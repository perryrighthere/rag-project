from dataclasses import dataclass, field
from typing import Any, TypedDict
from time import perf_counter
from rag_project.services.events import emit, observer as query_observer

from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

from rag_project.chat import OpenAICompatibleChatClient
from rag_project.qa import QAOrchestratorName, create_qa_orchestrator
from rag_project.retrieval import KnowledgeBaseRetriever


class QAState(TypedDict, total=False):
    rerank_enabled: bool
    generation_enabled: bool
    retrieval_query: str
    query: str
    kb_id: str
    filters: dict[str, Any]
    top_k: int
    top_n: int
    orchestrator: QAOrchestratorName
    include_agent_trace: bool
    filter_expr: str
    candidates: list[Document]
    reranked: list[Document]
    context: str
    answer: str
    citations: list[dict[str, Any]]
    agent_trace: list[dict[str, Any]]
    review_notes: str | None
    rerank_error: str | None
    error: str | None


@dataclass(frozen=True)
class QAResult:
    query: str
    answer: str
    filter_expr: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    reranked_documents: list[Document] = field(default_factory=list)
    rerank_error: str | None = None
    orchestrator: QAOrchestratorName = "single"
    agent_trace: list[dict[str, Any]] = field(default_factory=list)
    review_notes: str | None = None


class QAGraph:
    """Minimal LangGraph QA workflow for metadata-filtered retrieval and answer generation."""

    def __init__(
        self,
        *,
        retriever: KnowledgeBaseRetriever,
        chat_client: OpenAICompatibleChatClient,
        default_orchestrator: QAOrchestratorName = "single",
        agent_max_rounds: int = 3,
    ):
        self.retriever = retriever
        self.chat_client = chat_client
        self.default_orchestrator = default_orchestrator
        self.agent_max_rounds = max(1, agent_max_rounds)
        self._app = self._build_graph().compile()

    async def run(
        self,
        *,
        kb_id: str,
        query: str,
        filters: dict[str, Any],
        top_k: int,
        top_n: int | None = None,
        orchestrator: QAOrchestratorName | None = None,
        include_agent_trace: bool = False,
        retrieval_query: str | None = None,
        rerank_enabled: bool = True,
        generation_enabled: bool = True,
        observer=None,
    ) -> QAResult:
        from rag_project.services.query import validate_query
        from rag_project.qa.registry import ORCHESTRATORS
        validate_query(query, top_k, top_n)
        if (orchestrator or self.default_orchestrator) not in ORCHESTRATORS:
            raise ValueError("Unsupported QA orchestrator")
        limit = min(top_n or top_k, top_k)
        selected_orchestrator = orchestrator or self.default_orchestrator
        token = query_observer.set(observer or query_observer.get())
        try:
            state = await self._app.ainvoke(
                {
                    "rerank_enabled": rerank_enabled,
                    "generation_enabled": generation_enabled,
                    "kb_id": kb_id,
                    "query": query,
                    "retrieval_query": retrieval_query or query,
                    "filters": filters,
                    "top_k": top_k,
                    "top_n": limit,
                    "orchestrator": selected_orchestrator,
                    "include_agent_trace": include_agent_trace,
                }
            )
        finally:
            query_observer.reset(token)
        return QAResult(
            query=query,
            answer=state.get("answer") or "",
            filter_expr=state.get("filter_expr") or "",
            citations=list(state.get("citations") or []),
            reranked_documents=list(state.get("reranked") or []),
            rerank_error=state.get("rerank_error"),
            orchestrator=state.get("orchestrator", selected_orchestrator),
            agent_trace=list(state.get("agent_trace") or []),
            review_notes=state.get("review_notes"),
        )

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(QAState)
        graph.add_node("receive_query", self._observed("receive_query", self._receive_query))
        graph.add_node("build_metadata_filter", self._observed("build_metadata_filter", self._build_metadata_filter))
        graph.add_node("retrieve", self._observed("retrieve", self._retrieve))
        graph.add_node("rerank", self._observed("rerank", self._rerank))
        graph.add_node("generate_answer", self._observed("generate_answer", self._generate_answer))
        graph.add_node("return_answer", self._observed("return_answer", self._return_answer))

        graph.set_entry_point("receive_query")
        graph.add_edge("receive_query", "build_metadata_filter")
        graph.add_edge("build_metadata_filter", "retrieve")
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "generate_answer")
        graph.add_edge("generate_answer", "return_answer")
        graph.add_edge("return_answer", END)
        return graph

    def _observed(self, name, function):
        async def run(state):
            await emit(name, status="running")
            start = perf_counter()
            try:
                result = await function(state)
            except Exception:
                await emit(name, status="failed", elapsed_ms=round((perf_counter() - start) * 1000, 2))
                raise
            await emit(name, status="completed", elapsed_ms=round((perf_counter() - start) * 1000, 2), **result)
            return result
        return run

    async def _receive_query(self, state: QAState) -> dict[str, Any]:
        return {
            "query": state["query"].strip(),
            "filters": state.get("filters") or {},
        }

    async def _build_metadata_filter(self, state: QAState) -> dict[str, Any]:
        return {
            "filter_expr": self.retriever.build_filter_expr(
                kb_id=state["kb_id"],
                filters=state.get("filters") or {},
            )
        }

    async def _retrieve(self, state: QAState) -> dict[str, Any]:
        candidates = await self.retriever.retrieve_candidates(
            kb_id=state["kb_id"],
            query=state["retrieval_query"],
            filter_expr=state["filter_expr"],
            top_k=int(state["top_k"]),
        )
        return {"candidates": candidates}

    async def _rerank(self, state: QAState) -> dict[str, Any]:
        if not state.get("rerank_enabled", True):
            documents = list(state.get("candidates") or [])[:int(state["top_n"])]
            if hasattr(self.retriever, "assemble_context"):
                documents = self.retriever.assemble_context(documents)
            return {"reranked": documents, "rerank_error": None, "citations": [_citation(d) for d in documents]}
        reranked, rerank_error = await self.retriever.rerank_documents(
            query=state["query"],
            documents=list(state.get("candidates") or []),
            top_n=int(state["top_n"]),
        )
        if hasattr(self.retriever, "assemble_context"):
            reranked = self.retriever.assemble_context(reranked)
        return {
            "reranked": reranked,
            "rerank_error": rerank_error,
            "citations": [_citation(document) for document in reranked],
        }

    async def generate_from_evidence(self, query, evidence, citations, engine):
        return await self._generate_answer({"query":query, "reranked":evidence, "citations":citations,
                                            "orchestrator":engine, "include_agent_trace":True})

    async def _generate_answer(self, state: QAState) -> dict[str, Any]:
        if not state.get("generation_enabled", True):
            return {}
        import asyncio
        from rag_project.core.config import get_settings
        from rag_project.qa.policy import CallBudget, budget, choose_engine
        settings = get_settings()
        engine = state.get("orchestrator") or self.default_orchestrator
        if engine == "auto":
            engine, reason = await choose_engine(state["query"], state.get("reranked", []))
            await emit("routing", role=engine, content=reason, status="completed")
        orchestrator = create_qa_orchestrator(name=engine, chat_client=self.chat_client, max_rounds=self.agent_max_rounds)
        token = budget.set(CallBudget(settings.qa_call_budget))
        try:
            async with asyncio.timeout(settings.qa_deadline):
                result = await orchestrator.answer(query=state["query"], documents=list(state.get("reranked") or []),
                    citations=list(state.get("citations") or []))
        except TimeoutError:
            from rag_project.qa.base import QAOrchestratorExecutionError
            raise QAOrchestratorExecutionError("QA deadline exceeded") from None
        finally:
            budget.reset(token)
        from rag_project.qa.base import validated_chunk_ids
        validated_chunk_ids(result.answer, state.get("reranked") or [])
        return {
            "orchestrator": engine,
            "answer": result.answer,
            "review_notes": result.review_notes,
            "agent_trace": [step.to_dict() for step in result.agent_trace] if state.get("include_agent_trace") else [],
        }

    async def _return_answer(self, state: QAState) -> dict[str, Any]:
        return state


def _citation(document: Document) -> dict[str, Any]:
    metadata = document.metadata
    return {
        "chunk_id": metadata.get("chunk_id"),
        "document_id": metadata.get("document_id"),
        "source_uri": metadata.get("source_uri"),
        "index_version": metadata.get("index_version"),
        "context_origin": metadata.get("context_origin"),
        "heading_path": metadata.get("heading_path") or "",
        "page_start": metadata.get("page_start"),
        "page_end": metadata.get("page_end"),
        "score": metadata.get("score"),
        "rerank_score": metadata.get("rerank_score"),
    }
