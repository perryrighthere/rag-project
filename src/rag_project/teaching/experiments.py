import asyncio
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from rag_project.chat.openai_compatible import build_answer_prompt
from rag_project.graphs.qa import QAGraph
from rag_project.qa.base import QAOrchestratorName
from rag_project.services.query import resolve_intent
from rag_project.retrieval.intent import IntentAgent
from rag_project.qa.base import format_documents
from rag_project.teaching.dataset import load_dataset


class ExperimentRequest(BaseModel):
    kb_id: str | None = None
    auto_intent: bool = False
    query: str = Field(min_length=1, max_length=4000)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=8, ge=1, le=100)
    top_n: int = Field(default=4, ge=1, le=100)
    rerank: bool = True
    mode: Literal["search", "chat"] = "search"
    orchestrator: QAOrchestratorName = "single"

    @field_validator("query")
    @classmethod
    def strip_query(cls, value):
        if not value.strip():
            raise ValueError("问题不能为空")
        return value.strip()


def serialize_document(document) -> dict:
    return {"text": document.page_content, **document.metadata}


class RecordingChatClient:
    """Capture the actual generation prompts without logging credentials."""

    def __init__(self, client, report):
        self.client = client
        self.report = report
        self.config = client.config

    async def generate_text(self, prompt):
        self.report.setdefault("prompts", []).append(prompt)
        return await self.client.generate_text(prompt)

    async def generate_answer(self, *, query, documents):
        return await self.generate_text(build_answer_prompt(query, documents))


async def run_experiment(payload, *, store, reports, retriever_factory, chat_factory, settings) -> dict:
    start = perf_counter()
    report = {"id": f"exp_{uuid4().hex}", "created_at": datetime.now(timezone.utc).isoformat(),
              "status": "running", "request": payload.model_dump(mode="json"),
              "timings_ms": {}, "candidates": [], "matches": [], "answer": None,
              "models": {"embedding": settings.embedding_model, "embedding_dim": settings.embedding_dim,
                         "chat": settings.chat_model if payload.mode == "chat" else None,
                         "intent": settings.chat_model if payload.auto_intent else None,
                         "chat_temperature": settings.chat_temperature,
                         "chat_max_tokens": settings.chat_max_tokens,
                         "rerank": settings.rerank_model if payload.rerank and settings.rerank_base_url else None}}
    reports.save(report)
    phase = "snapshot"
    try:
        phase = "intent"
        stage = perf_counter()
        plan, kb_id, filters = await resolve_intent(payload, lambda: IntentAgent(store=store, chat_factory=chat_factory))
        retrieval_query = plan.retrieval_query if plan else payload.query
        if plan:
            report["intent"] = plan.model_dump(mode="json")
            report["models"]["intent"] = plan.model
            report["timings_ms"]["intent"] = round((perf_counter() - stage) * 1000, 2)
        report["effective_request"] = {"kb_id": kb_id, "filters": filters, "retrieval_query": retrieval_query}
        phase = "snapshot"
        kb = store.get_knowledge_base(kb_id)
        if kb is None:
            raise ValueError("知识库不存在")
        report["knowledge_base"] = kb.model_dump(mode="json")
        docs = store.list_documents(kb_id)
        report["documents"] = [{"document_id": doc.document_id, "filename": doc.filename,
            "status": doc.status, "metadata": doc.metadata,
            "parse_options": doc.parsed_document.parse_options if doc.parsed_document else {},
            "chunks": [chunk.model_dump(mode="json") for chunk in store.list_document_chunks(doc.document_id)]}
            for doc in docs]
        if not any(doc.status == "indexed" for doc in docs):
            raise ValueError("请先完成文档索引，再运行检索实验。")
        dataset = load_dataset()
        fixture_ids = {doc.parsed_document.parse_options.get("dataset_id") for doc in docs if doc.parsed_document}
        if dataset["id"] in fixture_ids:
            report["dataset"] = [doc.parsed_document.parse_options for doc in docs
                                 if doc.parsed_document and doc.parsed_document.parser == "teaching_fixture"]
            if all(item.get("dataset_sha256") == dataset["sha256"] for item in report["dataset"]):
                report["reference_questions"] = [q for q in dataset["questions"] if q["query"] == payload.query]
        async def observe(stage, details):
            nonlocal phase
            if stage in ("pi_tool", "pi_run", "agent", "model_call"):
                if stage == "pi_run":
                    report["models"]["pi"] = details.get("model")
                report.setdefault("execution_events", []).append({"stage": stage, **details})
                return
            phase = {"retrieve": "retrieval", "generate_answer": "generation"}.get(stage, stage)
            if details.get("status") != "completed":
                return
            if stage in ("retrieve", "rerank", "generate_answer"):
                report["timings_ms"][phase] = details.get("elapsed_ms", 0)
            if "filter_expr" in details:
                report["filter_expr"] = details["filter_expr"]
            if stage == "retrieve":
                report["candidates"] = [serialize_document(d) for d in details["candidates"]]
            if stage == "rerank":
                matches = details["reranked"]
                report.update(matches=[serialize_document(d) for d in matches],
                              context=format_documents(matches), citations=details["citations"],
                              rerank_error=details.get("rerank_error"))
                report["rerank_status"] = "disabled" if not payload.rerank else (
                    "fallback" if details.get("rerank_error") else (
                    "applied" if report["models"]["rerank"] else "not_configured"))
                if payload.mode == "chat" and payload.orchestrator == "single":
                    report["prompt"] = build_answer_prompt(payload.query, matches)
                reports.save(report)
        client = RecordingChatClient(chat_factory(), report) if payload.mode == "chat" else None
        result = await QAGraph(retriever=retriever_factory(), chat_client=client,
            agent_max_rounds=settings.qa_agent_max_rounds).run(
            kb_id=kb_id, query=payload.query, retrieval_query=retrieval_query, filters=filters,
            top_k=payload.top_k, top_n=payload.top_n, orchestrator=payload.orchestrator,
            include_agent_trace=True, rerank_enabled=payload.rerank,
            generation_enabled=payload.mode == "chat", observer=observe)
        if payload.mode == "chat":
            report.update(answer=result.answer, review_notes=result.review_notes, agent_trace=result.agent_trace)
        report["status"] = "succeeded"
    except asyncio.CancelledError:
        report.update(status="failed", failed_stage=phase, error="实验执行被中断，请重新运行。")
        raise
    except Exception as exc:
        if getattr(exc, "intent", None):
            report["intent"] = exc.intent
        error = str(exc)
        for secret in (settings.embedding_api_key, settings.chat_api_key, settings.rerank_api_key):
            if secret and secret != "EMPTY":
                error = error.replace(secret, "[redacted]")
        report.update(status="failed", failed_stage=phase, error=error)
    finally:
        report["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
        reports.save(report)
    return report
