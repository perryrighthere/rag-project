from dataclasses import dataclass
import json
from typing import Any, Callable

from langchain_core.documents import Document

from rag_project.embeddings import OpenAICompatibleEmbeddingClient
from rag_project.knowledge_base import MetadataSchema
from rag_project.rerankers import Reranker
from rag_project.retrieval.filters import MilvusFilterBuilder
from rag_project.services.store import Store
from rag_project.vectorstores import MilvusSearchMatch, MilvusVectorStoreAdapter


EmbeddingClientFactory = Callable[[], OpenAICompatibleEmbeddingClient]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    score: float | None
    rerank_score: float | None
    text: str
    source_uri: str | None
    heading_path: str
    page_start: int | None
    page_end: int | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    filter_expr: str
    matches: list[RetrievedChunk]
    rerank_error: str | None = None


class KnowledgeBaseRetriever:
    """Coordinates schema-safe filter building, vector search, and rerank."""

    def __init__(
        self,
        *,
        store: Store,
        embedding_client_factory: EmbeddingClientFactory,
        vector_store: MilvusVectorStoreAdapter,
        reranker: Reranker,
        filter_builder: MilvusFilterBuilder | None = None,
    ):
        self.store = store
        self.embedding_client_factory = embedding_client_factory
        self.vector_store = vector_store
        self.reranker = reranker
        self.filter_builder = filter_builder or MilvusFilterBuilder()

    def metadata_schema_for(self, kb_id: str) -> MetadataSchema:
        knowledge_base = self.store.get_knowledge_base(kb_id)
        if knowledge_base is None:
            raise KeyError(f"Knowledge base not found: {kb_id}")
        return knowledge_base.metadata_schema

    def build_filter_expr(self, *, kb_id: str, filters: dict[str, Any]) -> str:
        expression = self.filter_builder.build(
            kb_id=kb_id,
            metadata_schema=self.metadata_schema_for(kb_id),
            filters=filters,
        )
        active_ids = list(self.store.active_targets(kb_id)) if hasattr(self.store, "active_targets") else self.store.list_indexed_document_ids(kb_id)
        # Database state is authoritative, including logical deletion and failed reindexing.
        return f"{expression} and document_id in {json.dumps(active_ids, ensure_ascii=False)}" if active_ids else f'{expression} and document_id == ""'

    async def retrieve_candidates(
        self,
        *,
        query: str,
        filter_expr: str,
        top_k: int,
        kb_id: str,
    ) -> list[Document]:
        knowledge_base = self.store.get_knowledge_base(kb_id)
        if knowledge_base is None:
            raise KeyError(kb_id)
        if not self.store.has_indexed_documents(kb_id):
            return []
        client = self.embedding_client_factory()
        if (knowledge_base.embedding_model, knowledge_base.embedding_dim) != (client.config.model, client.config.dim):
            raise ValueError("Embedding model/dimension mismatch. Restore the knowledge base's original model before querying.")
        await self.vector_store.validate_embedding(model=client.config.model, dim=client.config.dim)
        query_vector = await client.embed_query(query)
        from rag_project.core.config import get_settings
        hybrid = (getattr(self, "mode", None) or get_settings().retrieval_mode) == "hybrid"
        search = self.vector_store.hybrid_search if hybrid else self.vector_store.search
        matches = await search(
            **({"query": query} if hybrid else {}),
            query_vector=query_vector,
            filter_expr=filter_expr,
            top_k=top_k,
        )
        # Recheck after network I/O so a document deleted during search is excluded too.
        if hasattr(self.store, "active_targets"):
            targets = self.store.active_targets(kb_id)
            documents = []
            for match in matches:
                if match.document_id in targets:
                    document = _search_match_to_document(match)
                    document.metadata.update(document_id=targets[match.document_id], index_version=match.document_id)
                    documents.append(document)
            return documents
        active_ids = set(self.store.list_indexed_document_ids(
            kb_id, document_ids={match.document_id for match in matches},
        ))
        return [_search_match_to_document(match) for match in matches if match.document_id in active_ids]

    async def rerank_documents(
        self,
        *,
        query: str,
        documents: list[Document],
        top_n: int,
    ) -> tuple[list[Document], str | None]:
        try:
            return await self.reranker.rerank(query, documents, top_n), None
        except Exception as exc:
            return documents[:top_n], str(exc)

    def assemble_context(self, documents):
        from rag_project.core.config import get_settings
        from rag_project.retrieval.context import assemble
        return assemble(self.store, documents, get_settings())

    async def search(
        self,
        *,
        kb_id: str,
        query: str,
        filters: dict[str, Any],
        top_k: int,
        top_n: int | None = None,
        retrieval_query: str | None = None,
    ) -> RetrievalResult:
        from rag_project.services.query import validate_query
        validate_query(query, top_k, top_n)
        limit = min(top_n or top_k, top_k)
        filter_expr = self.build_filter_expr(kb_id=kb_id, filters=filters)
        candidates = await self.retrieve_candidates(query=retrieval_query or query, filter_expr=filter_expr, top_k=top_k, kb_id=kb_id)
        reranked, rerank_error = await self.rerank_documents(query=query, documents=candidates, top_n=limit)
        return RetrievalResult(
            query=query,
            filter_expr=filter_expr,
            matches=[_document_to_retrieved_chunk(document) for document in reranked],
            rerank_error=rerank_error,
        )


def _search_match_to_document(match: MilvusSearchMatch) -> Document:
    source_metadata = dict(match.metadata)
    metadata = {
        **source_metadata,
        "_source_metadata": source_metadata,
        "chunk_id": match.chunk_id,
        "document_id": match.document_id,
        "score": match.score,
        "source_uri": match.source_uri,
        "heading_path": match.heading_path,
        "page_start": match.page_start,
        "page_end": match.page_end,
    }
    return Document(page_content=match.text, metadata=metadata)


def _document_to_retrieved_chunk(document: Document) -> RetrievedChunk:
    metadata = document.metadata
    return RetrievedChunk(
        chunk_id=str(metadata.get("chunk_id") or ""),
        document_id=str(metadata.get("document_id") or ""),
        score=_optional_float(metadata.get("score")),
        rerank_score=_optional_float(metadata.get("rerank_score")),
        text=document.page_content,
        source_uri=metadata.get("source_uri"),
        heading_path=str(metadata.get("heading_path") or ""),
        page_start=metadata.get("page_start"),
        page_end=metadata.get("page_end"),
        metadata=dict(metadata.get("_source_metadata") or {}),
    )


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None
