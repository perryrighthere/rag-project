"""Shared indexing operations for the standalone API job and ingestion graph."""

from collections.abc import Callable
from dataclasses import dataclass

from rag_project.chunking import ChunkRecord
from rag_project.embeddings import OpenAICompatibleEmbeddingClient
from rag_project.knowledge_base import MetadataSchema
from rag_project.services.store import Store
from rag_project.vectorstores import MilvusVectorStoreAdapter


EmbeddingClientFactory = Callable[[], OpenAICompatibleEmbeddingClient]


@dataclass(frozen=True)
class EmbeddedChunks:
    chunks: list[ChunkRecord]
    vectors: list[list[float]]
    embedding_model: str
    embedding_dim: int

    def validate(self) -> None:
        if len(self.chunks) != len(self.vectors):
            raise ValueError("chunks and vectors must have the same length")
        if any(len(vector) != self.embedding_dim for vector in self.vectors):
            raise ValueError("Vector dimension does not match the collection")


class DocumentIndexer:
    """Keep model checks and vector/SQL replacement consistent across both flows.

    Callers own task progress and document status. Replacement is not an atomic
    transaction across Milvus and SQL; a failed job must keep the document out of retrieval.
    """

    def __init__(
        self, *, store: Store, embedding_client_factory: EmbeddingClientFactory,
        vector_store: MilvusVectorStoreAdapter,
    ):
        self.store = store
        self.embedding_client_factory = embedding_client_factory
        self.vector_store = vector_store

    async def embed(
        self, chunks: list[ChunkRecord], *, kb_id: str, metadata_schema: MetadataSchema,
    ) -> EmbeddedChunks:
        client = self.embedding_client_factory()
        model, dim = client.config.model, client.config.dim
        await self.store.bind_embedding(kb_id, model, dim)
        await self.vector_store.ensure_collection(
            embedding_dim=dim, embedding_model=model, metadata_schema=metadata_schema,
        )
        vectors = await client.embed_documents([chunk.text for chunk in chunks])
        batch = EmbeddedChunks(
            chunks=[chunk.model_copy(update={"embedding_model": model, "embedding_dim": dim}) for chunk in chunks],
            vectors=vectors, embedding_model=model, embedding_dim=dim,
        )
        batch.validate()
        return batch

    async def replace(
        self, batch: EmbeddedChunks, *, kb_id: str, document_id: str, metadata_schema: MetadataSchema,
    ) -> list[ChunkRecord]:
        # Validate the complete embedding result before deleting the previous vectors.
        batch.validate()
        if any(chunk.kb_id != kb_id or chunk.document_id != document_id for chunk in batch.chunks):
            raise ValueError("Chunks must belong to the document being indexed")
        await self.vector_store.delete_document_chunks(kb_id=kb_id, document_id=document_id)
        await self.vector_store.upsert_chunks(
            batch.chunks, batch.vectors, metadata_schema=metadata_schema,
            embedding_dim=batch.embedding_dim, embedding_model=batch.embedding_model,
        )
        return await self.store.replace_document_chunks(document_id, batch.chunks)
