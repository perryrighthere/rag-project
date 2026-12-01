"""Shared indexing operations for the standalone API job and ingestion graph."""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
from uuid import uuid4
import logging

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

    Callers own task progress. SQL publishes the active revision only after Milvus verifies it.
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
        texts = [chunk.text for chunk in chunks]
        if hasattr(self.store, "cached_vectors"):
            signature = [model, dim, getattr(client.config, "base_url", None)]
            keys = [hashlib.sha256(json.dumps([signature, text], ensure_ascii=False).encode()).hexdigest() for text in texts]
            cached = self.store.cached_vectors(kb_id, list(set(keys)))
            missing = {key: text for key, text in zip(keys, texts) if key not in cached}
            if missing:
                fresh = await client.embed_documents(list(missing.values()))
                if len(fresh) != len(missing) or any(len(v) != dim for v in fresh):
                    raise ValueError("Embedding result does not match the expected count or dimension")
                values = dict(zip(missing, fresh))
                self.store.cache_vectors(kb_id, values)
                cached.update(values)
            vectors = [cached[key] for key in keys]
        else:
            vectors = await client.embed_documents(texts)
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
        if hasattr(self.store, "stage_revision"):
            version = uuid4().hex
            previous = self.store.stage_revision(document_id, version)
            chunks = [c.model_copy(update={"chunk_id": f"chunk_{version}_{i}"}) for i, c in enumerate(batch.chunks)]
            staged = [c.model_copy(update={"document_id": version}) for c in chunks]
            await self.vector_store.upsert_chunks(staged, batch.vectors, metadata_schema=metadata_schema,
                embedding_dim=batch.embedding_dim, embedding_model=batch.embedding_model)
            if hasattr(self.vector_store, "verify_chunks"):
                await self.vector_store.verify_chunks([c.chunk_id for c in staged])
            published = await self.store.replace_document_chunks(document_id, chunks, revision=version,
                embedding_model=batch.embedding_model, embedding_dim=batch.embedding_dim)
            retired = set(self.store.inactive_revisions(document_id))
            if previous:
                retired.add(previous)  # Includes legacy vectors stored under the logical document ID.
            for inactive in retired:
                try:
                    await self.vector_store.delete_document_chunks(kb_id=kb_id, document_id=inactive)
                    self.store.forget_revision(document_id, inactive)
                except Exception:
                    logging.getLogger(__name__).warning("Inactive revision retained for document purge")
            return published
        await self.vector_store.delete_document_chunks(kb_id=kb_id, document_id=document_id)
        await self.vector_store.upsert_chunks(
            batch.chunks, batch.vectors, metadata_schema=metadata_schema,
            embedding_dim=batch.embedding_dim, embedding_model=batch.embedding_model,
        )
        return await self.store.replace_document_chunks(document_id, batch.chunks)
