from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Protocol

from rag_project.domain.records import DocumentRecord, KnowledgeBaseRecord, TaskRecord
from rag_project.chunking import ChunkRecord


ACTIVE_TASK_STATUSES = frozenset({"pending", "running"})


@dataclass(frozen=True)
class DocumentMetadata:
    """Catalog projection; deliberately excludes uploaded files and parsed content."""

    document_id: str
    kb_id: str
    status: str
    metadata: dict[str, Any]


class Store(Protocol):
    def list_document_metadata(self) -> list[DocumentMetadata]:
        """Return metadata for non-deleted documents across knowledge bases."""
        ...

    def list_indexed_document_ids(
        self, kb_id: str, *, document_ids: Collection[str] | None = None,
    ) -> list[str]:
        ...

    def has_indexed_documents(self, kb_id: str) -> bool:
        ...

    def has_active_tasks(self, document_id: str) -> bool:
        ...

    def list_tasks(
        self, *, kb_id: str | None = None, statuses: Collection[str] | None = None,
    ) -> list[TaskRecord]:
        """Return matching tasks, newest first."""
        ...

    def count_document_chunks(self, document_id: str) -> int:
        ...

    async def delete_knowledge_base(self, kb_id: str) -> bool:
        ...

    def list_documents(self, kb_id: str) -> list[DocumentRecord]:
        ...

    async def bind_embedding(self, kb_id: str, model: str, dim: int) -> None:
        ...

    @property
    def knowledge_bases(self) -> dict[str, KnowledgeBaseRecord]:
        ...

    @property
    def documents(self) -> dict[str, DocumentRecord]:
        ...

    @property
    def tasks(self) -> dict[str, TaskRecord]:
        ...

    def list_knowledge_bases(self) -> list[KnowledgeBaseRecord]:
        ...

    def get_knowledge_base(self, kb_id: str) -> KnowledgeBaseRecord | None:
        ...

    def get_document(self, document_id: str) -> DocumentRecord | None:
        ...

    def get_task(self, task_id: str) -> TaskRecord | None:
        ...

    async def add_knowledge_base(self, record: KnowledgeBaseRecord) -> KnowledgeBaseRecord:
        ...

    async def update_knowledge_base(self, kb_id: str, **changes) -> KnowledgeBaseRecord | None:
        ...

    async def add_document(self, record: DocumentRecord) -> DocumentRecord:
        ...

    async def update_document(self, document_id: str, **changes) -> DocumentRecord | None:
        ...

    async def replace_document_chunks(self, document_id: str, chunks: list[ChunkRecord]) -> list[ChunkRecord]:
        ...

    def list_document_chunks(self, document_id: str) -> list[ChunkRecord]:
        ...

    async def add_task(self, record: TaskRecord) -> TaskRecord:
        ...

    async def update_task(self, task_id: str, **changes) -> TaskRecord | None:
        ...
