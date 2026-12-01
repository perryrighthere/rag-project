from typing import Any, Literal

from pydantic import BaseModel, Field

from rag_project.chunking import ChunkRecord, ChunkingConfig
from rag_project.knowledge_base import MetadataSchema
from rag_project.qa import QAOrchestratorName


from rag_project.domain.records import (DocumentStatus, TaskStatus, new_id, KnowledgeBaseRecord, DocumentRecord, TaskRecord)


class KnowledgeBaseCreate(BaseModel):
    name: str
    description: str | None = None
    metadata_schema: MetadataSchema = Field(default_factory=MetadataSchema)
    chunking_config: ChunkingConfig = Field(default_factory=ChunkingConfig)


class KnowledgeBaseUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    chunking_config: ChunkingConfig | None = None


class DocumentMetadataUpdate(BaseModel):
    metadata: dict[str, Any]


class RetrievalSearchRequest(BaseModel):
    auto_intent: bool = False
    kb_id: str | None = None
    query: str = Field(min_length=1, max_length=4000)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=10, ge=1, le=100)
    top_n: int | None = Field(default=None, ge=1, le=100)


class RetrievalMatch(BaseModel):
    chunk_id: str
    document_id: str
    score: float | None = None
    rerank_score: float | None = None
    text: str
    source_uri: str | None = None
    heading_path: str = ""
    page_start: int | None = None
    page_end: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalSearchResponse(BaseModel):
    intent: dict[str, Any] | None = None
    query: str
    filter_expr: str
    matches: list[RetrievalMatch] = Field(default_factory=list)
    rerank_error: str | None = None


class DocumentChunksResponse(BaseModel):
    document_id: str
    chunks: list[ChunkRecord]


class ChatRequest(BaseModel):
    auto_intent: bool = False
    kb_id: str | None = None
    query: str = Field(min_length=1, max_length=4000)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=10, ge=1, le=100)
    top_n: int | None = Field(default=None, ge=1, le=100)
    orchestrator: QAOrchestratorName | None = None
    include_agent_trace: bool = False


class ChatCitation(BaseModel):
    index_version: str | None = None
    context_origin: str | None = None
    chunk_id: str | None = None
    document_id: str | None = None
    source_uri: str | None = None
    heading_path: str = ""
    page_start: int | None = None
    page_end: int | None = None
    score: float | None = None
    rerank_score: float | None = None


class ChatResponse(BaseModel):
    intent: dict[str, Any] | None = None
    query: str
    answer: str
    filter_expr: str
    citations: list[ChatCitation] = Field(default_factory=list)
    matches: list[RetrievalMatch] = Field(default_factory=list)
    rerank_error: str | None = None
    orchestrator: QAOrchestratorName = "single"
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)
    review_notes: str | None = None
