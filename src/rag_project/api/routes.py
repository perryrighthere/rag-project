import json

from fastapi import Query, APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile, status

from rag_project.api.dependencies import (
    get_embedding_client,
    get_intent_agent,
    get_ingestion_graph,
    get_parser,
    get_qa_graph,
    get_retriever,
    get_vector_store,
)
from rag_project.api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentChunksResponse,
    DocumentMetadataUpdate,
    DocumentRecord,
    KnowledgeBaseCreate,
    KnowledgeBaseRecord,
    KnowledgeBaseUpdate,
    MetadataSchema,
    RetrievalMatch,
    RetrievalSearchRequest,
    RetrievalSearchResponse,
    TaskRecord,
)
from rag_project.core.config import get_settings
from rag_project.db import get_store
from rag_project.knowledge_base import MetadataValidationError
from rag_project.qa import QAOrchestratorError
from rag_project.qa.base import QAOrchestratorBusyError
from rag_project.retrieval.intent import IntentRequest, IntentPlan, IntentError


router = APIRouter()


def _store():
    return get_store()


def _require_idle(document_id: str) -> None:
    if _store().has_active_tasks(document_id):
        raise HTTPException(status_code=409, detail="Document has an active task; wait for it to finish.")


def _configured_service(factory):
    try:
        return factory()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Service configuration failed: {exc}") from exc


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def _create_document_task(task_type: str, document_id: str, *, force_parse=False) -> TaskRecord:
    try:
        record = TaskRecord(task_type=task_type, document_id=document_id)
        if get_settings().durable_document_jobs:
            return await _store().add_task(record, queued=True, force_parse=force_parse)
        return await _store().add_task(record)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/knowledge-bases", response_model=KnowledgeBaseRecord, status_code=status.HTTP_201_CREATED)
async def create_knowledge_base(payload: KnowledgeBaseCreate) -> KnowledgeBaseRecord:
    return await _store().add_knowledge_base(KnowledgeBaseRecord(**payload.model_dump()))


@router.get("/knowledge-bases", response_model=list[KnowledgeBaseRecord])
async def list_knowledge_bases() -> list[KnowledgeBaseRecord]:
    return _store().list_knowledge_bases()


@router.get("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseRecord)
async def get_knowledge_base(kb_id: str) -> KnowledgeBaseRecord:
    record = _store().get_knowledge_base(kb_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found")
    return record


@router.patch("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseRecord)
async def update_knowledge_base(kb_id: str, payload: KnowledgeBaseUpdate) -> KnowledgeBaseRecord:
    changes = payload.model_dump(exclude_unset=True)
    record = await _store().update_knowledge_base(kb_id, **changes)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found")
    return record


@router.patch("/knowledge-bases/{kb_id}/metadata-schema", response_model=KnowledgeBaseRecord)
async def update_metadata_schema(kb_id: str, payload: MetadataSchema) -> KnowledgeBaseRecord:
    record = await _store().update_knowledge_base(kb_id, metadata_schema=payload)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found")
    return record


@router.delete("/knowledge-bases/{kb_id}")
async def delete_knowledge_base(kb_id: str) -> dict:
    try:
        deleted = await _store().delete_knowledge_base(kb_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Knowledge base not found")
    return {"kb_id": kb_id, "deleted": True}


@router.post("/knowledge-bases/{kb_id}/documents", response_model=DocumentRecord, status_code=status.HTTP_201_CREATED)
async def upload_document(
    kb_id: str,
    file: UploadFile = File(...),
    metadata: str = Form(default="{}"),
) -> DocumentRecord:
    knowledge_base = _store().get_knowledge_base(kb_id)
    if knowledge_base is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found")
    try:
        parsed_metadata = json.loads(metadata)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="metadata must be a JSON object") from exc
    if not isinstance(parsed_metadata, dict):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="metadata must be a JSON object")
    try:
        knowledge_base.metadata_schema.validate_document_metadata(parsed_metadata)
    except MetadataValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    content = await file.read()
    record = DocumentRecord(
        kb_id=kb_id,
        filename=file.filename or "document",
        content_type=file.content_type,
        metadata=parsed_metadata,
        file_content=content,
    )
    try:
        return await _store().add_document(record)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/documents/{document_id}", response_model=DocumentRecord)
async def get_document(document_id: str) -> DocumentRecord:
    record = _store().get_document(document_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return record


@router.get("/knowledge-bases/{kb_id}/documents", response_model=list[DocumentRecord])
async def list_documents(kb_id: str) -> list[DocumentRecord]:
    await get_knowledge_base(kb_id)
    return _store().list_documents(kb_id)


@router.get("/knowledge-bases/{kb_id}/tasks", response_model=list[TaskRecord])
async def list_knowledge_base_tasks(kb_id: str) -> list[TaskRecord]:
    await get_knowledge_base(kb_id)
    return _store().list_tasks(kb_id=kb_id)


@router.get("/documents/{document_id}/chunks", response_model=DocumentChunksResponse)
async def list_document_chunks(document_id: str) -> DocumentChunksResponse:
    if _store().get_document(document_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return DocumentChunksResponse(document_id=document_id, chunks=_store().list_document_chunks(document_id))


@router.patch("/documents/{document_id}/metadata", response_model=DocumentRecord)
async def update_document_metadata(document_id: str, payload: DocumentMetadataUpdate) -> DocumentRecord:
    _require_idle(document_id)
    store = _store()
    document = store.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    if document.status == "deleted":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Deleted document metadata cannot be updated")

    knowledge_base = store.get_knowledge_base(document.kb_id)
    if knowledge_base is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found")
    try:
        knowledge_base.metadata_schema.validate_document_metadata(payload.metadata)
    except MetadataValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    schema_fields = set(knowledge_base.metadata_schema.field_map)
    chunks = store.list_document_chunks(document_id)
    updated_chunks = [
        chunk.model_copy(
            update={
                "metadata": {
                    **{key: value for key, value in chunk.metadata.items() if key not in schema_fields},
                    **payload.metadata,
                }
            }
        )
        for chunk in chunks
    ]
    if updated_chunks:
        try:
            vector_chunks = updated_chunks
            if hasattr(store, "active_targets"):
                targets = store.active_targets(document.kb_id, document_ids=[document_id])
                target = next(iter(targets), document_id)
                vector_chunks = [c.model_copy(update={"document_id": target}) for c in updated_chunks]
            await get_vector_store().update_chunk_metadata(
                vector_chunks,
                metadata_schema=knowledge_base.metadata_schema,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to synchronize metadata to Milvus: {exc}",
            ) from exc
        await store.replace_document_chunks(document_id, updated_chunks)

    updated = await store.update_document(document_id, metadata=payload.metadata)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return updated


@router.delete("/documents/{document_id}", response_model=DocumentRecord)
async def delete_document(document_id: str) -> DocumentRecord:
    _require_idle(document_id)
    record = await _store().update_document(document_id, status="deleted")
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return record


@router.post("/documents/{document_id}/parse", response_model=TaskRecord, status_code=status.HTTP_202_ACCEPTED)
async def parse_document(document_id: str, background_tasks: BackgroundTasks) -> TaskRecord:
    _require_idle(document_id)
    document = _store().get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    if document.status == "deleted":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Deleted documents cannot be parsed")
    if document.file_content is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Document file content is unavailable")

    if get_settings().durable_document_jobs:
        return await _create_document_task("parse", document_id, force_parse=True)
    parser = _configured_service(get_parser)
    task = await _create_document_task("parse", document_id)
    await _store().update_document(document_id, status="parsing", error=None)
    background_tasks.add_task(_run_parse_task, task.task_id, document_id, parser)
    return task


@router.post("/documents/{document_id}/index", response_model=TaskRecord, status_code=status.HTTP_202_ACCEPTED)
async def index_document(document_id: str, background_tasks: BackgroundTasks) -> TaskRecord:
    _require_idle(document_id)
    document = _store().get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    if document.status == "deleted":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Deleted documents cannot be indexed")
    if document.parsed_document is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Document must be parsed before indexing")

    if get_settings().durable_document_jobs:
        return await _create_document_task("index", document_id)
    vector_store = _configured_service(get_vector_store)
    task = await _create_document_task("index", document_id)
    await _store().update_document(document_id, status="chunking", error=None)
    background_tasks.add_task(
        _run_index_task,
        task.task_id,
        document_id,
        get_embedding_client,
        vector_store,
    )
    return task


@router.post("/documents/{document_id}/reindex", response_model=TaskRecord, status_code=status.HTTP_202_ACCEPTED)
async def reindex_document(document_id: str, background_tasks: BackgroundTasks) -> TaskRecord:
    document = _store().get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    if document.parsed_document is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Document must be parsed before reindexing")
    return await index_document(document_id, background_tasks)


@router.post("/documents/{document_id}/ingest", response_model=TaskRecord, status_code=status.HTTP_202_ACCEPTED)
async def ingest_document(document_id: str, background_tasks: BackgroundTasks, force_parse: bool = False) -> TaskRecord:
    _require_idle(document_id)
    document = _store().get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    if document.status == "deleted":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Deleted documents cannot be ingested")
    if document.file_content is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Document file content is unavailable")

    if get_settings().durable_document_jobs:
        return await _create_document_task("ingest", document_id, force_parse=force_parse)
    graph = _configured_service(get_ingestion_graph)
    task = await _create_document_task("ingest", document_id)
    background_tasks.add_task(graph.run, task_id=task.task_id, document_id=document_id, **({"force_parse": True} if force_parse else {}))
    return task


@router.get("/tasks/{task_id}", response_model=TaskRecord)
async def get_task(task_id: str) -> TaskRecord:
    record = _store().get_task(task_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    return record


@router.post("/intent/plan", response_model=IntentPlan)
async def plan_intent(payload: IntentRequest) -> IntentPlan:
    try:
        return await get_intent_agent().plan(payload.query)
    except IntentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _resolve_intent(payload):
    from rag_project.services.query import resolve_intent, QueryValidationError
    try:
        return await resolve_intent(payload, get_intent_agent)
    except QueryValidationError as exc:
        detail = {"message": str(exc), "intent": exc.intent} if exc.intent else str(exc)
        raise HTTPException(status_code=422, detail=detail) from exc


@router.post("/retrieval/search", response_model=RetrievalSearchResponse)
async def search(payload: RetrievalSearchRequest) -> RetrievalSearchResponse:
    plan, kb_id, filters = await _resolve_intent(payload)
    try:
        result = await get_retriever().search(
            kb_id=kb_id,
            query=payload.query,
            **({"retrieval_query": plan.retrieval_query} if plan else {}),
            filters=filters,
            top_k=payload.top_k,
            top_n=payload.top_n,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found") from exc
    except MetadataValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    return RetrievalSearchResponse(
        intent=plan.model_dump() if plan else None,
        query=result.query,
        filter_expr=result.filter_expr,
        rerank_error=result.rerank_error,
        matches=[
            RetrievalMatch(
                chunk_id=match.chunk_id,
                document_id=match.document_id,
                score=match.score,
                rerank_score=match.rerank_score,
                text=match.text,
                source_uri=match.source_uri,
                heading_path=match.heading_path,
                page_start=match.page_start,
                page_end=match.page_end,
                metadata=match.metadata,
            )
            for match in result.matches
        ],
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    plan, kb_id, filters = await _resolve_intent(payload)
    try:
        result = await get_qa_graph().run(
            kb_id=kb_id,
            query=payload.query,
            **({"retrieval_query": plan.retrieval_query} if plan else {}),
            filters=filters,
            top_k=payload.top_k,
            top_n=payload.top_n,
            orchestrator=payload.orchestrator,
            include_agent_trace=payload.include_agent_trace,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found") from exc
    except MetadataValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except QAOrchestratorBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "3"}) from exc
    except QAOrchestratorError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    return ChatResponse(
        intent=plan.model_dump() if plan else None,
        query=result.query,
        answer=result.answer,
        filter_expr=result.filter_expr,
        citations=result.citations,
        rerank_error=result.rerank_error,
        orchestrator=result.orchestrator,
        agent_trace=result.agent_trace,
        review_notes=result.review_notes,
        matches=[
            RetrievalMatch(
                chunk_id=str(document.metadata.get("chunk_id") or ""),
                document_id=str(document.metadata.get("document_id") or ""),
                score=document.metadata.get("score"),
                rerank_score=document.metadata.get("rerank_score"),
                text=document.page_content,
                source_uri=document.metadata.get("source_uri"),
                heading_path=str(document.metadata.get("heading_path") or ""),
                page_start=document.metadata.get("page_start"),
                page_end=document.metadata.get("page_end"),
                metadata=dict(document.metadata.get("_source_metadata") or {}),
            )
            for document in result.reranked_documents
        ],
    )


async def _run_parse_task(task_id, document_id, parser):
    from rag_project.services.documents import run_parse_task
    await run_parse_task(task_id, document_id, parser, store=_store())


async def _run_index_task(task_id, document_id, embedding_client_factory, vector_store):
    from rag_project.services.documents import run_index_task
    await run_index_task(task_id, document_id, embedding_client_factory, vector_store, store=_store())


@router.get("/capabilities")
async def get_capabilities():
    from rag_project.qa.registry import capabilities
    return await capabilities()

@router.post("/tasks/{task_id}/cancel", status_code=202)
async def cancel_document_job(task_id: str):
    try:
        _store().cancel_job(task_id)
        return {"task_id": task_id, "cancel_requested": True}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


@router.post("/documents/{document_id}/purge", status_code=202)
async def purge_document(document_id: str):
    if not get_settings().durable_document_jobs:
        raise HTTPException(409, "Permanent deletion requires the document worker")
    _require_idle(document_id)
    if not _store().get_document(document_id):
        raise HTTPException(404, "Document not found")
    return await _create_document_task("purge", document_id)


@router.get("/documents/{document_id}/location")
async def source_location(document_id: str):
    kb_id = _store().document_location(document_id)
    if kb_id is None:
        raise HTTPException(404, "The cited document is unavailable")
    return {"kb_id": kb_id}


@router.get("/documents/{document_id}/original")
async def download_original(document_id: str, preview: bool = False):
    from urllib.parse import quote
    from fastapi.responses import Response
    doc = _store().get_document(document_id)
    if doc is None or doc.status == "deleted" or doc.file_content is None:
        raise HTTPException(404, "Original file unavailable")
    if preview:
        if doc.filename.lower().endswith(".pdf") and doc.file_content.startswith(b"%PDF-"):
            media_type = "application/pdf"
        elif doc.filename.lower().endswith((".md", ".markdown", ".txt", ".csv", ".tsv", ".json")):
            media_type = "text/plain"
        else:
            raise HTTPException(415, "Download this file to view the original")
        return Response(doc.file_content, media_type=media_type, headers={
            "Content-Security-Policy": "sandbox; default-src 'none'", "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store"})
    return Response(doc.file_content, media_type="application/octet-stream", headers={
        "Content-Disposition": "attachment; filename*=UTF-8''" + quote(doc.filename, safe=""),
        "X-Content-Type-Options": "nosniff"})

@router.get("/documents/{document_id}/chunks/page")
async def chunk_page(document_id: str, offset: int = Query(0, ge=0), limit: int = Query(40, ge=1, le=100),
                     q: str = Query("", max_length=500), anchor: str | None = None):
    try:
        return _store().chunk_page(document_id, offset, limit, q, anchor)
    except KeyError:
        raise HTTPException(404, "Requested document or chunk version is unavailable") from None


@router.get("/knowledge-bases/{kb_id}/documents/page")
async def document_page(kb_id: str, offset: int = Query(0, ge=0), limit: int = Query(40, ge=1, le=100),
                        q: str = Query("", max_length=500), anchor: str | None = None):
    await get_knowledge_base(kb_id)
    return _store().document_page(kb_id, q, offset, limit, anchor)
