from collections.abc import Callable, Collection
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import and_, delete, func, insert, or_, select, update
from sqlalchemy.orm import Session

from rag_project.domain.records import DocumentRecord, KnowledgeBaseRecord, TaskRecord
from rag_project.chunking import ChunkRecord, ChunkingConfig
from rag_project.db.models import JobLeaseModel, EmbeddingCacheModel, IndexRevisionModel, ChunkModel, DocumentModel, IngestionTaskModel, KnowledgeBaseModel
from rag_project.knowledge_base import MetadataSchema
from rag_project.parsers import ParsedDocument
from rag_project.services.store import ACTIVE_TASK_STATUSES, DocumentMetadata


SessionFactory = Callable[[], Session]


class SQLAlchemyStore:
    """Small repository facade over SQLAlchemy ORM models.

    The public methods intentionally mirror `InMemoryStore` so API routes,
    retrieval, and graph code can depend on one narrow persistence contract.
    """

    def __init__(self, session_factory: SessionFactory):
        self._session_factory = session_factory

    def list_document_metadata(self) -> list[DocumentMetadata]:
        with self._session_factory() as session:
            rows = session.execute(select(
                DocumentModel.id, DocumentModel.kb_id, DocumentModel.status, DocumentModel.metadata_json,
            ).where(DocumentModel.status != "deleted")).all()
            return [DocumentMetadata(row.id, row.kb_id, row.status, dict(row.metadata_json or {})) for row in rows]

    def active_targets(self, kb_id, *, document_ids=None):
        statement = select(DocumentModel.id, DocumentModel.active_revision).where(
            DocumentModel.kb_id == kb_id, DocumentModel.status != "deleted",
            or_(DocumentModel.status == "indexed", DocumentModel.active_revision.is_not(None))
        ).order_by(DocumentModel.created_at)
        if document_ids is not None:
            statement = statement.where(DocumentModel.id.in_(document_ids))
        with self._session_factory() as session:
            return {revision or doc: doc for doc, revision in session.execute(statement)}

    def list_indexed_document_ids(self, kb_id, *, document_ids=None):
        return list(self.active_targets(kb_id, document_ids=document_ids).values())

    def has_indexed_documents(self, kb_id):
        with self._session_factory() as session:
            return bool(session.scalar(select(select(DocumentModel.id).where(DocumentModel.kb_id == kb_id,
                DocumentModel.status != "deleted", or_(DocumentModel.status == "indexed",
                DocumentModel.active_revision.is_not(None))).exists())))

    def stage_revision(self, doc, revision):
        with self._session_factory.begin() as session:
            document = session.get(DocumentModel, doc)
            if document is None or document.status == "deleted":
                raise ValueError("Document is unavailable")
            session.add(IndexRevisionModel(document_id=doc, revision=revision))
            return document.active_revision

    def fixture_options(self, kb_id):
        with self._session_factory() as session:
            rows = session.execute(select(DocumentModel.id, DocumentModel.parsed_document_json["parse_options"]).where(
                DocumentModel.kb_id == kb_id, DocumentModel.status != "deleted"))
            return {doc: options for doc, options in rows if options is not None}

    def find_parsed(self, kb_id, signature):
        with self._session_factory() as session:
            payload = session.scalar(select(DocumentModel.parsed_document_json).where(
                DocumentModel.kb_id == kb_id, DocumentModel.status != "deleted",
                DocumentModel.parse_signature == signature).limit(1))
            return ParsedDocument.model_validate(payload) if payload else None

    def inactive_revisions(self, document_id):
        with self._session_factory() as session:
            return list(session.scalars(select(IndexRevisionModel.revision).join(DocumentModel).where(
                DocumentModel.id == document_id, IndexRevisionModel.revision != DocumentModel.active_revision)))

    def forget_revision(self, document_id, revision):
        with self._session_factory.begin() as session:
            session.execute(delete(IndexRevisionModel).where(IndexRevisionModel.document_id == document_id,
                                                           IndexRevisionModel.revision == revision))

    def cached_vectors(self, kb_id, digests):
        found = {}
        with self._session_factory() as session:
            for offset in range(0, len(digests), 400):
                rows = session.execute(select(EmbeddingCacheModel.digest, EmbeddingCacheModel.vector).where(
                    EmbeddingCacheModel.kb_id == kb_id, EmbeddingCacheModel.digest.in_(digests[offset:offset+400])))
                found.update(rows.all())
        return found

    def cache_vectors(self, kb_id, values):
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert
        with self._session_factory.begin() as session:
            add = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
            rows = [dict(kb_id=kb_id, digest=key, vector=vector) for key, vector in values.items()]
            if rows:
                session.execute(add(EmbeddingCacheModel).on_conflict_do_nothing(), rows)

    def is_queued(self, task_id):
        with self._session_factory() as session:
            return session.get(JobLeaseModel, task_id) is not None

    def cancel_job(self, task_id):
        with self._session_factory.begin() as session:
            task = session.get(IngestionTaskModel, task_id)
            job = session.get(JobLeaseModel, task_id)
            if not task or not job or task.status not in {"running", "pending"}:
                raise ValueError("Only an active queued job can be cancelled")
            job.cancel_requested = True

    def has_active_tasks(self, document_id: str) -> bool:
        with self._session_factory() as session:
            return bool(session.scalar(select(select(IngestionTaskModel.id).where(
                IngestionTaskModel.document_id == document_id,
                IngestionTaskModel.status.in_(ACTIVE_TASK_STATUSES),
            ).exists())))

    def list_tasks(
        self, *, kb_id: str | None = None, statuses: Collection[str] | None = None,
    ) -> list[TaskRecord]:
        statement = select(IngestionTaskModel)
        if kb_id is not None:
            statement = statement.join(DocumentModel).where(DocumentModel.kb_id == kb_id)
        if statuses is not None:
            statement = statement.where(IngestionTaskModel.status.in_(statuses))
        with self._session_factory() as session:
            return [_task_to_record(row) for row in session.scalars(
                statement.order_by(IngestionTaskModel.created_at.desc())
            )]

    def count_document_chunks(self, document_id: str) -> int:
        with self._session_factory() as session:
            return session.scalar(select(func.count()).select_from(ChunkModel).where(
                ChunkModel.document_id == document_id,
            ))

    def list_documents(self, kb_id: str) -> list[DocumentRecord]:
        with self._session_factory() as session:
            records = session.scalars(select(DocumentModel).where(DocumentModel.kb_id == kb_id)
                                      .order_by(DocumentModel.created_at)).all()
            return [_document_to_record(record) for record in records]

    async def delete_knowledge_base(self, kb_id: str) -> bool:
        with self._session_factory() as session:
            model = session.scalar(select(KnowledgeBaseModel).where(KnowledgeBaseModel.id == kb_id).with_for_update())
            if model is None:
                return False
            active = session.scalar(select(IngestionTaskModel.id).join(DocumentModel).where(
                DocumentModel.kb_id == kb_id, IngestionTaskModel.status.in_(["pending", "running"])).limit(1))
            if active:
                raise ValueError("知识库中有正在执行的任务，请等待任务结束后再删除。")
            documents = select(DocumentModel.id).where(DocumentModel.kb_id == kb_id)
            tasks = select(IngestionTaskModel.id).where(IngestionTaskModel.document_id.in_(documents))
            session.execute(delete(JobLeaseModel).where(JobLeaseModel.task_id.in_(tasks)))
            session.execute(delete(IndexRevisionModel).where(IndexRevisionModel.document_id.in_(documents)))
            session.execute(delete(EmbeddingCacheModel).where(EmbeddingCacheModel.kb_id == kb_id))
            session.delete(model)  # ORM cascades documents, chunks and tasks in this transaction.
            session.commit()
            return True

    async def bind_embedding(self, kb_id: str, model: str, dim: int) -> None:
        # Compare-and-set prevents two first indexing jobs from claiming different models.
        with self._session_factory() as session:
            result = session.execute(update(KnowledgeBaseModel).where(
                KnowledgeBaseModel.id == kb_id,
                or_(and_(KnowledgeBaseModel.embedding_model.is_(None), KnowledgeBaseModel.embedding_dim.is_(None)),
                    and_(KnowledgeBaseModel.embedding_model == model, KnowledgeBaseModel.embedding_dim == dim)),
            ).values(embedding_model=model, embedding_dim=dim))
            if result.rowcount != 1:
                raise ValueError("Embedding model/dimension mismatch. Use the original model or a new knowledge base and collection.")
            session.commit()

    @property
    def knowledge_bases(self) -> dict[str, KnowledgeBaseRecord]:
        with self._session_factory() as session:
            records = session.scalars(select(KnowledgeBaseModel)).all()
            return {record.id: _kb_to_record(record) for record in records}

    @property
    def documents(self) -> dict[str, DocumentRecord]:
        with self._session_factory() as session:
            records = session.scalars(select(DocumentModel)).all()
            return {record.id: _document_to_record(record) for record in records}

    @property
    def tasks(self) -> dict[str, TaskRecord]:
        with self._session_factory() as session:
            records = session.scalars(select(IngestionTaskModel)).all()
            return {record.id: _task_to_record(record) for record in records}

    def list_knowledge_bases(self) -> list[KnowledgeBaseRecord]:
        with self._session_factory() as session:
            records = session.scalars(select(KnowledgeBaseModel).order_by(KnowledgeBaseModel.created_at)).all()
            return [_kb_to_record(record) for record in records]

    def get_knowledge_base(self, kb_id: str) -> KnowledgeBaseRecord | None:
        with self._session_factory() as session:
            model = session.get(KnowledgeBaseModel, kb_id)
            return _kb_to_record(model) if model else None

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._session_factory() as session:
            model = session.get(DocumentModel, document_id)
            return _document_to_record(model) if model else None

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._session_factory() as session:
            model = session.get(IngestionTaskModel, task_id)
            return _task_to_record(model) if model else None

    async def add_knowledge_base(self, record: KnowledgeBaseRecord) -> KnowledgeBaseRecord:
        with self._session_factory() as session:
            model = KnowledgeBaseModel(
                id=record.kb_id,
                name=record.name,
                description=record.description,
                metadata_schema_json=record.metadata_schema.model_dump(mode="json"),
                chunking_config_json=record.chunking_config.model_dump(mode="json"),
                embedding_model=record.embedding_model,
                embedding_dim=record.embedding_dim,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
            session.add(model)
            session.commit()
            session.refresh(model)
            return _kb_to_record(model)

    async def update_knowledge_base(self, kb_id: str, **changes: Any) -> KnowledgeBaseRecord | None:
        with self._session_factory() as session:
            model = session.get(KnowledgeBaseModel, kb_id)
            if model is None:
                return None
            for key, value in changes.items():
                if key == "metadata_schema":
                    model.metadata_schema_json = value.model_dump(mode="json")
                elif key == "chunking_config":
                    model.chunking_config_json = value.model_dump(mode="json")
                elif hasattr(model, key):
                    setattr(model, key, value)
            model.updated_at = _now()
            session.commit()
            session.refresh(model)
            return _kb_to_record(model)

    async def add_document(self, record: DocumentRecord) -> DocumentRecord:
        with self._session_factory() as session:
            if session.scalar(select(KnowledgeBaseModel).where(KnowledgeBaseModel.id == record.kb_id).with_for_update()) is None:
                raise ValueError("Knowledge base not found")
            model = DocumentModel(
                id=record.document_id,
                kb_id=record.kb_id,
                filename=record.filename,
                content_type=record.content_type,
                file_size=len(record.file_content) if record.file_content is not None else None,
                status=record.status,
                active_revision=record.document_id if record.status == "indexed" else None,
                raw_object_key=record.raw_object_key,
                metadata_json=record.metadata,
                parsed_document_json=_parsed_document_json(record.parsed_document),
                parser=record.parsed_document.parser if record.parsed_document else None,
                parser_task_id=record.parsed_document.parser_task_id if record.parsed_document else None,
                markdown_object_key=record.parsed_document.markdown_object_key if record.parsed_document else None,
                content_list_object_key=record.parsed_document.content_list_object_key if record.parsed_document else None,
                middle_json_object_key=record.parsed_document.middle_json_object_key if record.parsed_document else None,
                chunk_count=record.chunk_count,
                embedding_model=record.embedding_model,
                embedding_dim=record.embedding_dim,
                error_message=record.error,
                file_content=record.file_content,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
            session.add(model)
            session.commit()
            session.refresh(model)
            return _document_to_record(model)

    async def update_document(self, document_id: str, **changes: Any) -> DocumentRecord | None:
        with self._session_factory() as session:
            model = session.get(DocumentModel, document_id)
            if model is None:
                return None
            values = {}
            for key, value in changes.items():
                if key == "metadata":
                    values["metadata_json"] = value
                elif key == "parsed_document":
                    values.update(parsed_document_json=_parsed_document_json(value),
                        parse_signature=value.parse_options.get("signature") if value else None,
                        parser=value.parser if value else None,
                        parser_task_id=value.parser_task_id if value else None,
                        markdown_object_key=value.markdown_object_key if value else None,
                        content_list_object_key=value.content_list_object_key if value else None,
                        middle_json_object_key=value.middle_json_object_key if value else None)
                elif key == "error":
                    values["error_message"] = value
                elif hasattr(model, key):
                    values[key] = value
            # A late background job must never resurrect a deleted document.
            session.execute(update(DocumentModel).where(DocumentModel.id == document_id,
                DocumentModel.status != "deleted").values(**values, updated_at=_now()))
            session.commit()
            session.refresh(model)
            return _document_to_record(model)

    async def replace_document_chunks(self, document_id: str, chunks: list[ChunkRecord], *, revision=None, embedding_model=None, embedding_dim=None) -> list[ChunkRecord]:
        indexed = [chunk.model_copy(update={"chunk_index": index}) for index, chunk in enumerate(chunks)]
        with self._session_factory() as session:
            if revision:
                changed = session.execute(update(DocumentModel).where(DocumentModel.id == document_id,
                    DocumentModel.status != "deleted").values(active_revision=revision, chunk_count=len(indexed),
                        embedding_model=embedding_model, embedding_dim=embedding_dim, status="indexed", error_message=None))
                if changed.rowcount != 1:
                    raise ValueError("Document was removed during indexing")
            session.execute(delete(ChunkModel).where(ChunkModel.document_id == document_id))
            # Bound each batch without allocating ORM objects or re-reading all chunk text.
            for start in range(0, len(indexed), 1000):
                session.execute(
                    insert(ChunkModel).execution_options(render_nulls=True),
                    [_chunk_to_values(chunk) for chunk in indexed[start:start + 1000]],
                )
            session.commit()
        return indexed

    def neighbors(self, hit):
        from langchain_core.documents import Document
        key = hit.metadata["chunk_id"]
        with self._session_factory() as session:
            center = session.get(ChunkModel, key)
            if not center or center.document_id != hit.metadata["document_id"]:
                return []
            document = session.get(DocumentModel, center.document_id)
            if document.status == "deleted" or hit.metadata.get("index_version") != (document.active_revision or document.id):
                return []
            rows = session.scalars(select(ChunkModel).where(ChunkModel.document_id == center.document_id,
                ChunkModel.chunk_index.in_([center.chunk_index-1, center.chunk_index+1])).order_by(ChunkModel.chunk_index))
            return [Document(page_content=c.text, metadata={**(c.metadata_json or {}), "_source_metadata": c.metadata_json,
                "chunk_id": c.id, "document_id": c.document_id, "heading_path": c.heading_path,
                "source_uri": c.source_uri, "page_start": c.page_start, "page_end": c.page_end,
                "context_origin": key, "index_version": document.active_revision or document.id}) for c in rows]

    def document_location(self, document_id):
        with self._session_factory() as session:
            return session.scalar(select(DocumentModel.kb_id).where(DocumentModel.id == document_id, DocumentModel.status != "deleted"))

    def chunk_page(self, doc, offset, limit, query, anchor=None):
        with self._session_factory() as session:
            exists = session.scalar(select(DocumentModel.id).where(DocumentModel.id == doc, DocumentModel.status != "deleted"))
            if not exists:
                raise KeyError(doc)
            where = [ChunkModel.document_id == doc]
            if query:
                where.append(or_(ChunkModel.text.icontains(query, autoescape=True),
                                 ChunkModel.heading_path.icontains(query, autoescape=True)))
            if anchor:
                index = session.scalar(select(ChunkModel.chunk_index).where(*where, ChunkModel.id == anchor))
                if index is None:
                    raise KeyError(anchor)
                preceding = session.scalar(select(func.count()).select_from(ChunkModel).where(*where, ChunkModel.chunk_index < index))
                offset = preceding // limit * limit
            total = session.scalar(select(func.count()).select_from(ChunkModel).where(*where))
            rows = session.scalars(select(ChunkModel).where(*where).order_by(ChunkModel.chunk_index, ChunkModel.id)
                                   .offset(offset).limit(limit))
            return {"document_id": doc, "total": total, "offset": offset, "chunks": [_chunk_to_record(r) for r in rows]}

    def document_page(self, kb, query, offset, limit, anchor=None):
        with self._session_factory() as session:
            where = [DocumentModel.kb_id == kb, DocumentModel.status != "deleted"]
            if query:
                where.append(DocumentModel.filename.icontains(query, autoescape=True))
            if anchor:
                selected = session.execute(select(DocumentModel.created_at, DocumentModel.id).where(*where, DocumentModel.id == anchor)).first()
                if selected:
                    preceding = session.scalar(select(func.count()).select_from(DocumentModel).where(*where,
                        or_(DocumentModel.created_at < selected.created_at, and_(DocumentModel.created_at == selected.created_at, DocumentModel.id < selected.id))))
                    offset = preceding // limit * limit
            fields = (DocumentModel.id.label("document_id"), DocumentModel.filename, DocumentModel.status,
                      DocumentModel.chunk_count, DocumentModel.metadata_json.label("metadata"))
            total = session.scalar(select(func.count()).select_from(DocumentModel).where(*where))
            rows = session.execute(select(*fields).where(*where).order_by(DocumentModel.created_at, DocumentModel.id)
                                   .offset(offset).limit(limit)).mappings()
            chunks, indexed = session.execute(select(func.coalesce(func.sum(DocumentModel.chunk_count),0),
                func.count().filter(DocumentModel.status == "indexed")).where(*where)).one()
            return {"total": total, "documents": list(rows), "offset": offset, "chunk_count":chunks, "indexed":indexed}

    def list_document_chunks(self, document_id: str) -> list[ChunkRecord]:
        with self._session_factory() as session:
            records = session.scalars(
                select(ChunkModel).where(ChunkModel.document_id == document_id).order_by(ChunkModel.chunk_index)
            ).all()
            return [_chunk_to_record(record) for record in records]

    async def add_task(self, record: TaskRecord, *, queued=False, force_parse=False) -> TaskRecord:
        with self._session_factory() as session:
            if record.document_id:
                kb_id = session.scalar(select(DocumentModel.kb_id).where(DocumentModel.id == record.document_id))
                if kb_id is None or session.scalar(select(KnowledgeBaseModel).where(KnowledgeBaseModel.id == kb_id).with_for_update()) is None:
                    raise ValueError("Knowledge base or document not found")
            model = IngestionTaskModel(
                id=record.task_id,
                task_type=record.task_type,
                status=record.status,
                document_id=record.document_id,
                result_json=record.result,
                error_message=record.error,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
            if queued and session.scalar(select(IngestionTaskModel.id).where(IngestionTaskModel.document_id == record.document_id,
                    IngestionTaskModel.status.in_(["pending", "running"])).limit(1)):
                raise ValueError("Document already has an active job")
            session.add(model)
            if queued:
                session.flush()
                session.add(JobLeaseModel(task_id=model.id, force_parse=force_parse))
                if record.task_type == "purge":
                    session.get(DocumentModel, record.document_id).status = "deleted"
            session.commit()
            session.refresh(model)
            return _task_to_record(model)

    async def update_task(self, task_id: str, **changes: Any) -> TaskRecord | None:
        with self._session_factory() as session:
            model = session.get(IngestionTaskModel, task_id)
            if model is None:
                return None
            for key, value in changes.items():
                if key == "result":
                    model.result_json = value
                elif key == "error":
                    model.error_message = value
                elif hasattr(model, key):
                    setattr(model, key, value)
            model.updated_at = _now()
            session.commit()
            session.refresh(model)
            return _task_to_record(model)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _kb_to_record(model: KnowledgeBaseModel) -> KnowledgeBaseRecord:
    return KnowledgeBaseRecord(
        kb_id=model.id,
        name=model.name,
        description=model.description,
        metadata_schema=MetadataSchema.model_validate(model.metadata_schema_json or {}),
        chunking_config=ChunkingConfig.model_validate(model.chunking_config_json or {}),
        embedding_model=model.embedding_model,
        embedding_dim=model.embedding_dim,
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


def _document_to_record(model: DocumentModel) -> DocumentRecord:
    parsed_document = None
    if model.parsed_document_json:
        parsed_document = ParsedDocument.model_validate(model.parsed_document_json)
    return DocumentRecord(
        document_id=model.id,
        kb_id=model.kb_id,
        filename=model.filename,
        content_type=model.content_type,
        metadata=dict(model.metadata_json or {}),
        status=model.status,
        raw_object_key=model.raw_object_key,
        parsed_document=parsed_document,
        chunk_count=model.chunk_count,
        embedding_model=model.embedding_model,
        embedding_dim=model.embedding_dim,
        error=model.error_message,
        created_at=model.created_at,
        updated_at=model.updated_at,
        file_content=model.file_content,
    )


def _chunk_to_values(record: ChunkRecord) -> dict[str, Any]:
    return dict(
        id=record.chunk_id,
        kb_id=record.kb_id,
        document_id=record.document_id,
        chunk_index=record.chunk_index,
        text=record.text,
        heading_path=record.heading_path,
        page_start=record.page_start,
        page_end=record.page_end,
        source_uri=record.source_uri,
        metadata_json=record.metadata,
        embedding_model=record.embedding_model,
        embedding_dim=record.embedding_dim,
        created_at=record.created_at,
        updated_at=record.created_at,
    )


def _chunk_to_record(model: ChunkModel) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=model.id,
        kb_id=model.kb_id,
        document_id=model.document_id,
        chunk_index=model.chunk_index,
        text=model.text,
        heading_path=model.heading_path,
        page_start=model.page_start,
        page_end=model.page_end,
        source_uri=model.source_uri,
        metadata=dict(model.metadata_json or {}),
        embedding_model=model.embedding_model,
        embedding_dim=model.embedding_dim,
        created_at=model.created_at,
    )


def _task_to_record(model: IngestionTaskModel) -> TaskRecord:
    return TaskRecord(
        task_id=model.id,
        task_type=model.task_type,
        status=model.status,
        document_id=model.document_id,
        result=model.result_json,
        error=model.error_message,
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


def _parsed_document_json(parsed_document: ParsedDocument | None) -> dict[str, Any] | None:
    if parsed_document is None:
        return None
    return parsed_document.model_dump(mode="json")
