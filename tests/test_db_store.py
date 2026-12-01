from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.exc import IntegrityError

from rag_project.api.schemas import DocumentRecord, KnowledgeBaseRecord, TaskRecord
from rag_project.chunking import ChunkRecord, ChunkingConfig
from rag_project.db.models import Base
from rag_project.db.store import SQLAlchemyStore
from rag_project.knowledge_base import MetadataSchema
from rag_project.parsers import ParsedDocument


@pytest.fixture
def db_store() -> SQLAlchemyStore:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return SQLAlchemyStore(sessionmaker(bind=engine, autoflush=False, expire_on_commit=False))


@pytest.mark.asyncio
async def test_sqlalchemy_store_persists_knowledge_base_document_chunks_and_task(db_store: SQLAlchemyStore) -> None:
    schema = MetadataSchema(
        fields=[{"name": "doc_type", "type": "string", "required": True, "filterable": True}]
    )
    chunking_config = ChunkingConfig(chunk_size=400, chunk_overlap=40)
    kb = await db_store.add_knowledge_base(
        KnowledgeBaseRecord(
            kb_id="kb",
            name="policy",
            metadata_schema=schema,
            chunking_config=chunking_config,
        )
    )

    assert db_store.knowledge_bases["kb"].metadata_schema == schema
    assert kb.chunking_config.chunk_size == 400

    parsed = ParsedDocument(
        document_id="doc",
        parser="mineru",
        parser_task_id="mineru_task",
        markdown_text="# Title\n\nBody",
        markdown_object_key="parsed/kb/doc/markdown/demo.md",
        content_list_object_key="parsed/kb/doc/json/demo_content_list.json",
        middle_json_object_key="parsed/kb/doc/json/demo_middle.json",
        raw_object_key="raw/kb/doc/demo.pdf",
        parse_options={"backend": "pipeline"},
        created_at=datetime.now(timezone.utc),
    )
    await db_store.add_document(
        DocumentRecord(
            document_id="doc",
            kb_id="kb",
            filename="demo.pdf",
            metadata={"doc_type": "policy"},
            parsed_document=parsed,
            file_content=b"%PDF",
        )
    )

    stored_document = db_store.documents["doc"]
    assert stored_document.parsed_document == parsed
    assert stored_document.file_content == b"%PDF"

    chunks = await db_store.replace_document_chunks(
        "doc",
        [
            ChunkRecord(
                chunk_id="chunk_2",
                kb_id="kb",
                document_id="doc",
                chunk_index=99,
                text="second",
                metadata={"doc_type": "policy"},
            ),
            ChunkRecord(
                chunk_id="chunk_1",
                kb_id="kb",
                document_id="doc",
                chunk_index=99,
                text="first",
                metadata={"doc_type": "policy"},
            ),
        ],
    )

    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert [chunk.chunk_id for chunk in db_store.list_document_chunks("doc")] == ["chunk_2", "chunk_1"]

    task = await db_store.add_task(TaskRecord(task_id="task", task_type="index", document_id="doc"))
    assert task.status == "pending"
    updated_task = await db_store.update_task("task", status="succeeded", result={"chunk_count": 2})

    assert updated_task is not None
    assert db_store.tasks["task"].result == {"chunk_count": 2}


@pytest.mark.asyncio
async def test_embedding_binding_is_immutable_and_deleted_document_cannot_be_revived(db_store):
    await db_store.add_knowledge_base(KnowledgeBaseRecord(kb_id="kb", name="test"))
    await db_store.bind_embedding("kb", "model-a", 2)
    await db_store.bind_embedding("kb", "model-a", 2)
    with pytest.raises(ValueError, match="mismatch"):
        await db_store.bind_embedding("kb", "model-b", 2)
    with pytest.raises(ValueError, match="mismatch"):
        await db_store.bind_embedding("kb", "model-a", 3)
    assert db_store.get_knowledge_base("kb").embedding_model == "model-a"
    await db_store.add_document(DocumentRecord(document_id="doc", kb_id="kb", filename="a.md"))
    await db_store.update_document("doc", status="deleted")
    await db_store.update_document("doc", status="indexed", chunk_count=100)
    assert db_store.get_document("doc").status == "deleted"
    assert db_store.get_document("doc").chunk_count == 0


@pytest.mark.asyncio
async def test_bulk_chunk_replacement_preserves_fields_and_rolls_back_all_batches(db_store):
    await db_store.add_knowledge_base(KnowledgeBaseRecord(kb_id="kb", name="test"))
    await db_store.add_document(DocumentRecord(document_id="doc", kb_id="kb", filename="a.md"))
    original = ChunkRecord(chunk_id="original", kb_id="kb", document_id="doc", chunk_index=0, text="old")
    await db_store.replace_document_chunks("doc", [original])
    chunks = [ChunkRecord(chunk_id=f"c{index}", kb_id="kb", document_id="doc", chunk_index=99,
        text=f"text {index}", metadata={"tags": ["example"]}, heading_path="Title > Section",
        page_start=2 if index % 2 else None, source_uri="minio://bucket/doc.md",
        embedding_model="model", embedding_dim=2) for index in range(1001)]

    # A duplicate in the second batch must roll back the deletion and first batch too.
    invalid = [*chunks[:1000], chunks[0]]
    with pytest.raises(IntegrityError):
        await db_store.replace_document_chunks("doc", invalid)
    assert [chunk.chunk_id for chunk in db_store.list_document_chunks("doc")] == ["original"]

    result = await db_store.replace_document_chunks("doc", chunks)
    saved = db_store.list_document_chunks("doc")
    assert db_store.count_document_chunks("doc") == 1001
    assert [chunk.chunk_index for chunk in saved] == list(range(1001))
    assert [chunk.model_dump(exclude={"created_at"}) for chunk in saved] == [
        chunk.model_dump(exclude={"created_at"}) for chunk in result
    ]
    assert chunks[0].chunk_index == 99  # The caller's records are not mutated.
    assert await db_store.replace_document_chunks("doc", []) == []
    assert db_store.count_document_chunks("doc") == 0


@pytest.mark.asyncio
async def test_reindex_keeps_previous_revision_and_reuses_embeddings(db_store):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from rag_project.services.indexing import DocumentIndexer

    await db_store.add_knowledge_base(KnowledgeBaseRecord(kb_id="kb", name="campus"))
    await db_store.add_document(DocumentRecord(kb_id="kb", document_id="doc", filename="ledger"))
    embeddings = SimpleNamespace(config=SimpleNamespace(model="stub", dim=2, base_url="local"),
                                 embed_documents=AsyncMock(return_value=[[1.0, 0.5]]))
    vectors = AsyncMock()
    index = DocumentIndexer(store=db_store, embedding_client_factory=lambda: embeddings, vector_store=vectors)
    args = {"kb_id":"kb", "metadata_schema":MetadataSchema()}
    source = ChunkRecord(kb_id="kb", document_id="doc", chunk_index=0, text="same passage")
    batch = await index.embed([source, source], **args)
    published = await index.replace(batch, document_id="doc", **args)
    active = db_store.active_targets("kb")
    await db_store.update_document("doc", status="embedding")
    vectors.verify_chunks.side_effect = ValueError("incomplete")
    with pytest.raises(ValueError, match="incomplete"):
        await index.replace(await index.embed([source], **args), document_id="doc", **args)
    assert db_store.active_targets("kb") == active
    assert [c.chunk_id for c in db_store.list_document_chunks("doc")] == [c.chunk_id for c in published]
    vectors.delete_document_chunks.assert_not_awaited()
    vectors.verify_chunks.side_effect = None
    await index.replace(batch, document_id="doc", **args)
    assert db_store.active_targets("kb") != active
    assert db_store.inactive_revisions("doc") == []
    embeddings.embed_documents.assert_awaited_once_with(["same passage"])


@pytest.mark.asyncio
async def test_ten_thousand_chunks_have_bounded_filtered_anchor_pages(db_store):
    await db_store.add_knowledge_base(KnowledgeBaseRecord(kb_id="kb", name="large"))
    await db_store.add_document(DocumentRecord(kb_id="kb", document_id="doc", filename="ledger"))
    await db_store.replace_document_chunks("doc", [
        ChunkRecord(kb_id="kb", document_id="doc", chunk_id=f"chunk_{i}", chunk_index=i,
                    text="target" if i % 11 == 0 else "body") for i in range(10000)])
    page = db_store.chunk_page("doc", 0, 40, "", "chunk_9999")
    assert page["total"] == 10000 and page["offset"] == 9960 and len(page["chunks"]) == 40
    filtered = db_store.chunk_page("doc", 0, 40, "target", "chunk_9999")
    assert filtered["chunks"][-1].chunk_id == "chunk_9999"
    assert all(c.text == "target" for c in filtered["chunks"])
    with pytest.raises(KeyError):
        db_store.chunk_page("doc", 0, 40, "", "expired")


@pytest.mark.asyncio
async def test_leased_jobs_recover_and_cancellation_preserves_published_index(db_store, monkeypatch):
    from rag_project.services import worker
    from rag_project.db.models import JobLeaseModel

    await db_store.add_knowledge_base(KnowledgeBaseRecord(kb_id="kb", name="demo"))
    await db_store.add_document(DocumentRecord(kb_id="kb", document_id="doc", filename="source", status="indexed"))
    await db_store.add_task(TaskRecord(task_id="work", task_type="ingest", document_id="doc"), queued=True)
    monkeypatch.setattr(worker, "get_session_factory", lambda:db_store._session_factory)
    _, first = worker.claim()
    assert worker.claim() is None
    with db_store._session_factory.begin() as db:
        db.get(JobLeaseModel, "work").expires = 0
    _, second = worker.claim()
    assert first != second and not worker.renew("work", first)
    db_store.cancel_job("work")
    assert not worker.renew("work", second)
    with db_store._session_factory.begin() as db:
        db.get(JobLeaseModel, "work").expires = 0
    assert worker.claim() is None
    assert db_store.get_task("work").status == "cancelled"
    assert db_store.active_targets("kb") == {"doc":"doc"}


def test_upgrade_backfills_legacy_revision_and_is_repeatable(db_store, monkeypatch):
    from sqlalchemy import text
    from rag_project.db import session as database
    import asyncio

    asyncio.run(db_store.add_knowledge_base(KnowledgeBaseRecord(kb_id="kb", name="old")))
    asyncio.run(db_store.add_document(DocumentRecord(kb_id="kb", document_id="doc", filename="old", status="indexed")))
    engine = db_store._session_factory.kw["bind"]
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE documents DROP COLUMN active_revision"))
        connection.execute(text("DROP INDEX ix_documents_parse_signature"))
        connection.execute(text("ALTER TABLE documents DROP COLUMN parse_signature"))
    monkeypatch.setattr(database, "get_engine", lambda:engine)
    database.create_db_and_tables()
    database.create_db_and_tables()
    with engine.connect() as connection:
        assert connection.execute(text("SELECT active_revision FROM documents")).scalar_one() == "doc"
        assert list(connection.scalars(text("SELECT version FROM schema_versions ORDER BY version"))) == [1,2]
