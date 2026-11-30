from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from rag_project.api.schemas import DocumentRecord, KnowledgeBaseRecord, TaskRecord
from rag_project.db.models import Base
from rag_project.db.store import SQLAlchemyStore
from rag_project.retrieval.intent import build_catalog
from rag_project.retrieval.service import KnowledgeBaseRetriever
from rag_project.services.memory_store import InMemoryStore


@pytest.fixture(params=["sql", "memory"])
def store(request):
    if request.param == "memory":
        yield InMemoryStore()
        return
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    yield SQLAlchemyStore(sessionmaker(engine, expire_on_commit=False))
    engine.dispose()


@pytest.mark.asyncio
async def test_store_queries_preserve_scope_status_and_task_order(store):
    for kb_id in ("kb", "other"):
        await store.add_knowledge_base(KnowledgeBaseRecord(kb_id=kb_id, name=kb_id))
    for doc_id, kb_id, status in [("live", "kb", "indexed"), ("deleted", "kb", "deleted"),
                                   ("failed", "kb", "failed"), ("foreign", "other", "indexed")]:
        await store.add_document(DocumentRecord(document_id=doc_id, kb_id=kb_id,
            filename="doc.pdf", status=status, file_content=b"large upload", metadata={"year": 2025}))
    now = datetime.now(timezone.utc)
    for index, (task_id, doc_id, status) in enumerate([
        ("old", "live", "succeeded"), ("active", "live", "running"),
        ("deleted-task", "deleted", "failed"), ("foreign-task", "foreign", "pending"),
    ]):
        await store.add_task(TaskRecord(task_id=task_id, task_type="index", document_id=doc_id,
            status=status, created_at=now + timedelta(seconds=index)))

    assert store.list_indexed_document_ids("kb") == ["live"]
    assert store.list_indexed_document_ids("kb", document_ids=["live", "foreign", "deleted"]) == ["live"]
    assert store.list_indexed_document_ids("kb", document_ids=[]) == []
    assert store.has_indexed_documents("kb")
    assert not store.has_indexed_documents("missing")
    assert store.has_active_tasks("live")
    assert not store.has_active_tasks("deleted")
    assert [task.task_id for task in store.list_tasks(kb_id="kb")] == ["deleted-task", "active", "old"]
    assert [task.task_id for task in store.list_tasks(statuses={"pending", "running"})] == ["foreign-task", "active"]
    assert store.list_tasks(statuses=[]) == []
    summaries = {doc.document_id: doc for doc in store.list_document_metadata()}
    assert set(summaries) == {"live", "failed", "foreign"}
    assert summaries["live"].metadata == {"year": 2025}
    await store.update_document("live", status="deleted")
    assert not store.has_indexed_documents("kb")
    assert store.list_indexed_document_ids("kb", document_ids=["live"]) == []


@pytest.mark.asyncio
async def test_catalog_and_retrieval_queries_do_not_load_document_payloads():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    store = SQLAlchemyStore(sessionmaker(engine, expire_on_commit=False))
    for index in range(5):
        kb_id = f"kb{index}"
        await store.add_knowledge_base(KnowledgeBaseRecord(kb_id=kb_id, name=kb_id,
            metadata_schema={"fields": [{"name": "year", "type": "int", "filterable": True}]}))
        await store.add_document(DocumentRecord(document_id=f"doc{index}", kb_id=kb_id,
            filename="large.pdf", status="indexed", metadata={"year": 2025}, file_content=b"x" * 100_000))
    statements = []

    def capture(connection, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", capture)
    try:
        catalog = build_catalog(store)
        assert len(catalog) == 5
        assert all(kb["indexed_document_count"] == 1 for kb in catalog)
        assert all(kb["metadata_fields"][0]["sample_values"] == [2025] for kb in catalog)
        # One KB query and one metadata query, independent of the number of KBs.
        assert len(statements) == 2
        retriever = KnowledgeBaseRetriever(store=store, embedding_client_factory=None,
            vector_store=None, reranker=None)
        assert 'document_id in ["doc0"]' in retriever.build_filter_expr(kb_id="kb0", filters={})
        assert store.has_indexed_documents("kb0")
        assert store.list_indexed_document_ids("kb0", document_ids=["doc0", "doc1"]) == ["doc0"]
        assert not any("file_content" in sql or "parsed_document_json" in sql for sql in statements)
    finally:
        event.remove(engine, "before_cursor_execute", capture)
        engine.dispose()
