from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from rag_project.api import routes
from rag_project.api.schemas import DocumentRecord, KnowledgeBaseRecord, TaskRecord
from rag_project.chunking import ChunkRecord
from rag_project.graphs import IngestionGraph
from rag_project.parsers import ParsedDocument
from rag_project.services.memory_store import InMemoryStore


@pytest.mark.asyncio
@pytest.mark.parametrize("flow", ["index", "ingest"])
@pytest.mark.parametrize("vectors", [[], [[0.1]], [[0.1, 0.2], [0.3, 0.4]]])
async def test_invalid_embedding_results_preserve_old_vectors_and_fail_job(monkeypatch, flow, vectors):
    store = InMemoryStore()
    await store.add_knowledge_base(KnowledgeBaseRecord(kb_id="kb", name="test"))
    parsed = ParsedDocument(document_id="doc", parser="fake", parser_task_id="parser",
        markdown_text="# Title\n\nBody", markdown_object_key="parsed/doc.md", raw_object_key="raw/doc.pdf",
        parse_options={}, created_at=datetime.now(timezone.utc))
    await store.add_document(DocumentRecord(document_id="doc", kb_id="kb", filename="doc.pdf",
        file_content=b"pdf", parsed_document=parsed, status="indexed"))
    await store.replace_document_chunks("doc", [ChunkRecord(chunk_id="old", kb_id="kb",
        document_id="doc", chunk_index=0, text="old content")])
    task = await store.add_task(TaskRecord(task_type=flow, document_id="doc"))

    class Parser:
        async def parse(self, *args, **kwargs):
            return parsed

    class Embedding:
        config = SimpleNamespace(model="model", dim=2)

        async def embed_documents(self, texts):
            assert len(texts) == 1
            return vectors

    class Vector:
        async def ensure_collection(self, **kwargs):
            pass

        async def delete_document_chunks(self, **kwargs):
            pytest.fail("Invalid embeddings must not delete old vectors")

        async def upsert_chunks(self, *args, **kwargs):
            pytest.fail("Invalid embeddings must not write vectors")

    if flow == "index":
        monkeypatch.setattr(routes, "get_store", lambda: store)
        await routes._run_index_task(task.task_id, "doc", Embedding, Vector())
    else:
        graph = IngestionGraph(store=store, parser=Parser(), embedding_client_factory=Embedding, vector_store=Vector())
        await graph.run(task_id=task.task_id, document_id="doc")

    assert store.get_task(task.task_id).status == "failed"
    assert store.get_document("doc").status == "failed"
    assert [chunk.chunk_id for chunk in store.list_document_chunks("doc")] == ["old"]
