"""Benchmark local store work in a disposable in-memory database; no services needed.

Run from the repository root: PYTHONPATH=src python scripts/benchmark_store.py
The fixture has 10 knowledge bases and 300 documents, each with a 32 KiB upload
and 16 KiB parsed Markdown. Chunk replacement writes 1,000 records.
"""

import asyncio
import gc
import json
import statistics
import time
import tracemalloc
from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_project.chunking import ChunkRecord
from rag_project.db.models import Base, DocumentModel, KnowledgeBaseModel
from rag_project.db.store import SQLAlchemyStore
from rag_project.retrieval.intent import build_catalog
from rag_project.retrieval.service import KnowledgeBaseRetriever


def measure(operation):
    operation()  # Warm imports, SQL compilation, and connection setup.
    elapsed = []
    for _ in range(7):
        start = time.perf_counter()
        operation()
        elapsed.append((time.perf_counter() - start) * 1000)
    gc.collect()
    tracemalloc.start()
    try:
        operation()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {"median_ms": round(statistics.median(elapsed), 2), "peak_python_kib": round(peak / 1024)}


def seed(factory):
    now = datetime.now(timezone.utc)
    schema = {"fields": [{"name": "year", "type": "int", "filterable": True}]}
    with factory.begin() as session:
        session.execute(insert(KnowledgeBaseModel), [
            {"id": f"kb{i}", "name": f"Knowledge base {i}",
             "metadata_schema_json": schema, "chunking_config_json": {}}
            for i in range(10)
        ])
        rows = []
        for i in range(300):
            doc_id = f"doc{i}"
            parsed = {
                "document_id": doc_id, "parser": "fixture", "parser_task_id": "fixture",
                "markdown_text": "x" * 16384, "markdown_object_key": "parsed/example.md",
                "raw_object_key": "raw/example.pdf", "parse_options": {}, "created_at": now.isoformat(),
            }
            rows.append({
                "id": doc_id, "kb_id": f"kb{i % 10}", "filename": "example.pdf", "status": "indexed",
                "metadata_json": {"year": 2025}, "file_content": b"x" * 32768, "parsed_document_json": parsed,
            })
        session.execute(insert(DocumentModel), rows)


def main():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    try:
        Base.metadata.create_all(engine)
        factory = sessionmaker(engine, expire_on_commit=False)
        store = SQLAlchemyStore(factory)
        seed(factory)
        retriever = KnowledgeBaseRetriever(
            store=store, embedding_client_factory=None, vector_store=None, reranker=None,
        )
        chunks = [ChunkRecord(
            chunk_id=f"chunk{i}", kb_id="kb0", document_id="doc0", chunk_index=i,
            text="text " * 160, metadata={"year": 2025},
        ) for i in range(1000)]
        print(json.dumps({
            "retrieval_filter": measure(lambda: retriever.build_filter_expr(kb_id="kb0", filters={"year": 2025})),
            "intent_catalog": measure(lambda: build_catalog(store)),
            "replace_1000_chunks": measure(lambda: asyncio.run(store.replace_document_chunks("doc0", chunks))),
        }, indent=2))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
