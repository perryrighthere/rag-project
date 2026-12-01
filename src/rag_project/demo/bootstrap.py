"""Startup demo reset. SQL fixtures are local; external cleanup must precede new writes."""
import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx

from rag_project.chunking import ChunkingConfig, MarkdownChunker
from rag_project.db.reset import clear_project_data
from rag_project.domain.records import DocumentRecord, KnowledgeBaseRecord, TaskRecord
from rag_project.parsers import ParsedDocument
from rag_project.services.documents import run_index_task


def load_catalog():
    raw = Path(__file__).with_name("catalog.json").read_bytes()
    return {**json.loads(raw), "sha256": hashlib.sha256(raw).hexdigest()}


async def seed_demo(store):
    catalog = load_catalog()
    collections, document_ids = [], []
    for collection in catalog["collections"]:
        config = ChunkingConfig(chunk_size=650, chunk_overlap=80)
        kb = await store.add_knowledge_base(KnowledgeBaseRecord(
            name=collection["title"], description=collection["description"],
            metadata_schema=collection["metadata_schema"], chunking_config=config,
        ))
        for item in collection["documents"]:
            document = DocumentRecord(kb_id=kb.kb_id, filename=item["filename"],
                metadata=item["metadata"], content_type="text/markdown", status="parsed",
                file_content=item["markdown"].encode())
            document.parsed_document = ParsedDocument(
                document_id=document.document_id, parser="demo_fixture", parser_task_id="fixture",
                markdown_text=item["markdown"], markdown_object_key="", raw_object_key="",
                created_at=datetime.now(timezone.utc),
                source_uri=f"demo://{collection['id']}/{catalog['version']}/{item['id']}",
                parse_options={"dataset_id": collection["id"], "dataset_version": catalog["version"],
                               "dataset_sha256": catalog["sha256"], "fixture_id": item["id"]},
            )
            chunks = MarkdownChunker(config).chunk_parsed_document(document.parsed_document,
                kb_id=kb.kb_id, document_id=document.document_id,
                document_metadata=document.metadata, source_uri=document.parsed_document.source_uri)
            document.chunk_count = len(chunks)
            await store.add_document(document)
            await store.replace_document_chunks(document.document_id, chunks)
            document_ids.append(document.document_id)
        collections.append({k: v for k, v in collection.items() if k not in ("documents", "metadata_schema")} |
                           {"kb_id": kb.kb_id, "document_count": len(collection["documents"])})
    return collections, document_ids


def cleanup_error(name, exc):
    """Classify service errors without returning SDK messages or credential-bearing URLs."""
    message = str(exc).lower()
    if name == "vectors":
        if "invalidatecollectionmetacache" in message or "empty grpc client" in message:
            return "Milvus still references an unavailable internal proxy. Wait for service discovery to settle and retry cleanup. If this persists, restart Milvus."
        if "permission" in message or "unauth" in message:
            return "Milvus rejected access. Check the configured service permissions before retrying cleanup."
        return "Milvus cleanup failed. Check that Milvus, etcd and MinIO are healthy and MILVUS_URI is reachable from the API, then retry cleanup."
    if name == "objects":
        return "Object cleanup failed. Check MinIO connectivity, bucket permissions and storage settings, then retry cleanup."
    return "Pi cleanup failed. Check the runner connection and token, then retry cleanup."


class DemoBootstrap:
    def __init__(self, *, settings, store, sessions, storage, vectors, embedding_factory, retry_delays=(2, 4, 8, 16)):
        self.settings, self.store, self.sessions = settings, store, sessions
        self.storage, self.vectors, self.embedding_factory = storage, vectors, embedding_factory
        self.state = {"enabled": True, "session_id": uuid4().hex, "phase": "resetting",
                      "collections": [], "cleanup": {}, "indexed": 0, "total": 0, "errors": []}
        self.document_ids = []
        self.retry_delays = retry_delays
        self.state["cleanup_attempts"] = {}

    @property
    def blocks_writes(self):
        return self.state["phase"] in {"resetting", "cleanup", "cleanup_failed", "indexing"}

    async def prepare(self):
        clear_project_data(self.sessions)
        self.state["collections"], self.document_ids = await seed_demo(self.store)
        self.state.update(total=len(self.document_ids), phase="cleanup")

    async def _clear_pi(self):
        if not self.settings.pi_runner_url:
            return
        if not self.settings.pi_runner_token:
            raise ValueError("Pi token missing")
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.delete(self.settings.pi_runner_url.rstrip("/") + "/jobs",
                headers={"Authorization": f"Bearer {self.settings.pi_runner_token}"})
            response.raise_for_status()

    async def finish(self):
        # A manual retry resumes failed external cleanup only. It never re-seeds SQL
        # or clears a service that has already completed successfully.
        self.state.update(phase="cleanup", errors=[])
        async def clean(name, action):
            if self.state["cleanup"].get(name) == "completed":
                return
            for attempt in range(len(self.retry_delays) + 1):
                self.state["cleanup_attempts"][name] = attempt + 1
                self.state["cleanup"][name] = "running"
                try:
                    await action()
                    self.state["cleanup"][name] = "completed"
                    return
                except Exception as exc:
                    if attempt < len(self.retry_delays):
                        self.state["cleanup"][name] = "retrying"
                        await asyncio.sleep(self.retry_delays[attempt])
                    else:
                        self.state["cleanup"][name] = "failed"
                        self.state["errors"].append(f"{name}: {cleanup_error(name, exc)}")
        await asyncio.gather(clean("objects", self.storage.clear_project_artifacts),
                             clean("vectors", self.vectors.clear_project_collection),
                             clean("pi", self._clear_pi))
        if self.state["errors"]:
            self.state["phase"] = "cleanup_failed"
            return
        if not self.settings.demo_auto_index or not self.settings.embedding_model:
            self.state["phase"] = "browse_only"
            return
        self.state["phase"] = "indexing"
        # One index writer prevents collection creation/model-binding races.
        for document_id in self.document_ids:
            task = await self.store.add_task(TaskRecord(task_type="index", document_id=document_id))
            await run_index_task(task.task_id, document_id, self.embedding_factory, self.vectors, store=self.store)
            if self.store.get_document(document_id).status == "indexed":
                self.state["indexed"] += 1
            else:
                self.state["errors"].append(f"{self.store.get_document(document_id).filename}: indexing failed.")
                # Avoid repeating a provider failure for every document. Remaining sources stay browsable.
                break
        self.state["phase"] = "ready" if self.state["indexed"] == self.state["total"] else "index_failed"
