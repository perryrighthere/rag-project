"""One supervised document worker for the local API. SQL owns queue admission and leases."""

import asyncio
import contextlib
import fcntl
import json
import sys
import time
from uuid import uuid4

from sqlalchemy import select, delete

from rag_project.core.config import get_settings
from rag_project.core.runtime_settings import settings_path
from rag_project.db.models import (
    JobLeaseModel as Job,
    IngestionTaskModel as Task,
    DocumentModel as Document,
    IndexRevisionModel,
    EmbeddingCacheModel,
)
from rag_project.db.session import get_session_factory, get_store


@contextlib.contextmanager
def workspace_lock():
    path = settings_path().parent / ".document-worker.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def finish(session, task, status, message):
    task.status, task.error_message = status, message
    doc = session.get(Document, task.document_id) if task.document_id else None
    if doc and doc.status != "deleted":
        doc.status = (
            "indexed" if doc.active_revision else ("parsed" if doc.parsed_document_json else "uploaded")
        )
        doc.error_message = message


def claim():
    with get_session_factory().begin() as db:
        row = db.execute(
            select(Job, Task)
            .join(Task, Task.id == Job.task_id)
            .where(Task.status.in_(["running", "pending"]), Job.expires < int(time.time()))
            .order_by(Task.created_at)
            .limit(1)
            .with_for_update()
        ).first()
        if row is None:
            return None
        job, task = row
        if job.cancel_requested or job.attempts >= 3:
            finish(
                db,
                task,
                "cancelled" if job.cancel_requested else "failed",
                "Cancelled" if job.cancel_requested else "Retry limit reached",
            )
            return None
        job.attempts += 1
        job.owner = uuid4().hex
        job.expires = int(time.time()) + 30
        task.status = "running"
        return task.id, job.owner


def renew(task_id, owner):
    with get_session_factory().begin() as db:
        job = db.get(Job, task_id)
        if not job or job.owner != owner or job.cancel_requested:
            return False
        job.expires = int(time.time()) + 30
        return True


async def supervise():
    import logging

    while True:
        try:
            await _poll_queue()
        except Exception:
            logging.getLogger(__name__).exception("Document worker unavailable; retrying in five seconds")
            await asyncio.sleep(5)


async def _poll_queue():
    while True:
        lease = await asyncio.to_thread(claim)
        if not lease:
            await asyncio.sleep(1)
            continue
        task_id, owner = lease
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "rag_project.services.worker", task_id, owner, stdin=asyncio.subprocess.PIPE
        )
        try:
            # Pipe the active settings snapshot to keep staged restart-only settings inactive.
            process.stdin.write(get_settings().model_dump_json().encode())
            await process.stdin.drain()
            process.stdin.close()
            while process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), timeout=1)
                except TimeoutError:
                    if not await asyncio.to_thread(renew, task_id, owner):
                        break
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
            with get_session_factory().begin() as db:
                job = db.get(Job, task_id)
                task = db.get(Task, task_id)
                if job and task and job.owner == owner:
                    job.expires = 0
                    if job.cancel_requested and task.status not in {"succeeded", "failed"}:
                        finish(db, task, "cancelled", "Cancelled")
                    elif task.status == "failed" and job.attempts < 3:
                        task.status = "pending"
                        job.expires = int(time.time()) + 2**job.attempts


async def purge(store, task, storage, vectors):
    doc = store.get_document(task.document_id)
    if doc.status != "deleted":
        raise ValueError("Purge requires a deleted document")
    sessions = get_session_factory()
    with sessions() as db:
        versions = list(
            db.scalars(
                select(IndexRevisionModel.revision).where(IndexRevisionModel.document_id == doc.document_id)
            )
        )
    for target in [doc.document_id, *versions]:
        await vectors.delete_document_chunks(kb_id=doc.kb_id, document_id=target)
    await storage.clear_document(doc.kb_id, doc.document_id)
    with sessions.begin() as db:
        record = db.get(Task, task.task_id)
        record.document_id = None
        record.status = "succeeded"
        record.result_json = {"stage": "purged", "document_id": doc.document_id}
        db.flush()
        db.execute(delete(IndexRevisionModel).where(IndexRevisionModel.document_id == doc.document_id))
        # Identical passages can share a cache key. Invalidate the KB cache on physical purge.
        db.execute(delete(EmbeddingCacheModel).where(EmbeddingCacheModel.kb_id == doc.kb_id))
        prior_tasks = select(Task.id).where(Task.document_id == doc.document_id)
        db.execute(delete(Job).where(Job.task_id.in_(prior_tasks)))
        db.delete(db.get(Document, doc.document_id))


async def execute(task_id, owner):
    from rag_project.api.dependencies import (
        get_parser,
        get_vector_store,
        get_embedding_client,
        get_ingestion_graph,
        get_storage,
        close_clients,
    )
    from rag_project.services.documents import run_parse_task, run_index_task

    with workspace_lock():
        with get_session_factory()() as db:
            job = db.get(Job, task_id)
            if not job or job.owner != owner or job.cancel_requested:
                return
            force = job.force_parse
        store = get_store()
        task = store.get_task(task_id)
        if not task or task.status not in {"pending", "running"}:
            return
        try:
            if task.task_type == "parse":
                await run_parse_task(task_id, task.document_id, get_parser(), store=store)
            elif task.task_type == "index":
                await run_index_task(
                    task_id, task.document_id, get_embedding_client, get_vector_store(), store=store
                )
            elif task.task_type == "purge":
                await purge(store, task, get_storage(), get_vector_store())
            else:
                await get_ingestion_graph().run(
                    task_id=task_id, document_id=task.document_id, force_parse=force
                )
        except Exception as exc:
            await store.update_task(task_id, status="failed", error=str(exc))
        finally:
            await close_clients()


if __name__ == "__main__":
    from rag_project.core import runtime_settings

    runtime_settings._active = json.load(sys.stdin)
    asyncio.run(execute(*sys.argv[1:]))
