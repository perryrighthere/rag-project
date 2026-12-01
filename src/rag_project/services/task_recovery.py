from rag_project.services.store import ACTIVE_TASK_STATUSES, Store


INTERRUPTED_TASK_STATUSES = ACTIVE_TASK_STATUSES
INTERRUPTED_DOCUMENT_STATUSES = {"parsing", "chunking", "embedding"}
INTERRUPTED_TASK_ERROR = "Task was interrupted by an application restart. Re-run the operation."


async def mark_interrupted_tasks_failed(store: Store) -> int:
    """Fail tasks left active by a previous process.

    FastAPI BackgroundTasks are in-process. After a container rebuild or app restart,
    existing background coroutines are gone even though their database rows remain.
    """
    count = 0
    for task in store.list_tasks(statuses=INTERRUPTED_TASK_STATUSES):
        if hasattr(store, "is_queued") and store.is_queued(task.task_id):
            continue
        await store.update_task(task.task_id, status="failed", error=INTERRUPTED_TASK_ERROR)
        count += 1
        if not task.document_id:
            continue
        document = store.get_document(task.document_id)
        if document is not None and document.status in INTERRUPTED_DOCUMENT_STATUSES:
            await store.update_document(task.document_id, status="failed", error=INTERRUPTED_TASK_ERROR)
    return count
