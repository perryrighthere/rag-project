from contextlib import asynccontextmanager
from pathlib import Path
import asyncio

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, HTMLResponse

from rag_project.api.dependencies import get_qa_graph, get_retriever
from rag_project.api.routes import router
from rag_project.api.settings import router as settings_router
from rag_project.api.conversations import router as conversation_router, service as conversation_service
from rag_project.core.config import get_settings
from rag_project.db import create_db_and_tables, get_store
from rag_project.mcp import build_mcp_server
from rag_project.services.task_recovery import mark_interrupted_tasks_failed
from rag_project.teaching.routes import router as teaching_router


def create_app() -> FastAPI:
    settings = get_settings()
    create_db_and_tables()

    mcp_server = build_mcp_server(
        retriever_factory=get_retriever,
        qa_graph_factory=get_qa_graph,
        store_factory=get_store,
    )
    mcp_app = mcp_server.streamable_http_app()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with mcp_server.session_manager.run():
            if settings.demo_reset_on_startup:
                from rag_project.api.dependencies import get_storage, get_vector_store, get_embedding_client
                from rag_project.db.session import get_session_factory
                from rag_project.demo.bootstrap import DemoBootstrap
                bootstrap = DemoBootstrap(settings=settings, store=get_store(), sessions=get_session_factory(),
                    storage=get_storage(), vectors=get_vector_store(), embedding_factory=get_embedding_client)
                app.state.demo = bootstrap
                if settings.durable_document_jobs:
                    from rag_project.services.worker import workspace_lock
                    with workspace_lock():
                        await bootstrap.prepare()
                else:
                    await bootstrap.prepare()
                app.state.demo_task = asyncio.create_task(bootstrap.finish())
            else:
                await mark_interrupted_tasks_failed(get_store())
                conversation_service().store.recover()
            from rag_project.services.worker import supervise
            worker = asyncio.create_task(supervise()) if settings.durable_document_jobs else None
            try:
                yield
            finally:
                if worker:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                from rag_project.api.dependencies import close_clients
                if app.state.demo_task:
                    # Wait for thread-backed cleanup before closing its clients.
                    await app.state.demo_task
                await conversation_service().close()
                conversation_service.cache_clear()
                await close_clients()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.demo = None
    app.state.demo_task = None

    @app.middleware("http")
    async def demo_write_guard(request, call_next):
        demo = app.state.demo
        if not request.url.path.startswith(f"{settings.api_prefix}/settings/diagnostics/") and request.url.path not in {f"{settings.api_prefix}/settings", f"{settings.api_prefix}/demo/retry"} and demo and demo.blocks_writes and request.method not in {"GET", "HEAD", "OPTIONS"}:
            return JSONResponse(status_code=503, content={"detail":
                "Demo reset/indexing is incomplete. Browse sources and check /demo for progress."},
                headers={"Retry-After": "5"})
        return await call_next(request)

    @app.get(f"{settings.api_prefix}/demo", tags=["demo"])
    async def demo_status():
        return app.state.demo.state if app.state.demo else {"enabled": False, "phase": "disabled", "collections": []}
    @app.post(f"{settings.api_prefix}/demo/retry", status_code=202, tags=["demo"])
    async def retry_demo_cleanup():
        demo = app.state.demo
        if not demo or demo.state["phase"] != "cleanup_failed" or (app.state.demo_task and not app.state.demo_task.done()):
            raise HTTPException(409, "Cleanup can only be retried after a failed cleanup")
        demo.state.update(phase="cleanup", errors=[])
        app.state.demo_task = asyncio.create_task(demo.finish())
        return {"phase": "cleanup"}

    app.include_router(settings_router, prefix=settings.api_prefix)
    app.include_router(router, prefix=settings.api_prefix)
    app.include_router(conversation_router, prefix=settings.api_prefix)
    app.include_router(teaching_router, prefix=settings.api_prefix)
    workspace = Path(__file__).parent / "workbench" / "dist"
    if workspace.is_dir():
        app.mount(f"{settings.api_prefix}/workbench", StaticFiles(directory=workspace, html=True), name="workbench")
    else:
        @app.get(f"{settings.api_prefix}/workbench/", response_class=HTMLResponse)
        async def build_workbench():
            return HTMLResponse("<h1>Build the RAG workspace</h1><p>Run <code>npm ci --prefix frontend</code> and <code>npm run build --prefix frontend</code>, then restart the API.</p>", status_code=503)
    app.mount("/mcp", mcp_app)
    return app


app = create_app()
