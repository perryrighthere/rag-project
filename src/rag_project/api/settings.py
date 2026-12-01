from fastapi import APIRouter, HTTPException, Request, Response

from rag_project.api.dependencies import refresh_model_clients
from rag_project.core.config import get_settings
from rag_project.core.runtime_settings import public_settings, save_settings
from rag_project.services.diagnostics import ProbeRequest, diagnose

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("")
async def read_settings(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return public_settings()


@router.patch("")
async def update_settings(changes: dict, request: Request, response: Response):
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Settings must be changed from this workspace's origin")
    before = get_settings()
    try:
        result = save_settings(changes)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except OSError:
        raise HTTPException(503, "Settings could not be saved; check server configuration directory permissions") from None
    after = get_settings()
    refresh_model_clients({name for name in changes if getattr(before, name) != getattr(after, name)})
    response.headers["Cache-Control"] = "no-store"
    return result


@router.post("/diagnostics/{service}")
async def check_connection(service: str, payload: ProbeRequest, request: Request, response: Response):
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Diagnostics require the workspace origin")
    response.headers["Cache-Control"] = "no-store"
    try:
        return await diagnose(service, payload)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
