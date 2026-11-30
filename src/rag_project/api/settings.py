from fastapi import APIRouter, HTTPException, Request, Response

from rag_project.api.dependencies import refresh_model_clients
from rag_project.core.runtime_settings import public_settings, save_settings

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
    try:
        result = save_settings(changes)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except OSError:
        raise HTTPException(503, "Settings could not be saved; check server configuration directory permissions") from None
    refresh_model_clients()
    response.headers["Cache-Control"] = "no-store"
    return result
