"""Read-only connection probes. Never include upstream response bodies in results."""

import asyncio
import math
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from rag_project.core.config import Settings, get_settings
from rag_project.core.runtime_settings import GROUPS, _read, _validate
from rag_project.storage import MinioStorage, MinioStorageConfig
from rag_project.vectorstores import MilvusVectorStoreAdapter, VectorStoreConfig

GROUP = {
    "chat": "chat",
    "embedding": "embedding",
    "vision": "vision",
    "reranking": "reranking",
    "mineru": "parsing",
    "pi": "agents",
    "pi_model": "agents",
    "minio": "storage",
    "milvus": "storage",
}
DESTINATIONS = {
    "chat": ("chat_base_url", "chat_api_key"),
    "embedding": ("embedding_base_url", "embedding_api_key"),
    "vision": ("vlm_base_url", "vlm_api_key"),
    "reranking": ("rerank_base_url", "rerank_api_key"),
    "pi": ("pi_runner_url", "pi_runner_token"),
    "pi_model": ("pi_base_url", "pi_api_key"),
    "minio": ("minio_endpoint", "minio_access_key", "minio_secret_key"),
}


class ProbeRequest(BaseModel):
    source: Literal["active", "saved", "draft"] = "active"
    changes: dict[str, Any] = Field(default_factory=dict)


class CheckFailed(Exception):
    pass


def probe_settings(service, request):
    if service not in GROUP:
        raise ValueError("Unknown diagnostic service")
    if request.changes and request.source != "draft":
        raise ValueError("Only draft checks accept overrides")
    if set(request.changes) - set(GROUPS[GROUP[service]].split()):
        raise ValueError("Draft contains fields outside this connection")
    if request.source == "active":
        return get_settings()
    saved = _read()
    settings = _validate({**saved, **request.changes})
    if request.source == "draft" and service in DESTINATIONS:
        previous = Settings(**saved)
        dest, *keys = DESTINATIONS[service]
        changed = getattr(settings, dest) != getattr(previous, dest)
        if service == "minio":
            changed |= settings.minio_secure != previous.minio_secure
        if changed and any(
            getattr(settings, key) not in ("", None, "EMPTY") and not request.changes.get(key) for key in keys
        ):
            raise ValueError("Enter fresh credentials before testing a different destination")
    return settings


async def run_probe(service, settings):
    if service == "minio":
        client = MinioStorage(
            MinioStorageConfig(
                endpoint=settings.minio_endpoint,
                secure=settings.minio_secure,
                access_key=settings.minio_access_key,
                secret_key=settings.minio_secret_key,
                bucket=settings.minio_bucket,
            )
        )
        try:
            if not await asyncio.to_thread(client._client.bucket_exists, settings.minio_bucket):
                raise CheckFailed("Configured bucket does not exist")
            return "Bucket is visible"
        finally:
            await client.aclose()
    if service == "milvus":
        client = MilvusVectorStoreAdapter(VectorStoreConfig(settings.milvus_uri, settings.milvus_collection))
        try:
            exists = await asyncio.to_thread(
                lambda: client.client.has_collection(settings.milvus_collection, timeout=5)
            )
            if not exists:
                return "Milvus is reachable. Collection will be created at indexing."
            try:
                await client.validate_embedding(model=settings.embedding_model, dim=settings.embedding_dim)
            except ValueError:
                raise CheckFailed("Collection embedding signature does not match settings") from None
            return "Collection and embedding signature verified"
        finally:
            await client.aclose()
    async with httpx.AsyncClient(timeout=8, follow_redirects=False) as client:
        if service in {"mineru", "pi"}:
            base = settings.mineru_base_url if service == "mineru" else settings.pi_runner_url
            if not base:
                raise CheckFailed("Set the service URL first")
            headers = {"Authorization": f"Bearer {settings.pi_runner_token}"} if service == "pi" else {}
            response = await client.get(str(base).rstrip("/") + "/health", headers=headers)
            response.raise_for_status()
            if service == "pi" and not response.json().get("sandbox_ready"):
                raise CheckFailed("Runner responded but its sandbox image is unavailable")
            return (
                "Runner authentication and sandbox readiness verified"
                if service == "pi"
                else "MinerU health endpoint responded"
            )
        prefix = {"reranking": "rerank", "vision": "vlm", "pi_model": "pi"}.get(service, service)
        base = getattr(settings, prefix + "_base_url")
        model = getattr(settings, prefix + "_model")
        if not base or not model:
            raise CheckFailed("Set the model and base URL first")
        key = getattr(settings, prefix + "_api_key")
        route, payload = {
            "embedding": ("embeddings", {"input": ["connection check"]}),
            "reranking": ("rerank", {"query": "check", "documents": ["connection check"], "top_n": 1}),
        }.get(
            service,
            ("chat/completions", {"messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 16}),
        )
        if service == "vision":
            # A tiny inline PNG tests image input without fetching an external resource.
            png = (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jB2kAAAAASUVORK5CYII="
            )
            payload["messages"][0]["content"] = [
                {"type": "text", "text": "Describe this pixel in one word."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
            ]
        response = await client.post(
            base.rstrip("/") + "/" + route,
            json={"model": model, **payload},
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )
        response.raise_for_status()
        body = response.json()
        if service == "embedding":
            vector = body["data"][0]["embedding"]
            if not all(type(component) in (int, float) and math.isfinite(component) for component in vector):
                raise CheckFailed("Provider returned an invalid vector")
            dim = len(vector)
            if dim != settings.embedding_dim:
                raise CheckFailed(f"Expected {settings.embedding_dim} dimensions, received {dim}")
            return f"Embedding verified ({dim} dimensions)"
        if service == "reranking":
            if not (body.get("results") or body.get("data")):
                raise CheckFailed("Provider returned no ranked documents")
            return "Rerank request succeeded"
        if not (body.get("choices") and body["choices"][0].get("message", {}).get("content")):
            raise CheckFailed("Provider returned no completion choices")
        return "Image completion verified" if service == "vision" else "Text completion verified"


async def diagnose(service, request):
    settings = probe_settings(service, request)
    start = time.monotonic()
    ok = False
    try:
        async with asyncio.timeout(12):
            detail = await run_probe(service, settings)
        ok = True
    except CheckFailed as exc:
        detail = str(exc)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        detail = f"Provider returned HTTP {code}. " + (
            "Check credentials and permissions." if code in (401, 403) else "Check the endpoint and model."
        )
    except (TimeoutError, httpx.TimeoutException):
        detail = "Connection check timed out"
    except Exception:
        detail = "Check service availability, endpoint and credentials"
    return {
        "service": service,
        "source": request.source,
        "ok": ok,
        "detail": detail,
        "elapsed_ms": round((time.monotonic() - start) * 1000),
    }
