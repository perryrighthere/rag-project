"""Server-side configuration overrides. Secrets never form part of the public view."""
import json
import os
import tempfile
from pathlib import Path
from threading import RLock

from pydantic import ValidationError

# Infrastructure and index signatures are fixed for a process lifetime.
GROUPS = {
    "chat": "chat_base_url chat_api_key chat_model chat_timeout chat_temperature chat_max_tokens chat_extra_body",
    "embedding": "embedding_base_url embedding_api_key embedding_model embedding_dim embedding_batch_size embedding_timeout",
    "parsing": "mineru_base_url mineru_backend mineru_parse_method mineru_lang_list mineru_request_timeout mineru_max_wait_seconds parser_fallback_enabled",
    "reranking": "retrieval_mode context_token_budget include_neighbors rerank_base_url rerank_api_key rerank_model rerank_timeout",
    "vision": "vlm_image_explanations_enabled vlm_base_url vlm_api_key vlm_model vlm_timeout vlm_max_tokens vlm_concurrency",
    "agents": "qa_role_models qa_call_budget qa_deadline qa_orchestrator qa_agent_max_rounds pi_runner_url pi_runner_token pi_run_timeout pi_base_url pi_model pi_api_key",
    "storage": "minio_endpoint minio_access_key minio_secret_key minio_bucket minio_secure minio_public_endpoint milvus_uri milvus_collection",
    "demo": "demo_reset_on_startup demo_auto_index",
}
FIELDS = {name: group for group, names in GROUPS.items() for name in names.split()}
SECRETS = {name for name in FIELDS if name.endswith(("api_key", "secret_key", "access_key", "token"))}
RESTART = set(GROUPS["storage"].split()) | {"embedding_model", "embedding_dim", "demo_reset_on_startup", "demo_auto_index"}
_active: dict | None = None
_lock = RLock()


def settings_path() -> Path:
    return Path(os.environ.get("RAG_SETTINGS_FILE", "data/settings.json"))


def _read() -> dict:
    path = settings_path()
    if not path.exists():
        return {}
    try:
        values = json.loads(path.read_text())
        if not isinstance(values, dict) or set(values) - FIELDS.keys():
            raise ValueError()
        return values
    except (ValueError, OSError) as exc:
        raise RuntimeError("Cannot read saved application settings") from exc


def active_overrides() -> dict:
    global _active
    with _lock:
        if _active is None:
            _active = _read()
        return dict(_active)


def _validate(values):
    from urllib.parse import urlsplit
    from rag_project.core.config import Settings
    try:
        validated = Settings(**values)
    except ValidationError as exc:
        # Pydantic errors contain input values: never return those for credential fields.
        names = sorted({str(error["loc"][0]) for error in exc.errors()})
        raise ValueError("Invalid settings: " + ", ".join(names)) from None
    for name in FIELDS:
        value = getattr(validated, name)
        if (name.endswith("base_url") or name in {"pi_runner_url", "milvus_uri", "minio_public_endpoint"}) and value:
            url = urlsplit(str(value))
            if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
                raise ValueError(f"{name}: use an HTTP(S) URL without embedded credentials, query or fragment")
        if name.endswith(("timeout", "wait_seconds", "batch_size", "max_tokens", "max_rounds")) and value <= 0:
            raise ValueError(f"{name}: must be greater than zero")
    if not 1 <= validated.embedding_dim <= 32768:
        raise ValueError("embedding_dim: must be between 1 and 32768")
    if not 0 <= validated.chat_temperature <= 2:
        raise ValueError("chat_temperature: must be between 0 and 2")
    if not isinstance(validated.chat_extra_body, dict):
        raise ValueError("chat_extra_body: must be an object")
    return validated


def public_settings() -> dict:
    from rag_project.core.config import get_settings, Settings
    with _lock:
        current = get_settings()
        saved = Settings(**_read())
        values = saved.model_dump(mode="json")
        schema = Settings.model_json_schema()["properties"]
        # Suggestions are drafts only: optional services are enabled after an explicit save.
        host = "host.docker.internal" if Path("/.dockerenv").exists() else "127.0.0.1"
        defaults = {name: field["default"] for name, field in schema.items()
                    if name in FIELDS and name not in SECRETS and field.get("default") is not None}
        defaults.update({"chat_base_url": "https://api.openai.com/v1",
                         "embedding_base_url": "https://api.openai.com/v1",
                         "vlm_base_url": "https://api.openai.com/v1",
                         "pi_base_url": "https://api.openai.com/v1",
                         "mineru_base_url": f"http://{host}:18000",
                         "pi_runner_url": "http://pi-runner:8081" if Path("/.dockerenv").exists() else "http://127.0.0.1:8081",
                         "mineru_lang_list": ["ch"], "chat_extra_body": {}})
        pending = sorted(name for name in RESTART if getattr(saved, name) != getattr(current, name))
        return {"values": {name: values[name] for name in FIELDS if name not in SECRETS},
                "secrets": {name: bool(values[name] and values[name] != "EMPTY") for name in SECRETS},
                "fields": [{"name": name, "group": group, "secret": name in SECRETS,
                            "restart": name in RESTART, "schema": {k: v for k, v in schema[name].items() if k not in {"default", "title"}}}
                           for name, group in FIELDS.items()],
                "pending_restart": pending, "defaults": defaults}


def save_settings(changes: dict) -> dict:
    global _active
    from rag_project.core.config import get_settings
    with _lock:
        if set(changes) - FIELDS.keys():
            raise ValueError("Unknown or read-only settings: " + ", ".join(sorted(set(changes) - FIELDS.keys())))
        current = get_settings()
        saved = _read()
        normalized = dict(changes)
        for name, value in normalized.items():
            if value is None and name in SECRETS:
                normalized[name] = None if name == "pi_runner_token" else ""
            elif value == "" and (name.endswith(("base_url", "model")) or name in {"pi_runner_url", "minio_public_endpoint"}):
                normalized[name] = None
        candidate = _validate({**saved, **normalized})
        candidate_values = candidate.model_dump(mode="json")
        next_saved = {**saved, **{name: candidate_values[name] for name in normalized}}
        path = settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            fd, temporary = tempfile.mkstemp(prefix=".settings-", dir=path.parent)
            with os.fdopen(fd, "w") as output:
                os.fchmod(output.fileno(), 0o600)
                json.dump(next_saved, output, indent=2, ensure_ascii=False)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
        # Pin restart-only fields to their running values when refreshing model clients.
        _active = {**next_saved, **{name: current.model_dump(mode="json")[name] for name in RESTART}}
        get_settings.cache_clear()
        return public_settings()
