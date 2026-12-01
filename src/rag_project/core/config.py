from functools import lru_cache
from typing import Literal

from pydantic import Field, HttpUrl, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "rag-project"
    app_env: str = "local"
    api_prefix: str = ""
    database_url: str = "sqlite+pysqlite:///./rag_project.db"
    # This workspace is a repeatable showcase. Disable explicitly for durable deployments.
    demo_reset_on_startup: bool = True
    durable_document_jobs: bool = True
    demo_auto_index: bool = True

    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "rag-project"
    minio_secure: bool = False
    minio_public_endpoint: str | None = None

    mineru_base_url: HttpUrl | None = None
    parser_fallback_enabled: bool = True
    mineru_backend: str = "pipeline"
    mineru_parse_method: str = "auto"
    mineru_lang_list: list[str] = Field(default_factory=lambda: ["ch"])
    mineru_request_timeout: float = 60.0
    mineru_poll_interval_seconds: float = 2.0
    mineru_max_wait_seconds: float = 600.0

    vlm_image_explanations_enabled: bool = False
    vlm_base_url: str | None = None
    vlm_api_key: str = "EMPTY"
    vlm_model: str | None = None
    vlm_prompt: str | None = None
    vlm_timeout: float = 120.0
    vlm_max_tokens: int = 300
    vlm_concurrency: int = Field(default=4, ge=1)

    embedding_base_url: str | None = None
    embedding_api_key: str = "EMPTY"
    embedding_model: str | None = None
    embedding_dim: int = 1024
    embedding_batch_size: int = 32
    embedding_timeout: float = 60.0

    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_collection: str = "rag_chunks"

    rerank_base_url: str | None = None
    rerank_api_key: str = "EMPTY"
    rerank_model: str | None = None
    rerank_timeout: float = 60.0

    chat_base_url: str | None = None
    chat_api_key: str = "EMPTY"
    chat_model: str | None = None
    chat_timeout: float = 60.0
    chat_temperature: float = 0.2
    chat_max_tokens: int = 1200
    chat_extra_body: dict = Field(default_factory=dict)

    qa_orchestrator: Literal["auto", "single", "langgraph_multi", "langgraph_pi", "crewai", "autogen"] = "single"
    retrieval_mode: Literal["dense", "hybrid"] = "dense"
    context_token_budget: int = Field(6000, ge=128, le=64000)
    include_neighbors: bool = False
    qa_role_models: dict[str, str] = Field(default_factory=dict)
    qa_call_budget: int = Field(24, ge=1, le=100)
    qa_deadline: float = Field(240, ge=1, le=900)
    qa_agent_max_rounds: int = 3
    pi_base_url: str | None = None
    pi_model: str | None = None
    pi_api_key: str = "EMPTY"
    pi_runner_token_file: str | None = None
    pi_runner_url: str | None = None
    pi_runner_token: str | None = None
    pi_run_timeout: float = Field(default=180, ge=1, le=600)


    @field_validator("qa_role_models")
    @classmethod
    def supported_role_models(cls, value):
        roles = {"Query Analyst", "Evidence Mapper", "Answer Writer", "Citation Reviewer"}
        if set(value) - roles or any(not model.strip() for model in value.values()):
            raise ValueError("Use built-in team role names and nonempty model names")
        return value

    @model_validator(mode="after")
    def shared_pi_token(self):
        if not self.pi_runner_token and self.pi_runner_token_file:
            from pathlib import Path
            try:
                self.pi_runner_token = Path(self.pi_runner_token_file).read_text().strip()
            except OSError:
                raise ValueError("Cannot read Pi runner token file") from None
        return self

    @field_validator("mineru_base_url", mode="before")
    @classmethod
    def empty_mineru_url(cls, value):
        return None if value == "" else value


@lru_cache
def get_settings() -> Settings:
    from rag_project.core.runtime_settings import active_overrides
    return Settings(**active_overrides())
