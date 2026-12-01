from functools import lru_cache

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from rag_project.core.config import get_settings
from rag_project.db.models import Base
from rag_project.db.store import SQLAlchemyStore


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    kwargs = {"pool_pre_ping": True}
    if settings.database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if settings.database_url.endswith(":memory:"):
            kwargs["poolclass"] = StaticPool
    return create_engine(settings.database_url, **kwargs)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def create_db_and_tables() -> None:
    with get_engine().begin() as connection:
        # Upgrade existing 1.0 databases before ORM reads touch the new column.
        schema = inspect(connection)
        if schema.has_table("documents"):
            columns = {col["name"] for col in schema.get_columns("documents")}
            if "active_revision" not in columns:
                connection.execute(text("ALTER TABLE documents ADD COLUMN active_revision VARCHAR(80)"))
                connection.execute(text("UPDATE documents SET active_revision=id WHERE status='indexed'"))
            if "parse_signature" not in columns:
                connection.execute(text("ALTER TABLE documents ADD COLUMN parse_signature VARCHAR(64)"))
                connection.execute(text("CREATE INDEX IF NOT EXISTS ix_documents_parse_signature ON documents (parse_signature)"))
        Base.metadata.create_all(bind=connection)
        connection.execute(text("CREATE TABLE IF NOT EXISTS schema_versions (version INTEGER PRIMARY KEY)"))
        connection.execute(text("INSERT INTO schema_versions (version) VALUES (1), (2) ON CONFLICT DO NOTHING"))


@lru_cache
def get_store() -> SQLAlchemyStore:
    create_db_and_tables()
    return SQLAlchemyStore(get_session_factory())
