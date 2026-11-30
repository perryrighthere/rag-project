"""Reset only application-owned tables, preserving the database and unrelated tables."""
from sqlalchemy import delete

from rag_project.db.models import Base


def clear_project_data(session_factory) -> None:
    with session_factory.begin() as session:
        for table in reversed(Base.metadata.sorted_tables):
            session.execute(delete(table))
