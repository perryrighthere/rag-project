"""Shared intent resolution for every query entry point."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QueryRequest:
    query: str
    kb_id: str | None = None
    auto_intent: bool = False
    filters: dict[str, Any] = field(default_factory=dict)
    top_k: int = 10
    top_n: int | None = None
    orchestrator: str | None = None
    include_agent_trace: bool = False


class QueryValidationError(ValueError):
    def __init__(self, message, *, intent=None):
        super().__init__(message)
        self.intent = intent


async def resolve_intent(payload, intent_factory):
    if not payload.query.strip():
        raise QueryValidationError('问题不能为空')
    if not payload.auto_intent:
        if not payload.kb_id:
            raise QueryValidationError('手动模式必须选择知识库')
        return None, payload.kb_id, payload.filters
    if payload.filters:
        raise QueryValidationError('智能模式自动生成过滤条件；手动条件请使用手动模式。')
    plan = await intent_factory().plan(payload.query)
    if plan.needs_clarification:
        raise QueryValidationError(plan.clarification_question or "Please clarify the knowledge base or question.", intent=plan.model_dump())
    return plan, plan.kb_id, plan.filters


def validate_query(query, top_k, top_n=None):
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError('Question must contain 1 to 4000 characters')
    for value in (top_k, top_n):
        if value is not None and (type(value) is not int or not 1 <= value <= 100):
            raise ValueError('Retrieval limits must be integers between 1 and 100')
