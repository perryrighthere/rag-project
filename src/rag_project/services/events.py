"""Request-local progress observers, shared by graphs, reports and saved runs."""
from contextvars import ContextVar
from typing import Awaitable, Callable

Observer = Callable[[str, dict], Awaitable[None]]
observer: ContextVar[Observer | None] = ContextVar('query_observer', default=None)


async def emit(stage: str, **details) -> None:
    callback = observer.get()
    if callback:
        await callback(stage, details)
