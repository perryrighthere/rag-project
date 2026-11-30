from functools import lru_cache
from uuid import uuid4
import asyncio
import json
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Query
from fastapi.responses import StreamingResponse
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, field_validator
from rag_project.api import dependencies
from rag_project.db import get_store
from rag_project.db.session import get_session_factory
from rag_project.db.conversations import ConversationStore
from rag_project.qa.base import QAOrchestratorName
from rag_project.services.conversations import ConversationService

router = APIRouter(tags=['conversations'])


class ConversationCreate(BaseModel):
    kb_id: str | None = None
    title: str = Field(default='New conversation', min_length=1, max_length=255)


class MessageCreate(BaseModel):
    client_message_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=80)
    query: str = Field(min_length=1, max_length=4000)
    filters: dict = Field(default_factory=dict)
    top_k: int = Field(default=10, ge=1, le=100)
    top_n: int | None = Field(default=4, ge=1, le=100)
    orchestrator: QAOrchestratorName | None = None

    @field_validator('query')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('Question cannot be blank')
        return value.strip()


@lru_cache
def service():
    return ConversationService(ConversationStore(get_session_factory()), qa_factory=dependencies.get_qa_graph,
        chat_factory=dependencies.get_chat_client, intent_factory=dependencies.get_intent_agent)


def call(function, *args):
    try:
        return function(*args)
    except KeyError as exc:
        raise HTTPException(404, 'Conversation or run not found') from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post('/conversations', status_code=201)
async def create(payload: ConversationCreate):
    if payload.kb_id and get_store().get_knowledge_base(payload.kb_id) is None:
        raise HTTPException(404, 'Knowledge base not found')
    return service().store.create(payload.kb_id, payload.title)


@router.get('/conversations')
async def list_conversations():
    return service().store.list()


@router.get('/conversations/{conversation_id}')
async def get(conversation_id: str):
    return call(service().store.get, conversation_id)


@router.delete('/conversations/{conversation_id}')
async def delete(conversation_id: str):
    call(service().store.delete, conversation_id)
    return {'deleted': True}


@router.post('/conversations/{conversation_id}/messages', status_code=202)
async def submit(conversation_id: str, payload: MessageCreate, background_tasks: BackgroundTasks):
    run, created = call(service().store.submit, conversation_id, payload.model_dump())
    if created:
        background_tasks.add_task(service().execute, run['id'])
    return run


@router.get('/runs/{run_id}')
async def get_run(run_id: str):
    return call(service().store.run, run_id)


@router.get('/runs/{run_id}/events')
async def stream_run(run_id: str, request: Request, after: int = Query(default=0, ge=0)):
    store = service().store
    call(store.run, run_id)  # Return an ordinary 404 before opening a stream.
    try:
        cursor = max(after, int(request.headers.get('last-event-id', '0')))
    except ValueError:
        raise HTTPException(400, 'Invalid event cursor')

    async def events():
        nonlocal cursor
        ticks = 0
        while not await request.is_disconnected():
            try:
                run = store.run(run_id)
            except KeyError:
                yield 'event: removed\ndata: {}\n\n'
                return
            fresh = [e for e in run['events'] if e.get('sequence', 0) > cursor]
            if fresh:
                cursor = fresh[-1]['sequence']
                data = json.dumps({'events': fresh, 'status': run['status']}, ensure_ascii=False)
                yield f'id: {cursor}\nevent: progress\ndata: {data}\n\n'
            if run['status'] not in ('pending', 'running'):
                yield 'event: result\ndata: ' + json.dumps(jsonable_encoder(run), ensure_ascii=False) + '\n\n'
                return
            if ticks % 20 == 0:
                yield ': heartbeat\n\n'
            ticks += 1
            await asyncio.sleep(0.25)
    return StreamingResponse(events(), media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@router.post('/runs/{run_id}/cancel')
async def cancel(run_id: str):
    return call(service().cancel, run_id)
