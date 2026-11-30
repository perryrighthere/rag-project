import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from rag_project.db.models import Base
from rag_project.db.conversations import ConversationStore
from rag_project.services.conversations import ConversationService
from rag_project.graphs.qa import QAResult
from langchain_core.documents import Document


@pytest.fixture
def store():
    engine = create_engine('sqlite+pysqlite:///:memory:')
    Base.metadata.create_all(engine)
    yield ConversationStore(sessionmaker(engine, expire_on_commit=False))
    engine.dispose()


def payload(query='How much?', client_id=None):
    return {'query': query, 'client_message_id': client_id or uuid4().hex,
            'filters': {}, 'top_k': 10, 'top_n': 4, 'orchestrator': 'single'}


def test_idempotent_submission_and_busy_guard(store):
    conversation = store.create('kb1', 'Example')
    request = payload()
    first, created = store.submit(conversation['id'], request)
    assert created
    duplicate, created = store.submit(conversation['id'], request)
    assert duplicate['id'] == first['id'] and not created
    with pytest.raises(ValueError, match='active'):
        store.submit(conversation['id'], payload('Another question'))
    with pytest.raises(ValueError, match='different content'):
        store.submit(conversation['id'], {**request, 'query': 'Changed'})
    with pytest.raises(ValueError, match='Cancel'):
        store.delete(conversation['id'])


def test_recovery_cancellation_and_late_completion(store):
    conversation = store.create('kb1', 'Example')
    run, _ = store.submit(conversation['id'], payload())
    assert store.start(run['id'])
    assert store.recover() == 1
    assert store.run(run['id'])['status'] == 'failed'
    assert store.get(conversation['id'])['active_run_id'] is None
    assert not store.finish(run['id'], 'succeeded', result={'answer': 'Too late'})
    second, _ = store.submit(conversation['id'], payload())
    store.finish(second['id'], 'cancelled')
    assert not store.start(second['id'])
    assert store.history(conversation['id']) == ''
    store.delete(conversation['id'])
    with pytest.raises(KeyError):
        store.run(second['id'])


def test_history_bound_and_knowledge_base_immutable(store):
    conversation = store.create(None, 'Example')
    store.bind(conversation['id'], 'kb1')
    with pytest.raises(ValueError, match='cannot change'):
        store.bind(conversation['id'], 'kb2')
    for index in range(8):
        run, _ = store.submit(conversation['id'], payload(f'Question {index}'))
        store.finish(run['id'], 'succeeded', result={'answer': f'Answer {index}'})
    history = store.history(conversation['id'])
    assert 'Question 0' not in history and 'Question 1' not in history
    assert 'Question 2' in history and 'Answer 7' in history
    recreated = ConversationStore(store.sessions)
    assert len(recreated.get(conversation['id'])['messages']) == 16


@pytest.mark.asyncio
async def test_followup_uses_history_for_resolution_but_fresh_evidence(store):
    conversation = store.create('kb1', 'Example')
    first, _ = store.submit(conversation['id'], payload('Travel policy?'))
    store.finish(first['id'], 'succeeded', result={'answer': 'Previous answer is not evidence'})
    second, _ = store.submit(conversation['id'], payload('And the limit?'))
    prompts, calls = [], []
    class Chat:
        async def generate_text(self, prompt):
            prompts.append(prompt)
            return 'What is the travel policy limit?'
    class Graph:
        async def run(self, **kwargs):
            calls.append(kwargs)
            return QAResult(query=kwargs['query'], answer='450 [new]', filter_expr='kb_id == "kb1"',
                citations=[{'chunk_id': 'new'}], reranked_documents=[Document(page_content='450', metadata={'chunk_id':'new'})])
    service = ConversationService(store, qa_factory=Graph, chat_factory=Chat, intent_factory=lambda: None)
    await service.execute(second['id'])
    run = store.run(second['id'])
    assert run['status'] == 'succeeded'
    assert 'Previous answer' in prompts[0]
    assert calls[0]['query'] == 'What is the travel policy limit?'
    assert 'Previous answer' not in str(calls[0])
    assert run['result']['matches'][0]['chunk_id'] == 'new'
    assert run['result']['query'] == 'And the limit?'


@pytest.mark.asyncio
async def test_cancel_stops_inflight_generation(store):
    conversation = store.create('kb1', 'Example')
    run, _ = store.submit(conversation['id'], payload())
    entered = asyncio.Event()
    class Graph:
        async def run(self, **kwargs):
            entered.set()
            await asyncio.Event().wait()
    service = ConversationService(store, qa_factory=Graph, chat_factory=lambda: None, intent_factory=lambda: None)
    task = asyncio.create_task(service.execute(run['id']))
    await entered.wait()
    service.cancel(run['id'])
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.run(run['id'])['status'] == 'cancelled'
    assert store.get(conversation['id'])['active_run_id'] is None
    assert not service.tasks


@pytest.mark.asyncio
async def test_auto_intent_binds_first_turn_and_retrieves_selected_kb(store):
    conversation = store.create(None, 'Example')
    run, _ = store.submit(conversation['id'], payload())
    class Intent:
        async def plan(self, query):
            from rag_project.retrieval.intent import IntentPlan
            return IntentPlan(kb_id='kb2', retrieval_query=query, filters={}, rationale='match', needs_clarification=False, original_query=query, model='test', catalog=[], attempts=1)
    class Graph:
        async def run(self, **kwargs):
            assert kwargs['kb_id'] == 'kb2'
            return QAResult(query=kwargs['query'], answer='Answer', filter_expr='kb_id == "kb2"')
    service = ConversationService(store, qa_factory=Graph, chat_factory=lambda: None, intent_factory=Intent)
    await service.execute(run['id'])
    assert store.run(run['id'])['status'] == 'succeeded'
    assert store.get(conversation['id'])['kb_id'] == 'kb2'


def test_concurrent_duplicate_submission_has_one_run(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    engine = create_engine(f'sqlite+pysqlite:///{tmp_path / "concurrency.db"}')
    Base.metadata.create_all(engine)
    store = ConversationStore(sessionmaker(engine, expire_on_commit=False))
    conversation = store.create('kb1', 'Concurrent')
    request = payload(client_id='same-message')
    barrier = Barrier(4)
    def submit():
        barrier.wait()
        return store.submit(conversation['id'], request)
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(lambda _: submit(), range(4)))
        assert len({run['id'] for run, _ in results}) == 1
        assert sum(created for _, created in results) == 1
        assert len(store.get(conversation['id'])['messages']) == 1
    finally:
        engine.dispose()
