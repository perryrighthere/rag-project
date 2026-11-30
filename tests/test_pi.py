import asyncio
from types import SimpleNamespace
import httpx
import pytest
from langchain_core.documents import Document
from rag_project.qa.pi import PiRunnerClient
from rag_project.qa.base import QAOrchestratorExecutionError, QAOrchestratorBusyError
from rag_project.qa.langgraph_multi import LangGraphMultiQAOrchestrator


def client(handler, timeout=1):
    settings = SimpleNamespace(pi_runner_url='http://runner', pi_runner_token='secret', pi_run_timeout=timeout)
    return PiRunnerClient(settings, transport=httpx.MockTransport(handler))


def document():
    return Document(page_content='Budget 100, spend 40', metadata={'chunk_id':'c1'})


@pytest.mark.asyncio
async def test_pi_result_and_tool_events():
    from rag_project.services.events import observer
    events = []
    async def observe(stage, data):
        events.append((stage, data))
    def handler(request):
        assert request.headers['authorization'] == 'Bearer secret'
        if request.method == 'POST':
            return httpx.Response(202, json={'id':'run'})
        return httpx.Response(200, json={'status':'succeeded', 'events':[{'tool':'sandbox_bash','output':'60'}],
            'result':{'analysis':'Remaining budget is 60','chunk_ids':['c1']}})
    token = observer.set(observe)
    try:
        result = await client(handler).analyze(query='Remaining?', documents=[document()], evidence_map='budget')
    finally:
        observer.reset(token)
    assert result.chunk_ids == ['c1'] and events[0][0] == 'pi_tool'


@pytest.mark.asyncio
@pytest.mark.parametrize('result', [{'analysis':'invented','chunk_ids':['other']}, {'analysis':'','chunk_ids':[]}])
async def test_invalid_evidence_fails_and_cancels(result):
    methods = []
    def handler(request):
        methods.append(request.method)
        return httpx.Response(200, json={'status':'succeeded','result':result})
    with pytest.raises(QAOrchestratorExecutionError):
        await client(handler).analyze(query='Q', documents=[document()], evidence_map='')
    assert methods[-1] == 'DELETE'


@pytest.mark.asyncio
async def test_busy_has_no_qa_fallback():
    def handler(request):
        return httpx.Response(429 if request.method == 'POST' else 200, json={})
    with pytest.raises(QAOrchestratorBusyError, match='busy'):
        await client(handler).analyze(query='Q', documents=[document()], evidence_map='')


@pytest.mark.asyncio
async def test_cancellation_propagates_to_runner():
    methods = []
    entered = asyncio.Event()
    def handler(request):
        methods.append(request.method)
        if request.method == 'GET':
            entered.set()
        return httpx.Response(200, json={'status':'running'})
    task = asyncio.create_task(client(handler).analyze(query='Q', documents=[document()], evidence_map=''))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert methods[-1] == 'DELETE'


@pytest.mark.asyncio
async def test_pi_is_between_evidence_mapper_and_writer(monkeypatch):
    roles = []
    class Chat:
        async def generate_text(self, prompt):
            if '你是 Query Analyst' in prompt:
                roles.append('analyst')
                return 'Analyze budget'
            if '你是 Evidence Mapper' in prompt:
                roles.append('mapper')
                return 'c1 budget evidence'
            if '你是 Answer Writer' in prompt:
                roles.append('writer')
                assert 'Budget 100' in prompt and 'Remaining 60' in prompt
                return '60 [c1]'
            roles.append('reviewer')
            assert 'Budget 100' in prompt and 'Remaining 60' in prompt
            return 'FINAL_ANSWER: 60 [c1]\nREVIEW_NOTES: grounded'
    async def analyze(state):
        roles.append('pi')
        assert state['evidence_map'] == 'c1 budget evidence'
        return 'Remaining 60 [c1]'
    monkeypatch.setattr('rag_project.qa.pi.pi_analysis', analyze)
    result = await LangGraphMultiQAOrchestrator(chat_client=Chat(), use_pi=True).answer(
        query='Remaining?', documents=[document()], citations=[{'chunk_id':'c1'}])
    assert roles == ['analyst','mapper','pi','writer','reviewer']
    assert result.orchestrator == 'langgraph_pi'
    assert [s.role for s in result.agent_trace][2] == 'Pi Analyst'


@pytest.mark.asyncio
async def test_runner_deadline_cancels_job(monkeypatch):
    original_timeout = asyncio.timeout
    monkeypatch.setattr('rag_project.qa.pi.asyncio.timeout', lambda _: original_timeout(0.01))
    methods = []
    def handler(request):
        methods.append(request.method)
        return httpx.Response(200, json={'status':'running'})
    with pytest.raises(QAOrchestratorExecutionError, match='TimeoutError'):
        await client(handler).analyze(query='Q', documents=[document()], evidence_map='')
    assert methods[-1] == 'DELETE'


@pytest.mark.asyncio
async def test_capabilities_report_missing_pi_without_instantiating_models(monkeypatch):
    from rag_project.core.config import Settings
    from rag_project.qa.registry import capabilities
    settings = Settings(_env_file=None, chat_model='test-model', pi_runner_url=None, pi_runner_token=None)
    monkeypatch.setattr('rag_project.qa.registry.get_settings', lambda: settings)
    result = await capabilities()
    modes = {item['id']: item for item in result['orchestrators']}
    assert modes['single']['available']
    assert modes['langgraph_multi']['available']
    assert not modes['langgraph_pi']['available']
    assert modes['langgraph_pi']['reason'] == 'Pi runner is not configured'


@pytest.mark.asyncio
async def test_incremental_tool_starts_and_outputs_are_emitted_once():
    from rag_project.services.events import observer
    polls, observed = 0, []
    start = {'tool':'sandbox_bash','tool_call_id':'one','status':'running','input':'print(60)'}
    output = {**start,'status':'completed','output':'60'}
    def handler(request):
        nonlocal polls
        if request.method == 'POST': return httpx.Response(202,json={})
        polls += 1
        return httpx.Response(200,json={'status':'running' if polls == 1 else 'succeeded',
            'events':[start] if polls == 1 else [start,output],
            'result':{'analysis':'60','chunk_ids':['c1']}})
    async def observe(stage, details):
        if stage == 'pi_tool': observed.append(details)
    token = observer.set(observe)
    try:
        await client(handler).analyze(query='Q',documents=[document()],evidence_map='')
    finally: observer.reset(token)
    assert observed == [start,output]


@pytest.mark.asyncio
async def test_agent_events_include_handoff_and_failure():
    from rag_project.services.events import observer
    events = []
    class Chat:
        async def generate_text(self, prompt):
            if 'Evidence Mapper' in prompt: raise RuntimeError('model failed')
            return 'Find the spending limit.'
    async def observe(stage, details):
        if stage == 'agent': events.append(details)
    token = observer.set(observe)
    try:
        with pytest.raises(QAOrchestratorExecutionError):
            await LangGraphMultiQAOrchestrator(chat_client=Chat()).answer(query='Q',documents=[document()],citations=[])
    finally: observer.reset(token)
    assert events[1]['content'] == 'Find the spending limit.'
    assert events[-1]['role'] == 'Evidence Mapper' and events[-1]['status'] == 'failed'


@pytest.mark.asyncio
async def test_empty_model_output_is_a_failure_not_an_empty_handoff():
    from rag_project.chat.openai_compatible import OpenAICompatibleChatClient
    from rag_project.services.events import observer
    client = OpenAICompatibleChatClient.__new__(OpenAICompatibleChatClient)
    class Model:
        async def ainvoke(self, messages): return SimpleNamespace(content='')
    client._chat = Model()
    events = []
    async def observe(stage, details): events.append((stage,details))
    token = observer.set(observe)
    try:
        with pytest.raises(ValueError,match='no answer text'):
            await client.generate_text('Map the evidence')
    finally: observer.reset(token)
    assert events[0][1]['status'] == 'failed'


@pytest.mark.asyncio
async def test_frontend_pi_model_configuration_is_forwarded_per_job():
    import json
    settings = SimpleNamespace(pi_runner_url='http://runner', pi_runner_token='shared-token', pi_run_timeout=1,
                               pi_base_url='http://model/v1', pi_model='configured-pi', pi_api_key='private-key')
    def handler(request):
        if request.method == 'POST':
            payload = json.loads(request.content)
            assert payload['model_config'] == {'base_url': 'http://model/v1', 'model': 'configured-pi', 'api_key': 'private-key'}
            assert 'private-key' not in json.dumps(payload['evidence'])
            return httpx.Response(202, json={})
        return httpx.Response(200, json={'status': 'succeeded', 'result': {'analysis': '60', 'chunk_ids': ['c1']}})
    result = await PiRunnerClient(settings, transport=httpx.MockTransport(handler)).analyze(
        query='Remaining?', documents=[document()], evidence_map='budget')
    assert result.analysis == '60'


def test_pi_configuration_is_editable_and_secret_is_redacted(monkeypatch):
    from rag_project.core.config import Settings
    from rag_project.core.runtime_settings import public_settings, _validate
    settings = Settings(_env_file=None, pi_base_url='http://model/v1', pi_model='pi-test', pi_api_key='private-key')
    monkeypatch.setattr('rag_project.core.config.get_settings', lambda: settings)
    monkeypatch.setattr('rag_project.core.runtime_settings._read', lambda: {'pi_base_url': 'http://model/v1', 'pi_model': 'pi-test', 'pi_api_key': 'private-key'})
    result = public_settings()
    assert result['values']['pi_model'] == 'pi-test'
    assert result['secrets']['pi_api_key'] is True
    assert 'pi_api_key' not in result['values']
    assert 'private-key' not in str(result)
    with pytest.raises(ValueError):
        _validate({'pi_base_url': 'file:///tmp/model'})
