from fastapi.testclient import TestClient
from langchain_core.documents import Document
from rag_project.api import conversations, dependencies
from rag_project.db.conversations import ConversationStore
from rag_project.db.session import get_session_factory
from rag_project.graphs.qa import QAResult
from rag_project.main import create_app
from rag_project.services.conversations import ConversationService


def test_conversation_roundtrip_uses_persisted_runs(monkeypatch):
    class Graph:
        async def run(self, **kwargs):
            return QAResult(query=kwargs['query'], answer='450 [c1]', filter_expr='kb_id == "test"',
                citations=[{'chunk_id':'c1'}], reranked_documents=[Document(page_content='450', metadata={'chunk_id':'c1'})])
    service = ConversationService(ConversationStore(get_session_factory()), qa_factory=Graph,
        chat_factory=lambda: None, intent_factory=lambda: None)
    monkeypatch.setattr(conversations, 'service', lambda: service)
    client = TestClient(create_app())
    kb = client.post('/knowledge-bases', json={'name':'Conversation API fixture'}).json()
    conversation = client.post('/conversations', json={'kb_id':kb['kb_id'], 'title':'Travel policy'}).json()
    request = {'query':'Accommodation limit?', 'client_message_id':'unique-request'}
    response = client.post(f"/conversations/{conversation['id']}/messages", json=request)
    assert response.status_code == 202
    run_id = response.json()['id']
    run = client.get(f'/runs/{run_id}').json()
    assert run['status'] == 'succeeded'
    assert run['result']['matches'][0]['text'] == '450'
    duplicate = client.post(f"/conversations/{conversation['id']}/messages", json=request)
    assert duplicate.json()['id'] == run_id
    saved = client.get(f"/conversations/{conversation['id']}").json()
    assert [message['role'] for message in saved['messages']] == ['user', 'assistant']
    assert client.post(f"/conversations/{conversation['id']}/messages", json={'query':'   '}).status_code == 422
    assert client.post(f"/conversations/{conversation['id']}/messages", json={'query':'Q','orchestrator':'unknown'}).status_code == 422
    assert client.delete(f"/conversations/{conversation['id']}").status_code == 200
    assert client.get(f'/runs/{run_id}').status_code == 404


def test_workbench_respects_api_prefix(monkeypatch):
    from rag_project.core.config import get_settings
    settings = get_settings().model_copy(update={'api_prefix':'/rag'})
    monkeypatch.setattr('rag_project.main.get_settings', lambda: settings)
    client = TestClient(create_app())
    assert client.get('/rag/health').status_code == 200
    response = client.get('/rag/workbench/')
    assert response.status_code == 200
    assert 'RAG' in response.text
    assert client.get('/rag/conversations').status_code == 200


def test_event_stream_replays_after_cursor_and_sends_terminal_result():
    store = conversations.service().store
    conversation = store.create(None, 'Streaming fixture')
    run, _ = store.submit(conversation['id'], {'client_message_id':'stream', 'query':'Q'})
    store.event(run['id'], {'stage':'agent','role':'Pi Analyst','status':'running'})
    store.event(run['id'], {'stage':'pi_tool','tool':'sandbox_bash','tool_call_id':'call1','status':'running'})
    store.event(run['id'], {'stage':'pi_tool','tool':'sandbox_bash','tool_call_id':'call1','status':'completed','output':'60'})
    store.finish(run['id'], 'succeeded', result={'answer':'60'})
    client = TestClient(create_app())
    response = client.get(f"/runs/{run['id']}/events?after=1", headers={'Last-Event-ID':'2'})
    assert response.status_code == 200 and response.headers['content-type'].startswith('text/event-stream')
    progress = response.text.split('event: result')[0]
    assert 'id: 3' in progress and '"output": "60"' in progress
    assert '"sequence": 1' not in progress and '"sequence": 2' not in progress
    assert 'event: result' in response.text and '"answer": "60"' in response.text
    assert client.get('/runs/does-not-exist/events').status_code == 404
    assert client.get(f"/runs/{run['id']}/events",headers={'Last-Event-ID':'invalid'}).status_code == 400
    store.delete(conversation['id'])
