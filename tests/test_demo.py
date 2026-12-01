import asyncio
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text, select, func
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from rag_project.core.config import Settings
from rag_project.db.models import Base, ConversationModel, QARunModel, MessageModel, IngestionTaskModel, ExperimentReportModel
from rag_project.db.conversations import ConversationStore
from rag_project.db.store import SQLAlchemyStore
from rag_project.demo.bootstrap import DemoBootstrap, load_catalog
from rag_project.domain.records import TaskRecord


@pytest.fixture
def database():
    engine = create_engine('sqlite+pysqlite:///:memory:', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text('CREATE TABLE unrelated (value TEXT)'))
        connection.execute(text("INSERT INTO unrelated VALUES ('keep')"))
    sessions = sessionmaker(engine, expire_on_commit=False)
    yield SQLAlchemyStore(sessions), sessions
    engine.dispose()


class Services:
    def __init__(self):
        self.calls = []
    async def clear_project_artifacts(self): self.calls.append('objects')
    async def clear_project_collection(self): self.calls.append('vectors')
    async def ensure_collection(self, **kwargs): self.calls.append('ensure')
    async def delete_document_chunks(self, **kwargs): pass
    async def upsert_chunks(self, *args, **kwargs): self.calls.append('upsert')


class Embeddings:
    config = SimpleNamespace(model='fixture', dim=2)
    async def embed_documents(self, texts): return [[1., 0.] for _ in texts]


def bootstrap(database, services=None, **settings):
    store, sessions = database
    services = services or Services()
    return DemoBootstrap(settings=Settings(_env_file=None, demo_reset_on_startup=True, **({"embedding_model":None,"pi_runner_url":None} | settings)),
        store=store, sessions=sessions, storage=services, vectors=services, embedding_factory=Embeddings, retry_delays=())


@pytest.mark.asyncio
async def test_each_reset_removes_history_and_replaces_complete_dataset(database):
    store, sessions = database
    first = bootstrap(database)
    await first.prepare()
    original_ids = set(first.document_ids)
    conversation = ConversationStore(sessions)
    c = conversation.create(first.state['collections'][0]['kb_id'], 'Old history')
    run, _ = conversation.submit(c['id'], {'client_message_id':'old', 'query':'old private question'})
    conversation.finish(run['id'], 'succeeded', result={'answer':'old private answer'})
    await store.add_task(TaskRecord(task_type='index', document_id=first.document_ids[0]))
    with sessions.begin() as session:
        session.add(ExperimentReportModel(id='old-report', payload={'private':'old'}))
    second = bootstrap(database)
    await second.prepare()
    await second.finish()
    assert not original_ids.intersection(second.document_ids)
    assert second.state['phase'] == 'browse_only' and not second.blocks_writes
    assert len(second.state['collections']) == 2 and len(second.document_ids) == 13
    assert sum(len(c['questions']) for c in second.state['collections']) == 13
    for identifier in second.document_ids:
        doc = store.get_document(identifier)
        assert doc.status == 'parsed' and doc.file_content
        chunks = store.list_document_chunks(identifier)
        assert doc.chunk_count == len(chunks) > 0
        assert all(c.kb_id == doc.kb_id and c.document_id == identifier for c in chunks)
        assert all(c.embedding_model is None and c.source_uri.startswith('demo://') for c in chunks)
        assert 'reference_answer' not in doc.parsed_document.markdown_text
    with sessions() as session:
        for model in (ConversationModel, QARunModel, MessageModel, IngestionTaskModel, ExperimentReportModel):
            assert session.scalar(select(func.count()).select_from(model)) == 0
        assert session.scalar(text('SELECT value FROM unrelated')) == 'keep'


@pytest.mark.asyncio
async def test_cleanup_failure_blocks_indexing_and_writes_but_preserves_browsable_chunks(database):
    services = Services()
    async def fail(): raise RuntimeError('secret provider URL')
    services.clear_project_collection = fail
    demo = bootstrap(database, services, embedding_model='fixture')
    await demo.prepare()
    await demo.finish()
    assert demo.blocks_writes and demo.state['phase'] == 'cleanup_failed'
    assert demo.state['cleanup'] == {'objects':'completed', 'vectors':'failed', 'pi':'completed'}
    assert 'secret' not in str(demo.state)
    assert 'ensure' not in services.calls
    assert database[0].list_document_chunks(demo.document_ids[0])


@pytest.mark.asyncio
async def test_cleanup_precedes_real_indexing_and_records_model_signature(database):
    services = Services()
    demo = bootstrap(database, services, embedding_model='fixture')
    await demo.prepare()
    await demo.finish()
    assert demo.state['phase'] == 'ready' and demo.state['indexed'] == 13
    assert services.calls[:2] == ['objects', 'vectors']
    for identifier in demo.document_ids:
        doc = database[0].get_document(identifier)
        assert doc.status == 'indexed' and doc.embedding_model == 'fixture' and doc.embedding_dim == 2
        assert all(c.embedding_model == 'fixture' for c in database[0].list_document_chunks(identifier))


def test_minio_reset_scoped_to_project_prefixes_and_includes_versions():
    from rag_project.storage import MinioStorage, MinioStorageConfig
    storage = MinioStorage(MinioStorageConfig(endpoint='localhost:9000', access_key='x', secret_key='y', bucket='project'))
    calls, deleted = [], []
    class Client:
        def bucket_exists(self, bucket): return True
        def list_objects(self, bucket, **kwargs):
            calls.append((bucket,kwargs))
            return [SimpleNamespace(object_name=kwargs['prefix']+'doc', version_id='version1')]
        def remove_objects(self, bucket, objects):
            deleted.extend(objects)
            return iter([])
    storage._client = Client()
    asyncio.run(storage.clear_project_artifacts())
    assert [kwargs['prefix'] for _,kwargs in calls] == ['raw/','parsed/']
    assert all(bucket == 'project' and kwargs['include_version'] for bucket,kwargs in calls)
    assert len(deleted) == 2


def test_milvus_reset_drops_only_configured_collection():
    from rag_project.vectorstores import MilvusVectorStoreAdapter, VectorStoreConfig
    calls = []
    class Client:
        def has_collection(self, **kwargs): return True
        def drop_collection(self, **kwargs): calls.append(kwargs)
    adapter = MilvusVectorStoreAdapter(VectorStoreConfig(uri='unused',collection='project'),client=Client())
    asyncio.run(adapter.clear_project_collection())
    assert calls == [{'collection_name':'project','timeout':10}]


@pytest.mark.asyncio
async def test_incomplete_cleanup_allows_reads_but_blocks_rest_and_mcp(database, monkeypatch):
    from fastapi.testclient import TestClient
    from rag_project.main import create_app
    from rag_project.api import routes
    demo = bootstrap(database)
    await demo.prepare()
    app = create_app()
    app.state.demo = demo
    monkeypatch.setattr(routes, 'get_store', lambda: database[0])
    client = TestClient(app)
    for phase in ('cleanup', 'cleanup_failed', 'indexing'):
        demo.state['phase'] = phase
        assert client.get('/demo').json()['phase'] == phase
        assert len(client.get('/knowledge-bases').json()) == 2
        assert client.post('/knowledge-bases', json={'name':'Should not be created'}).status_code == 503
        assert client.post('/mcp', json={}).status_code == 503
    demo.state['phase'] = 'ready'
    assert client.post('/knowledge-bases', json={'name':'Allowed after cleanup'}).status_code == 201


@pytest.mark.asyncio
async def test_transient_proxy_failure_retries_and_then_indexes(database):
    services = Services()
    attempts = 0
    async def transient():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("InvalidateCollectionMetaCache failed: secret internal URL")
        services.calls.append("vectors")
    services.clear_project_collection = transient
    demo = bootstrap(database, services, embedding_model="fixture")
    demo.retry_delays = (0, 0)
    await demo.prepare()
    await demo.finish()
    assert demo.state["phase"] == "ready" and demo.state["indexed"] == 13
    assert demo.state["cleanup_attempts"]["vectors"] == 3
    assert demo.state["errors"] == []


@pytest.mark.asyncio
async def test_manual_cleanup_retry_preserves_sql_and_successful_services(database):
    services = Services()
    async def fail():
        raise RuntimeError("InvalidateCollectionMetaCache failed: secret")
    services.clear_project_collection = fail
    demo = bootstrap(database, services)
    await demo.prepare()
    ids = list(demo.document_ids)
    await demo.finish()
    assert "internal proxy" in demo.state["errors"][0]
    assert "secret" not in str(demo.state)
    async def recover(): services.calls.append("vectors")
    services.clear_project_collection = recover
    await demo.finish()
    assert demo.document_ids == ids
    assert services.calls == ["objects", "vectors"]
    assert demo.state["phase"] == "browse_only" and not demo.state["errors"]


@pytest.mark.asyncio
async def test_retry_endpoint_prevents_concurrent_resets(database):
    import httpx
    from rag_project.main import create_app
    demo = bootstrap(database)
    await demo.prepare()
    demo.state['phase'] = 'cleanup_failed'
    started, release = asyncio.Event(), asyncio.Event()
    async def delayed():
        started.set()
        await release.wait()
        demo.state['phase'] = 'browse_only'
    demo.finish = delayed
    app = create_app()
    app.state.demo = demo
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        assert (await client.post('/demo/retry')).status_code == 202
        await started.wait()
        assert (await client.post('/demo/retry')).status_code == 409
        assert (await client.post('/knowledge-bases', json={'name': 'blocked'})).status_code == 503
        release.set()
        await app.state.demo_task
        assert (await client.post('/demo/retry')).status_code == 409
