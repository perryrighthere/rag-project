import json
import stat

import pytest
from fastapi.testclient import TestClient

from rag_project.core import runtime_settings
from rag_project.core.config import get_settings
from rag_project.main import create_app


@pytest.fixture
def settings_client(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.setattr(runtime_settings, "_active", None)
    get_settings.cache_clear()
    client = TestClient(create_app())
    yield client
    get_settings.cache_clear()


def test_secret_write_redaction_clear_and_private_persistence(settings_client):
    response = settings_client.patch('/settings', json={'chat_api_key': 'private-test-key', 'chat_model': 'new-model'})
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.json()['secrets']['chat_api_key']
    assert 'private-test-key' not in response.text
    assert 'private-test-key' not in settings_client.get('/settings').text
    assert get_settings().chat_api_key == 'private-test-key'
    assert get_settings().chat_model == 'new-model'
    assert stat.S_IMODE(runtime_settings.settings_path().stat().st_mode) == 0o600
    assert json.loads(runtime_settings.settings_path().read_text())['chat_api_key'] == 'private-test-key'
    response = settings_client.patch('/settings', json={'chat_api_key': None})
    assert not response.json()['secrets']['chat_api_key']
    assert get_settings().chat_api_key == ''


def test_restart_settings_stay_pinned_until_process_reload(settings_client, monkeypatch):
    before = get_settings().embedding_dim
    response = settings_client.patch('/settings', json={'embedding_dim': before + 1})
    assert response.status_code == 200
    assert 'embedding_dim' in response.json()['pending_restart']
    assert get_settings().embedding_dim == before
    settings_client.patch('/settings', json={'chat_temperature': 0.3})
    assert get_settings().embedding_dim == before
    monkeypatch.setattr(runtime_settings, '_active', None)
    get_settings.cache_clear()
    assert get_settings().embedding_dim == before + 1
    assert not settings_client.get('/settings').json()['pending_restart']


@pytest.mark.parametrize('changes', [
    {'chat_api_key': {'secret': 'never-echo-this'}},
    {'chat_base_url': 'https://user:never-echo-this@example.com/v1'},
    {'embedding_dim': 0}, {'mineru_request_timeout': -1}, {'chat_extra_body': []},
])
def test_validation_does_not_save_or_echo_invalid_inputs(settings_client, changes):
    response = settings_client.patch('/settings', json=changes)
    assert response.status_code == 422
    assert 'never-echo-this' not in response.text
    assert not runtime_settings.settings_path().exists()


def test_unknown_settings_and_cross_origin_writes_rejected(settings_client):
    assert settings_client.patch('/settings', json={'database_url': 'x'}).status_code == 422
    assert settings_client.patch('/settings', json={}, headers={'Origin': 'https://other.example'}).status_code == 403
    assert settings_client.patch('/settings', json={'mineru_base_url': ''}, headers={'Origin': 'http://testserver'}).status_code == 200
    assert get_settings().mineru_base_url is None


def test_settings_remain_editable_when_demo_cleanup_is_blocked(settings_client):
    from types import SimpleNamespace
    settings_client.app.state.demo = SimpleNamespace(blocks_writes=True)
    assert settings_client.patch('/settings', json={'chat_temperature': .4}).status_code == 200


def test_diagnostic_draft_requires_fresh_credential_for_new_destination(settings_client, monkeypatch):
    from rag_project.services import diagnostics
    from unittest.mock import AsyncMock
    probe = AsyncMock(return_value="Text completion verified")
    monkeypatch.setattr(diagnostics, "run_probe", probe)
    settings_client.patch("/settings", json={"chat_base_url":"http://first.test/v1", "chat_api_key":"saved-key"})
    changes = {"chat_base_url":"http://second.test/v1"}
    path = "/settings/diagnostics/chat"
    assert settings_client.post(path, json={"source":"draft", "changes":changes}).status_code == 422
    probe.assert_not_awaited()
    changes["chat_api_key"] = "draft-key"
    response = settings_client.post(path, json={"source":"draft", "changes":changes})
    assert response.json()["ok"] and response.headers["cache-control"] == "no-store"
    assert "draft-key" not in response.text
    assert probe.await_args.args[1].chat_api_key == "draft-key"
    assert get_settings().chat_api_key == "saved-key"
    assert settings_client.post(path, json={}, headers={"Origin":"https://other.test"}).status_code == 403


@pytest.mark.asyncio
async def test_replaced_client_pool_closes_after_request_releases_it(monkeypatch):
    from rag_project.api import dependencies
    from unittest.mock import AsyncMock
    from functools import lru_cache
    import asyncio
    import gc

    closer = AsyncMock()
    class Client:
        def pool_closer(self):
            return closer
    factory = lru_cache()(Client)
    monkeypatch.setattr(dependencies, "get_chat_client", factory)
    held = factory()
    dependencies.refresh_model_clients({"qa_deadline"})
    assert factory() is held
    dependencies.refresh_model_clients({"chat_model"})
    assert factory() is not held
    closer.assert_not_awaited()
    del held
    gc.collect()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    closer.assert_awaited_once()
