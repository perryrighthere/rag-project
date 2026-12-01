"""Run against the local Compose services with RAG_STACK_TESTS=1. Every namespace is temporary."""

import json
import os
import re
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


class ModelHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            data = [
                {"object": "embedding", "index": i, "embedding": [1.0, 0.1, 0.2, 0.3]}
                for i, _ in enumerate(payload["input"])
            ]
            body = {
                "object": "list",
                "model": "smoke",
                "data": data,
                "usage": {"total_tokens": 1, "prompt_tokens": 1},
            }
        else:
            citation = re.search(r"chunk_[a-f0-9]{32}_\d+", str(payload["messages"]))
            answer = f"Example finding [{citation.group()}]" if citation else "insufficient evidence"
            body = {
                "id": "smoke",
                "object": "chat.completion",
                "created": 1,
                "model": "smoke",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        encoded = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


@pytest.mark.skipif(os.environ.get("RAG_STACK_TESTS") != "1", reason="requires local Compose services")
def test_compose_reset_retrieval_and_worker(tmp_path):
    namespace = "rag_check_" + uuid4().hex
    bucket = namespace.replace("_", "-")
    pg = URL.create(
        "postgresql+psycopg",
        username="rag",
        password="rag",
        host="127.0.0.1",
        port=int(os.getenv("POSTGRES_PORT", 5432)),
        database="rag",
    )
    engine = create_engine(pg)
    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    with engine.begin() as connection:
        connection.execute(text(f"CREATE SCHEMA {namespace}"))
    try:
        from pymilvus import MilvusClient
        from minio import Minio

        milvus = f"http://127.0.0.1:{os.getenv('MILVUS_PORT', 19530)}"
        minio = f"127.0.0.1:{os.getenv('MINIO_API_PORT', 9000)}"
        # A clean working directory and explicit settings keep developer credentials out of this test.
        env = {key: os.environ[key] for key in ("PATH", "HOME", "TMPDIR") if key in os.environ}
        env.update(
            PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
            DATABASE_URL=pg.update_query_dict({"options": f"-csearch_path={namespace}"}).render_as_string(
                hide_password=False
            ),
            RAG_SETTINGS_FILE=str(tmp_path / "settings.json"),
            MILVUS_URI=milvus,
            MILVUS_COLLECTION=namespace,
            MINIO_ENDPOINT=minio,
            MINIO_BUCKET=bucket,
            MINIO_ACCESS_KEY="minioadmin",
            MINIO_SECRET_KEY="minioadmin",
            PI_RUNNER_URL="",
            PI_RUNNER_TOKEN="",
            PI_RUNNER_TOKEN_FILE="",
            MINERU_BASE_URL="",
            RERANK_BASE_URL="",
            RERANK_MODEL="",
            VLM_IMAGE_EXPLANATIONS_ENABLED="false",
            CHAT_API_KEY="smoke",
            EMBEDDING_API_KEY="smoke",
            CHAT_EXTRA_BODY="{}",
            CHAT_MODEL="smoke",
            CHAT_BASE_URL=url,
            EMBEDDING_MODEL="smoke",
            EMBEDDING_DIM="4",
            EMBEDDING_BASE_URL=url,
        )
        try:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve())],
                cwd=tmp_path,
                env=env,
                check=True,
                timeout=240,
            )
        finally:
            vectors = MilvusClient(milvus, timeout=10)
            if vectors.has_collection(namespace, timeout=10):
                vectors.drop_collection(namespace, timeout=10)
            vectors.close()
            storage = Minio(minio, "minioadmin", "minioadmin", secure=False)
            if storage.bucket_exists(bucket):
                for obj in storage.list_objects(bucket, recursive=True, include_version=True):
                    storage.remove_object(bucket, obj.object_name, version_id=obj.version_id)
                storage.remove_bucket(bucket)
    finally:
        with engine.begin() as connection:
            connection.execute(text(f"DROP SCHEMA {namespace} CASCADE"))
        engine.dispose()
        server.shutdown()
        server.server_close()
        thread.join()


def exercise_app():
    from fastapi.testclient import TestClient
    from rag_project.db.session import get_engine, create_db_and_tables
    from rag_project.db.models import Base

    # Exercise upgrading a previous PostgreSQL installation before the showcase lifecycle.
    with get_engine().begin() as connection:
        Base.metadata.create_all(connection)
        connection.execute(text("ALTER TABLE documents DROP COLUMN active_revision"))
        connection.execute(text("ALTER TABLE documents DROP COLUMN parse_signature"))
    create_db_and_tables()
    create_db_and_tables()
    from rag_project.main import app
    from rag_project.api.dependencies import get_vector_store
    from rag_project.demo.bootstrap import DemoBootstrap
    from unittest.mock import patch

    def result(response):
        assert response.is_success, response.text[:1000]
        return response.json()

    def poll(client, path, field, terminal):
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            value = result(client.get(path))
            if value[field] in terminal:
                return value
            time.sleep(0.2)
        raise AssertionError(f"Timed out waiting for {path}: {value}")

    from functools import partialmethod

    clear_collection = get_vector_store().clear_project_collection
    offline = True

    async def simulated_outage():
        if offline:
            raise RuntimeError("smoke outage")
        await clear_collection()

    with patch.object(DemoBootstrap, "__init__", partialmethod(DemoBootstrap.__init__, retry_delays=())):
        with patch.object(get_vector_store(), "clear_project_collection", simulated_outage):
            with TestClient(app) as client:
                status = poll(client, "/demo", "phase", {"cleanup_failed"})
                assert status["total"] == 13
                assert client.post("/knowledge-bases", json={"name": "blocked"}).status_code == 503
                # Restore the actual adapter on the running app before retrying.
                offline = False
                result(client.post("/demo/retry"))
                status = poll(client, "/demo", "phase", {"ready", "index_failed", "cleanup_failed"})
                if status["phase"] != "ready":
                    from rag_project.db import get_store

                    raise AssertionError(
                        (
                            status["errors"],
                            [
                                (d.filename, d.error)
                                for d in get_store().list_documents(status["collections"][0]["kb_id"])
                                if d.error
                            ],
                        )
                    )
                kb = status["collections"][0]["kb_id"]
                for mode in ("dense", "hybrid"):
                    result(client.patch("/settings", json={"retrieval_mode": mode}))
                    matches = result(client.post("/retrieval/search", json={"kb_id": kb, "query": "travel"}))[
                        "matches"
                    ]
                    assert matches
                question = result(client.get(f"/teaching/comparisons/questions/{kb}"))[0]["id"]
                for kind in ("retrieval", "generation"):
                    report = result(
                        client.post(
                            "/teaching/comparisons",
                            json={
                                "kb_id": kb,
                                "kind": kind,
                                "question_ids": [question],
                                "engines": ["single"],
                            },
                        )
                    )
                    assert report["status"] == "succeeded", report["cases"]
                    assert result(client.get(f"/teaching/experiments/{report['id']}"))["cases"]
                    exported = client.get(f"/teaching/experiments/{report['id']}/markdown")
                    assert "Recorded evidence" in exported.text
                conversation = result(
                    client.post("/chat", json={"kb_id": kb, "query": "travel", "orchestrator": "single"})
                )
                assert conversation["citations"] and conversation["answer"]
                new_kb = result(client.post("/knowledge-bases", json={"name": "Worker smoke"}))["kb_id"]
                doc = result(
                    client.post(
                        f"/knowledge-bases/{new_kb}/documents",
                        files={"file": ("source.txt", b"Local extraction and hybrid search", "text/plain")},
                    )
                )["document_id"]
                for action in ("ingest", "purge"):
                    task = result(client.post(f"/documents/{doc}/{action}"))
                    done = poll(client, f"/tasks/{task['task_id']}", "status", {"failed", "succeeded"})
                    assert done["status"] == "succeeded", done
                    if action == "ingest":
                        assert result(client.get(f"/documents/{doc}/chunks/page"))["total"] == 1
                assert client.get(f"/documents/{doc}/original").status_code == 404


if __name__ == "__main__":
    exercise_app()
