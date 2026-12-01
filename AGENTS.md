# Repository Guide

## Commands

- Use Python 3.12. Set up with `python -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt`.
- Run the API from the repository root with `PYTHONPATH=src uvicorn rag_project.main:app --reload`.
- Start the app plus PostgreSQL, MinIO, Milvus, etcd, and Attu with `docker compose -f docker-compose.yml -f docker-compose.local.yml up --build`.
- Install `requirements-dev.txt` for Python tests; production dependencies are in `requirements.txt`.
- Run the isolated unit suite with `DATABASE_URL='sqlite+pysqlite:///:memory:' python -m pytest`. The override matters: API tests use the cached SQLAlchemy store and otherwise load the developer's `.env` database.
- Run one test with the same override, for example `DATABASE_URL='sqlite+pysqlite:///:memory:' python -m pytest tests/test_graphs.py::test_ingestion_graph_indexes_document_with_in_memory_store`.
- Install `requirements-agentic.txt` only for the optional `crewai` or `autogen` QA orchestrators; `single` and `langgraph_multi` do not need it.
- Frontend: `npm ci --prefix frontend`, `npm run build --prefix frontend` (includes TypeScript checking), `npm test --prefix frontend`, and `npm run test:e2e --prefix frontend` (install Chromium with `frontend/node_modules/.bin/playwright install chromium`).
- Pi runner: `npm ci --prefix pi-runner`, `npm run build --prefix pi-runner`, `npm test --prefix pi-runner`. Docker integration tests use `PI_DOCKER_TESTS=1`; see `docs/workspace_modernization.md`.
- GitHub Actions runs locked Python tests, frontend and Pi builds, browser tests, and a scoped Compose smoke test. Install requirements-dev.lock to reproduce the Python test environment.

## Runtime Shape

- `src/rag_project/main.py` is the runtime entrypoint. App creation applies the additive upgrades in `db/session.py` and then creates missing SQLAlchemy tables.
- `api/routes.py` owns HTTP adapters; `services/documents.py` owns separate parse/index jobs. Business records live in `domain/records.py` and are re-exported by API schemas for compatibility. `graphs/ingestion.py` powers only the combined `/documents/{document_id}/ingest` flow; `graphs/qa.py` powers `/chat`, MCP QA, saved conversations and teaching experiments; request-local observers record progress and reports.
- Production persistence is `db/store.py` through `services/store.py`'s contract. `services/memory_store.py` is a test fake.
- External-service construction is centralized in `api/dependencies.py`. Settings and several clients are `lru_cache`d, so tests that change environment variables after import must clear the relevant caches or inject fakes before constructing the app.
- `/workbench/` serves built React assets; source checkouts without `npm run build --prefix frontend` display build instructions.
- Conversations and QA runs use additive SQL tables and in-process BackgroundTasks. One API worker and one optional Pi runner per Docker daemon are supported; unfinished runs fail at restart.
- Unit tests fake MinerU, MinIO, model APIs, and Milvus and require no running services. The local Compose stack still does not provide MinerU or OpenAI-compatible embedding/chat/rerank endpoints.

## Behavioral Constraints

- By default `DEMO_RESET_ON_STARTUP=true`: startup clears application SQL tables, raw/parsed object versions in the configured bucket, the configured Milvus collection, and configured Pi jobs, then seeds 13 documents across two knowledge bases. `DEMO_AUTO_INDEX=true` indexes them when embeddings are configured. Use one API worker. Set `DEMO_RESET_ON_STARTUP=false` before starting a durable deployment.
- Parse, index, ingest and purge use SQL leases and an API-supervised subprocess by default. With demo reset disabled, managed jobs can retry after restart. Unmanaged legacy jobs are marked failed.
- `demo/bootstrap.py` owns demo reset/seeding and external cleanup. Incomplete cleanup retries boundedly, then blocks mutations (including MCP) while sources remain browsable; Settings and `/demo/retry` remain accessible; `/demo` reports progress. Tests disable automatic reset in `tests/conftest.py` and test the lifecycle explicitly.
- Metadata filters are a security boundary: callers provide structured filters, `retrieval/filters.py` validates them against the knowledge-base schema, and generated Milvus expressions must always include `kb_id` isolation. Never accept raw Milvus expressions.
- Reranking is optional and failure intentionally falls back to vector-search order. Embedding model and dimension are recorded on knowledge bases, documents, and chunks and must stay consistent with Milvus writes.
- DELETE is logical. Explicit purge queues removal of scoped object versions, vector revisions, and SQL document records.
- Use the two Compose files for local Milvus; obsolete standalone scripts and tracked runtime data have been removed.

## Project Guidance

- `docs/technical_architecture.md` describes the verified runtime; current code, tests, `.env.example`, and Compose files win if they disagree.
- For domain changes, consult the matching repo guide: `skills/rag-ingestion-builder/SKILL.md`, `skills/rag-retrieval-builder/SKILL.md`, or `skills/rag-project-architect/SKILL.md`. Preserve their verified module boundaries and retrieval safety rules, but check planned details against current code.

- Frontend connection overrides live in `RAG_SETTINGS_FILE` (default `data/settings.json`) and survive demo resets. Secrets are write-only; storage and embedding signatures require restart.
- `get_parser()` composes MinerU with local Python extraction. Preserve parser provenance and explicit OCR limitations.
