# RAG Knowledge Workspace

A local RAG workspace for document ingestion, metadata-filtered retrieval, grounded answers, and observable multi-agent workflows. The React interface provides knowledge-base management, dataset and chunk inspection, saved conversations, experiments, reports, and connection settings in English and Chinese.

## Start with Docker

```sh
cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
```

Open [the workspace](http://localhost:8000/workbench/) and configure your providers in **Settings**. The stack includes PostgreSQL, MinIO, Milvus, etcd, Attu, the API, and an isolated Pi runner. Model APIs and MinerU are external services. Without model configuration, the sample sources and chunks remain browsable.

**Every API startup replaces all project data by default.** This includes SQL history, uploaded documents, project object versions, the configured vector collection, and Pi jobs. Thirteen sample documents across two knowledge bases are seeded to demonstrate version conflicts, metadata filters, tables, calculations, cross-document questions, and insufficient evidence. Set `DEMO_RESET_ON_STARTUP=false` before starting a durable deployment. Use one API worker.

## Configure connections

**Settings** supports chat, embedding, MinerU, reranking, vision, Pi, storage, and demo options. Saved settings override environment defaults and survive demo resets. They are written atomically to `data/settings.json` with owner-only permissions; `RAG_SETTINGS_FILE` changes the path. Compose persists this file in its `app_settings` volume. API keys are write-only in the UI: a blank field keeps the saved value, and **Clear key** removes it on save.

Model and parser connection changes apply to new work. Storage connections, embedding model/dimension, and startup demo flags require an API restart. Changing embedding signatures also requires compatible indexes; for retained data, use a new collection and rebuild with one model. This is a trusted local workspace without application authentication; keep it on a trusted network.

| Capability | Required configuration |
| --- | --- |
| Browse sample sources/chunks | App and database |
| Index and retrieve | Embedding endpoint, model, dimension, key, Milvus |
| Generate answers / coordinate agents | Chat endpoint, model and key |
| Parse uploaded documents | MinIO; MinerU is optional |
| OCR / complex layout / image explanations | MinerU; optional vision model |
| Pi coding analyst | Pi runner and a streaming, tool-capable model |
| Rerank results | Optional reranking endpoint and model |

Pi starts privately in the default Compose stack. Configure its model in **Settings → Agents & Pi**; its sandbox executes code without network access. See [workspace operations](docs/workspace_modernization.md) for the protocol and resource limits.

## Document extraction

When MinerU is configured, the parser tries it first. If it fails, times out, returns empty text, or is not configured, local extraction handles PDF (`pypdf`), DOCX (`python-docx`), XLSX (`openpyxl`), PPTX (`python-pptx`), HTML, CSV/TSV, JSON, Markdown and TXT. Set `PARSER_FALLBACK_ENABLED=false` to require MinerU.

Raw files and extracted Markdown follow the same MinIO → chunking → embedding → Milvus path. **Dataset explorer → Source document** shows the parser, fallback reason and extraction warnings. Local extraction does not perform OCR: scanned PDFs/images need MinerU. Legacy Office formats require conversion. Local limits are 25 MB input, 100 MB expanded Office content, and two million extracted characters.

## Startup recovery

`GET /demo` reports cleanup, indexing, and any errors. Cleanup retries temporary failures with bounded backoff. If it still fails, the workspace stays read-only so stale external data cannot mix with the new SQL dataset; Settings remains available.

Restore the failed service, then click **Retry cleanup**. This repeats only failed external cleanup and continues indexing without replacing the newly seeded SQL data. If a Milvus error mentions an unavailable internal proxy after container recreation, let service discovery settle; restart Milvus if it persists:

```sh
docker compose -f docker-compose.yml -f docker-compose.local.yml restart milvus
```

Wait for Milvus health, then retry from the page. Changing a saved storage endpoint requires restarting the API to activate it. Compose uses `http://milvus:19530` inside the API container; host Python uses the published host port.

## Local development

Python 3.12 and Node 22.19+ are required. The repository pins Node 22.23.2 for container builds.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.lock
npm ci --prefix frontend
npm run build --prefix frontend
PYTHONPATH=src uvicorn rag_project.main:app --reload
```

Run infrastructure through Compose or configure existing services. For UI development, `npm run dev --prefix frontend` proxies API requests to port 8000. Built assets are served at `/workbench/`, respecting `API_PREFIX`. Docker builds the frontend automatically.

```sh
DATABASE_URL='sqlite+pysqlite:///:memory:' python -m pytest
npm test --prefix frontend
npm run build --prefix frontend
frontend/node_modules/.bin/playwright install chromium
npm run test:e2e --prefix frontend
npm ci --prefix pi-runner
npm run build --prefix pi-runner
npm test --prefix pi-runner
```

Unit tests fake external services, disable automatic demo reset, and isolate saved settings. The SQLite override prevents tests from using your `.env` database. Optional CrewAI/AutoGen workflows require `requirements-agentic.txt`; built-in single and LangGraph workflows do not.

## Architecture and APIs

- [Verified runtime architecture](docs/technical_architecture.md): module boundaries, ingestion, retrieval, safety invariants and persistence.
- [Workspace operations and Pi](docs/workspace_modernization.md): conversations, live events, experiments and sandbox checks.
- [Interactive API reference](http://localhost:8000/docs): knowledge bases, documents, tasks, retrieval, chat, settings, demo recovery and experiments.
- `/mcp`: structured retrieval and QA tools for MCP clients.

Metadata filters apply knowledge-base isolation to dense and BM25 search. New Milvus collections support both. To enable hybrid search for retained data in a legacy dense-only collection, choose a new collection in Settings, restart with demo reset disabled, and reindex each document.

## Document processing and evaluation

- **Settings** can test active, saved, or unsaved connections. A probe reports the operation it verified and the elapsed time. Model probes make a small provider request.
- **Knowledge** queues extraction, indexing and permanent deletion. A supervised process claims SQL jobs, renews its lease and retries interrupted work up to three times. With demo reset disabled, pending work survives API restarts. Saved conversation runs still execute inside the API and are marked failed if interrupted.
- **Reindex** builds and verifies a new vector revision before switching the SQL pointer. Queries can use the previous revision throughout the rebuild. Identical passages reuse embeddings within the KB. Identical uploads with matching parser settings can reuse extraction while retaining independent artifacts. **Extract again** bypasses the parse cache.
- **Dataset explorer** searches and pages through documents and chunks. Source links open the cited revision’s chunk while it exists. The source tab shows the extracted passage, its surrounding text when available, and the original file.
- **Agent Studio** can route a question automatically or use a selected engine. Live events show the selected workflow, reason, role handoffs and Pi tool results. Configure per-role models, the built-in call budget and generation deadline in Settings.
- **Experiments → Compare runs** measures dense and hybrid retrieval or runs the engines against shared evidence. Reports store the corpus fingerprint, evidence, timings and available model usage. Document recall, cited-ID checks, numeric checks and abstention checks support human review.

The full stack smoke test uses disposable PostgreSQL, MinIO and Milvus namespaces and a local model stub. With the local Compose services running:

```sh
DATABASE_URL='sqlite+pysqlite:///:memory:' RAG_STACK_TESTS=1 python -m pytest tests/test_stack_smoke.py
```
