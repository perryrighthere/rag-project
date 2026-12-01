# Knowledge workspace and Pi integration

## Running the workspace

Use Python 3.12 and Node 22.23.2 (minimum Node 22.19). Build the browser assets once:

```sh
npm ci --prefix frontend
npm run build --prefix frontend
PYTHONPATH=src uvicorn rag_project.main:app --reload
```

Open `/workbench/`, or `${API_PREFIX}/workbench/` when an API prefix is configured. Assets are local, with hash routing and relative paths. The Dockerfile builds them automatically. A source checkout without built assets displays build instructions. For frontend development, `npm run dev --prefix frontend` proxies `/api` to the API on port 8000.

The React workspace includes knowledge-base/schema/chunking settings, document upload and processing, saved conversations, evidence inspection, teaching datasets, experiments and exported reports. Chinese and English interface translations are selected from browser language and persisted locally. Source documents and generated answers retain their original language; existing Chinese answer prompts are unchanged.

## Application boundaries

- `domain/records.py` owns business records; HTTP schemas re-export them for compatibility. Storage and application services do not import HTTP schemas.
- `services/documents.py` owns separate parse/index jobs. Combined ingestion retains its LangGraph and shared `DocumentIndexer`.
- `services/query.py` owns intent resolution and shared input validation. Normal chat, MCP QA and experiments run the same `QAGraph`; experiments observe its actual candidates, reranked evidence, timings and generation. Reference answers stay outside prompts.
- `services/events.py` provides request-local async observers. No mutable global observer is shared between concurrent queries.
- Model clients reuse connection pools and close on FastAPI shutdown. Milvus remains lazy and closes only if initialized.
- `GET /capabilities` reports configured and available orchestrators, including optional packages and runner readiness.

Metadata filters remain structured, schema-validated and knowledge-base isolated. Embedding signature checks, rerank fallback, logical document deletion and SQL batch indexing remain in place. Document metadata changes are rejected while an ingestion task is active.

## Saved conversations

Additive tables `conversations`, `conversation_messages` and `qa_runs` are created through the existing `create_all` setup. The schema upgrade also backfills active vector revisions for existing indexed documents.

| Endpoint | Behavior |
| --- | --- |
| `POST /conversations` | Create with optional `kb_id` and title. Missing KB uses first-turn intent resolution. |
| `GET /conversations` | Latest 100 conversations. |
| `GET /conversations/{id}` | Messages, saved answers/evidence, runs and current active run. |
| `DELETE /conversations/{id}` | Delete messages and runs; rejects an active run. |
| `POST /conversations/{id}/messages` | Validated query, client message ID, engine, structured filters and retrieval limits; returns `202` and run. |
| `GET /runs/{id}` | Persisted status, progress, result or error. |
| `POST /runs/{id}/cancel` | Cancel the active coroutine and its Pi execution. |

Submission uses a transaction and conditional active-run update. Repeating the same client message ID with identical content returns the same run; changing its content returns a conflict. Only one run can be active per conversation.

Each conversation binds to one KB. Auto-intent resolves the first turn and fixes that binding. The latest six successful exchanges, capped at 12,000 characters, may resolve references in a follow-up question. The resolved question retrieves new evidence; prior answers never become retrieved evidence. Failed/cancelled turns are excluded from history. Conversations retain snapshots after a KB is deleted; new queries still require an existing KB.

Conversation runs use in-process background tasks. Shutdown cancels active work. By default startup replaces the entire workspace with demo data; with `DEMO_RESET_ON_STARTUP=false`, startup marks unfinished persisted runs failed. Document jobs use a separate SQL lease and retry path. Run one API worker, as in the existing local deployment. This remains a trusted local workspace without user authentication.

## Pi coding specialist

`langgraph_pi` runs Query Analyst → Evidence Mapper → Pi Analyst → Answer Writer → Citation Reviewer. Pi can calculate or compare supplied evidence with code. Both final roles receive the original retrieved context and Pi's analysis. Pi's structured result can cite only IDs from that retrieved set. This validates provenance, not the factual correctness of arbitrary generated text.

The private Node runner pins `@earendil-works/pi-coding-agent` 1.6.1. Each job uses a fresh in-memory session, explicit model configuration, an empty resource loader, and four custom tools: sandbox read, write, edit and bash. It does not discover local Pi settings, skills, extensions or MCP servers.

Pi starts with the default Compose stack. In **Settings → Agents & Pi**, configure **Pi model base URL**, **Pi model** and **Pi model API key** for a streaming OpenAI-compatible model supporting tool calls, then save. New jobs use the saved configuration without restarting the runner; in-flight jobs retain their configuration. Alternatively set `PI_BASE_URL`, `PI_MODEL`, and `PI_API_KEY` in `.env`. Then run:

```sh
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
```

The default stack builds a Python 3.12 sandbox image with NumPy and pandas, and starts the runner with no published port. Only the trusted runner mounts Docker's socket; the API and generated-code containers do not. Runner endpoints require the shared token. When `PI_RUNNER_TOKEN` is blank, the runner generates a random token in the persistent `pi_auth` volume; the API reads this volume through a read-only mount. Explicit tokens must have at least 24 characters and match on both services. The runner is healthy before model setup so the frontend can be used to configure it; Pi remains unavailable until model settings and the sandbox are ready. The token protects this private service; it is not a replacement for application authentication.

Defaults are two concurrent runs, 180 seconds per run, 30 seconds per command, 20 tool calls, one CPU, 512 MB memory, 64 process IDs, and a 64 MB workspace. Containers have no network, run as UID 10001, have a read-only root, drop capabilities, and use `no-new-privileges`. Only copied evidence enters their temporary workspace; model credentials remain in the runner. A separate 16 MB temporary directory supports Python tools. The Python adapter's timeout setting may shorten its wait; the runner always enforces its independent 180-second deadline.

The runner's authenticated job protocol is `POST /jobs`, `GET /jobs/{id}`, `DELETE /jobs/{id}` and `GET /health`. Busy admission returns 429. Model configuration errors, tool failures and unavailable Docker cause an explicit failure, never host execution or a different QA mode. Bounded tool inputs/outputs appear in conversation progress and experiment exports. No chain-of-thought stream is recorded. Workspaces and generated files are ephemeral.

Cancellation, timeout, failure and shutdown remove the execution container. Startup removes leftover containers bearing the dedicated Pi sandbox label; run only one runner against a Docker daemon. Finished runner records expire after ten minutes; SQL remains the source of truth for completed conversation results and reports.

## Verification

```sh
DATABASE_URL='sqlite+pysqlite:///:memory:' .venv/bin/python -m pytest
npm run build --prefix pi-runner
npm test --prefix pi-runner
npm run build --prefix frontend
npm test --prefix frontend
frontend/node_modules/.bin/playwright install chromium
npm run test:e2e --prefix frontend
```

Browser tests use a fake API to exercise documents, conversations, citations, Pi activity, experiments and exports at desktop/mobile sizes. Python API tests separately verify persisted runs and message validation. Run the optional Docker integration tests with:

```sh
docker build -f pi-runner/Dockerfile.sandbox -t rag-pi-sandbox:local .
PI_DOCKER_TESTS=1 npm test --prefix pi-runner
```

These exercise actual sandbox execution, network/environment isolation, cleanup, and a real Pi SDK session against a local fake model. Real model-provider credentials, MinerU, MinIO and Milvus are not required for unit tests. A live provider smoke test remains deployment-specific.

## Repeatable showcase lifecycle

`demo/bootstrap.py` seeds the versioned `demo/catalog.json` after `db/reset.py` deletes application-owned SQL tables in foreign-key order. Catalog questions are UI suggestions; only source document Markdown is chunked and indexed. The original teaching fixture remains unchanged for repeatable experiments.

The app exposes seeded sources before network-dependent work finishes. External cleanup runs at startup with bounded retries against `raw/` and `parsed/` (all object versions), the exact configured Milvus collection, and authenticated `DELETE /jobs` on the configured Pi runner. A write guard covers REST and MCP until cleanup and initial indexing finish; Settings and cleanup recovery remain accessible. Failed cleanup remains read-only until services recover and **Retry cleanup** succeeds; it never reports a successful reset. Cleanup is idempotent, so interrupted cleanup can be repeated at the next startup. This is a local, single-worker demo lifecycle, not distributed coordination.

After cleanup, the existing document indexer performs real embedding and vector writes sequentially, preserving embedding signatures. Indexing stops on the first failed provider request instead of repeating that failure for every sample; stored chunks remain browsable. `/demo` reports the failed phase and progress. Disable `DEMO_RESET_ON_STARTUP` for retained data; disable `DEMO_AUTO_INDEX` to seed for browsing without model calls.

## Live execution contract

Conversation events have monotonic sequence numbers and UTC timestamps, retaining the latest 512 entries. `/runs/{id}/events?after=N` streams progress, heartbeats, and a terminal result. `Last-Event-ID` supports reconnection; deleted runs send `removed`. SSE disconnects do not cancel a run; cancellation remains an explicit action. The browser also polls as a fallback for proxies without streaming support.

LangGraph role events include requested handoff outputs and durations, plus failure markers. They do not expose private model reasoning. Pi emits immutable tool-start, bounded output-update, and terminal events keyed by `tool_call_id`; the UI merges snapshots into one card per call. Tool budgets remain 20 calls/run. Console output is capped at 16,000 characters with at most eight intermediate updates per call, plus the final result. Inputs are capped at 64,000 characters. The private runner's authenticated reset waits for cancellation and sandbox cleanup before removing job records.

Dataset explorer and Agent studio are lazy-loaded routes. Startup replaces stale knowledge-base selections, and both desktop/mobile layouts expose sources and actual execution records. No historical answers or agent animations are seeded.

Provider integration checks also reject empty model handoffs instead of treating them as successful analyses. `CHAT_EXTRA_BODY` forwards optional provider-specific JSON (for example, `{"reasoning":{"enabled":false}}` for a compatible OpenRouter hybrid model). Small completion budgets may be consumed by reasoning before any answer text is produced; use a larger `CHAT_MAX_TOKENS` or a supported reasoning setting. See [OpenRouter's reasoning-token contract](https://github.com/OpenRouterTeam/docs/blob/main/guides/best-practices/reasoning-tokens.mdx). Embedding requests send strings, never OpenAI-specific token-ID arrays, because project chunking already bounds text inputs.


## Experiment protocol

The original teaching dataset remains versioned separately from the startup showcase. Imported copies record the fixture ID, version and SHA-256. Reference answers and expected fixture IDs are for evaluation only and never enter retrieval context or generation prompts. Compare chunk size/overlap, metadata filters, reranking and agent modes using the same question and source version. Reports retain request/intent snapshots, retrieved evidence, timings and answers; Markdown and JSON exports preserve that record.

The dataset includes single-source questions, version conflicts, department filters, calculations, cross-document evidence and unanswerable questions. A failed or ambiguous intent request is recorded without falling back to unfiltered retrieval. Reports use actual wall time, including provider/network waits, rather than claiming pure model inference time. Default startup reset removes history; disable demo reset to retain experiments.
