# RAG runtime architecture

This document describes the implementation, not a future migration plan. See [workspace operations](workspace_modernization.md) for user flows and Pi deployment.

## 1. Purpose

Provide traceable document ingestion and retrieval, metadata isolation, grounded answers, and observable single-agent or multi-agent workflows in a local workspace.

## 2. Runtime

```mermaid
flowchart LR
  UI[React workspace] --> API[FastAPI adapters]
  API --> SQL[SQLAlchemy store]
  API --> JOB[Leased SQL document jobs]
  JOB --> ING[Ingestion services / graph]
  ING --> PARSE[MinerU / Python extraction]
  PARSE --> OBJ[MinIO artifacts]
  ING --> EMB[Embedding client]
  EMB --> VEC[Milvus]
  API --> QA[Shared QA graph]
  QA --> RET[Validated retrieval]
  RET --> VEC
  QA --> LLM[Chat / reranking clients]
  QA --> PI[Private Pi runner]
  PI --> BOX[Ephemeral code sandbox]
```

`main.create_app()` creates SQL tables immediately. Lifespan owns MCP sessions, demo startup, background cleanup/indexing and client shutdown. Deploy one API worker and one Pi runner per Docker daemon. The API supervises a single document worker and serializes reset with active document writes.

## 3. Framework boundaries

LangChain supplies model adapters and text splitting. LangGraph coordinates combined ingestion and QA. Project modules own business records, storage contracts, metadata validation, vector writes, source provenance, retries and reporting. External client construction is centralized in `api/dependencies.py`.

## 4. Modules

### 4.1 API service

`api/routes.py` validates HTTP requests and delegates processing to services. `api/conversations.py` exposes saved runs and events. `api/settings.py` exposes redacted configuration. `teaching/routes.py` owns experiment adapters. `domain/records.py` owns business records; API schemas re-export them for compatibility.

### 4.2 Document parsing

`parsers/base.py` defines `DocumentParser`, uploads, options and normalized `ParsedDocument`. `get_parser()` composes MinerU with a local fallback. MinerU health has a short timeout; the overall attempt has a configurable deadline. A missing service, provider failure or empty output triggers local extraction when enabled. Cancellation propagates.

`parsers/local.py` extracts text/Office documents off the event loop, bounds input and output sizes, and persists raw files and Markdown. It records its extractor, fallback reason and warnings. It does not claim OCR or image understanding. MinerU retains image artifacts and optional VLM explanations.

### 4.3 Object storage

`storage/minio_storage.py` owns asynchronous MinIO access through thread-backed I/O. `storage/object_keys.py` sanitizes project keys. Raw and parsed content are separate prefixes; Markdown image references become stored object URLs. Ordinary deletion is logical. Demo cleanup removes all versions under only `raw/` and `parsed/` in the configured bucket.

### 4.4 Knowledge bases and metadata

`knowledge_base/` defines schemas and values. The SQL store validates document metadata, rejects unsafe concurrent mutations during processing and records embedding signatures. Knowledge-base deletion removes associated SQL data; remaining objects/vectors are excluded by active-document scope.

### 4.5 Chunking

`chunking/` normalizes Markdown and splits it using knowledge-base size/overlap configuration. Stored chunks retain text, source, heading/page information, metadata and embedding provenance. Image explanation chunks remain distinguishable from source text.

### 4.6 Embeddings

`embeddings/` sends strings to OpenAI-compatible endpoints in batches, avoiding provider-specific token-ID assumptions. Models and dimensions are explicit. Knowledge bases, documents, chunks and vector collections must agree on the embedding signature.

### 4.7 Milvus

`vectorstores/milvus.py` owns collection creation, signature validation, writes, filtered search and metadata updates. Construction is lazy; blocking SDK work is offloaded to threads. Collection cleanup drops only the configured collection. A health endpoint being ready does not guarantee collection mutations are ready after service discovery changes; demo cleanup therefore retries boundedly.

### 4.8 Metadata filters

`retrieval/filters.py` accepts structured filters only, checks field names/types/operators against the knowledge-base schema, and constructs escaped expressions with mandatory `kb_id` isolation. Callers and model agents cannot provide raw Milvus expressions. Dense and BM25 branches both filter on current physical revision IDs before ranking. Reciprocal rank fusion combines their results. Retrieval maps accepted hits back to logical document IDs. Optional neighbor expansion follows SQL chunk order within the same published document.

### 4.9 Reranking

`rerankers/` is optional. Provider failure preserves vector-search ordering and is surfaced in results; it never silently discards the original evidence.

### 4.10 Retrieval and intent

`KnowledgeBaseRetriever` shares retrieval semantics across HTTP, MCP, conversations and experiments. `services/query.py` resolves intent and input validation. Intent receives the knowledge-base catalog and bounded metadata examples, not document bodies; its structured plan is revalidated before retrieval. Ambiguous or cross-knowledge-base requests require clarification rather than unrestricted search.

### 4.11 QA graph

`graphs/qa.py` implements single, LangGraph multi-agent, Pi-enhanced, and optional external orchestrators. Roles operate on retrieved evidence and emit explicit handoffs via request-local observers. Pi receives bounded evidence and returns analysis whose cited IDs are checked against that evidence. The final writer and reviewer also receive original evidence. The system does not expose private reasoning streams.

### 4.12 Ingestion graph and services

Separate `/parse` and `/index` requests run through `services/documents.py`. Combined `/ingest` uses `graphs/ingestion.py`; both paths share `services/indexing.py` for indexing. A supervised subprocess runs each leased SQL job. A lost lease is reclaimable after 30 seconds, with a limit of three attempts. Pending jobs survive restart when demo reset is disabled. A fresh index revision becomes searchable after Milvus verifies its IDs and SQL atomically publishes its chunks and pointer. A failed verification keeps the previous revision active.

## 5. Persistence

`db/store.py` implements `services/store.py` over SQLAlchemy. `services/memory_store.py` is a unit-test fake. SQL also records job leases, index revisions and cached embeddings. `db/session.py` applies additive upgrades and records schema versions. On upgrade, indexed legacy documents point to their original Milvus document IDs. SQL batch operations avoid per-chunk commits.

MinIO stores document artifacts. Milvus stores embeddings and searchable chunk fields. SQL remains the source of truth for active records and saved results. The Pi runner's temporary job records expire; sandbox files are ephemeral.

## 6. Configuration lifecycle

`core/config.py` loads typed environment defaults. `core/runtime_settings.py` validates frontend overrides, atomically writes a permission-restricted JSON file and returns only non-secret values plus secret-presence flags. Overrides survive demo resets. New work gets refreshed model clients; retired clients close once work holding them releases its references. Storage and embedding-signature changes are staged until restart. Pi model overrides are supplied per new job.

This is a trusted local application without end-user authentication. Settings writes enforce same-origin browser requests. Infrastructure configuration is server-side and should not be exposed publicly without an authentication layer.

## 7. Demo lifecycle

`demo/bootstrap.py` clears application SQL tables and seeds a versioned catalog of 13 documents in two knowledge bases. Sources and chunks become browsable before external services finish. Cleanup concurrently clears project objects, the configured vector collection and authenticated Pi jobs. Each failed service gets at most five attempts with 2/4/8/16-second backoff. Mutations remain blocked during cleanup and initial indexing; Settings and cleanup recovery remain available.

`POST /demo/retry` is admitted only after failed cleanup and resumes only failed services. It neither re-seeds SQL nor clears already successful services. Concurrent retries are rejected. Errors classify common service failures without echoing SDK credentials or URLs. After cleanup, documents index sequentially; the first provider failure stops automatic indexing while sources stay browsable. `/demo` exposes phase, per-service attempts, counts and errors.

## 8. Verification

Python tests use an isolated SQLite database and fake external services. Parser tests create representative files and cover fallback, provenance, cancellation and OCR limits. Settings tests cover secret redaction, file permissions, validation and restart staging. Demo tests cover scoped deletion, transient failures and recovery. Frontend tests cover documents, citations, agents, reports and responsive flows. Pi Docker integration tests check actual code execution, resource isolation and cleanup. Commands are in the root README.
