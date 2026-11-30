# RAG Project

面向复杂文档处理与知识检索的 RAG 服务，提供从文档解析、结构化切分和向量索引，到元数据过滤检索、重排序与引用式问答的完整能力。

## 课堂教学工作台

启动服务后访问 **http://127.0.0.1:8000/workbench/** 。如果配置了 `API_PREFIX`，在 `/workbench/` 前加上相同前缀。界面使用原生 HTML/CSS/JavaScript，无 npm 安装、构建步骤或 CDN 依赖；Docker 镜像也包含页面与固定数据。

1. **资料与切分**：选择虚构的“青禾学院”制度文档，调整 Chunk 长度和重叠，观察原文与片段。此步骤只需应用和数据库。
2. **创建教学知识库副本**：将 5 份预解析 Markdown 导入为 `parsed` 文档，不调用 MinerU/MinIO。每次创建独立知识库，适合比较不同切分参数。固定数据包含 7 个问题、参考答案、预期来源和观察目标；参考答案不进入索引或模型上下文。
3. **索引 / 重建**：配置真实 Embedding API 和 Milvus，再点击索引按钮。关闭 Intent Agent 后，无需 Chat 服务即可运行“仅检索”实验。修改切分参数做对照时，创建新副本；预览参数不会修改已有索引。
4. **运行实验**：默认启用 Intent Agent，基于全部知识库及元数据分类选择目标库、生成过滤条件并改写检索问题，需要 Chat API。可先预览理解结果；关闭后可手动选择知识库与过滤条件。选择 top_k/top_n、重排开关，以及仅检索或问答模式。问答需要 Chat API；重排未配置或失败时保留向量顺序。展开候选片段检查原文，比较召回和重排。向量分数与重排分数不可直接比较。
5. **查看报告**：有效实验请求开始时即写入数据库 `experiment_reports` 表，完成后保存参数、数据版本/校验和、Chunk 快照、过滤表达式、候选排序、上下文、实际提示词、答案和分阶段耗时。失败也保存报告。历史报告不随文档删除而变化，可下载 Markdown 或查看 JSON。参数校验未通过的请求不会创建实验。

**上传自定义资料**：打开工作台“上传与入库”，选择已有知识库或新建空白知识库，选择一个或多个文件，按自动显示的字段填写 metadata。可选择“仅上传”或“上传并完整入库”。同批文件共用一份 metadata；不同 metadata 请分批上传。普通文件通过真实 MinerU/MinIO 解析，再经 Embedding/Milvus 索引。文档列表支持仅解析、完整入库、索引/重建、失败重试，以及查看解析 Markdown 和索引片段。任务阶段与 MinerU 任务编号可查询；刷新页面后会恢复所选知识库，可点击“继续查看进度”。

数据文件：[`src/rag_project/teaching/dataset.json`](src/rag_project/teaching/dataset.json)。使用说明与建议对照实验见 [`docs/classroom_workbench.md`](docs/classroom_workbench.md)。预览无需外部模型，但真实检索与答案质量仍取决于配置的服务；工作台不会用固定回答冒充模型输出。

### 已有索引升级

现在知识库首次索引会绑定 Embedding 模型名和维度，Milvus collection 描述也记录同一标识。写入与查询均检查一致性，包括“维度相同但模型不同”。旧 collection 缺少这一标识时会拒绝使用，防止不确定来源的向量影响实验。

保留原 Embedding 配置，将 `MILVUS_COLLECTION` 改为新的名称（例如 `rag_chunks_classroom_v1`），重启应用，然后为需要使用的全部文档重新索引即可。旧 collection 不会被自动删除。若更换 Embedding 模型，使用新知识库副本和新 collection。不要仅修改 collection 描述绕过检查；同名模型在供应商侧更换实际权重无法单靠名称识别，应由教师固定模型版本。

普通文档仍使用原有 MinerU/MinIO 流程。教学数据是明确的预解析导入路径，其来源使用 `teaching://` 标识，不代表对象已上传至 MinIO。

## 核心能力

- **知识库管理**：通过 FastAPI 管理知识库、文档、任务及检索问答接口。
- **复杂文档解析**：集成 MinerU HTTP API，支持 Markdown、图片及结构化 JSON 产物。
- **对象存储**：使用 MinIO 统一保存原始文件和解析产物，并重写文档中的图片地址。
- **结构化切分**：结合 Markdown 标题层级与递归切分策略生成语义完整的 Chunk。
- **向量索引**：接入 OpenAI-compatible Embedding API，并通过 Milvus 提供向量写入和检索。
- **元数据治理**：支持知识库级 Metadata Schema、文档元数据校验及安全的 Milvus Filter 构造。
- **检索增强**：集成 OpenAI-compatible Rerank API；服务不可用时自动降级为向量召回顺序。
- **问答编排**：使用 LangGraph 编排入库与 QA 工作流，支持单模型及多 Agent 问答模式。
- **持久化**：通过 SQLAlchemy 保存知识库、文档、Chunk 和任务状态，支持 SQLite 与 PostgreSQL。

## 系统架构

```mermaid
flowchart LR
    Client["API Client"] --> API["FastAPI"]
    API --> DB["PostgreSQL / SQLite"]
    API --> Ingest["LangGraph Ingestion"]
    Ingest --> MinerU["MinerU"]
    Ingest --> MinIO["MinIO"]
    Ingest --> Embedding["Embedding API"]
    Embedding --> Milvus["Milvus"]
    API --> QA["LangGraph QA"]
    QA --> Milvus
    QA --> Rerank["Rerank API"]
    QA --> Chat["Chat API"]
```

## 项目结构

```text
src/rag_project/
  api/        FastAPI 路由、请求/响应模型、依赖
  chat/       OpenAI-compatible ChatModel facade
  chunking/   Markdown 标准化、可配置切分、LangChain Document 转换
  core/       配置
  embeddings/ OpenAI-compatible Embedding 客户端
  graphs/     LangGraph QA 与文档入库工作流
  knowledge_base/ metadata schema 与校验
  parsers/    DocumentParser 抽象与 MinerUApiParser
  qa/         single、LangGraph multi-agent、CrewAI、AutoGen QA 编排
  rerankers/  OpenAI-compatible rerank adapter 与降级实现
  retrieval/  Milvus filter builder、检索与 rerank 编排
  storage/    MinIO 客户端、对象路径约定、Markdown 图片路径重写
  vectorstores/ Milvus collection/upsert/search 封装
  db/         SQLAlchemy models、session、store repository
  services/   store 契约与测试用内存实现
```

`services/indexing.py` 统一独立索引与入库图中的 Embedding 校验、模型绑定和向量/SQL 写入。
检索仅查询有效文档 ID，并在 Milvus 返回后重新核验命中文档的状态；Intent 目录仅加载元数据，
避免读取上传文件和解析全文。任务检查与列表查询由 SQL 按范围过滤，Chunk 使用分批事务写入。

可在仓库根目录运行本地数据库性能基准，无需模型服务或读取开发数据库：

```bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_store.py
```

基准在临时内存 SQLite 中创建 10 个知识库、300 份文档（每份 32 KiB 原文件和 16 KiB Markdown），
测量过滤构造、Intent 目录构造和 1,000 个 Chunk 替换的七次运行中位数及 Python 峰值分配。
结果仅用于比较数据库路径，不代表真实模型调用或端到端检索耗时。正确性测试同时检查轻量查询、
批量写入回滚，以及错误向量返回时保留原索引的行为。

## 配置

配置可通过环境变量或 `.env` 提供：

```bash
cp .env.example .env
```

默认 Docker Compose 本地依赖栈会由 `docker-compose.local.yml` 注入 PostgreSQL、Milvus 和 MinIO 的容器内地址。`.env` 主要用于模型 API、端口和外部服务覆盖。

```bash
APP_PORT=8000

# Docker Compose local dependencies leave these unset.
# App-only mode can override them to external services:
# DATABASE_URL=postgresql+psycopg://rag:rag@host.docker.internal:5432/rag
# MILVUS_URI=http://host.docker.internal:19530
# MINIO_ENDPOINT=host.docker.internal:9000

MINERU_BASE_URL=http://host.docker.internal:18000
MINERU_BACKEND=pipeline
MINERU_PARSE_METHOD=auto
MINERU_LANG_LIST='["ch"]'
MINERU_REQUEST_TIMEOUT=60
MINERU_POLL_INTERVAL_SECONDS=2
MINERU_MAX_WAIT_SECONDS=600

VLM_IMAGE_EXPLANATIONS_ENABLED=false
VLM_BASE_URL=
VLM_API_KEY=EMPTY
VLM_MODEL=
VLM_TIMEOUT=120
VLM_MAX_TOKENS=300

EMBEDDING_BASE_URL=https://your-openai-compatible-provider.example.com/v1
EMBEDDING_API_KEY=your-api-key
EMBEDDING_MODEL=text-embedding-model
EMBEDDING_DIM=1024
EMBEDDING_BATCH_SIZE=32
EMBEDDING_TIMEOUT=60

MILVUS_COLLECTION=rag_chunks

RERANK_BASE_URL=https://your-openai-compatible-provider.example.com/v1
RERANK_API_KEY=your-api-key
RERANK_MODEL=rerank-model
RERANK_TIMEOUT=60

CHAT_BASE_URL=https://your-openai-compatible-provider.example.com/v1
CHAT_API_KEY=your-api-key
CHAT_MODEL=chat-model
CHAT_TIMEOUT=60
CHAT_TEMPERATURE=0.2
CHAT_MAX_TOKENS=1200

QA_ORCHESTRATOR=single
QA_AGENT_MAX_ROUNDS=3
```

如果不在 Docker 容器中运行应用，而是在宿主机直接执行 `uvicorn`，本地服务地址可以使用 `localhost` 或 `127.0.0.1`。如果应用在容器里、MinerU 在宿主机上，通常应使用 `host.docker.internal`：

```bash
MINERU_BASE_URL=http://host.docker.internal:18000
```

## 运行

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src uvicorn rag_project.main:app --reload
```

如果要使用可选的 CrewAI 或 AutoGen QA 编排模式，再安装：

```bash
python -m pip install -r requirements-agentic.txt
```

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

启动后也可以打开交互式 API 文档：

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

## Docker Compose

默认本地运行方式会启动应用、PostgreSQL、MinIO、etcd、Milvus standalone 和 Attu：

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml up --build
```

常用访问地址：

- API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- MinIO API: `http://127.0.0.1:9000`
- MinIO Console: `http://127.0.0.1:9001`
- PostgreSQL: `127.0.0.1:5432`
- Milvus: `127.0.0.1:19530`
- Attu: `http://127.0.0.1:3000`（已默认连接 Compose 中的 Milvus）

只运行应用并连接外部 PostgreSQL、Milvus 和 MinIO 时，只使用基础 compose 文件，并在 `.env` 中覆盖外部地址：

```bash
docker compose up --build app
```

```bash
DATABASE_URL=postgresql+psycopg://rag:rag@host.docker.internal:5432/rag
MILVUS_URI=http://host.docker.internal:19530
MINIO_ENDPOINT=host.docker.internal:9000
MINIO_PUBLIC_ENDPOINT=http://localhost:9000
MINERU_BASE_URL=http://host.docker.internal:18000
```

停止并移除本地依赖栈：

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml down
```

同时删除本地数据卷：

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml down -v
```

## 使用指南

服务覆盖以下处理链路：

```text
上传文档 → MinerU 解析 → MinIO 产物持久化 → Chunking → Embedding
→ Milvus 索引 → Metadata 过滤检索 → Rerank → QA
```

Docker Compose 本地依赖栈使用 PostgreSQL 保存知识库、文档、Chunk 和任务状态，使用 Milvus 保存向量索引，使用 MinIO 保存原始文件及解析产物。生产环境应独立部署或采用托管的 PostgreSQL、MinIO 和 Milvus，并通过环境变量配置服务地址及访问凭据。

应用启动时通过 SQLAlchemy `create_all` 创建缺失表，适用于本地开发和轻量部署。生产环境应使用 Alembic 管理数据库结构变更。异步任务目前由 FastAPI `BackgroundTasks` 执行并与应用进程绑定：进程停止、热重载或 Worker 切换后，数据库中的任务记录仍会保留，但执行过程不会自动恢复；应用重启时会将遗留的 `pending` 和 `running` 任务标记为 `failed`。对任务可靠性有严格要求的部署应接入独立任务队列及持久化工作流状态。

使用前需要确保以下外部服务可访问：

- MinIO：用于保存原始文件、Markdown、图片和 JSON。
- MinerU API：需要提供 `GET /health`、`POST /tasks`、`GET /tasks/{task_id}`、`GET /tasks/{task_id}/result`。
- Embedding API：OpenAI-compatible `/embeddings`。
- Milvus：用于保存 chunk 向量和可过滤 scalar 字段。
- Rerank API：可选，OpenAI-compatible `/rerank`；未配置时自动降级为向量召回顺序。
- Chat API：使用 `/chat` 时必需，OpenAI-compatible chat completions。

### 1. 创建知识库

```bash
curl -s -X POST http://127.0.0.1:8000/knowledge-bases \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "政策知识库",
    "description": "用于测试文档解析",
    "metadata_schema": {
      "fields": [
        {"name": "doc_type", "type": "string", "required": false, "filterable": true},
        {"name": "department", "type": "string", "required": false, "filterable": true},
        {"name": "year", "type": "int", "required": false, "filterable": true},
        {"name": "tags", "type": "string_array", "required": false, "filterable": true}
      ]
    },
    "chunking_config": {
      "chunk_size": 800,
      "chunk_overlap": 120,
      "separators": ["\n## ", "\n### ", "\n\n", "\n", "。", "，", " "]
    }
  }'
```

响应中会返回 `kb_id`，后续上传文档时使用它。上传文档 metadata 必须符合该 schema；未声明字段、缺少 required 字段或类型错误都会返回 `422`。

### 2. 上传文档

```bash
KB_ID="kb_xxx"

curl -s -X POST "http://127.0.0.1:8000/knowledge-bases/${KB_ID}/documents" \
  -F "file=@/absolute/path/to/document.pdf;type=application/pdf" \
  -F 'metadata={"doc_type":"policy","department":"finance","year":2025,"tags":["travel"]}'
```

响应中会返回 `document_id`。当前实现会把上传文件内容随文档记录保存到数据库，以便后续后台解析任务读取；真正写入 MinIO 发生在解析任务启动后。大文件生产部署建议进一步调整为“上传即写 MinIO，数据库只保存 raw object key”。文档完成索引时，metadata 会同时写入每个 Milvus Chunk 的 `metadata_json` 和 schema 对应的 scalar/dynamic 字段。

修改文档 metadata 使用完整替换语义：

```bash
curl -s -X PATCH "http://127.0.0.1:8000/documents/${DOCUMENT_ID}/metadata" \
  -H 'Content-Type: application/json' \
  -d '{"metadata":{"doc_type":"policy","department":"hr","year":2025,"tags":["benefits"]}}'
```

服务会先按知识库 metadata schema 校验。已索引文档会同步更新数据库 Chunk 和 Milvus Chunk metadata，并复用原向量，不会重复调用 Embedding API；未索引文档会在后续索引时携带最新 metadata。

### 3. 启动 MinerU 解析

```bash
DOCUMENT_ID="doc_xxx"

curl -s -X POST "http://127.0.0.1:8000/documents/${DOCUMENT_ID}/parse"
```

响应中会返回 `task_id`。服务会在后台执行：

1. 将原始文件保存到 MinIO：`raw/{kb_id}/{document_id}/{filename}`。
2. 调用 MinerU `/tasks` 提交解析任务。
3. 轮询 MinerU 任务状态。
4. 下载 MinerU 结果 zip。
5. 解压并上传 Markdown、图片、middle json、content list 到 MinIO。
6. 将 Markdown 和 JSON 里的 `images/...`、`./images/...` 重写为 MinIO HTTP URL。

### 4. 查询任务状态

```bash
TASK_ID="task_xxx"

curl -s "http://127.0.0.1:8000/tasks/${TASK_ID}"
```

任务状态：

- `pending`：任务已创建。
- `running`：正在调用 MinerU 或保存产物。
- `succeeded`：解析成功，`result` 中包含 `ParsedDocument`。
- `failed`：解析失败，`error` 中包含失败原因。

`POST /documents/{document_id}/parse` 返回 `202` 时，响应里的任务状态可能仍是 `pending`，这是任务刚创建时的快照。后台任务会在响应返回后开始执行，并把任务状态更新为 `running`。如果服务进程停止、`uvicorn --reload` 触发重启或多进程 worker 切换，当前进程内的后台执行不会自动恢复；应用下次启动时会把上一次遗留的 `pending`/`running` 任务标记为 `failed`，避免任务永久停留在 `running`。解析任务提交 MinerU 后，会在 task `result.stage` 中记录阶段信息和 `parser_task_id`，便于排查卡在提交、轮询、结果下载还是产物持久化。

### 5. 查询文档和解析结果

```bash
curl -s "http://127.0.0.1:8000/documents/${DOCUMENT_ID}"
```

解析成功后，文档状态会变为 `parsed`，并包含：

- `raw_object_key`
- `parsed_document.markdown_text`
- `parsed_document.markdown_object_key`
- `parsed_document.middle_json_object_key`
- `parsed_document.content_list_object_key`
- `parsed_document.image_object_keys`

这些 object key 对应 MinIO 中的对象；Markdown 内的图片引用会指向 `MINIO_PUBLIC_ENDPOINT` 或 `MINIO_ENDPOINT` 生成的 HTTP URL。

如果启用了 VLM 图片解释，`parsed_document.markdown_text` 会在图片行后追加引用块形式的图片说明，`parsed_document.image_explanation_chunks` 会返回独立的图片说明 Chunk，并随文档正文参与索引。

### 6. 启动索引

```bash
curl -s -X POST "http://127.0.0.1:8000/documents/${DOCUMENT_ID}/index"
```

响应中会返回 `task_id`。服务会在后台执行：

1. 标准化 MinerU Markdown。
2. 按知识库 `chunking_config` 使用 Markdown header splitter 和 recursive splitter 生成 chunks。
3. 将标题路径拼回 chunk 正文，使标题语义参与 embedding。
4. 合并系统 metadata、用户 metadata、chunk metadata。
5. 调用 OpenAI-compatible Embedding API，并校验向量维度等于 `EMBEDDING_DIM`。
6. 删除该文档旧 chunks，再 upsert 新 chunks 到 Milvus collection。
7. 将文档状态更新为 `indexed`，并记录 `chunk_count`、`embedding_model`、`embedding_dim`。

重新索引使用同一个流程：

```bash
curl -s -X POST "http://127.0.0.1:8000/documents/${DOCUMENT_ID}/reindex"
```

查询当前数据库中的 chunks：

```bash
curl -s "http://127.0.0.1:8000/documents/${DOCUMENT_ID}/chunks"
```

### 7. 使用 LangGraph 完整入库

如果希望一次执行“解析 -> chunk -> embedding -> Milvus upsert -> 标记 indexed”，可以使用 ingestion graph：

```bash
curl -s -X POST "http://127.0.0.1:8000/documents/${DOCUMENT_ID}/ingest"
```

该接口创建 `ingest` 任务，后台按 LangGraph 节点执行：

```text
validate_upload -> save_raw_file -> parse_with_mineru -> normalize_markdown -> merge_metadata -> chunk_document -> embed_chunks -> upsert_milvus -> verify_index -> mark_indexed
```

任一节点失败时会进入 `mark_failed`，任务和文档状态都会记录错误。

### 8. Metadata 过滤检索 + Rerank

```bash
curl -s -X POST http://127.0.0.1:8000/retrieval/search \
  -H 'Content-Type: application/json' \
  -d '{
    "kb_id": "'"${KB_ID}"'",
    "query": "报销政策是什么？",
    "top_k": 5,
    "top_n": 3,
    "filters": {
      "doc_type": {"$eq": "policy"},
      "year": {"$gte": 2024},
      "department": {"$in": ["finance", "hr"]},
      "tags": {"$contains": "travel"}
    }
  }'
```

服务会先用知识库 metadata schema 校验字段、操作符和值类型，再生成 Milvus filter expr。调用方不能传原始 Milvus 表达式。向量检索取 `top_k`，rerank 后返回 `top_n`；如果没有配置 `RERANK_BASE_URL`/`RERANK_MODEL`，服务会按向量检索原始顺序返回；如果已配置但调用失败，服务同样降级，并在响应中带上 `rerank_error`。

支持的操作符：

```text
$eq
$ne
$gt
$gte
$lt
$lte
$in
$nin
$contains
```

响应包含 `filter_expr`、`matches` 和可选 `rerank_error`。`filter_expr` 会自动附加 `kb_id == "<kb_id>"`，确保检索隔离到当前知识库。每个 match 会返回 `score`、可选 `rerank_score`、文本、来源和 metadata。

### 9. QA Graph 问答

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "kb_id": "'"${KB_ID}"'",
    "query": "报销政策是什么？",
    "top_k": 8,
    "top_n": 4,
    "filters": {
      "doc_type": {"$eq": "policy"}
    }
  }'
```

`/chat` 使用 LangGraph QA flow，并在 `generate_answer` 节点接入可插拔 QA orchestrator：

```text
receive_query -> build_metadata_filter -> retrieve -> rerank -> generate_answer -> return_answer
```

默认 `QA_ORCHESTRATOR=single`，保持原有单次答案生成行为。也可以在请求中覆盖：

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "kb_id": "'"${KB_ID}"'",
    "query": "报销政策是什么？",
    "top_k": 8,
    "top_n": 4,
    "orchestrator": "langgraph_multi",
    "include_agent_trace": true,
    "filters": {
      "doc_type": {"$eq": "policy"}
    }
  }'
```

支持的 orchestrator：

```text
single
langgraph_multi
crewai
autogen
```

`langgraph_multi` 不需要额外依赖。`crewai` 和 `autogen` 需要先安装 `requirements-agentic.txt`，否则接口返回 `503`。响应包含 `answer`、`filter_expr`、`citations`、`matches`、`orchestrator`、可选 `review_notes` 和可选 `agent_trace`；`include_agent_trace=false` 时默认不返回中间步骤。使用前必须配置 `CHAT_MODEL`，否则接口返回 `503`。

### 10. 删除文档

```bash
curl -s -X DELETE "http://127.0.0.1:8000/documents/${DOCUMENT_ID}"
```

删除接口执行逻辑删除，将数据库中的文档状态标记为 `deleted`。所有检索入口（REST、MCP、工作台）只检索当前知识库中 `indexed` 状态的文档，并在向量查询返回后再次检查，因此残留向量不再参与新的检索。删除不会同步清理 MinIO 对象或 Milvus Chunk，历史报告保留原快照。有活动任务时接口返回 `409`；数据库也禁止晚到的后台状态更新复活已删除文档。对象和向量的物理清理仍需另行处理。

### 11. Hermes Agent 通过 MCP 接入

应用启动时会在 `http://127.0.0.1:8000/mcp` 挂载一个 MCP (Model Context Protocol) server，把知识库检索、QA 问答和任务状态查询暴露为工具，供 [Hermes Agent](https://hermes-agent.nousresearch.com/) 等 MCP 客户端调用。

暴露的工具：

| 工具 | 说明 |
| --- | --- |
| `list_knowledge_bases` | 列出知识库 ID、名称和描述 |
| `retrieval_search` | metadata 过滤的向量检索，返回带来源的 Chunk |
| `qa_chat` | 基于知识库生成带引用的中文答案 |
| `get_task_status` | 查询 parse/index/ingest 任务状态 |

MCP 工具复用 `/retrieval/search` 和 `/chat` 的同一套实现：metadata filter 同样经过 schema 校验并强制附加 `kb_id` 隔离，不接收原始 Milvus 表达式；rerank 失败时同样降级为向量召回顺序。

在 Hermes 的 `~/.hermes/config.yaml` 中把本服务注册为 MCP server：

```yaml
mcp_servers:
  rag_project:
    url: "http://127.0.0.1:8000/mcp"
    headers:
      Authorization: "Bearer <API_TOKEN>"
```

然后启动 Hermes 并调用知识库能力，例如：

```text
先用 list_knowledge_bases 找到政策知识库的 ID，再检索"报销政策是什么？"，并基于结果回答。
```

需要认证时，应先把 RAG API 及 `/mcp` 放到同一认证网关后（当前 FastAPI 未内置认证中间件），再用 `headers` 传递访问令牌。若服务部署在其他主机，将 `url` 改为可访问的地址即可。

## API 参考

- `POST /knowledge-bases`
- `GET /knowledge-bases`
- `GET /knowledge-bases/{kb_id}`
- `PATCH /knowledge-bases/{kb_id}`
- `PATCH /knowledge-bases/{kb_id}/metadata-schema`
- `POST /knowledge-bases/{kb_id}/documents`
- `GET /documents/{document_id}`
- `GET /documents/{document_id}/chunks`
- `PATCH /documents/{document_id}/metadata`
- `DELETE /documents/{document_id}`
- `POST /documents/{document_id}/parse`
- `POST /documents/{document_id}/index`
- `POST /documents/{document_id}/reindex`
- `POST /documents/{document_id}/ingest`
- `GET /tasks/{task_id}`
- `POST /retrieval/search`
- `POST /chat`
- `POST /mcp`（MCP over Streamable HTTP）

## Metadata Schema 与 Filter 安全边界

知识库 schema 支持字段类型：

```text
string
int
float
bool
date
datetime
string_array
```

上传文档时会校验：

- 字段必须在 schema 中声明。
- `required=true` 字段必须提供。
- 值类型必须与字段类型匹配。

检索时会校验：

- filter 字段必须在 schema 中声明。
- filter 字段必须设置 `filterable=true`。
- 操作符必须受支持且适用于字段类型。
- 字符串会由项目代码转义后再拼入 Milvus expr。
- filter 深度和条件数有限制，避免复杂表达式直接穿透到 Milvus。
- 过滤表达式直接作为 Milvus vector search 的 `filter` 执行，先在 Milvus 中过滤候选 Chunk，再进行向量相似度匹配。

## MinerU 解析流程

`MinerUApiParser` 集成以下 MinerU API：

- `GET /health`
- `POST /tasks`
- `GET /tasks/{task_id}`
- `GET /tasks/{task_id}/result`

默认参数：`backend=pipeline`、`parse_method=auto`、`lang_list=["ch"]`、返回 Markdown、middle json、content list、图片和 zip。可通过 `MINERU_BACKEND` 切换为 MinerU 支持的其他后端，例如 `hybrid-auto-engine`、`vlm-auto-engine`、`vlm-http-client`。

`POST /tasks` 使用 MinerU FastAPI 的实际 multipart 契约：

- 文件字段名必须是 `files`，类型是文件列表；即使只上传一个文件，也按 `files=[...]` 发送。
- `lang_list` 按表单列表发送，例如 `["ch"]`，不是 JSON 字符串。
- 布尔参数按小写字符串发送，例如 `return_md=true`、`response_format_zip=true`。

等价的 MinerU 直连调试请求：

```bash
curl -X POST "${MINERU_BASE_URL}/tasks" \
  -F "files=@/absolute/path/to/document.pdf;type=application/pdf" \
  -F "lang_list=ch" \
  -F "backend=pipeline" \
  -F "parse_method=auto" \
  -F "formula_enable=true" \
  -F "table_enable=true" \
  -F "return_md=true" \
  -F "return_middle_json=true" \
  -F "return_content_list=true" \
  -F "return_images=true" \
  -F "response_format_zip=true"
```

如果 MinerU 日志出现 `POST /tasks HTTP/1.1" 422 Unprocessable Entity`，优先检查字段名是否误写成了单数 `file`，以及 `lang_list` 是否被作为 JSON 字符串发送。

解析结果会写入 MinIO：

```text
raw/{kb_id}/{document_id}/{filename}
parsed/{kb_id}/{document_id}/markdown/{filename}.md
parsed/{kb_id}/{document_id}/images/{image_name}
parsed/{kb_id}/{document_id}/json/{filename}_middle.json
parsed/{kb_id}/{document_id}/json/{filename}_content_list.json
```

Markdown 和 JSON 中的 `images/...`、`./images/...` 会被重写为 MinIO HTTP URL。

## VLM 图片解释增强

可通过以下环境变量启用 VLM 图片解释：

```bash
VLM_IMAGE_EXPLANATIONS_ENABLED=true
VLM_BASE_URL=https://your-openai-compatible-vlm.example.com/v1
VLM_API_KEY=your-api-key
VLM_MODEL=your-vlm-model
VLM_TIMEOUT=120
VLM_MAX_TOKENS=300
VLM_CONCURRENCY=4
```

启用后，解析流程会在 MinerU 产物保存阶段额外执行：

1. 使用已上传到 MinIO 的图片内容调用 OpenAI-compatible VLM。
2. 将图片说明写回 Markdown，格式为 `> 图片解释：...`。
3. 为每条图片说明生成独立的 `image_explanation_chunks`。

`image_explanation_chunks` 示例：

```json
{
  "chunk_id": "img_chunk_xxx",
  "chunk_index": 0,
  "text": "图片展示了审批流程的关键节点。",
  "page_content": "图片说明：图片展示了审批流程的关键节点。\n\n图片地址：http://...",
  "image_url": "http://...",
  "image_object_key": "parsed/kb/doc/images/figure.png",
  "metadata": {
    "kb_id": "kb_xxx",
    "document_id": "doc_xxx",
    "chunk_type": "image_explanation",
    "image_object_key": "parsed/kb/doc/images/figure.png",
    "image_url": "http://..."
  }
}
```

默认不启用该能力。启用时必须同时配置 `VLM_BASE_URL` 和 `VLM_MODEL`；否则解析任务会失败并在任务 `error` 中返回配置错误。MinerU 完成后，应用仍需下载结果、保存产物，并为图片生成解释；任务在这些步骤完成前会保持 `running`。图片解释默认通过 `VLM_CONCURRENCY=4` 并发执行，可根据 VLM 服务限流和处理能力调整。若不需要图片解释，设置 `VLM_IMAGE_EXPLANATIONS_ENABLED=false` 可显著缩短 MinerU 完成后的处理时间。

## 测试

```bash
PYTHONPATH=src pytest
```


## Knowledge workspace and Pi

The bilingual React workspace adds saved conversations and an optional LangGraph + Pi coding specialist. Build with `npm ci --prefix frontend && npm run build --prefix frontend`, then open `/workbench/`. Docker builds assets automatically. See [workspace architecture, setup and verification](docs/workspace_modernization.md) for the private Pi runner and sandbox deployment.


### Repeatable demo workspace

The default startup now **replaces all project data** with a fresh showcase. This includes knowledge bases, uploaded document bytes, chunks, ingestion tasks, conversations, runs, messages, experiment reports, all versions of objects under `raw/` and `parsed/` in `MINIO_BUCKET`, the exact `MILVUS_COLLECTION`, and jobs in the configured private Pi runner. Other SQL tables, object prefixes, buckets, and vector collections are preserved. Set `DEMO_RESET_ON_STARTUP=false` before starting a deployment that should retain data. Run one API worker; each reload also starts a fresh demo.

Startup installs 13 fictional documents, 44 browsable chunks, and 13 guided scenarios across campus policies/expenses and cloud operations. Samples include policy versions, tabular expense and budget audits, SLO calculations, code blocks, cross-document approvals, incident reviews, metadata filters, and deliberately unanswerable questions. Sample text is available without MinerU. Embeddings and Milvus are still required for actual retrieval; no results are simulated.

- **Dataset explorer**: choose a source, search stored chunks, inspect headings/pages/metadata/model signatures, and switch to the source document.
- **Agent studio**: select a scenario and run a LangGraph team or LangGraph + Pi. Follow retrieval, role handoffs, tool inputs/code, bounded live console output, and cited answers. Completed runs also appear in Conversations.
- `/demo` exposes reset/cleanup/indexing progress. Failed external cleanup keeps the app read-only; restore the indicated service and restart. `DEMO_AUTO_INDEX=false` skips automatic indexing while retaining chunks for browsing. When indexing fails, inspect the failed task and index documents from Knowledge.
- Live run events use `/runs/{run_id}/events` (SSE with replay cursors); polling remains a fallback. Runs execute in-process and cannot resume after a restart.

The default Compose stack starts the private Pi runner and builds its sandbox image. Configure the Pi model base URL, model and API key in **Settings → Agents & Pi**; changes apply to new jobs without a runner restart. A persistent shared authentication token is generated automatically unless `PI_RUNNER_TOKEN` is explicitly supplied. See [the workspace guide](docs/workspace_modernization.md). Until a model is configured, Pi is shown as unavailable.

If the API runs directly in Python on the host, add `-f docker-compose.pi.host.yml` to the Pi Compose command and set `PI_RUNNER_URL=http://127.0.0.1:8081`. This optional overlay publishes only the private runner's authenticated loopback port. The regular Compose deployment keeps the runner unexposed.
