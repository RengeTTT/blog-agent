# blog-agent

> 独立 RAG Agent 项目，与 `blog-nginx` 解耦。  
> 当前状态：**聊天/SSE + 短期会话上下文已实现**；Java BFF 已接入（Compose 启用，生产状态以实际部署为准）；SPEC/API/DEPLOY 0.3.0。长期记忆和索引 metadata 尚未做。

## 文档

| 文件 | 作用 |
|---|---|
| [SPEC.md](SPEC.md) | 最高工程约束：边界、功能、安全、验收、TBD 决策 |
| [API.md](API.md) | Agent 内部接口、SSE、错误、Citation |
| [DEPLOY.md](DEPLOY.md) | FastAPI、Docker、Redis Vector、入库、回滚 |
| README.md | 入口与导航，不新增硬约束 |

文档层级：

```text
SPEC.md  >  API.md / DEPLOY.md  >  README.md
```

## 项目边界

- 本项目只负责 RAG Agent：入库、检索、生成、引用、内部 SSE。
- 博客站点、Java 业务、管理端、生产 Nginx 继续由 `blog-nginx` 负责。
- Java BFF 是唯一公开入口，Agent 本身不公开端口、不被浏览器直连；两者通过显式 `blog-assistant-net` 通信。
- 语料仅为博客已发布文章。
- Agent 通过博客公开 API 读取内容；不读博客主 Redis、不持有 admin token、不调用 views/likes。
- Agent 使用独立 `redis-vector`，不与博客主 Redis 混用。
- 不修改 `blog-nginx`、不执行 Git 操作。

## 工程结构

```text
blog-agent/
  SPEC.md / API.md / DEPLOY.md / README.md
  requirements.txt
  requirements-prod.txt
  requirements-dev.txt
  requirements-embeddings.txt   # 可选本地 embedding
  pyproject.toml
  .env.example
  Dockerfile
  docker-compose.yml
  app/
    main.py                     # create_app / app
    api/v1/chat.py              # /v1/chat/stream
    api/v1/health.py            # /healthz /readyz
    core/config.py
    schemas/
    services/
    repositories/
    rag/
    graph/
    clients/
    utils/
  scripts/
    demo.py                     # 本地 Mock + fake embedding 完整演示
    smoke.py                    # 对运行中的 Agent 做 HTTP SSE 冒烟
  tests/
```

## 当前实现默认

本地/测试默认不依赖外部模型和 Redis：

- `VECTOR_BACKEND=memory`
- `EMBEDDING_PROVIDER=fake`
- `LLM_PROVIDER=fake`
- `X_INTERNAL_TOKEN=dev-internal-token`

这用于测试和离线演示，不代表生产选型。Embedding 已支持 DashScope 的
`text-embedding-v4`（LlamaIndex OpenAI-compatible）。LLM 支持 `fake` / `openai`；
百度等兼容接口统一使用 `LLM_PROVIDER=openai`，通过 `LLM_BASE_URL`、`LLM_MODEL`、
`LLM_API_KEY` 配置，不使用单独的 `baidu` provider。

流式默认请求 `stream_options.include_usage` 以获取 usage；网关不支持时设
`LLM_STREAM_INCLUDE_USAGE=false`，回答仍可流式但不发送 usage。非流式回退不发送 usage。

短期会话上下文由 Java BFF 管理（`assistant:conversation:*`，默认 7 天、8 条消息），
Agent 只接收有界 `history`；可用 `REWRITE_ENABLED=false` 关闭历史感知的查询改写。

## 生产 Embedding（DashScope · LlamaIndex）

Embedding 和 LLM 的凭据已经分开，不再复用 `LLM_BASE_URL` / `LLM_API_KEY`：

```dotenv
EMBEDDING_PROVIDER=dashscope
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_BASE_URL=https://<workspace-id>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
EMBEDDING_API_KEY=sk-...
EMBEDDING_DIM=1024
EMBEDDING_BATCH_SIZE=10
EMBEDDING_TIMEOUT_SECONDS=30
```

说明：

- `text-embedding-v4` 默认维度是 **1024**，也支持 2048/1536/1024/768/512/256/128/64；`EMBEDDING_DIM` 必须与实际输出一致。
- DashScope OpenAI-compatible 接口一次最多 10 条 input，因此 `EMBEDDING_BATCH_SIZE=10`。
- `EMBEDDING_PROVIDER=openai` 也可以；`dashscope` 是本项目对 OpenAI-compatible DashScope 的别名。
- 更换 embedding 模型或维度后，必须重建 Redis 向量索引并全量重新入库。
- API Key 从阿里云百炼（Model Studio）控制台的 **API Key** 页面获取；注意地域和业务空间要与
  `EMBEDDING_BASE_URL` 匹配，不能跨地域混用。

API Key 页面（北京示例）：
`https://bailian.console.aliyun.com/cn-beijing/model/settings/api-key`

## 本地运行

```bash
cd F:\AI-Tools\test\proj2\blog-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt

# 博客 Mock（另一个终端）
cd ..\blog-nginx
node server/mock-server.js
```

启动 Agent：

```bash
cd ..\blog-agent
uvicorn app.main:app --reload --port 8000
```

健康检查：

```bash
curl.exe -s http://127.0.0.1:8000/healthz
curl.exe -s http://127.0.0.1:8000/readyz
```

SSE（建议用 ASCII 测试串，避免 Windows curl 参数编码问题）：

```powershell
curl.exe -N -X POST http://127.0.0.1:8000/v1/chat/stream `
  -H "Content-Type: application/json" `
  -H "X-Internal-Token: dev-internal-token" `
  -H "Accept: text/event-stream" `
  -d "{\"message\":\"hello\",\"requestId\":\"smoke-1\"}"
```

## 本地完整演示

`scripts/demo.py` 会从博客 Mock 入库 6 篇已发布文章，然后在本进程内用 fake embedding/LLM 跑完整 Retrieval + SSE：

```bash
cd F:\AI-Tools\test\proj2\blog-agent
.venv\Scripts\python.exe scripts\demo.py
```

## 测试

```bash
.venv\Scripts\python.exe -m pytest -q
```

当前结果：**30 passed**。  
测试覆盖：切块、published 过滤、增量/全量入库、stale 删除、RAGGraph 全流程/引用/通用问题/流式回退、**短期 history 与 query rewrite**、usage、415/405/readyz、内部 token、参数校验、SSE 契约。

## 入库

```bash
# 真实 Redis Vector（需要配置 REDIS_VECTOR_URL / VECTOR_BACKEND=redis）
python -m app.rag.ingest --incremental
python -m app.rag.ingest --full
```

使用未筛选 `GET /posts?limit=N` 读取，逐条检查 `published !== false`；不调用带 tags/category 的列表。

## Docker（内部）

```bash
cd F:\AI-Tools\test\proj2\blog-agent
copy .env.example .env
# 修改 .env 中的 Redis 密码/内部 token/模型配置

docker compose up -d --build redis-vector agent
docker compose ps
docker compose logs -f agent
```

- `agent` / `redis-vector` 都不发布接口到 host。
- `redis-vector` 必须验证 `MODULE LIST` / `FT._LIST`。
- 本机没有 Docker，容器与真实 Redis 8 集成需要在服务器验证。

## 当前限制

- 生产静态页 `html/js/chat-bot.js` 已通过 Java BFF 调用本 Agent；本次不接 Nuxt。
- Java BFF 已接入并启用；本轮只改 Agent 聊天/SSE，不改 BFF 生产代码、前端和索引。
- Embedding 已选型 DashScope `text-embedding-v4`（LlamaIndex OpenAI-compatible），真实 endpoint/key 由部署环境变量提供；LLM 使用 OpenAI-compatible provider，具体厂商/模型由 `LLM_*` 环境变量决定。
- 真实 Redis Vector 集成未在本机执行，需在服务器验证 `MODULE LIST` / `FT._LIST`。
- 短期会话上下文由 BFF 注入；Agent 不持久化会话，也没有跨会话长期记忆（Phase 2）或摘要/compaction（Phase 3）。
- 本轮未完成：索引 metadata（`published`/`published_at`）、heading `anchor`、可观测性/性能预算；这些需要单独阶段。
- 不执行 Git 初始化/提交；由项目负责人完成。

## 相关项目

- 博客：`F:\AI-Tools\test\proj2\blog-nginx`
- 博客 API 契约：`blog-nginx/API.md`
- 博客后端实现说明：`blog-nginx/BACKEND.md`