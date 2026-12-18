# blog-agent

> 独立 RAG Agent 项目，与 `blog-nginx` 解耦。  
> 当前状态：**聊天/SSE + 短期会话上下文 + LangGraph 官方 Agentic RAG 路由重构已完成**；路由使用 `ChatOpenAI.bind_tools` + `ToolNode` + 条件边 + `with_structured_output` Grader，LlamaIndex 继续负责 Redis 向量检索。`blog_rag_v4` 已构建并切换（旧 `blog_rag_v3` 保留回滚），`RETRIEVAL_MIN_SCORE=0.50`；`GRADER_ENABLED`/`CATEGORY_FILTER_ENABLED`/`SHORT_QUERY_REWRITE_ENABLED` 默认关闭。Phase 3（BM25/rerank）dense baseline 已达标、暂不启用。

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
    trace_retrieval.py          # 只读单条检索 trace
    eval_retrieval.py           # golden set 检索指标
    audit_index.py              # 只读索引体检（stale/orphan/doc_id）
  evals/
    retrieval_golden.jsonl      # 检索 golden set（32 条 T0 样本，可继续补充）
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

Agentic RAG（0.5.0）新增配置默认保守：

```dotenv
# 留空/注释表示关闭阈值
# RETRIEVAL_MIN_SCORE=0.50
GRADER_ENABLED=false
CATEGORY_FILTER_ENABLED=false
SHORT_QUERY_REWRITE_ENABLED=false
MAX_REWRITE_RETRIES=1
```

- 路由使用 LangGraph 官方 Agentic RAG：`ChatOpenAI.bind_tools` 判断是否调用 `retrieve_blog_posts`、`list_blog_posts`（宽泛/文章列表问题）或 `decline_question`，`ToolNode` 执行工具，无 tool call 走 direct 分支并优先复用 Router 返回的直接回答；`hello`/`你好`/emoji/`hello world`/能力引用类元问题不检索；`hello world mysql`、`redis hello`、`AOF` 走 `rag`。
- Router/Grader/Rewrite 复用 `LLM_*` 配置，也可用 `ROUTER_MODEL`/`ROUTER_BASE_URL`/`ROUTER_API_KEY`/`ROUTER_TIMEOUT_SECONDS` 单独配置更快、支持 tool calling 的模型；模型需支持 tool calling / function calling；`rule_route` 仅作为 LLM 不可用或输出非法时的兜底。
- `RETRIEVAL_MIN_SCORE` 只对 `rag` 生效；无有效上下文时固定无答案且不调用生成 LLM。
- `GRADER_ENABLED=true` 时只把相关 contexts 交给生成；全部不相关时按 `MAX_REWRITE_RETRIES` 重试 rewrite；解析失败回退阈值上下文。
- `CATEGORY_FILTER_ENABLED=true` 需要含 `category TAG` 的新索引 `blog_rag_v4`；Domain 为 `unknown/other` 时全局检索 + 阈值。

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

当前结果：**136 passed**（LangGraph 官方 Agentic RAG 路由重构）。  
测试覆盖：切块（fence/heading/锚点/heading-only）、published 过滤、增量/全量入库、category 规范化/重建、stale 删除、LangGraph `StateGraph`/`ToolNode`/`bind_tools` 路由、direct/refuse/rag 分支、Grader + rewrite retry、阈值与 category 过滤、short-query 开关、引用/通用问题/流式回退、短期 history 与 query rewrite、历史问题正反例、route/domain/阈值评估、检索 trace/结构化日志脱敏、golden 指标、索引体检、新旧索引前缀隔离、citation section/snippet/越界 marker、Redis `ref_doc_id` 删除回归、usage、415/405/readyz、内部 token、参数校验、SSE 契约。

0.5.x 待补验证：真实 Redis `FT._LIST`/`blog_rag_v4` 全量重建、服务器端 anchor/category 与前端 heading id 对比、真实 embedding/LLM 的 Router/Grader/阈值扫描与 citation precision/recall。

## 检索质量、Agentic RAG 与引用溯源（代码已实现，索引与部署待执行）

规范见 `SPEC.md` §4.2.1、F-20~F-29 与 `API.md §3.5`。路由已迁移为 LangGraph 官方 Agentic RAG：`ChatOpenAI.bind_tools`、`ToolNode`、LangGraph 条件边、`with_structured_output` Grader 和受控 rewrite 循环；LlamaIndex 继续负责 Redis 向量检索（`RedisVectorStore` + `VectorStoreIndex.as_retriever` + `MetadataFilters`），不使用 `RouterQueryEngine` 承担顶层路由。已提供本地只读 trace/eval/audit、结构化检索日志、citation `section/snippet/anchor`、heading 级切块与阈值评估。当前检索仍是 dense vector，暂不加 BM25/rerank。

```bash
# 单条检索 trace（只读，容器内）
docker compose exec agent python scripts/trace_retrieval.py "Redis 怎么持久化？"

# golden set 评估：hit@1/hit@k/recall@k/MRR/section 命中/分数分布
# evals/ 不在镜像内，需临时挂载
docker compose run --rm -e INDEX_NAME=blog_rag_v4 \
  -v "$PWD/evals:/app/evals:ro" agent \
  python scripts/eval_retrieval.py --backend redis

# 索引体检：orphan/dangling/stale chunk、doc hash、broken doc_id
docker compose exec agent python scripts/audit_index.py --backend redis
```

- `evals/retrieval_golden.jsonl`：32 条 T0 问题，覆盖当前已发布文章的标题/章节/精确关键词、不可答、通用问题，以及 greeting、boundary、out_of_scope 路由样本；新增独立 `expected_domain` 字段与本地 baseline 报告命令见 `evals/README.md`。
- 2026-11-27 dense baseline（历史 20 题，memory 精确余弦 + 真实 `text-embedding-v4` 1024 维，top_k=6）：hit@1=hit@6=0.9375、recall@6=0.9375、MRR=0.9375、section_hit=1.0（13 题）；唯一 miss 是 13 字 hello,world。T0 32 题真实索引 baseline 与阈值扫描需在服务器上重新跑，不能沿用历史数字；暂不启用 BM25/rerank，待 T0-T4 指标决定。
- Phase 2 已让 citation 带上 `section/snippet/anchor`，前端显示章节并深链到标题锚点；0.5.0 的 `blog_rag_v4`（含 `category TAG`）需在服务器全量重建后切换，旧 `blog_rag_v3` 保留回滚。
- 0.5.0 评估新增：route accuracy、domain accuracy、cross-domain leakage、greeting bypass、false refusal/answer、no-answer accuracy；`--scan-thresholds` 可比较 rag recall 与 refuse 误答。验收目标：rag Recall@k 相对 v3 下降 ≤5%、refuse 误答≈0、无答案不产生 citation。
- Phase 3：dense baseline 已达标，本轮不启用 BM25/hybrid/rerank；若新索引/语料增长后 eval 回退，只按 LlamaIndex 组件启用，**不写自研 BM25**。
- trace/eval/audit 不是 HTTP 端点，不经 BFF，不写入服务日志；`--generate` 暂未实现。
- 切换前可用 `--index-name blog_rag_v4` 对新建索引做只读 trace/eval/audit，确认后再改 `INDEX_NAME`。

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
- 短期会话上下文由 BFF 注入；Agent 不持久化会话，也没有跨会话长期记忆或摘要/compaction。
- Phase 1/2 代码已实现：retrieval trace/eval/audit、结构化检索日志、历史问题正则收窄、citation `section/snippet/anchor`、heading 级切块与锚点、新索引 schema、Redis `ref_doc_id` 删除修复。
- Agentic RAG Phase 0-5 代码已实现：统一 graph/stream 准备链、Router/domain、route 阈值、Grader + rewrite retry、category metadata/filter、short-query 开关与 route/domain 评估；新索引 `blog_rag_v4` 与真实 LLM grader/路由联调待服务器执行。
- 部署待执行：`blog_rag_v4` 全量重建/切换、Agent 镜像、BFF jar、nginx 静态资源；旧索引仍可能含 `doc_id=None` 和 stale chunk。
- 召回仍为 dense vector；BM25/hybrid/rerank 只在 Phase 3 eval 未达标时按 LlamaIndex 组件启用，当前不加。
- 可观测性/性能预算仍待后续；trace/eval/audit 只在本地 CLI，不新增公开端点。
- 不执行 Git 初始化/提交；由项目负责人完成。

## 相关项目

- 博客：`F:\AI-Tools\test\proj2\blog-nginx`
- 博客 API 契约：`blog-nginx/API.md`
- 博客后端实现说明：`blog-nginx/BACKEND.md`