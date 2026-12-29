# blog-agent

个人博客的 RAG Agent：基于 **LangGraph Agentic RAG**、**LlamaIndex Redis Vector** 和 OpenAI-compatible 模型，为博客前台提供带引用溯源、流式输出和可评估检索链路的问答能力。

> 本项目只负责 RAG Agent 本身；公开聊天入口、登录/配额、SSE 转发和博客文章 API 由外部 Java BFF / 博客后端负责。Agent 默认只作为内部服务运行，不直接向公网暴露端口。

## 核心特性

- **LangGraph 官方 Agentic RAG 拓扑**
  - `ChatOpenAI.bind_tools` 由模型决定是否检索，不依赖关键词硬编码路由；
  - `ToolNode` 执行 `retrieve_blog_posts` / `list_blog_posts` / `decline_question`；
  - 条件边处理 `rag` / `direct` / `refuse` 分支；
  - `with_structured_output` Grader 做文档相关性评估；
  - 受控 `rewrite → route` 重试循环，超过预算返回固定无答案。
- **LlamaIndex 原生检索层**
  - `RedisVectorStore` + `VectorStoreIndex.as_retriever`；
  - 支持 `MetadataFilters(category=...)`；
  - 文章按 heading section 切块，保留 `section` / `anchor`；
  - 独立的 `RetrievalPolicy` 统一 top_k、余弦阈值、category 过滤和 short-query 预处理。
- **引用与流式输出**
  - SSE 事件顺序：`meta → status? → token* → citation* → usage? → done`；
  - citation 只来自实际检索并过滤后的上下文；
  - 支持 `[n]` 标记、越界 marker 过滤，以及模型漏写 marker 时的上下文引用兜底；
  - 生成 provider 支持 `reasoning_content`、usage 和流式回退。
- **可评估的 RAG**
  - 32 条 T0 golden set；
  - hit@1 / hit@k / recall@k / MRR / section_hit；
  - route / domain accuracy、greeting bypass、false refusal/answer、no-answer accuracy；
  - 阈值扫描、离线检索 trace 和索引体检 CLI。
- **可观测性**
  - 结构化日志：`route` / `retrieval` / `timing`；
  - 内部 Prometheus `/metrics`；
  - 独立 Docker Compose 监控栈：Prometheus + Grafana + node-exporter + redis-exporter。
- **工程约束**
  - 服务日志不记录问题原文、回答、chunk、prompt 或 Grader 理由；
  - metrics label 只用低基数枚举；
  - 测试默认使用 memory vector + fake LLM/embedding，不依赖外部服务。

## 架构

```mermaid
flowchart TB
    User["用户 / 博客前端"]
    BFF["Java BFF / 博客后端<br/>认证 · 配额 · history · SSE 转发"]

    subgraph Agent ["blog-agent 内部服务（无公网端口）"]
        API["FastAPI<br/>/v1/chat/stream · /metrics"]
        Service["AgentService<br/>SSE meta / done / error"]
        Facade["RAGGraph<br/>兼容 facade"]
        Metrics["metrics.py<br/>Prometheus counters / histograms"]

        subgraph RAGRun ["app/graph/rag_run"]
            Route["Router<br/>ChatOpenAI.bind_tools"]
            Tools["ToolNode<br/>retrieve / list / decline"]
            Collect["collect_contexts<br/>tool codec decode"]
            Grade["Grader<br/>with_structured_output"]
            Rewrite["rewrite_question<br/>bounded retry"]
            Generate["Generate / citations / guardrail"]
        end

        Model["AgentModel<br/>LangChain / Fake / Fallback"]
        Policy["RetrievalPolicy<br/>top_k / threshold / category"]
        Citation["CitationPolicy<br/>markers / fallback citations"]
        Catalog["PostCatalog<br/>TTL cache"]
        Llama["LlamaIndex<br/>RedisVectorStore + retriever"]
    end

    subgraph Infra ["ECS Docker Compose"]
        Redis["Redis 8 Vector<br/>独立 redis-vector"]
        Prom["Prometheus"]
        Graf["Grafana"]
        NodeExp["node-exporter"]
        RedisExp["redis-exporter"]
    end

    BlogAPI["博客公开 API"]
    LLM["LLM / Embedding provider"]

    User --> BFF
    BFF -->|内部 HTTP + SSE| API
    API --> Service
    Service --> Facade
    Service --> Metrics
    Facade --> Route
    Facade --> Model
    Facade --> Citation

    Route -->|tool_calls| Tools
    Route -->|direct / refuse| Generate
    Tools --> Collect --> Grade
    Grade -->|relevant| Generate
    Grade -->|irrelevant / retry budget| Rewrite
    Rewrite --> Route

    Tools --> Policy
    Tools --> Catalog
    Policy --> Llama
    Llama -->|vector query| Redis
    Catalog -->|public posts| BlogAPI
    Model --> LLM

    Prom -->|scrape /metrics| API
    Prom --> NodeExp
    Prom --> RedisExp
    Graf --> Prom
    RedisExp --> Redis
```

> GitHub 原生支持 Mermaid，直接在 README 页面渲染；不需要额外的图片构建流程。

### 请求执行链

1. **Router**：模型看到问题 + 有界 history，决定直接回答、调用检索工具、列出文章或拒答。
2. **Retrieve**：`retrieve_blog_posts` 经过 `RetrievalPolicy` 调用 LlamaIndex retriever；`list_blog_posts` 读取带 TTL 的 post catalog。
3. **Collect**：`ToolMessage` 通过单一 codec 解码回 typed `RetrievedChunk`。
4. **Grade**：开启 Grader 时只保留相关上下文；全部不相关则最多按 `MAX_REWRITE_RETRIES` 重试。
5. **Generate**：流式生成答案；direct 分支优先复用 Router 的直接回答，避免第二次 LLM 调用。
6. **Citation / Guardrail**：只允许真实上下文对应的引用编号，清理越界 marker，保证无答案不产生 citation。

## 技术栈

| 层 | 选型 |
|---|---|
| Web | FastAPI + Gunicorn/Uvicorn |
| RAG 编排 | LangGraph `StateGraph`、`ToolNode`、`bind_tools` |
| Retriever / Index | LlamaIndex + Redis 8 Vector (`RedisVectorStore`、`redisvl`) |
| LLM | OpenAI-compatible provider，支持 tool calling / function calling |
| Embedding | DashScope `text-embedding-v4`（1024 维，OpenAI-compatible）或 OpenAI-compatible |
| 向量存储 | Redis 8 Query Engine（独立 `redis-vector` 实例） |
| 监控 | Prometheus + Grafana（ECS 自托管 Docker Compose） |
| 测试 | pytest，memory/fake 模式下无外网依赖 |

## 项目结构

```text
blog-agent/
├── app/
│   ├── main.py                 # FastAPI 应用 / lifespan
│   ├── api/v1/                 # /v1/chat/stream、/healthz、/readyz、/metrics
│   ├── core/
│   │   ├── config.py           # Settings / 环境变量
│   │   ├── metrics.py          # Prometheus metrics seam
│   │   └── logging.py
│   ├── clients/
│   │   ├── agent_llm.py        # AgentModel、LangChainAgentModel、FakeAgentModel
│   │   ├── llm.py              # 生成 LLM provider
│   │   └── embeddings.py       # Embedding provider
│   ├── graph/
│   │   ├── rag_graph.py        # 兼容 facade
│   │   └── rag_run/            # RAG run 内部模块
│   │       ├── state.py        # RAGState / RetrievalTrace / GraphEvent
│   │       ├── rules.py        # Router fallback 规则与 prompt
│   │       ├── fallback.py     # FallbackAgentModel
│   │       ├── tools.py        # ToolNode 工具适配
│   │       ├── retrieval.py    # RetrievalPolicy
│   │       ├── codec.py        # ToolMessage 编解码
│   │       ├── catalog.py      # PostCatalog TTL 缓存
│   │       ├── citations.py    # citation / marker policy
│   │       └── runner.py       # RAGGraph 编排
│   ├── repositories/           # Blog API / Redis Vector 适配
│   ├── services/               # 入库、AgentService
│   ├── rag/                    # 切块、索引体检、检索评估
│   ├── schemas/                # Pydantic / dataclass schemas
│   └── gunicorn_conf.py        # Gunicorn + multiprocess metrics 生命周期
├── evals/
│   ├── retrieval_golden.jsonl  # 32 条 T0 golden set
│   └── README.md
├── monitoring/
│   ├── prometheus/prometheus.yml
│   └── grafana/                # 自动配置 datasource + dashboard
├── scripts/
│   ├── audit_index.py          # 只读索引体检
│   ├── eval_retrieval.py       # golden set / threshold 评估
│   ├── trace_retrieval.py      # 单条检索 trace
│   ├── smoke.py                # SSE 冒烟
│   ├── demo.py                 # 本地演示
│   └── monitoring.sh           # 监控 Compose 封装
├── tests/                      # 161 个单元测试
├── docker-compose.yml          # Agent + Redis Vector
├── docker-compose.monitoring.yml
├── Dockerfile
├── SPEC.md / API.md / DEPLOY.md / GLOSSARY.md
├── .env.example
└── .env.monitoring.example
```

## 快速开始

### 1. 本地运行（fake / memory）

要求 Python 3.11–3.13。

```bash
git clone https://github.com/RengeTTT/blog-agent.git
cd blog-agent

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
```

`.env` 至少保留本地测试模式：

```dotenv
VECTOR_BACKEND=memory
EMBEDDING_PROVIDER=fake
LLM_PROVIDER=fake
X_INTERNAL_TOKEN=dev-internal-token
```

启动：

```bash
uvicorn app.main:app --reload --port 8000
```

健康检查：

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/readyz
```

调用内部 SSE 接口：

```bash
curl -N -X POST http://127.0.0.1:8000/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -H "X-Internal-Token: dev-internal-token" \
  -d '{"message":"这个博客主要写什么？","requestId":"local-1"}'
```

### 2. 运行测试

```bash
python -m pytest -q
```

当前测试数量：

```text
161 passed
```

测试覆盖切块、入库、路由、ToolNode、Grader/retry、阈值与 category 过滤、citation marker、SSE 契约、Redis repository、post catalog 缓存、metrics、gunicorn 多进程配置、检索评估等。

## 配置说明

核心环境变量见 `.env.example`。常用配置：

| 变量 | 说明 |
|---|---|
| `BLOG_API_BASE` | 博客公开文章 API |
| `VECTOR_BACKEND` | `memory` / `redis` |
| `REDIS_VECTOR_URL` | 独立 Redis Vector URL |
| `INDEX_NAME` | Redis Vector 索引名 |
| `EMBEDDING_PROVIDER` | `fake` / `dashscope` / `openai` / `local` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | 默认 `text-embedding-v4` / `1024` |
| `LLM_PROVIDER` | `fake` / `openai` |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | OpenAI-compatible 生成模型及 Router/Grader/Rewrite 模型配置 |
| `ROUTER_MODEL` / `ROUTER_BASE_URL` / `ROUTER_API_KEY` / `ROUTER_TIMEOUT_SECONDS` | 可选：给 Router/Grader/Rewrite 单独配置模型 |
| `RETRIEVAL_MIN_SCORE` | 仅对 `rag` 生效的余弦相似度阈值；不配置即关闭 |
| `GRADER_ENABLED` | 是否启用 Grader；默认 `false` |
| `CATEGORY_FILTER_ENABLED` | 是否按 domain 过滤 `category`；默认 `false` |
| `MAX_REWRITE_RETRIES` | 检索失败后最多 rewrite 重试次数，默认 `1` |
| `BLOG_CATALOG_TTL_SECONDS` | `list_blog_posts` 目录缓存 TTL，默认 `300` |

本地测试不需要真实密钥；生产环境通过环境变量或 Secret 注入，`.env` 不提交到 Git。监控凭据使用独立的 `.env.monitoring`（参考 `.env.monitoring.example`）。

## 检索与评估

`evals/retrieval_golden.jsonl` 包含 32 条 T0 样本，覆盖标题/章节事实、不可答问题、通用问题、问候、边界和越界路由样本，并包含独立的 `expected_domain` 字段。

评估命令：

```bash
# 单条检索 trace（只读）
python scripts/trace_retrieval.py "Redis 怎么持久化？"

# golden set 评估（memory / fake 模式用于本地；redis 用于真实索引）
python scripts/eval_retrieval.py --backend memory --summary

# 阈值扫描
python scripts/eval_retrieval.py --backend memory --summary \
  --scan-thresholds 0.45,0.50,0.55

# 索引体检
python scripts/audit_index.py --backend memory
```

说明：

- `eval_retrieval.py` 的离线 route 指标使用确定性 fallback router；线上 LLM Router 判断需用真实问题回归验证。
- 检索仍为 dense vector；在已有 T0 评估中暂未启用 BM25/hybrid/rerank。
- `trace_retrieval.py` 是只读本地工具，不暴露 HTTP 端点，不写入服务日志。

## 观测与监控

Agent 暴露内部 `/metrics`（不经过 nginx，不开放公网），包含：

- `agent_requests_total`
- `agent_request_errors_total`
- `agent_request_duration_seconds`
- `agent_first_token_seconds`
- `agent_stage_duration_seconds`
- `agent_retrieval_hits`
- `agent_router_fallback_total`
- `agent_no_answer_total`
- `agent_grader_verdict_total`
- `agent_rewrite_total`
- `agent_citations_total`
- `agent_llm_tokens_total`
- `agent_llm_errors_total`

结构化日志包括 `route`、`retrieval` 和 `timing`，不包含问题原文、回答、chunk 或 prompt。ECS 上可用独立 Compose 启动 Prometheus + Grafana：

```bash
cp .env.monitoring.example .env.monitoring
chmod 600 .env.monitoring
# 填写监控专用变量后：
./scripts/monitoring.sh up -d
```

Grafana 与 Prometheus 只绑定 ECS loopback，通过 SSH 隧道查看：

```bash
ssh -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 user@your-ecs
```

## API 与设计文档

- [SPEC.md](SPEC.md)：工程约束、功能要求、Agentic RAG 核心原则、数据模型和验收标准。
- [API.md](API.md)：内部 `/v1/chat/stream`、SSE 事件、错误和 citation 契约。
- [DEPLOY.md](DEPLOY.md)：Docker/Compose、Redis Vector、索引重建、监控与回滚。
- [GLOSSARY.md](GLOSSARY.md)：项目领域术语。

Agent 默认不直接对外暴露端口；生产环境由 Java BFF 负责认证、配额、会话 history 和对外 SSE。

## 设计取舍

- **模型决定是否检索**：retriever 绑定为工具，由模型返回的 `tool_calls` 决定进入 `ToolNode` 还是直接回答；`rule_route` 只在模型不可用或输出非法时兜底。
- **Grader 不是 answer grader**：只过滤相关上下文，不引入额外的事实判定模型。
- **检索策略集中**：top_k、阈值、category、short-query 预处理统一放在 `RetrievalPolicy`，避免 live/eval/trace 分叉。
- **工具边界显式**：`RetrievedChunk` 仍然经过 `ToolNode` 的 `ToolMessage` JSON 边界，但编解码集中在单一 codec。
- **流式与引用安全**：流式 marker 过滤、越界清理、无答案不产生 citation；模型漏写 marker 时从真实过滤后的 context 生成兜底 citation。
- **观测不泄漏内容**：日志和 metrics 只保留枚举、计数和耗时，不记录用户问题、回答、chunk、prompt 或密钥。

## 当前限制与后续方向

- citation / stream policy 的进一步模块化（新增 stream policy module）仍在规划中；目前 citation 规则集中在 `app/graph/rag_run/citations.py`，流式循环仍在 `runner.py`。
- 语义更强的 online LLM Router / Grader 评估与 requestId 全链路探针尚在完善。
- 生产 Redis Vector 索引重建、真实 embedding/LLM 联调和监控 SLO 需在部署环境执行。
- `scripts/trace_retrieval.py` 使用离线 fallback router，不代表线上真实模型路由结果。

## License

本项目采用 [MIT License](LICENSE)。
