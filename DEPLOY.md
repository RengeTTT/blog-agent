# blog-agent · 部署与运维规范

> **版本**：0.5.0  
> **状态**：已评审生效（2026-12-16；Agentic RAG Phase 0-5 代码已实现；`blog_rag_v4` 新索引重建/切换与部署待执行；`GRADER_ENABLED`/`CATEGORY_FILTER_ENABLED`/`SHORT_QUERY_REWRITE_ENABLED` 默认关闭，`RETRIEVAL_MIN_SCORE` 未配置）  
> **约束级别**：Normative。部署实现必须与本文件及 `SPEC.md` 一致。

## 1. 部署边界

- 独立项目：`blog-agent`，与 `blog-nginx` 分开。
- 独立 Docker Compose、独立 Redis Vector；通过显式 `blog-assistant-net` 与 Java BFF 通信。
- 不修改 `blog-nginx` 的业务代码、Nginx、Java、HTML；只共享外部网络配置。
- Java BFF 是唯一公开入口；Agent 无公网端口。
- Agent 通过博客公开 API 读取已发布文章。
- 不加入博客的 `blog-net`；只使用显式 `blog-assistant-net`，不猜测其他网络名。

## 2. 目标拓扑

```text
blog-agent compose
  ├─ agent:8000        (内部)
  ├─ redis-vector:6379 (内部)
  ├─ rag-net           (internal bridge, Redis only)
  └─ blog-assistant-net (external bridge, Java BFF ↔ Agent)

agent ── HTTPS ──> https://www.rengettt.xyz/api/v1
agent ── internal ──> redis-vector:6379
agent ── blog-assistant-net ──> Java backend (BFF)
```

- `agent` 不发布 host 端口。
- `redis-vector` 不发布 host 端口。
- `blog-assistant-net` 已写入两份 Compose；需先创建一次。
- 本阶段测试通过 `docker compose exec` 或本地 venv 完成。

## 3. 环境变量

| 变量 | 必填 | 说明 |
|---|---|---|
| `BLOG_API_BASE` | 是 | 生产 `https://www.rengettt.xyz/api/v1`；本地 `http://127.0.0.1:3000/api/v1` |
| `REDIS_VECTOR_URL` | 是 | 指向独立 Redis Vector，例如内部地址；不要指向博客主 Redis |
| `RAG_REDIS_PASSWORD` | 是 | Redis Vector 密码；不进 Git |
| `X_INTERNAL_TOKEN` | 是 | Agent 内部调用 token；不进 Git/日志 |
| `LLM_PROVIDER` | 是（真实 LLM） | `fake` / `openai`；百度等兼容接口使用 `openai` |
| `LLM_BASE_URL` | 是（真实 LLM） | LLM（生成）OpenAI-compatible base URL；代码会自动追加 `/chat/completions` |
| `LLM_API_KEY` | 是（真实 LLM） | LLM（生成）密钥；不进 Git/日志 |
| `LLM_MODEL` | 是（真实 LLM） | 生成模型；Router/Grader/Rewrite 通过 LangChain `ChatOpenAI` 复用该 OpenAI-compatible 配置，模型需支持 tool calling / function calling |
| `ROUTER_MODEL` / `ROUTER_BASE_URL` / `ROUTER_API_KEY` / `ROUTER_TIMEOUT_SECONDS` | 否 | 可选：为 LangGraph Router/Grader/Rewrite 单独配置模型与超时；留空复用 `LLM_*`，可把路由切到更快且支持 tool calling 的模型以降低首 token 延迟 |
| `BLOG_CATALOG_TTL_SECONDS` | 否 | 默认 `300`：`list_blog_posts` 文章目录缓存 TTL；过期后重新抓取，失败时回退旧目录 |
| `LLM_STREAM_INCLUDE_USAGE` | 否 | 默认 `true`：流式请求 `stream_options.include_usage`；网关不支持时设 `false`，回答仍流式但不发 usage |
| `REWRITE_ENABLED` | 否 | 默认 `true`：有 BFF 注入的 history 时，用 LLM 生成独立检索 query；失败/关闭时回退原问题 |
| `RETRIEVAL_MIN_SCORE` | 否 | 默认未配置（关闭）：仅对 `route=rag` 生效的余弦相似度下限；建议先用 `--scan-thresholds` 在 T0 上确认（候选约 `0.50`） |
| `GRADER_ENABLED` | 否 | 默认 `false`：开启后在 retrieve 后、generate 前批量判相关性；失败/解析异常回退阈值上下文；不建议和阈值同时贸然开启，需先做真实索引评估 |
| `CATEGORY_FILTER_ENABLED` | 否 | 默认 `false`：开启后按 Router domain 对 `mysql/redis/leetcode` 做 `MetadataFilters(category=domain)`；必须使用含 `category TAG` 的新索引 `blog_rag_v4` |
| `SHORT_QUERY_REWRITE_ENABLED` | 否 | 默认 `false`：无 history 的 rag 短查询预处理实验开关 |
| `MAX_REWRITE_RETRIES` | 否 | 默认 `1`：阈值/grader 无结果且存在 history 时最多 rewrite 重试次数 |
| `EMBEDDING_PROVIDER` | 是（生产） | `dashscope` / `openai`；本地测试可用 `fake` / `local` |
| `EMBEDDING_MODEL` | 是（生产） | `text-embedding-v4` |
| `EMBEDDING_BASE_URL` | 是（生产） | DashScope OpenAI-compatible 地址，必须以 `/compatible-mode/v1` 结尾 |
| `EMBEDDING_API_KEY` | 是（生产） | 百炼/Model Studio 的 API Key；不进 Git/日志 |
| `EMBEDDING_DIM` | 是（生产） | v4 默认 `1024`；必须与 Redis 索引 dims 一致 |
| `EMBEDDING_BATCH_SIZE` | 否 | 默认 `10`；DashScope 单次最多 10 条 input |
| `EMBEDDING_TIMEOUT_SECONDS` | 否 | 默认 `30` |
| `LOG_LEVEL` | 否 | 默认 `INFO` |
| `INDEX_NAME` | 否 | 默认 `blog_rag`；当前生产 `blog_rag_v3`；0.5.0 新 schema 验证后切 `blog_rag_v4` |

### 3.1 密钥规则

- 所有密钥只从环境变量或部署 Secret 读取。
- 不把 `.env`、API key、Redis 密码、内部 token 提交到 Git。
- 日志不得打印完整 `X-Internal-Token`、LLM key、Embedding key 或完整用户问题/回答。
- Embedding Key 从阿里云百炼（Model Studio）控制台 → **API Key** 页面获取；
  北京示例：`https://bailian.console.aliyun.com/cn-beijing/model/settings/api-key`。
  地域和业务空间必须与 `EMBEDDING_BASE_URL` 匹配（例如北京地域不能使用其他地域的 Key）。
- 更换 embedding 模型或 `EMBEDDING_DIM` 后，必须重建 Redis 索引并全量入库。

## 4. 本地开发

```bash
git clone https://github.com/RengeTTT/blog-agent.git
cd blog-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

本地内容源：

```bash
# 博客 Mock（在 blog-nginx 目录）
node server/mock-server.js
```

```text
BLOG_API_BASE=http://127.0.0.1:3000/api/v1
```

启动 Agent：

```bash
uvicorn app.main:app --reload --port 8000
```

本地没有 Docker/Redis 8 时：

- 可以用 fake embedding/vector repository 跑单元测试；
- 真实 Redis Vector 集成必须到服务器/staging；
- 不得用博客主 Redis 代替 `redis-vector`。

## 5. Docker 运行

`blog-agent/docker-compose.yml` 定义 `rag-net` 和共享的 `blog-assistant-net`：

```yaml
services:
  agent:
    build: .
    image: blog-agent:local
    restart: unless-stopped
    env_file: .env
    depends_on:
      redis-vector:
        condition: service_healthy
    networks: [rag-net, blog-assistant-net]
    # 不写 ports

  redis-vector:
    image: <pinned-redis-8-image>
    restart: unless-stopped
    command: >
      redis-server
      --appendonly no
      --save 900 1
      --maxmemory 512mb
      --maxmemory-policy noeviction
      --requirepass ${RAG_REDIS_PASSWORD}
    volumes:
      - redis-vector-data:/data
    networks: [rag-net]
    healthcheck:
      test: ["CMD-SHELL", "redis-cli -a \"$$RAG_REDIS_PASSWORD\" ping"]
      interval: 15s
      timeout: 3s
      retries: 10

networks:
  rag-net:
    internal: true
  blog-assistant-net:
    external: true
    name: blog-assistant-net
```

- 这只是结构示例；实际镜像 tag 必须经过验证后写入。
- `agent` 不发布 host 端口。
- `redis-vector` 不发布 host 端口。
- `blog-assistant-net` 由两份 Compose 以相同 `name:` 引用；启动前执行：
  ```bash
  docker network inspect blog-assistant-net >/dev/null 2>&1 \
    || docker network create blog-assistant-net
  ```

### 5.1 Redis 8 镜像验证

必须使用带 Redis Query Engine 的 Redis 8：

```bash
docker compose up -d redis-vector
docker compose exec redis-vector redis-cli -a "$RAG_REDIS_PASSWORD" INFO server
docker compose exec redis-vector redis-cli -a "$RAG_REDIS_PASSWORD" MODULE LIST
docker compose exec redis-vector redis-cli -a "$RAG_REDIS_PASSWORD" FT._LIST
```

- `MODULE LIST` 必须包含 search/Query Engine。
- `FT._LIST` 不能返回 unknown command。
- 若镜像不带模块：换完整 `redis:8` 或 `redis/redis-stack-server`；不得降级到普通 `redis:7`。
- 镜像使用精确 `8.x.y` tag 或 digest，不使用浮动 `latest`。

## 6. 启动与健康检查

```bash
docker compose up -d --build redis-vector agent
docker compose ps
docker compose logs -f agent
docker compose exec agent python -c \
  "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/readyz').read().decode())"
```

- `/healthz` 检查进程。
- `/readyz` 检查 Redis Vector、索引、provider 初始化；不调用外部 LLM。
- Agent 未就绪时返回 503，不返回伪造的 ready。

## 7. 入库

入库是独立任务，不在 Web 启动时执行：

```bash
docker compose exec agent python -m app.rag.ingest --full
docker compose exec agent python -m app.rag.ingest --incremental
```

规则：

- 使用 `BLOG_API_BASE` 的未筛选 `GET /posts?limit=N`。
- 逐条检查 `published !== false`。
- 不调用 views/likes。
- 内容 hash/updatedAt/规范化 category 未变化则跳过；仅改文章分类也会触发重建。
- 删除/草稿按真实 `doc_id` 清理；写入时 Redis 顶层 `doc_id` 必须是 post id（不能是 `None`），并有回归测试。
- chunk 不跨 heading 合并；长 section 再切，保证 `section`/`anchor` 精确。
- 文章 `category` 规范化为 `mysql/redis/leetcode/other` 写入 chunk metadata 与 Redis `category TAG`。
- 新 schema（`anchor`/`published`/`published_at`/`category`）必须新建索引（本轮 `blog_rag_v4`）并全量入库，验证后再切换；不要先删旧索引，也不要在 `blog_rag_v3` 上原地改 schema。

## 7.1 检索质量工具（非 HTTP）

```bash
# 单条 trace：只读真实索引，输出 rank/score/post/section/anchor
docker compose exec agent python scripts/trace_retrieval.py "Redis 怎么持久化？"

# golden set 评估：hit@1/hit@k/recall@k/MRR/section 命中/分数分布 + route/domain 指标
# evals/ 不在生产镜像内，必须用 run 临时挂载（exec 不能追加 -v）
docker compose run --rm -e INDEX_NAME=blog_rag_v4 \
  -v "$PWD/evals:/app/evals:ro" agent \
  python scripts/eval_retrieval.py --backend redis

# 阈值扫描（不修改服务配置；用于选择 RETRIEVAL_MIN_SCORE）
docker compose run --rm -e INDEX_NAME=blog_rag_v4 \
  -v "$PWD/evals:/app/evals:ro" agent \
  python scripts/eval_retrieval.py --backend redis --summary \
  --scan-thresholds 0.45,0.50,0.55

# 索引体检：orphan/dangling/stale chunk、doc hash、broken doc_id
docker compose exec agent python scripts/audit_index.py --backend redis
```

- `evals/retrieval_golden.jsonl` 由项目负责人补充/审核；32 条 T0 样本覆盖当前已发布文章的标题、章节事实、数字/配置事实，以及不可答、通用、问候、边界与越界问题，并包含独立 `expected_domain`。
- `--backend memory` 用于 CI/fake；`--backend redis` 只读真实索引，不写入、不调用 views/likes。
- 离线 trace 使用 `FakeAgentModel`/规则兜底，不能代表线上 LLM Router 决策；线上路由由 LangGraph `ToolNode` + `ChatOpenAI.bind_tools` 决定。
- 离线路由/领域指标（由规则兜底 Router 预测，不能替代线上 LLM Router 实测）：route accuracy、domain accuracy、cross-domain leakage、greeting bypass、false refusal/answer、no-answer accuracy；阈值扫描输出 rag hit/recall/false refusal 与 refuse false answer。
- 上线前需做真实模型 tool-calling 预检：确认 `ChatOpenAI.bind_tools([retrieve_blog_posts])` 能返回 `retrieve_blog_posts` tool call；若 provider 不支持，不要静默切回关键词路由。
- 切换前可加 `--index-name blog_rag_v4` 只读验证新索引，不改变 `INDEX_NAME`；先确认 `audit_index.py` 无 stale/orphan/dangling/broken doc_id，再跑 eval。
- 必做验收：新索引 `blog_rag_v4` 上 `run`/`stream` 路由一致（`hello` 不检索、`hello world mysql`/`redis hello`/`AOF` 走 rag）、rag Recall@k 相对 v3 下降 ≤5%、refuse 误答≈0、无答案不产生 citation。
- 可选 `--generate` 用真实 LLM 统计 citation precision/recall 与 marker 有效率；当前未实现。
- 这些脚本不是 HTTP 端点，不经 Java BFF，不新增公网入口。

## 7.2 Prometheus + Grafana 监控（ECS Compose）

Agent 镜像已内置 `prometheus-client` 的指标和内部 `/metrics` 端点；该端点不经过 nginx、不开放公网。

在 ECS 上确认 Agent 的内部网络实际名称：

```bash
cd /root/blog-project/blog-agent
docker inspect blog-agent --format '{{json .NetworkSettings.Networks}}'
docker network ls --format '{{.Name}}' | grep -E 'rag-net|blog-assistant'
```

监控栈使用独立环境文件，避免 Grafana 密码被注入 Agent 容器：

```bash
cp .env.monitoring.example .env.monitoring
chmod 600 .env.monitoring
```

编辑 `.env.monitoring`：

```dotenv
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=<强密码>
RAG_REDIS_PASSWORD=<与 .env 中一致>
AGENT_RAG_NETWORK=<实际 rag-net 名称，例如 blog-agent_rag-net>
```

`GRAFANA_ADMIN_PASSWORD` 或 `RAG_REDIS_PASSWORD` 为空时 Compose 会直接拒绝启动。

启动独立监控栈（只需首次执行；容器带 `restart: unless-stopped`，之后 Docker 会自动拉起）：

```bash
./scripts/monitoring.sh up -d
./scripts/monitoring.sh ps
```

`scripts/monitoring.sh` 只是封装 `docker compose --env-file .env.monitoring -f docker-compose.monitoring.yml`，日常查看/排障可以继续用：

```bash
./scripts/monitoring.sh ps
./scripts/monitoring.sh logs -f --tail=100
./scripts/monitoring.sh restart
```

验证 Agent 指标（仅内部网络）：

```bash
docker compose exec agent python -c \
  "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/metrics').read().decode())" | head
```

从本地查看 Grafana 和 Prometheus（两者只绑定 ECS 的 `127.0.0.1`）：

```bash
ssh -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 root@<ecs-ip>
# 本机浏览器打开 http://127.0.0.1:3000 （Grafana）
# 本机浏览器打开 http://127.0.0.1:9090 （Prometheus）
```

可以写进本地 `~/.ssh/config`（不是 bash 命令），之后直接 `ssh blog-ecs` 即自动建立隧道：

```sshconfig
Host blog-ecs
  HostName <ecs-ip>
  User root
  LocalForward 3000 127.0.0.1:3000
  LocalForward 9090 127.0.0.1:9090
```

Security group 不需要打开 3000/9090；只通过 SSH 隧道访问。Grafana 和 Prometheus 都只绑定 ECS loopback，不发布公网端口。

监控配置在：

```text
docker-compose.monitoring.yml
.env.monitoring.example
monitoring/prometheus/prometheus.yml
monitoring/grafana/provisioning/
monitoring/grafana/dashboards/blog-agent.json
```

注意：Grafana 的 `GF_SECURITY_ADMIN_PASSWORD` 只在首次初始化数据库时生效；如果已经初始化过 `grafana-data`，修改环境变量不会自动改已有 admin 密码，需要在 Grafana 内修改或重建该 volume。

注意：

- 镜像必须 pin tag；不使用 `latest`；
- 监控数据只留在 ECS 内部；`/metrics` 禁止经 nginx 暴露；
- Gunicorn `-w 2` 已配置 `PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus`，多 worker 指标可聚合；
- 当前提供 Prometheus/Grafana/node-exporter/redis-exporter；如需容器级 CPU/内存可后续增加 cAdvisor；
- 不要把 `GRAFANA_ADMIN_PASSWORD`、Redis 密码写入 Git；监控凭据只放在 `.env.monitoring`（已 gitignore），不要放进 Agent 的 `.env`。

## 8. 日志、指标与资源

- 结构化日志输出到 stdout/stderr，Docker 日志轮转。
- 默认不记录完整问题、回答、prompt、chunk 文本、token/key。
- 允许记录：requestId、耗时、首 token、检索 top-k 分数、`post_id/section/anchor/node_id`、route/domain 枚举、no_answer/grader verdict、token 用量、错误类型。
- 异常日志只记录异常类；不要记录可能含用户内容的 provider message。
- trace/eval CLI 只输出到操作者终端，不写入服务日志。
- 设置容器内存限制和日志轮转；本地 embedding 模型需要额外内存预算。
- 监控：ready 状态、429/5xx、LLM 错误率、Redis 内存、索引文档数。

## 9. 备份与重建

- `redis-vector` 是派生数据；优先保证可从博客文章重建。
- 如需快照，单独备份 `redis-vector-data`；不与博客主 Redis 备份混用。
- 记录索引名、embedding 模型/维度、构建时间。
- 重建流程（0.5.0 代码已支持新 schema）：
  1. 新索引 `blog_rag_v4`（含 `anchor TAG`、`published TAG`、`published_at NUMERIC`、`category TAG`）；
  2. 全量入库（chunk 按 heading section 边界，写入 `ref_doc_id` 与规范化 category）；
  3. 验证文章数/草稿过滤/category metadata/`anchor` 与前端 heading id 一致/引用深链；
  4. 验证 audit/eval/阈值扫描与 Router 行为；
  5. 切换 `INDEX_NAME=blog_rag_v4`，按验证结果逐步开启 `CATEGORY_FILTER_ENABLED` / `RETRIEVAL_MIN_SCORE` / `GRADER_ENABLED`；
  6. 保留旧索引 `blog_rag_v3` 一个观察周期后再删除。
- 旧索引中的 `doc_id` 仍是字符串 `None`；不要在原索引上继续增量更新，必须新建索引并全量入库。`audit_index.py` 会把旧索引的 broken `doc_id` 与 stale chunk 报为 WARN。
- 旧索引回滚：切回旧 `INDEX_NAME`，不要改 Redis 实例。

### 9.1 0.5.0 上线顺序（不删除旧索引）

```bash
cd /root/blog-project/blog-agent
# 1) 先用新代码替换 Agent 容器，但仍指向旧索引 blog_rag_v3，线上检索不中断
docker compose up -d --build agent

# 2) 构建新索引；run 的一次性容器只写 blog_rag_v4
docker compose run --rm -e INDEX_NAME=blog_rag_v4 agent \
  python -m app.rag.ingest --full

# 3) 切换 INDEX_NAME 前只读验证新索引
docker compose exec -e INDEX_NAME=blog_rag_v4 agent \
  python scripts/audit_index.py --backend redis
docker compose run --rm -e INDEX_NAME=blog_rag_v4 \
  -v "$PWD/evals:/app/evals:ro" agent \
  python scripts/eval_retrieval.py --backend redis --summary \
  --scan-thresholds 0.45,0.50,0.55
docker compose exec -e INDEX_NAME=blog_rag_v4 agent \
  python scripts/trace_retrieval.py "Redis 怎么持久化？"

# 4) 编辑 .env: INDEX_NAME=blog_rag_v4；先用保守配置，再验证新索引
#    RETRIEVAL_MIN_SCORE 可由阈值扫描决定（候选 0.50）
#    GRADER_ENABLED=false / CATEGORY_FILTER_ENABLED=false 先保持关闭
docker compose up -d --force-recreate agent

# 5) 观察期后再逐步开启 grader/category filter/threshold，并用真实问题回归
```

- 步骤 2 的 chunk 数会明显高于旧索引（heading 级切块不再跨节合并），embedding 时间和费用随之增加，属预期。
- 新索引自动使用独立 key 前缀 `rag_v2:blog_rag_v4:chunk`；`blog_rag_v3` 保持原前缀，观察期内两个索引不会互相扫到对方的 chunk。
- 验证重点：`audit_index.py` 的 `broken_doc_id_chunks=0`、`stale_chunks=0`；`eval_retrieval.py` 的 section_hit、hit@k、route/domain 指标；`trace` 输出 anchor/category 非空；`hello` 不检索、`AOF` 走 rag。
- `GRADER_ENABLED` 会额外调用 LLM（每次最多一次批量，重试时有 history 才会多一次），先评估成本和延迟再开启；解析失败会回退阈值上下文。
- 确认无误后再切换 `.env`；旧索引至少保留一个观察周期，回滚只改回 `INDEX_NAME` 并关闭新开关。

## 10. 回滚

- 镜像：保留上一个 `blog-agent` 镜像 tag；`docker compose up -d --no-deps agent` 回滚。
- 索引：切换回旧索引名；旧索引在验证期内不删除。
- 配置：保留上一版 `.env`/Secret 引用；不要在回滚时改变 Redis 实例。若网关拒绝 `stream_options`，先设 `LLM_STREAM_INCLUDE_USAGE=false` 并重启 Agent，不要把 usage 失败当成回答失败。
- Agentic RAG 回滚：`GRADER_ENABLED=false`、`CATEGORY_FILTER_ENABLED=false`、`SHORT_QUERY_REWRITE_ENABLED=false`、移除/清空 `RETRIEVAL_MIN_SCORE`，或切回 `INDEX_NAME=blog_rag_v3`；不要删除新索引。
- 生产静态页已有流量；本轮只回滚 Agent 镜像，不影响 Java BFF、前端和索引，也没有数据迁移。

## 11. 与博客/Java 的边界

- Agent 通过公开 API 读取文章，不加入博客的 `blog-net`。
- Java BFF 是唯一公开入口；Agent 通过 `blog-assistant-net` 接收 Java 调用，不发布公网端口。
- 不修改生产 Nginx；公开 `/api/v1/assistant/chat` 由 Java/Nginx 负责。
- `rag-net` 只用于 Redis Vector；`blog-assistant-net` 是普通 bridge，同时给 Agent 提供出网能力。
- 如果要进一步隔离 Agent 出网，可增加独立 egress 网络；当前不这样做。

## 12. 故障排查

| 现象 | 检查 |
|---|---|
| `FT._LIST` unknown command | Redis 镜像不含 Query Engine；换镜像 |
| `eval_retrieval.py` 报 `/app/evals/retrieval_golden.jsonl` 不存在 | 生产镜像不包含 `evals/`；用 `docker compose run --rm -v "$PWD/evals:/app/evals:ro" ...` 挂载后执行，`exec` 不能追加 `-v` |
| `/readyz` 503 | Redis Vector、索引、provider 初始化 |
| SSE 无输出 | 是否使用 `StreamingResponse`、是否被代理缓冲 |
| 索引无结果 | embedding 维度、索引名、published 过滤 |
| 草稿出现在结果 | 入库来源是否用了筛选列表，是否二次检查 published |
| 版本冲突 | LlamaIndex/RedisVL/redis-py 是否锁定 |
| Docker 网络错误 | 先创建 `blog-assistant-net`；确认 backend/agent 都加入该网络；Redis Vector 仍只用 `rag-net` |

## 13. 验收清单

- [ ] `agent`/`redis-vector` 启动，无 host 公网端口。
- [ ] Redis 8 `FT._LIST` 正常。
- [ ] `/healthz`、`/readyz` 正确。
- [ ] 全量/增量入库成功。
- [ ] 6 篇已发布进入索引，草稿不进入。
- [ ] 更新/删除/草稿转换同步。
- [ ] SSE 顺序/终止语义通过：`meta → status? → token* → citation* → usage? → done`；`error` 终止。
- [ ] usage 有则发、无则省略；415/405 与 `/readyz` 的稳定 reason 符合 API。
- [ ] 通用问题可直接回答；博客事实无检索依据时不编造；citation 可打开且只来自检索结果。
- [ ] retrieval trace/eval 可运行：rank/score/post/section/anchor 可见，golden set 输出 hit@k/MRR/section 命中。
- [ ] citation 显示文章 + 章节 + snippet；anchor 可深链且与前端 heading id 一致；越界 `[n]` 不进入 citation。
- [ ] 历史问题正/反例通过：对话历史问题可跳过检索，博客事实问题不被误跳过。
- [ ] Router 验收：`hello`/`hello world` 不检索；`hello world mysql`/`redis hello`/`AOF` 走 rag；通用/问候/越界不产生 citation。
- [ ] 阈值/Grader 验收：无有效上下文时固定无答案、无 citation、不调用生成 LLM；grader 过滤后 citation 重新对应保留上下文；rewrite 重试受 `MAX_REWRITE_RETRIES` 控制。
- [ ] 新索引 `blog_rag_v4` 含 `category TAG`，全量重建后无 stale/orphan/dangling/broken doc_id；旧索引 `blog_rag_v3` 可回滚。
- [ ] eval 输出 route/domain accuracy、cross-domain leakage、greeting bypass、false refusal/answer、no-answer accuracy 与阈值扫描；rag Recall@k 下降 ≤5%、refuse 误答≈0。
- [ ] dense baseline 达标时不添加 BM25/rerank；未达标才按 LlamaIndex 组件启用并有对比数据。
- [ ] 日志无密钥/完整问题/回答/chunk 文本/grader 理由；只出现 route/domain 枚举与结构化检索字段。
- [ ] 未修改 `blog-nginx`。