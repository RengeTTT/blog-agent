# blog-agent · 部署与运维规范

> **版本**：0.3.0  
> **状态**：已评审生效（2026-11-26，短期会话上下文）  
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
| `LLM_MODEL` | 是（真实 LLM） | 生成模型 |
| `LLM_STREAM_INCLUDE_USAGE` | 否 | 默认 `true`：流式请求 `stream_options.include_usage`；网关不支持时设 `false`，回答仍流式但不发 usage |
| `REWRITE_ENABLED` | 否 | 默认 `true`：有 BFF 注入的 history 时，用 LLM 生成独立检索 query；失败/关闭时回退原问题 |
| `EMBEDDING_PROVIDER` | 是（生产） | `dashscope` / `openai`；本地测试可用 `fake` / `local` |
| `EMBEDDING_MODEL` | 是（生产） | `text-embedding-v4` |
| `EMBEDDING_BASE_URL` | 是（生产） | DashScope OpenAI-compatible 地址，必须以 `/compatible-mode/v1` 结尾 |
| `EMBEDDING_API_KEY` | 是（生产） | 百炼/Model Studio 的 API Key；不进 Git/日志 |
| `EMBEDDING_DIM` | 是（生产） | v4 默认 `1024`；必须与 Redis 索引 dims 一致 |
| `EMBEDDING_BATCH_SIZE` | 否 | 默认 `10`；DashScope 单次最多 10 条 input |
| `EMBEDDING_TIMEOUT_SECONDS` | 否 | 默认 `30` |
| `LOG_LEVEL` | 否 | 默认 `INFO` |
| `INDEX_NAME` | 否 | 默认 `blog_rag`；重建时可用新版本名 |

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
cd F:\AI-Tools\test\proj2\blog-agent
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
- 内容 hash/updatedAt 未变化则跳过。
- 删除/草稿按 `doc_id` 清理。
- 全量重建使用新索引名，验证后再切换；不要先删旧索引。

## 8. 日志、指标与资源

- 结构化日志输出到 stdout/stderr，Docker 日志轮转。
- 默认不记录完整问题、回答、prompt、token/key。
- 建议记录：requestId、耗时、首 token、检索 top-k 分数、token 用量、错误类型。
- 设置容器内存限制和日志轮转；本地 embedding 模型需要额外内存预算。
- 监控：ready 状态、429/5xx、LLM 错误率、Redis 内存、索引文档数。

## 9. 备份与重建

- `redis-vector` 是派生数据；优先保证可从博客文章重建。
- 如需快照，单独备份 `redis-vector-data`；不与博客主 Redis 备份混用。
- 记录索引名、embedding 模型/维度、构建时间。
- 重建流程：
  1. 新索引 `blog_rag_vN`；
  2. 全量入库；
  3. 验证文章数/草稿过滤/引用；
  4. 切换 `INDEX_NAME`；
  5. 保留旧索引一个观察周期后再删除。

## 10. 回滚

- 镜像：保留上一个 `blog-agent` 镜像 tag；`docker compose up -d --no-deps agent` 回滚。
- 索引：切换回旧索引名；旧索引在验证期内不删除。
- 配置：保留上一版 `.env`/Secret 引用；不要在回滚时改变 Redis 实例。若网关拒绝 `stream_options`，先设 `LLM_STREAM_INCLUDE_USAGE=false` 并重启 Agent，不要把 usage 失败当成回答失败。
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
- [ ] 日志无密钥/完整问题/回答。
- [ ] 可回滚镜像和索引。
- [ ] 未修改 `blog-nginx`。