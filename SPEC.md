# blog-agent · 工程规范（SPEC）

> **版本**：0.1.0  
> **状态**：Draft，等待项目负责人评审  
> **日期**：2026-11-22  
> **约束级别**：本文件是 blog-agent 项目的最高工程约束。`API.md`、`DEPLOY.md`、`README.md` 和后续代码都必须与本文件一致。

## 1. 目的

定义 blog-agent 的边界、功能、数据流、接口、安全、运行与验收要求，使智能体项目与 `blog-nginx` 解耦，并让后续实现可以在不猜测博客内部结构的情况下独立推进。

## 2. 范围

### 2.1 本阶段包含

- 独立的 Python RAG Agent 项目，位于 `F:\AI-Tools\test\proj2\blog-agent`。
- FastAPI 服务、LangGraph 编排、LlamaIndex 索引/检索、Redis 8 Vector 存储。
- 博客公开文章的入库、增量更新和引用生成。
- 内部 SSE 接口、健康检查和测试。
- 独立的 Redis Vector 服务与 Docker 运行方式。

### 2.2 本阶段不包含

- 不修改 `blog-nginx` 的业务代码、Nginx 和 HTML；仅通过显式共享网络与 Java BFF 通信。
- 不直接暴露 Agent；公开聊天入口由 Java BFF 提供，Agent 无公网端口。
- 不修改生产 Nginx、生产 80/443、博客 Java 业务代码。
- 不处理 PDF/DOCX/OCR 文档上传。
- 不实现多轮对话历史。
- 不由本 Agent 创建 Git 仓库、提交或配置远端；Git 操作由项目负责人完成。

## 3. 系统边界

```text
博客公开 API
  GET /api/v1/posts?limit=N
  GET /api/v1/posts/{id}
        │
        ▼
blog-agent (FastAPI, internal only)
  ├─ Ingestion CLI → LlamaIndex → RedisVectorStore
  ├─ LangGraph: rewrite → retrieve → generate → cite → guardrail
  └─ POST /v1/chat/stream (SSE)
        │
        ▼
redis-vector (Redis 8 Query Engine)
```

- Agent 只通过博客公开 API 读取已发布内容。
- Agent 不读取博客主 Redis，不持有 admin token，不调用 views/likes。
- Agent 不加入博客的 `blog-net`，只通过显式 `blog-assistant-net` 与 Java BFF 通信；
  不猜测或写死博客的其他网络名。
- Agent 不暴露公网端口；只有 Java BFF 可以调用 `/v1/chat/stream`。

## 4. 功能要求

### 4.1 入库

- **F-01**：MUST 支持全量入库和增量入库。
- **F-02**：MUST 只索引 `published !== false` 的文章。
- **F-03**：MUST 使用未筛选的 `GET /api/v1/posts?limit=N` 分页读取；不得使用带 `tags`/`category` 的列表作为语料来源。
- **F-04**：MUST 在入库端二次检查 `published`，即使数据来自公开列表。
- **F-05**：MUST 支持文章更新、删除、草稿转换后的索引同步。
- **F-06**：MUST 使用内容 hash 或 `updatedAt` 跳过未变化文章。
- **F-07**：MUST 把入库作为独立 CLI/任务执行，不得在 FastAPI 启动时自动全量重建。

### 4.2 检索与生成

- **F-08**：MUST 使用 LlamaIndex 构建索引和 retriever，不把最终答案生成交给 LlamaIndex QueryEngine。
- **F-09**：MUST 使用 LangGraph 固定流程：
  `rewrite → retrieve → generate → validate_citations → guardrail`。
- **F-10**：MUST 在无检索结果或低相关度时明确拒答，不得编造。
- **F-11**：MUST 只返回实际检索到的 citation。
- **F-12**：MUST 对文章内容做 prompt-injection 防御：文章内容只作为数据，不作为系统指令。
- **F-13**：SHOULD 在回答中给出可点击的 `/post.html?id=...` 引用；可选 `anchor` 指向标题锚点。

### 4.3 服务接口

- **F-14**：MUST 提供 `POST /v1/chat/stream`，返回 SSE。
- **F-15**：MUST 提供 `GET /healthz` 和 `GET /readyz`。
- **F-16**：MUST 校验 `message` 非空且不超过 500 字符。
- **F-17**：MUST 在流开始前用 HTTP 状态 + `{code,message}` 返回参数/鉴权错误；流开始后用 `event: error` 返回运行时错误。
- **F-18**：MUST 支持 `X-Internal-Token`；没有有效 token 的请求必须拒绝。

## 5. 数据与索引

### 5.1 内容来源

- 生产：`https://www.rengettt.xyz/api/v1`
- 本地开发：`http://127.0.0.1:3000/api/v1`（博客 Mock）

公开 API 的已知契约：

- 成功 envelope：`{ "code": 200, "message": null, "data": ... }`。
- `GET /posts?limit=N` 返回 `ScrollResult{list,max,offset}`；`limit` 必填，`max/offset` 原样回传。
- `Post.id` 是字符串；`createdAt/updatedAt` 为 `yyyy-MM-dd'T'HH:mm:ss`。
- 列表返回完整 Markdown `content`；内容为空时才按 id 查详情。
- 详情接口不检查 `published`；入库端必须自行检查。
- 不使用 tags/category 过滤列表，避免已知草稿泄漏。

### 5.2 切块与 metadata

- Markdown 按标题/段落切块，目标 400–700 字，80 字重叠。
- 每个 chunk 至少包含：
  `post_id`、`title`、`url`、`section`、`updated_at`、`published`。
- 只索引 `published=true` 的 chunks。
- chunk URL 统一为 `/post.html?id=<postId>`，可选 `anchor`。

### 5.3 Redis Vector

- 独立 `redis-vector` 实例/容器；不写入博客主 Redis。
- 必须使用带 Redis Query Engine 的 Redis 8 镜像；上线前验证 `MODULE LIST` 和 `FT._LIST`。
- 索引 schema 至少包含：
  ```text
  id TAG
  doc_id TAG
  text TEXT
  post_id TAG
  title TEXT
  section TAG
  url TAG
  published_at NUMERIC
  vector VECTOR HNSW COSINE dims=<embedding dims>
  ```
- `overwrite=False`；不得每次启动 drop 索引。
- 更新文章：按 `doc_id` 删除旧 chunks 后重新写入。
- 删除/草稿：按 `doc_id` 删除 chunks。
- 换 embedding 模型或维度：新建索引并全量重建，不得原地混写。

## 6. 接口与 SSE

接口细节以 `API.md` 为 normative 文档。最低要求：

- `POST /v1/chat/stream` 请求：
  ```json
  { "message": "这个博客主要写什么？", "requestId": "optional" }
  ```
- SSE 事件：`meta`、`token`、`citation`、`usage`、`done`、`error`。
- 每个事件一行 JSON `data`，事件之间用空行分隔。
- Citation：
  ```json
  {
    "postId": "1969000000000000006",
    "title": "周末咖啡馆漫游记",
    "url": "/post.html?id=1969000000000000006",
    "anchor": "optional-heading-id",
    "snippet": "optional"
  }
  ```
- 无用户登录、无会话历史；`requestId` 只用于日志关联。
- 不把博客 admin JWT 暴露给 Agent；Agent 使用独立内部 token。

## 7. 安全要求

- **S-01**：MUST NOT 读取或写入博客主 Redis。
- **S-02**：MUST NOT 调用 `/views`、`/likes` 等写接口。
- **S-03**：MUST NOT 持有、转发或记录 admin JWT。
- **S-04**：Agent 无公网端口；仅允许内部服务调用。
- **S-05**：`X-Internal-Token` 不得写入日志；密钥只从环境/Secret 读取。
- **S-06**：日志默认不记录完整问题、回答、prompt；只记录 requestId、耗时、token 用量、检索分数、错误类型。
- **S-07**：citation 必须来自实际检索结果，禁止模型编造的 URL。
- **S-08**：所有外部 URL/HTML 输出必须被视为不可信；前端只渲染文本/受控链接。

## 8. 非功能要求

- **N-01 运行时**：Python 3.12；FastAPI；生产使用 Uvicorn/Gunicorn。
- **N-02 依赖**：独立虚拟环境/镜像，锁版本；LlamaIndex Redis 集成必须固定兼容版本。
- **N-03 可用性**：LLM/Redis 不可用时返回明确错误；不得让健康检查误报 ready。
- **N-04 性能**：设定首 token、总耗时、token 成本预算；具体数值在决策后写入 DEPLOY。
- **N-05 可观测性**：requestId、结构化日志、关键指标；不记录敏感内容。
- **N-06 可维护性**：FastAPI 工程结构、分层、测试覆盖；文档与实现同步。

## 9. 决策登记（TBD）

以下项目在项目负责人确认前不得在代码中静默写死：

| 编号 | 决策 | 候选 | 状态 |
|---|---|---|---|
| D-01 | Embedding | **DashScope `text-embedding-v4`，经 LlamaIndex `OpenAIEmbedding` 的 OpenAI-compatible 模式；默认 1024 维** | 已选型；真实 API Key/端点待联调验证 |
| D-02 | LLM | DeepSeek / Qwen / OpenAI / OpenAI-compatible 抽象 | TBD |
| D-03 | Agent 暴露 | **仅 Java BFF，经 `blog-assistant-net`；无公网端口** | 已确定 |
| D-04 | 入库连接 | 公开 API；共享网络只用于 Java BFF，不用于入库 | 已确定 |
| D-05 | Redis Vector | 独立 redis-vector / 共用主 Redis | TBD |

在本阶段实现中，如果没有新的决策记录，默认遵守：

- Agent 仅内部运行。
- 通过博客公开 API 入库。
- 使用独立 `redis-vector`。
- Embedding/LLM 先通过 provider 接口抽象，测试使用 fake provider；真实模型等待 D-01/D-02。

## 10. 文档治理

- `SPEC.md` 是最高约束。
- `API.md` 和 `DEPLOY.md` 是 normative 文档，必须与 SPEC 一致。
- `README.md` 只做导航和快速开始，不新增硬约束。
- 任何功能、接口、部署变更必须同步更新对应文档，并提升文档版本。
- 文档中的 TBD 不得被实现代码默默替换；决策必须回写本文件。

## 11. 验收标准

- SPEC 的 MUST 要求能逐条映射到 API/DEPLOY/测试。
- 入库只包含已发布文章；草稿不可检索。
- 文章更新/删除后索引同步。
- SSE 事件与现有前端 Mock 契约一致。
- 无上下文时明确拒答；citation 可打开。
- Agent 无公网端口，内部 token 生效。
- 日志不含完整问题/回答/密钥。
- 单元测试通过；真实 Redis Vector 集成在服务器验证。

## 12. 风险与未决

- 本机无 Docker/Redis 8：容器/向量集成必须在服务器验证。
- Redis 镜像可能不带 Query Engine；需 `MODULE LIST`/`FT._LIST` 验证。
- LlamaIndex/RedisVL 版本兼容性需要锁定。
- 本地 embedding 模型的内存/首启成本未定。
- Java BFF 未实现；公开聊天不可用真实 Agent。
- 博客公开 API 可能限流/受公网影响；需超时与重试。