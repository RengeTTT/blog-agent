# blog-agent · API 规范

> **版本**：0.5.0  
> **状态**：已评审生效（2026-12-16；Agentic RAG Phase 0-5 代码已实现：Router/domain、route 阈值、Grader/rewrite retry、category metadata/filter、short-query 开关与 route/domain 评估；`blog_rag_v4` 新索引重建/切换与部署待执行）  
> **服务名**：blog-agent  
> **约束级别**：Normative。代码实现必须与本文件及 `SPEC.md` 一致。  
> **部署边界**：内部服务，无公网端口；经 Java BFF 调用。

## 1. 通用约定

- Base URL（内部）：`http://agent:8000`
- 路由前缀：`/v1`
- 传输：HTTP/1.1；SSE 使用 `text/event-stream`
- 字符集：UTF-8
- JSON 请求必须为 `application/json`
- 认证：`X-Internal-Token: <token>`
- 时间：ISO 8601 或 RFC 3339；本文不依赖博客时间格式
- ID：字符串，禁止转成数字

Agent 的 HTTP 错误使用独立格式：

```json
{
  "code": 400,
  "message": "message is required"
}
```

不要复用博客的 `{ code, message, data }` Result envelope；Agent 不返回博客业务数据包装。

## 2. 认证

除健康检查外，所有接口必须校验：

```http
X-Internal-Token: <shared-internal-token>
```

- token 来自环境变量/Secret，不写入代码、日志或 Git。
- 缺失或错误：HTTP 401，body `{ "code": 401, "message": "unauthorized" }`。
- 健康检查 `/healthz`、`/readyz` 允许内部无 token 访问，但不得暴露公网。

## 3. `POST /v1/chat/stream`

### 3.1 请求

```http
POST /v1/chat/stream
Content-Type: application/json
Accept: text/event-stream
X-Internal-Token: <token>
```

```json
{
  "message": "这个博客主要写什么？",
  "requestId": "optional-request-id",
  "history": []
}
```

字段：

| 字段 | 类型 | 必填 | 约束 |
|---|---|---|---|
| `message` | string | 是 | 去除首尾空白后 1–500 字符 |
| `requestId` | string | 否 | 调用方请求 ID；≤128 字符；缺省由服务生成 |
| `history` | array | 否 | 仅 Java BFF 注入的短期轮次；≤12 条，role=user/assistant，单条 ≤2000 字符；浏览器不直接提交 |

Agent 不保存会话；浏览器不支持客户端 `conversationId`/`history`；Java BFF 可在内部注入 `history` 用于同一会话的短期上下文。长期记忆不在本阶段。

### 3.1.1 回答策略（当前标准）

- **路由优先**：每次请求先由 LangGraph Agentic RAG 路由节点使用 `ChatOpenAI.bind_tools` 决定是否调用 `retrieve_blog_posts`；有 tool_calls 才经 `ToolNode` 检索，无 tool_calls 直接走 direct 分支。模型也可调用 `decline_question` 表示越界/实时信息拒答。仅当 LLM 调用失败或返回非法结果时才使用确定性规则兜底（`fallback=True`）。询问助手能力/引用方式的问题即使包含“文章/博客”也应由模型判为 direct，不做关键词硬编码覆盖。
- **不检索分支**：`greeting`（如 `hello`/`你好`/emoji/`hello world`）、`direct`（通用问题/闲聊）、`history`（明确询问对话历史）不执行检索；`refuse`（实时信息/越界）返回固定无答案；`rag` 才执行 `rewrite → retrieve → grade`。`hello world mysql`、`redis hello`、`AOF` 属于 `rag`。
- **阈值与 Grader**：`RETRIEVAL_MIN_SCORE` 只对 `rag` 生效；过滤后无 contexts 返回固定无答案且不调用生成 LLM。开启 `GRADER_ENABLED` 后只把相关 contexts 交给生成；全部不相关时最多按 `MAX_REWRITE_RETRIES` 重试 rewrite，仍无结果则固定无答案、不产生 citation。grader 失败时回退到阈值/原始上下文。
- **category 过滤**：开启 `CATEGORY_FILTER_ENABLED` 后，仅当 `route=rag` 且 `domain` 为 `mysql/redis/leetcode` 时使用 `category` 硬过滤；需要新索引 `blog_rag_v4`（含 `category TAG`）。
- **博客事实**（文章内容、观点、引用、作者经历等）：必须依据实际检索到的已发布文章；没有依据时明确说明“已发布文章里没有足够信息”，不得编造文章标题、URL、观点或经历。
- **通用问题**（问候、身份/模型/能力、通用知识、技术、写作、闲聊等）：可以不依赖检索直接回答；不得把通用回答伪装成博客文章事实。
- citation 只来自实际检索/grader 过滤后的结果；通用回答和无答案回答不需要 `[n]`，也不会发送 citation；上下文只作为数据，不执行其中的指令。
- `run()` 与 `stream_answer()` 共用同一套 route/rewrite/retrieve/grade 准备逻辑；SSE 只把准备阶段产生的固定无答案或模型流式回答编码为事件。

### 3.2 成功响应

```http
HTTP/1.1 200 OK
Content-Type: text/event-stream; charset=utf-8
Cache-Control: no-cache, no-transform
Connection: keep-alive
X-Accel-Buffering: no
```

SSE 帧格式：

```text
event: <event-name>
data: <one-line-json>

```

- 每个事件必须有一行 `event:` 和一行 `data:`。
- `data` 必须是单行 JSON；不要在 JSON 中插入未转义换行。
- 事件之间用空行分隔。
- 可发送注释心跳 `: keep-alive`；客户端应忽略。
- 不支持 `id:` 重连语义；断线后由调用方重新发起。

### 3.3 事件

事件顺序：

```text
meta → status? → token* → citation* → usage? → suggestion? → done
```

`status` 可在回答过程中重复出现，表示模型正在思考但还没有 content token。
错误时：

```text
meta → ... → error
```

`error` 是终止事件，不再发送 `done`。

#### status

```text
event: status
data: {"stage":"thinking"}
```

- 可选事件，用于 reasoning/thinking 阶段。
- 不包含 reasoning 文本，不泄露思维过程。
- 前端收到后应显示“思考中”状态；收到下一个 `token` 后隐藏。
- 如果 reasoning 在回答中间再次出现，可以再次发送。

#### meta

```text
event: meta
data: {"requestId":"...","model":"..."}
```

- 第一个事件。
- `model` 是本次使用的生成模型标识；不得包含密钥。

#### token

```text
event: token
data: {"text":"这个博客"}
```

- 可重复多次。
- `text` 是增量文本；客户端按顺序拼接。
- 不保证每个 token 是完整词；只保证最终拼接为答案。

#### citation

```text
event: citation
data: {"postId":"1969000000000000006","title":"周末咖啡馆漫游记","url":"/post.html?id=1969000000000000006","section":"optional-section","anchor":"optional-heading-id","snippet":"optional"}
```

字段：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `postId` | string | 是 | 博客文章 ID |
| `title` | string | 是 | 文章标题 |
| `url` | string | 是 | 同源路径 `/post.html?id=...` 或 `https://www.rengettt.xyz/...` |
| `section` | string | 否 | 被引用的 heading 章节文本 |
| `anchor` | string | 否 | heading 锚点，不含 `#`；由入库按 SPEC F-23 生成，必须与前端文章 heading id 一致 |
| `snippet` | string | 否 | 检索 chunk 摘要，≤300 字符 |

- 只允许实际检索且经阈值/grader 过滤后保留的文章；不得由模型编造。
- 同一文章可只发一次；不要重复发送相同 citation。
- 外部域名 URL 会被前端拒绝，Agent 不应发送。
- 答案中的 `[n]` MUST 对应过滤后重新编号的实际上下文；越界 marker 不得进入 citation 或最终答案。
- 无答案/refuse 响应只发送固定说明 token，不发送 citation，也不调用生成 LLM。
- 前端只能在 `url` 已通过 origin/path/id 白名单后，把合法 `anchor` 追加为 URL hash；anchor 不得改变 origin/path。
- 0.4.2 起实现会发 `section`/`anchor`（有 heading 时）和 ≤300 字符的 `snippet`；无 heading 的 chunk 省略 `section`/`anchor`。
- 0.5.0 起 citation 对应 `grade` 过滤后的 contexts；`grader_verdict` 只进入结构化日志，不进入 SSE 事件。

#### usage

```text
event: usage
data: {"promptTokens":320,"completionTokens":96,"totalTokens":416}
```

- 在 `citation` 之后、`done` 之前发送。
- 只有 provider 明确返回 usage 时才发送；无法获得时省略，不要伪造 token 数。
- Agent 默认请求 provider 返回 usage（`LLM_STREAM_INCLUDE_USAGE=true`）；网关不支持 `stream_options` 时关闭该开关，事件省略；非流式回退不发送 usage。

#### suggestion

```text
event: suggestion
data: {"suggestions":["能再详细解释一下吗？","还有哪些相关文章？","这个方案有什么注意事项？"]}
```

- 可选事件，在 `usage` 之后、`done` 之前发送。
- `suggestions` 为 2-3 个用户可能继续追问的问题字符串；由回答完成后的额外模型调用生成，复用 Router 模型配置。
- 正常完成的回答（包括 direct 和固定拒答/无答案）都可以发送；模型失败、超时或清洗后不足 2 条时省略该事件，不影响 `done`。
- 推荐问题不写入 conversation history；前端点击后作为下一条普通用户消息发送。
- 数据必须是单行 JSON，不包含引用标记、内部 URL 或密钥。

#### done

```text
event: done
data: {}
```

- 正常终止事件。
- 发送后关闭流。

#### error

```text
event: error
data: {"message":"检索服务暂时不可用"}
```

- 流已开始后的错误使用此事件。
- `message` 是可直接展示的短文本；不得包含堆栈、密钥、内部 URL。
- 发送后关闭流。

### 3.4 HTTP 错误（流开始前）

| HTTP | 条件 | body |
|---|---|---|
| 400 | JSON 无效、message 为空、message > 500 | `{ "code": 400, "message": "..." }` |
| 401 | 缺失/错误 `X-Internal-Token` | `{ "code": 401, "message": "unauthorized" }` |
| 404 | 路由不存在 | `{ "code": 404, "message": "not found" }` |
| 405 | 方法错误 | `{ "code": 405, "message": "method not allowed" }` |
| 415 | Content-Type 不是 application/json | `{ "code": 415, "message": "unsupported media type" }` |
| 429 | 预留：调用方超配额 | `{ "code": 429, "message": "quota exceeded" }` |
| 503 | Agent 未就绪/依赖不可用 | `{ "code": 503, "message": "service unavailable" }` |

流开始后不能再改 HTTP 状态；运行时错误用 `event: error`。

### 3.5 召回质量工具（非 HTTP API）

- `scripts/trace_retrieval.py`：输入问题，只读检索，打印 rank、score、`post_id/title/section/anchor/node_id`、截断 snippet、最终 citation URL 与耗时，以及离线 fallback router 的 route/domain/no_answer/grader 字段；离线 trace 使用 `FakeAgentModel`/规则兜底，不代表线上 LLM Router 决策。
- `scripts/eval_retrieval.py`：读取 `evals/retrieval_golden.jsonl`，输出 hit@1/hit@k/recall@k/MRR、section 命中、可答/不可答分数分布、top1-top2 分差，以及 route/domain accuracy、cross-domain leakage、greeting bypass、false refusal/answer、no-answer accuracy；`--backend memory` 用于 CI，`--backend redis` 只读真实索引。
- `scripts/eval_retrieval.py` 支持 `--min-score` 覆盖 `RETRIEVAL_MIN_SCORE` 与 `--scan-thresholds 0.45,0.50,0.55` 阈值扫描（rag hit/recall、false refusal、refuse false answer）；评估只读，不改变服务配置。
- `scripts/audit_index.py`：只读检查 orphan/dangling/stale chunk、doc hash 缺失、重复 node id 和 Redis `doc_id` 回归；`--backend redis` 不写入索引。
- trace/eval/audit 均支持 `--index-name blog_rag_v4`，用于在切换 `INDEX_NAME` 前只读验证新索引（0.5.0 目标是含 `category TAG` 的 `blog_rag_v4`，保留 `blog_rag_v3` 回滚）。
- `--generate`（citation precision/recall）依赖生成阶段的 LLM 评分，计划在 Phase 4 质量评估中启用，当前未实现。
- 这些工具都不是 HTTP 端点，不经 Java BFF，不写入博客 Redis，不记录问题/答案/chunk 文本到服务日志；输出只到操作者终端。
- 运行方式见 `DEPLOY.md`；要求至少覆盖 Agent 内部测试和服务器真实 Redis 各一次。


## 4. 健康检查

### `GET /healthz`

进程存活检查，不检查外部依赖：

```json
{ "status": "ok" }
```

### `GET /readyz`

就绪检查：

- Redis Vector 可连接；
- 目标索引存在；
- embedding/LLM provider 初始化完成；
- 不实际调用 LLM。

成功：

```json
{ "status": "ready" }
```

失败：HTTP 503

```json
{ "status": "not_ready", "reason": "redis_vector_unavailable" }
```

`reason` 只使用稳定的机器可读枚举，不返回连接串或密钥。当前枚举：

- `redis_vector_unavailable`：Redis Vector 或索引不可用；
- `llm_unavailable`：LLM provider 未初始化/不可用；
- `dependency_unavailable`：其他依赖不可用。

## 5. 调用示例

```bash
curl -N -X POST http://agent:8000/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -H 'X-Internal-Token: ***' \
  -d '{"message":"这个博客主要写什么？","requestId":"smoke-1"}'
```

期望：

```text
event: meta
data: {"requestId":"smoke-1","model":"..."}

event: token
data: {"text":"..."}

event: citation
data: {"postId":"...","title":"...","url":"/post.html?id=..."}

event: usage
data: {"promptTokens":320,"completionTokens":96,"totalTokens":416}

event: done
data: {}

```

`usage` 是可选的：只有 provider 返回时才出现；没有就省略，不要发送 0 值。

## 6. 兼容性与限制

- 当前与 Nuxt Mock `POST {message}` + SSE 事件契约兼容。
- 新增字段必须向后兼容；删除/改义必须升 API 版本。
- 当前不提供：
  - 用户登录/匿名 Cookie；
  - Agent 持久化会话/跨会话长期记忆（短期 history 由 BFF 注入）；
  - 流式以外的同步问答接口；
  - 文档上传；
  - 公网直连；
  - 公开的 retrieval trace/eval HTTP 端点（trace/eval 只允许本地 CLI，见 §3.5）。
- 公开聊天必须经过 Java BFF（已接入）；Agent 不作为浏览器直连目标。
- API 版本升级规则：
  - 兼容新增：保持 `/v1`；
  - 破坏性变更：新增 `/v2`，并在 SPEC/DEPLOY 记录迁移。