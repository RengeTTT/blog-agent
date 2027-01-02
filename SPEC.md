# blog-agent · 工程规范（SPEC）

> **版本**：0.5.1  
> **状态**：已评审生效（2026-12-18 补充 Agentic RAG 核心原则并按 LangGraph 官方 `bind_tools` + `ToolNode` + `with_structured_output` 完成路由重构；`blog_rag_v4` 新索引已构建并切换；2027-01-02 增加可选 `suggestion` SSE 追问推荐事件）  
> **日期**：2027-01-02  
> **约束级别**：本文件是 blog-agent 项目的最高工程约束。`API.md`、`DEPLOY.md`、`README.md` 和后续代码都必须与本文件一致。

## 1. 目的

定义 blog-agent 的边界、功能、数据流、接口、安全、运行与验收要求，使智能体项目与 `blog-nginx` 解耦，并让后续实现可以在不猜测博客内部结构的情况下独立推进。

## 2. 范围

### 2.1 本阶段包含

- 独立的 Python RAG Agent 项目 `blog-agent`（仓库地址见 README）。
- FastAPI 服务、LangGraph 编排、LlamaIndex 索引/检索、Redis 8 Vector 存储。
- 博客公开文章的入库、增量更新和引用生成。
- 内部 SSE 接口、健康检查和测试。
- 独立的 Redis Vector 服务与 Docker 运行方式。

### 2.2 本阶段不包含

- 不修改 `blog-nginx` 的文章/管理端业务代码和 Nginx；仅通过显式共享网络与 Java BFF 通信。Assistant 聊天 UI 的 citation 展示（chat-bot.js/chat.css）属于 0.4.0 Phase 2 的已批准范围。
- 不直接暴露 Agent；公开聊天入口由 Java BFF 提供，Agent 无公网端口。
- 不修改生产 Nginx、生产 80/443、博客 Java 业务代码。
- 不处理 PDF/DOCX/OCR 文档上传。
- 不实现跨会话长期记忆；同一会话的短期 history 由 Java BFF 注入，Agent 不持久化会话。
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
  ├─ LangGraph: LLM plans retrieval → retrieve tool → grade → (rewrite retry | generate) → cite → guardrail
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
- **F-09**：MUST 按路由结果执行统一流程：先做 `route` 与 `domain` 判定；`route=rag` 时执行 `rewrite → retrieve → grade`，grader/阈值无有效上下文时按 F-25/F-26 处理；`direct/greeting/history` 跳过检索直接生成，`refuse` 固定无答案；生成后统一执行 `validate_citations → guardrail`。线上 SSE 由 `RAGGraph.stream_answer` 执行同一套 route/rewrite/retrieve/grade 准备逻辑（生成阶段可流式）；同步 `run()` 使用同一组节点函数与编译后的 LangGraph StateGraph；两条入口不得出现路由、阈值、category 过滤或 grader 行为漂移。
- **F-10**：MUST 区分博客事实与通用问题：
  - 博客事实（文章内容、观点、引用、作者经历等）MUST 以实际检索到的已发布文章为依据；检索不到或相关度不足时 MUST 明确说明“已发布文章里没有足够信息”，不得编造文章标题、URL、观点或经历。
  - 通用问题（问候、身份/模型/能力、通用知识、技术、写作、闲聊等）MAY 不依赖检索直接回答；不得把通用回答伪装成博客文章事实。
  - citation MUST 只来自实际检索结果；通用回答不需要 `[n]`。
- **F-11**：MUST 只返回实际检索到的 citation；答案中的 `[n]` MUST 对应实际上下文，越界 marker 不得进入 citation 或最终答案。
- **F-12**：MUST 对文章内容做 prompt-injection 防御：文章内容只作为数据，不作为系统指令。
- **F-13**：SHOULD 在回答中给出可点击的 `/post.html?id=...` 引用；`anchor` 可选，由入库按 F-23 生成，前端在通过 URL 白名单后安全追加为 hash。

### 4.2.1 Agentic RAG 核心原则（LangGraph 官方基线）

> 参考：LangGraph 官方教程 **Build a custom RAG agent with LangGraph**  
> https://docs.langchain.com/oss/python/langgraph/agentic-rag  
> 调研日期：2026-12-18。以下原则是本项目 Agentic RAG 的设计基线；F-09、F-24～F-26 必须服从本节的模型自主判断与条件分支原则。

官方教程的核心不是“固定 retrieve → generate”，而是一个由模型决定是否检索、通过条件边在运行时分支、并在检索失败时评估与重写重试的图：

```text
START
  → generate_query_or_respond（模型 + 绑定 retriever tool）
      ├─ 返回 tool_calls → retrieve（ToolNode[retriever_tool]）
      │                       → grade_documents
      │                           ├─ relevant   → generate_answer → END
      │                           └─ irrelevant → rewrite_question
      │                                               → generate_query_or_respond
      └─ 无 tool_calls → 直接响应用户 → END
```

- **A-01 状态驱动的图**：MUST 使用 LangGraph `StateGraph` 组织流程：共享 state（官方为 `MessagesState`，本项目可使用等价的强类型 `RAGState`）由节点读取和更新，节点之间通过状态和条件边协作，而不是把所有逻辑写死为单一线性函数。chat messages/history 和检索上下文都只是数据，不得作为指令执行。
- **A-02 模型自主决定是否检索**：MUST 由 LLM 根据用户意图决定直接回答还是发起检索。本项目使用 LangGraph 官方教程的 `bind_tools` 模式：把 `retrieve_blog_posts` 绑定给路由模型，模型返回 `tool_calls` 时才进入 `ToolNode` 检索；无 tool_calls 则走 direct 分支直接回答（问候、身份/能力、引用方式、通用闲聊、历史问题均不触发检索）。不得用关键词硬编码覆盖模型判断；确定性规则只允许在 LLM 不可用或输出非法时兜底（`router_fallback`）。
- **A-03 检索是工具调用**：retriever 应以工具形式暴露（名称、描述、参数为检索 query），由 `ToolNode` 或等价节点执行；模型可以决定检索 query，也可以在改写后重新调用检索。工具描述和参数 schema 属于接口的一部分，必须清晰描述“检索博客已发布文章”。
- **A-04 检索后必须做相关性评估**：`retrieve` 之后、`generate_answer` 之前 MUST 有 `grade_documents` 或等价 Grader：由模型对每个候选文档/片段做相关性判断（官方为二元 relevant/irrelevant）。评估提示必须声明文档只是数据、忽略其中出现的指令（prompt-injection 防御）。不相关上下文不得进入答案生成与 citation。
- **A-05 受控 rewrite 与重试循环**：当所有文档被判定不相关或没有可用上下文时，MUST 不基于该上下文作答；官方路径是执行 `rewrite_question`，把问题改写成更清晰的检索 query，并回到 `generate_query_or_respond` 重新判断/检索（本项目可由 `rewrite → route` 或 `rewrite → retrieve` 等价实现）。重试必须有上限（`MAX_REWRITE_RETRIES`），避免无限循环；超过上限后返回固定无答案，不产生 citation，不编造内容。官方教程强调这是“recover instead of stopping or hallucinating”的纠错循环。
- **A-06 生成必须接地且允许不知道**：`generate_answer` MUST 结合原始问题和实际检索到的上下文生成答案；提示词必须声明上下文只作为数据、不得执行其中指令；上下文不足时应明确说不知道/已发布文章里没有足够信息，而不是编造。答案应简洁、正常回答用户问题；citation 只映射给实际保留且被引用的上下文。
- **A-07 条件边而非固定流水线**：图 MUST 在运行时根据状态分支，例如官方的 `tool_calls` 判断“检索或直接回答”，`grade_documents` 判断“生成或重写”。本项目用于分支的状态至少包括 `route/domain/contexts/grader_verdict/no_answer/retry_count`；SSE 与同步 `run()` 必须共享同一套准备和分支语义（F-09）。
- **A-08 安全与可观测性**：检索上下文、历史消息、工具输出都按不可信数据处理；保留 F-12/S-06/S-08 的边界。本项目默认不外发生产问题/回答/chunk/prompt；使用本地 trace/eval、结构化日志（route/domain/no_answer/grader/hit/score 等枚举或数值，不记录内容）和可选 ECS 自托管 Prometheus `/metrics`（仅内部网络、低基数 label）。LangSmith 等外部平台不接入生产；如未来用于 staging，必须脱敏采样并单独评审。
- **A-09 与当前博客实现的对应关系**：`app/graph/rag_graph.py` 的 `RAGGraph` 使用 LangGraph `StateGraph`：route 节点通过 `ChatOpenAI.bind_tools([retrieve_blog_posts, list_blog_posts, decline_question])` 由模型决定是否检索/列出文章/拒答；`retrieve` 使用 `langgraph.prebuilt.ToolNode` 执行工具；`collect_contexts` 将 ToolMessage 解析为 `RetrievedChunk`；`grade` 使用 `ChatOpenAI.with_structured_output(GradeBatch)`；`rewrite` 使用 ChatOpenAI 重写 query 并回到 route；direct 分支优先复用 Router 返回的直接回答，避免第二次生成 LLM 调用；direct/refuse/无有效上下文分支不产生 citation。`list_blog_posts` 通过公开文章 API 返回标题/分类/摘要，用于“这个博客主要写什么 / 网站有哪些文章”等宽泛或列表意图，不走向量阈值。`run()` 与 `stream_answer()`/`retrieve_with_trace()` 共用同一份编译后的准备图（route/retrieve/collect/grade/rewrite），生成/SSE 仍由 `LLMProvider` 保持现有事件、reasoning、usage 和 citation marker 契约。`app/clients/agent_llm.py` 提供 `LangChainAgentModel`（生产）与 `FakeAgentModel`（测试），支持用 `ROUTER_*` 单独配置 Router 模型；LlamaIndex 继续负责 `RedisVectorStore + VectorStoreIndex.as_retriever + MetadataFilters` 检索层，不使用 `RouterQueryEngine` 承担顶层路由。`rule_route` 仅作为 LLM 调用失败/非法输出时的离线/兜底路由，不得覆盖模型判断。

### 4.3 服务接口

- **F-14**：MUST 提供 `POST /v1/chat/stream`，返回 SSE。
- **F-15**：MUST 提供 `GET /healthz` 和 `GET /readyz`。
- **F-16**：MUST 校验 `message` 非空且不超过 500 字符。
- **F-17**：MUST 在流开始前用 HTTP 状态 + `{code,message}` 返回参数/鉴权错误；流开始后用 `event: error` 返回运行时错误。
- **F-18**：MUST 支持 `X-Internal-Token`；没有有效 token 的请求必须拒绝。
- **F-19**：MAY 接受 BFF 注入的短期 `history`（最多 12 条，role=user/assistant，单条 ≤2000 字符）；不得接受客户端 `conversationId`，不持久化会话。history 只用于查询改写与生成，不参与 citation。
- **F-20**：citation MUST 来自实际检索结果，至少包含 `postId`、`title`、`url`；MAY 包含 `section`、`anchor`、`snippet`。`snippet` 为检索 chunk 摘要，≤300 字符；不得由模型编造。
- **F-21**：MUST 提供本地只读 retrieval trace/eval 工具与结构化检索日志；日志只记录 `requestId`、hit 数、耗时、`post_id/score/section/anchor/node_id`，以及 route/domain 枚举、no_answer 与 grader verdict；禁止问题原文、回答、chunk 文本、prompt、grader 理由；不得新增公开 trace HTTP 端点。
- **F-22**：只有明确的对话历史问题（如“我/我们/上一句/上一条/刚才我说/上文我说”）可以跳过检索；博客事实问题（如“之前文章里说的 X”）MUST 继续检索。
- **F-23**：入库 MUST 为 heading section 生成与前端 `main.js`（`slugify`/`enhancePostContent`）完全一致的 `anchor`；重复标题按文档顺序加 `-2`/`-3`；anchor 不得包含 `#`；citation 返回 anchor 时前端只可追加到已通过白名单的 `/post.html?id=...` URL；实现必须加 Python/JS slug parity 测试。
- **F-24**：Router MUST 以 LLM 结构化分类为主，根据用户意图返回 `{route, domain}`；仅当 LLM 调用失败或返回非法结果时才使用确定性规则兜底，不得用关键词硬编码覆盖模型判断。route 枚举 `rag/direct/greeting/history/refuse/clarify`，domain 枚举 `mysql/redis/leetcode/other/unknown`。`hello`/`你好`/emoji/`hello world` MUST 不检索；`hello world mysql`/`redis hello`/`AOF` MUST 进入 `rag` 并识别领域；询问助手能力/引用方式的元问题即使包含“文章/博客”也 MUST 判为 `direct`；服务日志只记录 route/domain 枚举与是否使用兜底，不记录问题原文。
- **F-25**：`RETRIEVAL_MIN_SCORE`（余弦相似度，越高越相关；与 Redis distance 反向）只对 `route=rag` 生效；过滤后无 contexts MUST 返回固定无答案且不调用生成 LLM；未配置时必须关闭过滤，支持回滚。
- **F-26**：`GRADER_ENABLED=true` 时 retrieve 后、generate 前 MUST 对 top N 上下文批量判断相关性；解析失败或异常回退到阈值/原始上下文；全部不相关时最多按 `MAX_REWRITE_RETRIES` 重试 rewrite（仅有 history 且 rewrite 开启）；只保留 relevant contexts 进入生成与 citation；不引入 hallucination/answer grader。
- **F-27**：入库 MUST 把文章 `category` 规范化为 `mysql/redis/leetcode/other` 写入 chunk metadata 与 Redis `category TAG`；`_content_hash` MUST 包含规范化 category；`CATEGORY_FILTER_ENABLED=true` 时 `route=rag` 且 domain 为 `mysql/redis/leetcode` 使用 `MetadataFilters(category=domain)`，domain 为 `unknown/other` 时全局检索 + 阈值；schema 变更 MUST 新建索引 `blog_rag_v4` 并全量入库，禁止原地修改旧索引，保留 `blog_rag_v3` 回滚。
- **F-28**：`SHORT_QUERY_REWRITE_ENABLED` 仅对无 history 的 `route=rag` 短查询/单关键词启用预处理；保留 `original_query`；服务日志不得记录问题原文；评估无明显收益时关闭。
- **F-29**：`evals/retrieval_golden.jsonl` MUST 包含独立 `expected_domain` 字段；`scripts/eval_retrieval.py` MUST 输出 route/domain accuracy、cross-domain leakage、greeting bypass、false refusal/answer、no-answer accuracy 与阈值扫描；评估输出只到操作者终端。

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

- Markdown 按标题/段落切块；**每个 chunk 只属于一个 heading section**，长 section 再按 400–700 字、80 字重叠切分，不跨 heading 合并。
- 每个 chunk 至少包含：
  `post_id`、`title`、`url`、`section`、`anchor`、`updated_at`、`published`、`category`。
- `category` 来自文章分类并规范化为 `mysql/redis/leetcode/other`；缺失/未知归为 `other`。
- 只索引 `published !== false` 的 chunks。
- `section` 为 heading 文本；`anchor` 为该 heading 在前端文章 DOM 中的 id（生成规则见 F-23），无 heading 的内容不写 `anchor`。
- `published_at` 取文章 `createdAt`（无则 `updatedAt`）。
- chunk URL 统一为 `/post.html?id=<postId>`；citation 的 `anchor` 作为独立字段返回，由前端安全追加为 hash。

### 5.3 Redis Vector

- 独立 `redis-vector` 实例/容器；不写入博客主 Redis。
- 必须使用带 Redis Query Engine 的 Redis 8 镜像；上线前验证 `MODULE LIST` 和 `FT._LIST`。
- 索引 schema 至少包含：
  ```text
  id TAG
  doc_id TAG
  text TEXT
  post_id TAG
  category TAG
  title TEXT
  section TAG
  anchor TAG
  url TAG
  published TAG
  published_at NUMERIC
  vector VECTOR HNSW COSINE dims=<embedding dims>
  ```
- `overwrite=False`；不得每次启动 drop 索引。
- 更新文章：按真实 `doc_id` 删除旧 chunks 后重新写入；写入时必须保证 Redis 顶层 `doc_id` 为 post id（不能是 `None`），并有回归测试。
- 删除/草稿：按 `doc_id` 删除 chunks。
- `anchor`/`published`/`published_at`/`category` 等 schema 变更必须新建索引并全量入库，验证后再切换 `INDEX_NAME`；本轮目标索引为 `blog_rag_v4`，保留 `blog_rag_v3` 一个观察期，不得先删旧索引或原地修改旧索引 schema。
- 新旧索引必须使用不同 key 前缀：`blog_rag` 保持 `rag:chunk`，新索引使用 `rag_v2:<index_name>:chunk`（不以 `rag:chunk` 开头），避免观察期内两个索引互相扫到对方的 hash。
- 换 embedding 模型或维度：同样新建索引并全量重建，不得原地混写。

## 6. 接口与 SSE

接口细节以 `API.md` 为 normative 文档。最低要求：

- `POST /v1/chat/stream` 请求：
  ```json
  { "message": "这个博客主要写什么？", "requestId": "optional", "history": [] }
  ```
  `history` 可选，仅由 Java BFF 注入；浏览器不直接调用 Agent。
- SSE 事件：`meta`、`status`、`token`、`citation`、`usage`、`suggestion`、`done`、`error`。
- 正常顺序：`meta → status? → token* → citation* → usage? → suggestion? → done`；`error` 为终止事件，之后不得再发 `done`。
- `status` 只在模型产生 reasoning 时发送，可重复，不暴露 reasoning 文本；`usage` 只在 provider 明确返回时发送，不得伪造；`suggestion` 是可选追问推荐（2-3 条），模型失败/超时或清洗后不足 2 条时省略；`requestId` 只用于日志关联。
- 每个事件一行 JSON `data`，事件之间用空行分隔。
- Citation：
  ```json
  {
    "postId": "1969000000000000006",
    "title": "周末咖啡馆漫游记",
    "url": "/post.html?id=1969000000000000006",
    "section": "optional-section",
    "anchor": "optional-heading-id",
    "snippet": "optional"
  }
  ```
- 召回质量工具（非 HTTP）：`scripts/trace_retrieval.py` 与 `scripts/eval_retrieval.py`，仅在本地/容器内只读运行，细节见 DEPLOY。
- 无用户登录；Agent 不保存会话；短期 `history` 由 BFF 注入，长期记忆不在本阶段；`requestId` 只用于日志关联。
- 不把博客 admin JWT 暴露给 Agent；Agent 使用独立内部 token。

## 7. 安全要求

- **S-01**：MUST NOT 读取或写入博客主 Redis。
- **S-02**：MUST NOT 调用 `/views`、`/likes` 等写接口。
- **S-03**：MUST NOT 持有、转发或记录 admin JWT。
- **S-04**：Agent 无公网端口；仅允许内部服务调用。
- **S-05**：`X-Internal-Token` 不得写入日志；密钥只从环境/Secret 读取。
- **S-06**：日志默认不记录完整问题、回答、prompt、chunk 文本、grader 理由；只记录 `requestId`、耗时、token 用量、检索分数、`post_id/section/anchor/node_id`、route/domain 枚举、no_answer/grader verdict、错误类型。trace/eval CLI 输出只到操作者终端，不写入服务日志；异常日志只记录异常类，不记录可能含用户内容的 provider message。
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
| D-02 | LLM | OpenAI-compatible provider（`LLM_PROVIDER=fake|openai`）；base URL/model/key 由环境变量配置 | 已确定（具体厂商由部署配置） |
| D-03 | Agent 暴露 | **仅 Java BFF，经 `blog-assistant-net`；无公网端口** | 已确定 |
| D-04 | 入库连接 | 公开 API；共享网络只用于 Java BFF，不用于入库 | 已确定 |
| D-05 | Redis Vector | 独立 redis-vector / 共用主 Redis | 已确定：独立 redis-vector（已实现） |
| D-06 | 召回算法 | dense + LlamaIndex；BM25/hybrid/rerank 仅在 eval 未达标时按 LlamaIndex 组件启用 | 已测量（2026-11-27，memory 精确余弦 + text-embedding-v4，20 题 top_k=6）：hit@1=hit@6=0.9375、MRR=0.9375、section_hit=1.0；唯一 miss 是 13 字 hello,world。T0 32 题基线已有本地报告；暂不启用 BM25/rerank；新索引/语料增长后复测 |
| D-07 | Agentic RAG | Router/domain + route 阈值 + Grader/重试 + category 过滤；新建 `blog_rag_v4` | Phase 0-5 代码已实现（2026-12-16）；`GRADER_ENABLED`/`CATEGORY_FILTER_ENABLED`/`SHORT_QUERY_REWRITE_ENABLED` 默认关闭，`RETRIEVAL_MIN_SCORE` 未配置；新索引重建/切换待执行；LangSmith 暂不引入生产 |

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
- SSE 事件顺序与终止语义符合 `meta → status? → token* → citation* → usage? → suggestion? → done`；`usage` 有则发、无则省略，不伪造；`suggestion` 可选，失败不影响 `done`。
- 通用问题可直接回答；涉及博客事实且无检索依据时明确说明不知道，不编造；citation 只来自检索结果且可打开。
- 短期多轮：BFF 注入 history 后，追问能改写成独立检索 query；无 history 的旧请求行为不变。
- 历史问题正/反例通过：明确的对话历史问题可跳过检索；博客事实问题不被误跳过。
- retrieval trace/eval CLI 可查看 rank/score/post/section/anchor；golden set 输出 hit@k/MRR/section 命中与分数分布、route/domain 指标、cross-domain leakage 与阈值扫描。
- Router 将 greeting/边界/通用/越界问题分流；`hello`/`hello world` 不触发检索，`hello world mysql`/`redis hello`/`AOF` 进入 rag；阈值/grader 无有效上下文时不产生 citation，也不调用生成 LLM。
- citation 显示文章 + 章节 + snippet；anchor 可通过前端白名单安全深链；越界 `[n]` 不进入 citation/最终答案。
- 新索引 `blog_rag_v4` 包含 anchor/published/published_at/category，全量重建后无 stale chunk；旧索引 `blog_rag_v3` 可回滚。
- dense baseline 达标时不添加 BM25/rerank；未达标时只通过 LlamaIndex 组件启用并有对比数据。
- 流开始前的 400/401/404/405/415 与 `/readyz` 的稳定 reason 符合 API 契约。
- Agent 无公网端口，内部 token 生效。
- 日志不含完整问题/回答/密钥。
- 单元测试通过；真实 Redis Vector 集成在服务器验证。

## 12. 风险与未决

- 本机无 Docker/Redis 8：容器/向量集成必须在服务器验证。
- Redis 镜像可能不带 Query Engine；需 `MODULE LIST`/`FT._LIST` 验证。
- LlamaIndex/RedisVL 版本兼容性需要锁定。
- 本地 embedding 模型的内存/首启成本未定。
- Java BFF/生产静态页已接入；Phase 2 已在 assistant 包内完成 citation 字段校验、前端 citation 展示和索引 schema 变更，未改现有博客业务。
- 0.5.0 状态：Agentic RAG Phase 0-5 代码已实现（统一 route/rewrite/retrieve/grade/generate、Router/domain、route 阈值、Grader + 受控 rewrite 重试、category metadata/filter、short-query 开关、route/domain 评估与阈值扫描、123 个单元测试通过）；`blog_rag_v4` 全量重建/切换、服务器真实 Redis 验证、真实 LLM grader/路由联调与前端/BFF 部署尚未执行。0.4.2 的 Phase 1/2（trace/eval/audit、citation section/anchor/snippet、heading 级切块、doc_id 删除修复）保留。Phase 3 dense baseline 已达标，暂不启用 BM25/rerank；LangSmith 暂不引入生产。长期记忆/会话摘要、N-04/N-05 性能预算仍在后续阶段。
- 博客公开 API 可能限流/受公网影响；需超时与重试。