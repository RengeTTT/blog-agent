# 检索 golden set

`retrieval_golden.jsonl` 每行一个 JSON 对象，用于 `scripts/eval_retrieval.py`
计算 hit@1/hit@k/recall@k/MRR、section 命中、分数分布，以及 route/domain 路由评估和阈值扫描。
不要写问题/答案进服务日志；该文件只作为本地评估输入。

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | 唯一短标识 |
| `question` | 是 | 用户会真实问的问题 |
| `answerable` | 否 | 默认 `true`；`false` 表示不可答/通用问题 |
| `expected_post_ids` | 可答时必填 | 应被召回的文章 ID（字符串） |
| `expected_sections` | 否 | 应命中的 heading 文本；必须与文章 heading 完全一致 |
| `category` | 否 | `title`/`section`/`exact`/`edge`/`unanswerable`/`general`/`greeting`/`boundary`/`out_of_scope` |
| `expected_route` | 否 | `rag` / `direct` / `refuse`；缺省时按 `answerable` 和 `category` 推导 |
| `expected_domain` | 否 | 文章领域 `mysql` / `redis` / `leetcode` / `other` / `none`；与样本类型 `category` 独立 |
| `expected_citation` | 否 | 是否应产生博客引用；`rag` 通常为 `true` |
| `tier` | 否 | `T0` / `T1` 等分层标记 |
| `note` | 否 | 给维护者的说明 |

约定：

- `answerable=false` 的条目不要再填 `expected_post_ids`；
- `expected_sections` 只有在填了 `expected_post_ids` 时才有意义；
- `expected_route` 缺省推导：`answerable=true` → `rag`；`answerable=false` 且 `category=general/greeting` → `direct`；其余 → `refuse`；
- `expected_domain` 缺省：可答题 → `other`；不可答/通用/问候 → `none`；`other` 表示非 MySQL/Redis/LeetCode 领域，`none` 表示不需要领域分类；
- 路由/领域指标由规则兜底 Router 离线预测（线上 LLM Router 的判断需另做真实问题回归）：`route_accuracy`、`domain_accuracy`、`cross_domain_leakage`、`greeting_bypass_rate`、`false_refusal_rate`、`false_answer_rate`、`no_answer_accuracy`；
- `--min-score` 覆盖 `RETRIEVAL_MIN_SCORE`；`--scan-thresholds 0.45,0.50,0.55` 输出阈值扫描（rag recall / false refusal / refuse false answer）；
- 不可答/通用问题的 `top1` 分数用于观察 dense 检索的“误召回”分布，不参与 hit/MRR；
- heading 文本以 Agent 切块结果为准（`## 4.2 AOF（追加日志持久化）` 的 section 是
  `4.2 AOF（追加日志持久化）`，不含 `##`）。

当前 32 条覆盖 2026-12-15 的 4 篇已发布文章，并新增 greeting、boundary、out_of_scope 样本。
2026-11-27 的 20 条历史 baseline（top_k=6）为 hit@1=hit@6=0.9375、MRR=0.9375、section_hit=1.0；
新增条目后请重新跑真实索引 baseline，不要沿用历史数字。

```bash
# 在真实 Redis Vector 索引上只读评估（不写索引）
# evals/ 不在生产镜像内；用 run 临时挂载（exec 不能追加 -v）
docker compose run --rm -e INDEX_NAME=blog_rag_v4 \
  -v "$PWD/evals:/app/evals:ro" agent \
  python scripts/eval_retrieval.py --backend redis --summary

# 阈值扫描：观察 rag recall 与 refuse 误答的权衡（不改变服务配置）
docker compose run --rm -e INDEX_NAME=blog_rag_v4 \
  -v "$PWD/evals:/app/evals:ro" agent \
  python scripts/eval_retrieval.py --backend redis --summary \
  --scan-thresholds 0.45,0.50,0.55

# 生成 T0 baseline markdown（包含截断 chunk 片段；只保存到本地/操作者环境）
# compose exec 不能追加 -v；容器用户不是 root 时挂载目录可能无写权限，加 --user 0
docker compose run --rm --user 0 -v "$PWD/evals:/app/evals" agent \
  python scripts/eval_retrieval.py --backend redis \
  --report evals/baseline_report.md --include-snippets

# 机器可读结果（默认不含 chunk 文本）
docker compose run --rm -e INDEX_NAME=blog_rag_v4 \
  -v "$PWD/evals:/app/evals:ro" agent \
  python scripts/eval_retrieval.py --backend redis --json
```

注意：

- `--include-snippets` / `--report` 仅用于本地/运维终端，不能接入服务日志或公开接口；
- 使用 `EMBEDDING_PROVIDER=fake` 时分数没有阈值意义；
- 当前 `.env` 的 `INDEX_NAME` 与服务器实际索引可能因部署历史不同而不同，运行前先用 `FT._LIST` 或 `--index-name` 确认；
- `baseline_report.md` 中的 `score` 是 LlamaIndex 返回的余弦相似度（越大越相关），不是 Redis 距离。