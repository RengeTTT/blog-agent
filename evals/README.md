# 检索 golden set

`retrieval_golden.jsonl` 每行一个 JSON 对象，用于 `scripts/eval_retrieval.py` 计算
hit@1/hit@k/recall@k/MRR、section 命中与分数分布。不要写问题/答案进服务日志；
该文件只作为本地评估输入。

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | 唯一短标识 |
| `question` | 是 | 用户会真实问的问题 |
| `answerable` | 否 | 默认 `true`；`false` 表示不可答/通用问题 |
| `expected_post_ids` | 可答时必填 | 应被召回的文章 ID（字符串） |
| `expected_sections` | 否 | 应命中的 heading 文本；必须与文章 heading 完全一致 |
| `category` | 否 | `title`/`section`/`exact`/`edge`/`unanswerable`/`general` |
| `note` | 否 | 给维护者的说明 |

约定：

- `answerable=false` 的条目不要再填 `expected_post_ids`；
- `expected_sections` 只有在填了 `expected_post_ids` 时才有意义；
- 不可答/通用问题的 `top1` 分数用于观察 dense 检索的“误召回”分布，不参与 hit/MRR；
- heading 文本以 Agent 切块结果为准（`## 4.2 AOF（追加日志持久化）` 的 section 是
  `4.2 AOF（追加日志持久化）`，不含 `##`）。

当前 20 条覆盖 2026-11-27 的 4 篇已发布文章。2026-11-27 的真实 embedding
memory baseline（top_k=6）为 hit@1=hit@6=0.9375、MRR=0.9375、section_hit=1.0；
唯一 miss 是 13 字的 `hello,world` 文章。新增文章后请补充条目并重跑：

```bash
docker compose exec agent python scripts/eval_retrieval.py --backend redis --summary
```