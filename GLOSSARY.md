# blog-agent · Domain Glossary

- **RAG run**: one question's lifecycle through route, retrieve, grade, rewrite, generate, citation validation, and guardrail. Owned by the `app/graph/rag_run` package; `app/graph/rag_graph.py` is a compatibility facade.
- **Route**: the model-decided intent branch for a question: `rag`, `direct`, `greeting`, `history`, `refuse`, or `clarify`.
- **Domain**: the technical domain used for retrieval filtering: `mysql`, `redis`, `leetcode`, `other`, or `unknown`.
- **Context**: a filtered `RetrievedChunk` supplied to grading, generation, and citation resolution.
- **Citation**: a public source reference derived from actual contexts, carrying post id, title, URL, and optional section/anchor/snippet.
- **Fallback route**: deterministic `rule_route` decision used only when the LLM router is unavailable or returns an invalid decision; it must not override a valid model decision.
- **Rewrite**: turning a follow-up or failed query into a standalone retrieval query; bounded by `MAX_REWRITE_RETRIES`.
- **Grader**: relevance assessment that filters contexts before generation; failure falls back to threshold-approved contexts.
- **Retrieval policy**: the single owner of query preparation (short-query prefix), category resolution, vector retrieval invocation, and score-threshold filtering; returns typed `RetrievedChunk`s.
- **Tool codec**: the single adapter that encodes typed `RetrievedChunk`s into `ToolMessage` JSON payloads and decodes them back for the RAG graph.
- **Post catalog**: the TTL-cached list of published post summaries used by `list_blog_posts`; stale entries are retained as a fallback when the public blog API is unavailable.
- **Timing log**: a content-free structured log line with router/retrieve/grade/rewrite, first-token, and total durations for one RAG run.
