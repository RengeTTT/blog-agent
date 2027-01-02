from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app.graph.rag_run.catalog import PostCatalog
from app.graph.rag_run.codec import (
    chunk_from_payload,
    decode_chunks,
    encode_chunks,
)
from app.graph.rag_run.retrieval import RetrievalPolicy
from app.schemas.documents import RetrievedChunk

# Keep the historical logger name so structured log lines remain in the same
# stream/location after the package split.
logger = logging.getLogger("app.graph.rag_graph")

_RETRIEVE_TOOL_NAME = "retrieve_blog_posts"
_LIST_TOOL_NAME = "list_blog_posts"
_DECLINE_TOOL_NAME = "decline_question"
_RETRIEVAL_TOOL_NAMES = {_RETRIEVE_TOOL_NAME, _LIST_TOOL_NAME}


class RetrieveToolInput(BaseModel):
    query: str = Field(description="独立、可检索的中文查询，保留专有名词和限定条件。")
    domain: Literal["mysql", "redis", "leetcode", "other", "unknown"] = Field(
        default="unknown",
        description="问题所属技术领域；不确定时使用 unknown。",
    )


class ListPostsToolInput(BaseModel):
    limit: int = Field(
        default=20,
        ge=1,
        le=50,
        description="最多返回的文章数量。",
    )


class DeclineToolInput(BaseModel):
    reason: str = Field(
        default="out_of_scope",
        description="out_of_scope 或 realtime。",
    )


def build_retriever_tool(policy: RetrievalPolicy) -> BaseTool:
    def retrieve(query: str, domain: str = "unknown") -> str:
        try:
            chunks = policy.retrieve(query, domain)
        except Exception as exc:
            logger.info("retrieval tool unavailable error=%s", type(exc).__name__)
            chunks = []
        return encode_chunks(chunks)

    return StructuredTool.from_function(
        func=retrieve,
        name=_RETRIEVE_TOOL_NAME,
        description=(
            "检索 RengeTTT 博客已发布文章。用于回答文章内容、事实、观点、代码和作者经历；"
            "凡是 mysql/redis/leetcode 等技术主题、代码、配置、学习笔记问题，以及用户要求基于"
            "博客/网站/文章/知识库回答的问题，都必须调用本工具检索，不要凭记忆直接回答；"
            "输入独立检索 query 和可选技术领域 domain。"
        ),
        args_schema=RetrieveToolInput,
    )


def build_list_tool(catalog: PostCatalog) -> BaseTool:
    def list_blog_posts(limit: int = 20) -> str:
        return encode_chunks(catalog.get(limit))

    return StructuredTool.from_function(
        func=list_blog_posts,
        name=_LIST_TOOL_NAME,
        description=(
            "列出 RengeTTT 博客已发布文章（标题、分类、摘要、URL）。"
            "当用户询问博客主要写什么、网站有哪些文章、文章列表或目录时调用；"
            "不要用向量检索去猜宽泛的文章列表问题。"
        ),
        args_schema=ListPostsToolInput,
    )


def build_decline_tool() -> BaseTool:
    def decline(reason: str = "out_of_scope") -> str:
        return "declined"

    return StructuredTool.from_function(
        func=decline,
        name=_DECLINE_TOOL_NAME,
        description=(
            "当用户询问实时信息（天气/新闻/股价等）或明显超出博客与助手范围时调用，"
            "表示应固定拒答而不进行检索。"
        ),
        args_schema=DeclineToolInput,
    )


def collect_contexts(messages: list) -> list[RetrievedChunk]:
    contexts: list[RetrievedChunk] = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            continue
        if getattr(message, "name", None) not in (None, *_RETRIEVAL_TOOL_NAMES):
            continue
        contexts = decode_chunks(str(message.content or "[]"))
        break
    return contexts


__all__ = [
    "_DECLINE_TOOL_NAME",
    "_LIST_TOOL_NAME",
    "_RETRIEVE_TOOL_NAME",
    "_RETRIEVAL_TOOL_NAMES",
    "DeclineToolInput",
    "ListPostsToolInput",
    "RetrieveToolInput",
    "build_decline_tool",
    "build_list_tool",
    "build_retriever_tool",
    "chunk_from_payload",
    "collect_contexts",
]
