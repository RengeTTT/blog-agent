from __future__ import annotations

import langchain_openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.clients.agent_llm import (
    FakeAgentModel,
    GradeBatch,
    LangChainAgentModel,
    build_agent_model,
)
from app.clients.llm import FakeLLM
from app.core.config import Settings


class _FakeChatOpenAI:
    instances: list["_FakeChatOpenAI"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.tools = []
        self.schema = None
        self.invoked = []
        self.response = AIMessage(content="")
        self.__class__.instances.append(self)

    def bind_tools(self, tools, **kwargs):
        self.tools = list(tools)
        self.tool_choice = kwargs.get("tool_choice")
        return self

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.invoked.append(list(messages))
        return self.response


@pytest.fixture()
def fake_chat(monkeypatch):
    _FakeChatOpenAI.instances = []
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", _FakeChatOpenAI)
    return _FakeChatOpenAI


def _settings() -> Settings:
    return Settings(
        llm_provider="openai",
        llm_base_url="http://127.0.0.1:1/v1",
        llm_api_key="sk-test",
        llm_model="test-model",
        llm_timeout_seconds=60,
        router_model="",
        router_base_url="",
        router_api_key="",
        router_timeout_seconds=None,
    )


def test_langchain_agent_model_decide_binds_tools(fake_chat):
    model = LangChainAgentModel(_settings())
    fake = fake_chat.instances[0]
    fake.response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "retrieve_blog_posts",
                "args": {"query": "Redis AOF", "domain": "redis"},
                "id": "call-1",
                "type": "tool_call",
            }
        ],
    )
    tools = ["retrieve", "decline"]

    response = model.decide([HumanMessage(content="AOF")], tools)

    assert fake.kwargs["base_url"] == "http://127.0.0.1:1/v1"
    assert fake.kwargs["model"] == "test-model"
    assert fake.kwargs["temperature"] == 0
    assert fake.tools == tools
    assert response.tool_calls[0]["name"] == "retrieve_blog_posts"


def test_langchain_agent_model_grade_uses_structured_output(fake_chat):
    model = LangChainAgentModel(_settings())
    fake = fake_chat.instances[0]
    fake.response = GradeBatch(relevant=[True, False])
    contexts = [
        type("C", (), {"text": "redis", "title": "Redis", "section": "AOF"})(),
        type("C", (), {"text": "other", "title": "Other", "section": ""})(),
    ]

    result = model.grade("Redis 怎么持久化？", contexts)

    assert fake.schema is GradeBatch
    assert result == [True, False]
    assert "Redis 怎么持久化？" in str(fake.invoked[0][-1].content)


def test_langchain_agent_model_rewrite_returns_query(fake_chat):
    model = LangChainAgentModel(_settings())
    fake = fake_chat.instances[0]
    fake.response = AIMessage(content="Redis AOF 持久化")

    result = model.rewrite("那 AOF 呢", [type("H", (), {"role": "user", "content": "Redis 持久化"})()])

    assert result == "Redis AOF 持久化"


def test_fake_agent_model_and_builder():
    llm = FakeLLM()
    model = FakeAgentModel(llm)
    assert isinstance(build_agent_model(Settings(llm_provider="fake"), llm), FakeAgentModel)

    retrieve = model.decide(
        [SystemMessage(content="router"), HumanMessage(content="AOF")],
        [],
    )
    assert retrieve.tool_calls[0]["name"] == "retrieve_blog_posts"

    decline = model.decide(
        [SystemMessage(content="router"), HumanMessage(content="今天北京天气怎么样？")],
        [],
    )
    assert decline.tool_calls[0]["name"] == "decline_question"

    direct = model.decide(
        [SystemMessage(content="router"), HumanMessage(content="hello")],
        [],
    )
    assert direct.tool_calls == []


def test_router_model_settings_override_llm_settings(fake_chat):
    settings = Settings(
        llm_provider="openai",
        llm_base_url="http://llm/v1",
        llm_api_key="sk-llm",
        llm_model="gen-model",
        router_base_url="http://router/v1",
        router_api_key="sk-router",
        router_model="router-model",
        router_timeout_seconds=20,
    )
    LangChainAgentModel(settings)
    fake = fake_chat.instances[0]

    assert fake.kwargs["base_url"] == "http://router/v1"
    assert fake.kwargs["api_key"] == "sk-router"
    assert fake.kwargs["model"] == "router-model"
    assert fake.kwargs["timeout"] == 20
