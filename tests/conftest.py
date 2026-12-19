import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.store import SupportStore  # noqa: E402
from agent.tools import build_tools  # noqa: E402


class ScriptedChatModel(BaseChatModel):
    """Deterministic stand-in for an LLM: replays scripted AIMessages and records what it was sent."""

    responses: list[AIMessage] = Field(default_factory=list)
    received: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.received.append(list(messages))
        msg = self.responses.pop(0) if self.responses else AIMessage("(script exhausted)")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def tool_call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


@pytest.fixture()
def store() -> SupportStore:
    s = SupportStore(today=date(2026, 6, 15))
    s.seed_demo_data()
    return s


@pytest.fixture()
def tools(store):
    return {t.name: t for t in build_tools(store)}
