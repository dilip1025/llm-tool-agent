"""Conversation memory with a token budget.

Long sessions are the main source of runaway token spend: every turn re-sends the
whole history. Before each model call the history is trimmed to the most recent
messages that fit ``max_tokens``, always starting on a human turn so a tool
result is never sent without the AI message that requested it.
"""
from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, trim_messages


def approx_tokens(messages: Sequence[BaseMessage]) -> int:
    total = 0
    for m in messages:
        content = m.content if isinstance(m.content, str) else json.dumps(m.content)
        total += 4 + len(content) // 4
        if isinstance(m, AIMessage) and m.tool_calls:
            total += len(json.dumps(m.tool_calls)) // 4
    return total


def trim_history(messages: list[BaseMessage], max_tokens: int) -> list[BaseMessage]:
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        token_counter=approx_tokens,
        strategy="last",
        start_on="human",
        include_system=False,
        allow_partial=False,
    )


class SessionStore:
    """Thread-safe in-memory session store. Swap for Redis in a multi-instance deployment."""

    def __init__(self, max_sessions: int = 10_000) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self.max_sessions = max_sessions

    def get_or_create(self, session_id: str | None) -> tuple[str, list[BaseMessage], threading.Lock]:
        with self._guard:
            sid = session_id or uuid.uuid4().hex
            if sid not in self._sessions:
                if len(self._sessions) >= self.max_sessions:
                    oldest = next(iter(self._sessions))
                    self._sessions.pop(oldest)
                    self._locks.pop(oldest)
                self._sessions[sid] = []
                self._locks[sid] = threading.Lock()
            return sid, self._sessions[sid], self._locks[sid]

    def get(self, session_id: str) -> list[BaseMessage] | None:
        return self._sessions.get(session_id)

    def delete(self, session_id: str) -> bool:
        with self._guard:
            self._locks.pop(session_id, None)
            return self._sessions.pop(session_id, None) is not None
