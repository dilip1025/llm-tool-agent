"""FastAPI service for the support agent.

Run:  uvicorn agent.api:app --reload      (needs an LLM key, see agent/llm.py)
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from . import __version__
from .memory import SessionStore
from .runner import AgentRunner
from .store import SupportStore
from .tools import build_tools

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(None, max_length=64)


def create_app(llm_factory: Callable[[], BaseChatModel] | None = None, store: SupportStore | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if llm_factory is None:
            from .llm import build_chat_model

            llm = build_chat_model()
        else:
            llm = llm_factory()
        support = store or SupportStore()
        if store is None:
            support.seed_demo_data()
        app.state.store = support
        app.state.runner = AgentRunner(llm, build_tools(support))
        app.state.sessions = SessionStore()
        yield

    app = FastAPI(title="LLM Tool Agent", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/tools")
    def tools(request: Request) -> list[dict]:
        return [{"name": t.name, "description": t.description} for t in request.app.state.runner.tools.values()]

    @app.post("/chat")
    def chat(body: ChatRequest, request: Request) -> dict:
        sid, history, lock = request.app.state.sessions.get_or_create(body.session_id)
        start = time.perf_counter()
        with lock:  # one turn at a time per session keeps history consistent
            result = request.app.state.runner.run(history, body.message)
        return {"session_id": sid, **asdict(result), "latency_ms": round((time.perf_counter() - start) * 1000, 1)}

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str, request: Request) -> list[dict]:
        history = request.app.state.sessions.get(session_id)
        if history is None:
            raise HTTPException(404, "session not found")
        return [{"type": m.type, "content": m.content} for m in history]

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str, request: Request) -> dict:
        if not request.app.state.sessions.delete(session_id):
            raise HTTPException(404, "session not found")
        return {"deleted": session_id}

    @app.get("/tickets")
    def tickets(request: Request) -> list[dict]:
        return request.app.state.store.tickets()

    return app


app = create_app()
