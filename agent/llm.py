"""Chat-model factory. Provider and model come from the environment:

    LLM_PROVIDER=openai     LLM_MODEL=gpt-4o-mini        OPENAI_API_KEY=...
    LLM_PROVIDER=anthropic  LLM_MODEL=claude-sonnet-5-5  ANTHROPIC_API_KEY=...

Any OpenAI-compatible server (vLLM, Ollama, LM Studio) works via OPENAI_BASE_URL.
"""
from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

DEFAULT_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-sonnet-5-5"}


def build_chat_model() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = os.getenv("LLM_MODEL", DEFAULT_MODELS.get(provider, ""))
    temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, max_tokens=1024)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, base_url=os.getenv("OPENAI_BASE_URL") or None)
    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}' (use openai or anthropic)")
