"""Chat-model backends selected by env var, all OpenAI-compatible.

LLM_BACKEND=llamacpp   (default) local llama-server; LLAMACPP_BASE_URL (default http://localhost:8080/v1)
LLM_BACKEND=openrouter OPENROUTER_API_KEY + OPENROUTER_MODEL (paid; opt-in only)
LLM_BACKEND=fake       deterministic offline model for tests/CI
Common: LLM_MAX_TOKENS (128), LLM_TIMEOUT_S (60), LLM_MAX_RETRIES (2)
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

OPENROUTER_URL = "https://openrouter.ai/api/v1"


class BackendConfigError(ValueError):
    pass


class EchoFirstOptionModel(GenericFakeChatModel):
    """Fake model: answers 'A. ...' citing [1]. Deterministic, no network."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGeneration, ChatResult

        text = str(messages[-1].content)
        m = re.search(r"^A\. (.+)$", text, re.M)
        answer = f"A. {m.group(1)} [1]" if m else "I cannot answer from the provided context."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])


def make_chat_model(env: Mapping[str, str] | None = None) -> tuple[BaseChatModel, str]:
    env = os.environ if env is None else env
    backend = env.get("LLM_BACKEND", "llamacpp").lower()
    max_tokens = int(env.get("LLM_MAX_TOKENS", "128"))
    timeout = float(env.get("LLM_TIMEOUT_S", "60"))
    retries = int(env.get("LLM_MAX_RETRIES", "2"))
    if backend == "fake":
        return EchoFirstOptionModel(messages=iter(())), "fake"

    from langchain_openai import ChatOpenAI

    if backend == "llamacpp":
        base = env.get("LLAMACPP_BASE_URL", "http://localhost:8080/v1")
        model = env.get("LLAMACPP_MODEL", "esg")
        # llama-server ignores the key unless started with --api-key; the client requires a value.
        key = env.get("LLAMACPP_API_KEY", "not-needed")
    elif backend == "openrouter":
        key = env.get("OPENROUTER_API_KEY")
        model = env.get("OPENROUTER_MODEL")
        if not key or not model:
            raise BackendConfigError("openrouter backend needs OPENROUTER_API_KEY and OPENROUTER_MODEL")
        base = OPENROUTER_URL
    else:
        raise BackendConfigError(f"unknown LLM_BACKEND {backend!r}; use llamacpp, openrouter or fake")
    llm = ChatOpenAI(
        model=model,
        base_url=base,
        api_key=key,
        temperature=0,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=retries,
    )
    return llm, f"{backend}:{model}"
