"""Lazy LLM & Long-Term Memory initialization for BioProAgent.

Deferring `ChatOpenAI` and `mem0` construction until first invocation guarantees that
importing `main_evaluate` or running offline tests/verifiers never crashes when API keys
have not been configured yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from config import settings


@dataclass
class _ChatModelConfig:
    model_attr: str
    temperature: float = 0.0
    max_tokens_cap: Optional[int] = None


class _LazyChatLLM:
    """Transparent lazy proxy around `langchain_openai.ChatOpenAI`."""

    def __init__(self, cfg: _ChatModelConfig):
        self._cfg = cfg
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from langchain_openai import ChatOpenAI

            model_name = getattr(settings, self._cfg.model_attr, None) or settings.MODEL_NAME
            api_key = settings.MODEL_API_KEY or "EMPTY"
            max_toks = settings.MODEL_MAX_TOKENS
            if self._cfg.max_tokens_cap is not None:
                max_toks = min(max_toks, self._cfg.max_tokens_cap)

            kwargs: dict[str, Any] = {
                "model": model_name,
                "api_key": api_key,
                "temperature": self._cfg.temperature,
                "max_tokens": max_toks,
            }
            if settings.MODEL_BASE_URL:
                kwargs["base_url"] = settings.MODEL_BASE_URL
            self._client = ChatOpenAI(**kwargs)
        return self._client

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_client().invoke(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_client(), name)


fast_llm = _LazyChatLLM(
    _ChatModelConfig(
        model_attr="FAST_MODEL_NAME",
        temperature=0.0,
        max_tokens_cap=2000,
    )
)

general_llm = _LazyChatLLM(
    _ChatModelConfig(
        model_attr="GENERAL_MODEL_NAME",
        temperature=settings.MODEL_TEMPERATURE,
    )
)

quality_llm = _LazyChatLLM(
    _ChatModelConfig(
        model_attr="QUALITY_MODEL_NAME",
        temperature=0.1,
    )
)

long_context_llm = _LazyChatLLM(
    _ChatModelConfig(
        model_attr="LONG_CONTEXT_MODEL_NAME",
        temperature=0.0,
    )
)


class _NoopMemory:
    def add(self, *args: Any, **kwargs: Any) -> None:
        return None

    def search(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []


class _LazyMemory:
    """Optional `mem0` wrapper that falls back cleanly to `_NoopMemory` if unconfigured or uninstalled."""

    def __init__(self) -> None:
        self._backend: Any = None

    def _get_backend(self) -> Any:
        if self._backend is not None:
            return self._backend
        if not settings.MODEL_API_KEY:
            self._backend = _NoopMemory()
            return self._backend
        try:
            from mem0 import Memory

            self._backend = Memory.from_config(
                {
                    "llm": {
                        "provider": "openai",
                        "config": {
                            "model": settings.MEMORY_MODEL_NAME,
                            "api_key": settings.MODEL_API_KEY,
                            "base_url": settings.MODEL_BASE_URL or None,
                        },
                    }
                }
            )
        except Exception:
            self._backend = _NoopMemory()
        return self._backend

    def add(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_backend().add(*args, **kwargs)

    def search(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_backend().search(*args, **kwargs)


mem = _LazyMemory()
