"""LLM provider selection: Gemini / OpenAI (if an API key exists), local Ollama, or an offline extractive fallback."""
from __future__ import annotations

import logging
import os
import re

import requests
from langchain_core.messages import AIMessage

from src.config import settings

log = logging.getLogger(__name__)


class ExtractiveLLM:
    """Offline fallback with no model: returns the most relevant sentences from the provided context.

    It keeps the app fully functional (and grounded) when neither an API key nor Ollama is available.
    """

    name = "extractive (no LLM)"
    generative = False

    def invoke(self, messages) -> AIMessage:  # pragma: no cover - thin wrapper
        text = messages if isinstance(messages, str) else messages[-1].content
        ctx = re.search(r"CONTEXT:\n(.*?)\n\nQUESTION:", text, re.S)
        q = re.search(r"QUESTION:\n(.*)", text, re.S)
        if not ctx or not q:
            return AIMessage(content=text)
        q_terms = set(re.findall(r"[a-z0-9]+", q.group(1).lower())) - {"the", "a", "is", "what", "how", "of", "to", "and", "for", "my", "do", "i"}
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", ctx.group(1)) if len(s.strip()) > 25]
        scored = sorted(
            ((len(q_terms & set(re.findall(r"[a-z0-9]+", s.lower()))), s) for s in sentences), reverse=True
        )
        best = [s for n, s in scored[:3] if n > 0]
        return AIMessage(content=" ".join(best) if best else "NOT_FOUND")


class _Wrapped:
    """Adds a ``name`` and ``generative`` flag to a LangChain chat model."""

    generative = True

    def __init__(self, model, name: str):
        self.model, self.name = model, name

    def invoke(self, messages):
        return self.model.invoke(messages)


def _ollama_ready() -> bool:
    try:
        r = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=2)
        names = [m["name"] for m in r.json().get("models", [])]
        return any(n == settings.ollama_model or n.split(":")[0] == settings.ollama_model.split(":")[0] for n in names)
    except Exception:
        return False


def get_llm(provider: str | None = None):
    provider = (provider or settings.llm_provider).lower()
    has_gemini = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    has_openai = bool(os.getenv("OPENAI_API_KEY"))

    if provider == "auto":
        provider = "gemini" if has_gemini else "openai" if has_openai else "ollama" if _ollama_ready() else "extractive"

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return _Wrapped(
            ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=settings.temperature, google_api_key=key),
            f"Gemini ({settings.gemini_model})",
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return _Wrapped(ChatOpenAI(model=settings.openai_model, temperature=settings.temperature), f"OpenAI ({settings.openai_model})")
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return _Wrapped(
            ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=settings.temperature),
            f"Ollama ({settings.ollama_model})",
        )
    return ExtractiveLLM()
