"""Chat model factory: local Ollama by default; OpenAI or Gemini only if the user has an API key."""
from __future__ import annotations

import os

import requests
from langchain_core.language_models import BaseChatModel

from src.config import settings


class LLMUnavailableError(RuntimeError):
    pass


def _ollama_has_model() -> bool:
    try:
        tags = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=3).json()
    except Exception:
        return False
    wanted = settings.ollama_model
    return any(m["name"] in (wanted, f"{wanted}:latest") for m in tags.get("models", []))


def resolve_provider(provider: str | None = None) -> str:
    provider = (provider or settings.llm_provider).lower()
    if provider != "auto":
        return provider
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return "ollama"


def get_llm(provider: str | None = None) -> tuple[BaseChatModel, str]:
    """Return (chat model, display name)."""
    provider = resolve_provider(provider)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.openai_model, temperature=settings.temperature,
                          timeout=settings.llm_timeout), f"OpenAI {settings.openai_model}"
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=settings.temperature,
                                      google_api_key=key), f"Gemini {settings.gemini_model}"
    if provider == "ollama":
        if not _ollama_has_model():
            raise LLMUnavailableError(
                f"Ollama is not running or the model '{settings.ollama_model}' is missing. "
                f"Start Ollama and run: ollama pull {settings.ollama_model}"
            )
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url,
                          temperature=settings.temperature,
                          client_kwargs={"timeout": settings.llm_timeout}), f"Ollama {settings.ollama_model} (local)"
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use auto, ollama, openai or gemini.")
