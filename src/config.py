"""Central configuration. Values can be overridden through environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # Paths
    docs_dir: Path = Path(os.getenv("DOCS_DIR", ROOT / "data" / "docs"))
    index_dir: Path = Path(os.getenv("INDEX_DIR", ROOT / "data" / "index"))

    # Chunking
    chunk_size: int = _i("CHUNK_SIZE", 500)
    chunk_overlap: int = _i("CHUNK_OVERLAP", 80)

    # Models
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # LLM: auto | ollama | gemini | openai | extractive
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").lower()
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    temperature: float = _f("LLM_TEMPERATURE", 0.0)

    # Retrieval
    vector_k: int = _i("VECTOR_K", 8)
    bm25_k: int = _i("BM25_K", 8)
    rrf_k: int = _i("RRF_K", 60)
    vector_weight: float = _f("VECTOR_WEIGHT", 1.0)
    bm25_weight: float = _f("BM25_WEIGHT", 1.0)
    rerank_top_n: int = _i("RERANK_TOP_N", 4)
    # Cross-encoder logit below which a chunk is considered irrelevant (hallucination guard).
    min_rerank_score: float = _f("MIN_RERANK_SCORE", -4.0)
    # Once the best chunk passes the guard above, supporting chunks are kept down to this score.
    support_min_score: float = _f("SUPPORT_MIN_SCORE", -6.0)

    # Memory: number of past user/assistant turns kept in the prompt
    memory_turns: int = _i("MEMORY_TURNS", 6)

    supported_extensions: tuple[str, ...] = field(default=(".pdf", ".docx", ".txt", ".md"))


settings = Settings()
