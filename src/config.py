"""Central configuration. Every value can be overridden with an environment variable or a .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _quiet_local_models() -> None:
    """Once the Hugging Face models are downloaded, run fully offline and without progress-bar noise."""
    cache = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    needed = ["models--sentence-transformers--all-MiniLM-L6-v2", "models--cross-encoder--ms-marco-MiniLM-L-6-v2"]
    if all((cache / n).exists() for n in needed):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


_quiet_local_models()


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

    # Local Hugging Face models (free, run on CPU)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # LLM provider: auto | ollama | openai | gemini   (auto = API key if present, else local Ollama)
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").lower()
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    temperature: float = _f("LLM_TEMPERATURE", 0.0)
    llm_timeout: int = _i("LLM_TIMEOUT", 120)

    # Stage 1 - hybrid retrieval (EnsembleRetriever = weighted Reciprocal Rank Fusion)
    vector_k: int = _i("VECTOR_K", 8)
    bm25_k: int = _i("BM25_K", 8)
    vector_weight: float = _f("VECTOR_WEIGHT", 0.5)
    bm25_weight: float = _f("BM25_WEIGHT", 0.5)

    # Stage 2 - cross-encoder reranking
    rerank_top_n: int = _i("RERANK_TOP_N", 4)
    # Hallucination guard 1: the best chunk must reach this score, otherwise "not found" (LLM is not called).
    min_rerank_score: float = _f("MIN_RERANK_SCORE", -4.0)
    # Supporting chunks are kept down to this score once the best chunk passed the guard.
    support_min_score: float = _f("SUPPORT_MIN_SCORE", -6.0)

    # Citation engine: an answer sentence is "supported" by a chunk at or above this cosine similarity.
    citation_min_similarity: float = _f("CITATION_MIN_SIMILARITY", 0.45)

    # Memory: number of past user/assistant turns given to the LLM
    memory_turns: int = _i("MEMORY_TURNS", 6)

    supported_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")


settings = Settings()
