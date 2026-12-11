"""Embeddings + persistent local FAISS vector store with a staleness manifest."""
from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.chunking import split_documents
from src.config import settings
from src.loaders import load_documents

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def _fingerprint(folder: Path) -> str:
    """Hash of file names, sizes and mtimes plus chunking params; changes => re-index."""
    h = hashlib.sha256()
    h.update(f"v2|{settings.chunk_size}|{settings.chunk_overlap}|{settings.embedding_model}".encode())
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in settings.supported_extensions:
            st = p.stat()
            h.update(f"{p.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


def build_index(folder: Path | None = None) -> tuple[FAISS, list[Document]]:
    """Load -> chunk -> embed -> store in FAISS, then persist to disk."""
    folder = Path(folder or settings.docs_dir)
    docs = load_documents(folder)
    chunks = split_documents(docs)
    log.info("Embedding %d chunks from %d section(s)", len(chunks), len(docs))
    store = FAISS.from_documents(chunks, get_embeddings())
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(settings.index_dir))
    (settings.index_dir / "manifest.json").write_text(
        json.dumps({"fingerprint": _fingerprint(folder), "chunks": len(chunks)}), encoding="utf-8"
    )
    return store, chunks


def load_or_build_index(folder: Path | None = None, force: bool = False) -> tuple[FAISS, list[Document]]:
    folder = Path(folder or settings.docs_dir)
    manifest = settings.index_dir / "manifest.json"
    if not force and manifest.exists() and (settings.index_dir / "index.faiss").exists():
        try:
            if json.loads(manifest.read_text(encoding="utf-8")).get("fingerprint") == _fingerprint(folder):
                store = FAISS.load_local(
                    str(settings.index_dir), get_embeddings(), allow_dangerous_deserialization=True
                )  # safe: index is produced locally by this app
                chunks = list(store.docstore._dict.values())
                log.info("Loaded existing index (%d chunks)", len(chunks))
                return store, chunks
        except Exception as exc:
            log.warning("Existing index unusable (%s); rebuilding", exc)
    return build_index(folder)
