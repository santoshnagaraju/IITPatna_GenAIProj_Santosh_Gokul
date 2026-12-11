"""Data ingestion with LangChain document loaders (PDF, DOCX, TXT, MD)."""
from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from src.config import settings

log = logging.getLogger(__name__)

LOADERS = {
    ".pdf": PyPDFLoader,                                     # one Document per page, keeps page number
    ".docx": Docx2txtLoader,
    ".txt": lambda p: TextLoader(p, encoding="utf-8"),
    ".md": lambda p: TextLoader(p, encoding="utf-8"),
}


def load_documents(folder: Path | None = None) -> list[Document]:
    """Load every supported file in ``folder``. Unreadable files are logged and skipped."""
    folder = Path(folder or settings.docs_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Documents folder not found: {folder}")

    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        ext = path.suffix.lower()
        if not path.is_file() or ext not in LOADERS:
            continue
        try:
            loaded = [d for d in LOADERS[ext](str(path)).load() if d.page_content.strip()]
        except Exception as exc:  # a corrupt or encrypted file must not stop ingestion
            log.error("Skipping %s: %s", path.name, exc)
            continue
        for d in loaded:
            page = d.metadata.get("page")
            d.metadata = {"source": path.name, "page": page + 1 if isinstance(page, int) else None}
        log.info("Loaded %s (%d section(s))", path.name, len(loaded))
        docs.extend(loaded)

    if not docs:
        raise ValueError(f"No readable documents ({', '.join(settings.supported_extensions)}) in {folder}")
    return docs
