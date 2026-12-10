"""Document loading: PDF, DOCX, TXT, MD from a local folder."""
from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document

from src.config import settings

log = logging.getLogger(__name__)


def _load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"page": i}))
    return docs


def _load_docx(path: Path) -> list[Document]:
    from docx import Document as DocxDocument

    d = DocxDocument(str(path))
    text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
    return [Document(page_content=text, metadata={})] if text.strip() else []


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [Document(page_content=text, metadata={})] if text else []


_LOADERS = {".pdf": _load_pdf, ".docx": _load_docx, ".txt": _load_text, ".md": _load_text}


def load_documents(folder: Path | None = None) -> list[Document]:
    """Load every supported file in ``folder``. Unreadable files are logged and skipped."""
    folder = Path(folder or settings.docs_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Documents folder not found: {folder}")

    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in settings.supported_extensions or not path.is_file():
            continue
        try:
            loaded = _LOADERS[path.suffix.lower()](path)
        except Exception as exc:  # corrupt/encrypted file should not break ingestion
            log.error("Skipping %s: %s", path.name, exc)
            continue
        for d in loaded:
            d.metadata.update({"source": path.name, "path": str(path)})
        log.info("Loaded %s (%d section(s))", path.name, len(loaded))
        docs.extend(loaded)

    if not docs:
        raise ValueError(f"No readable documents ({', '.join(settings.supported_extensions)}) in {folder}")
    return docs
