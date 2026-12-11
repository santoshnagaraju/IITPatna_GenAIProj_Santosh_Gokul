"""Two-stage retrieval.

Stage 1 - Hybrid search: FAISS vector retriever + BM25 keyword retriever, combined by LangChain's
          EnsembleRetriever (weighted Reciprocal Rank Fusion).
Stage 2 - Re-ranking: a cross-encoder reads (query, chunk) pairs together and re-scores the candidates.
          Implemented as a LangChain document compressor, the same interface used by ContextualCompressionRetriever.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Sequence

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import ConfigDict

from src.config import settings

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "what", "how", "do", "i", "my", "me",
    "can", "does", "it", "be", "with", "about", "also", "any", "which", "when", "where", "who", "why", "its", "if",
    "so", "tell", "please", "that", "this", "there", "s",
}


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stopwords (used by BM25 and the query-rewrite check)."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def build_hybrid_retriever(store: FAISS, chunks: list[Document]) -> EnsembleRetriever:
    vector = store.as_retriever(search_kwargs={"k": settings.vector_k})
    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize, k=settings.bm25_k)
    return EnsembleRetriever(
        retrievers=[vector, bm25],
        weights=[settings.vector_weight, settings.bm25_weight],
        id_key="chunk_id",
    )


@lru_cache(maxsize=1)
def get_cross_encoder() -> HuggingFaceCrossEncoder:
    return HuggingFaceCrossEncoder(model_name=settings.reranker_model)


class CrossEncoderReranker(BaseDocumentCompressor):
    """Re-scores documents with a cross-encoder and keeps the best ``top_n``.

    Unlike LangChain's built-in reranker it stores the score in ``metadata["rerank_score"]``,
    which the hallucination guard and the UI need.
    """

    model: HuggingFaceCrossEncoder
    top_n: int = 4
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def compress_documents(self, documents: Sequence[Document], query: str, callbacks=None) -> list[Document]:
        if not documents:
            return []
        scores = self.model.score([(query, d.page_content) for d in documents])
        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)[: self.top_n]
        return [
            Document(page_content=d.page_content, metadata={**d.metadata, "rerank_score": float(s)})
            for d, s in ranked
        ]


def build_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(model=get_cross_encoder(), top_n=settings.rerank_top_n)
