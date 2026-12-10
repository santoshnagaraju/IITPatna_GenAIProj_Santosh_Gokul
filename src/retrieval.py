"""Hybrid retrieval (FAISS vector + BM25 fused with Reciprocal Rank Fusion) and cross-encoder reranking."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.config import settings

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "what", "how", "do", "i", "my", "me", "can", "does", "it", "be", "with",
         "about", "also", "any", "which", "when", "where", "who", "why", "its", "if", "so", "tell", "please", "that", "this", "there", "s"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _key(doc: Document) -> int:
    return doc.metadata["chunk_id"]


@dataclass
class ScoredDoc:
    doc: Document
    score: float
    origin: str = ""  # which retriever(s) found it: vector, bm25, vector+bm25


class HybridRetriever:
    """Vector search + BM25 keyword search, fused with weighted Reciprocal Rank Fusion."""

    def __init__(self, vector_store, chunks: list[Document]):
        self.vs = vector_store
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])

    def vector_search(self, query: str, k: int | None = None) -> list[Document]:
        return self.vs.similarity_search(query, k=k or settings.vector_k)

    def bm25_search(self, query: str, k: int | None = None) -> list[Document]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: k or settings.bm25_k]
        return [self.chunks[i] for i in order if scores[i] > 0]

    def search(self, query: str) -> list[ScoredDoc]:
        vec = self.vector_search(query)
        kw = self.bm25_search(query)
        fused: dict[int, ScoredDoc] = {}
        for weight, label, results in (
            (settings.vector_weight, "vector", vec),
            (settings.bm25_weight, "bm25", kw),
        ):
            for rank, d in enumerate(results, start=1):
                s = weight / (settings.rrf_k + rank)
                if _key(d) in fused:
                    fused[_key(d)].score += s
                    fused[_key(d)].origin += f"+{label}"
                else:
                    fused[_key(d)] = ScoredDoc(d, s, label)
        return sorted(fused.values(), key=lambda x: x.score, reverse=True)


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.reranker_model)


def rerank(query: str, candidates: list[ScoredDoc], top_n: int | None = None) -> list[ScoredDoc]:
    """Re-score candidates with a cross-encoder (query, passage) model and keep the best."""
    if not candidates:
        return []
    scores = _cross_encoder().predict([(query, c.doc.page_content) for c in candidates])
    ranked = [ScoredDoc(c.doc, float(s), c.origin) for c, s in zip(candidates, scores)]
    ranked.sort(key=lambda x: x.score, reverse=True)
    return ranked[: top_n or settings.rerank_top_n]
