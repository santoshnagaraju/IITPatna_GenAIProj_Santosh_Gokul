"""Citation engine + post-generation hallucination guard.

For every sentence of the generated answer we find the retrieved chunk that supports it best
(cosine similarity of sentence embeddings). Only chunks that actually support a sentence are cited.
Numbers in the answer (days, amounts, limits) must also appear in the retrieved chunks.
All checks run in code, so they do not depend on the LLM judging itself.
"""
from __future__ import annotations

import re

import numpy as np
from langchain_core.documents import Document
from pydantic import BaseModel

from src.config import settings
from src.vectorstore import get_embeddings

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


class SentenceSupport(BaseModel):
    sentence: str
    source: str | None
    similarity: float
    supported: bool


class CitationReport(BaseModel):
    cited_chunk_ids: list[int]
    sentences: list[SentenceSupport]
    groundedness: float  # share of answer sentences supported by a retrieved chunk (0..1)
    unsupported_numbers: list[str]

    @property
    def warnings(self) -> list[str]:
        out = []
        if self.unsupported_numbers:
            out.append(f"Numbers not found in the sources: {', '.join(self.unsupported_numbers)}")
        if self.groundedness < 1:
            n = sum(not s.supported for s in self.sentences)
            out.append(f"{n} statement(s) could not be matched to a source passage.")
        return out


def _sentences(text: str) -> list[str]:
    parts = [p.strip(" -*•\t") for p in _SENTENCE.split(text)]
    parts = [p for p in parts if p and not p.endswith(":")]
    return parts or [text.strip()]


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def build_citations(answer: str, docs: list[Document], question: str = "") -> CitationReport:
    sentences = _sentences(answer)
    emb = get_embeddings()  # normalized vectors, so dot product = cosine similarity
    # A very short answer ("INR 9,000.") has little meaning alone, so it is matched together with the question.
    to_embed = [f"{question} {s}" if len(s.split()) < 6 and question else s for s in sentences]
    # Compare against each whole chunk AND each sentence inside the chunks: a chunk that mixes several
    # topics (e.g. an FAQ) matches poorly as a whole, but its relevant sentence matches well.
    units, owner = [], []
    for j, d in enumerate(docs):
        for text in [d.page_content, *_sentences(d.page_content)]:
            units.append(text)
            owner.append(j)
    s_vecs = np.array(emb.embed_documents(to_embed))
    u_vecs = np.array(emb.embed_documents(units))
    sims = s_vecs @ u_vecs.T

    support, cited = [], []
    for i, sentence in enumerate(sentences):
        best = int(sims[i].argmax())
        j, score = owner[best], float(sims[i, best])
        ok = score >= settings.citation_min_similarity
        support.append(SentenceSupport(sentence=sentence, source=docs[j].metadata["source"] if ok else None,
                                       similarity=round(score, 3), supported=ok))
        if ok and docs[j].metadata["chunk_id"] not in cited:
            cited.append(docs[j].metadata["chunk_id"])

    context_numbers = set().union(*(_numbers(d.page_content) for d in docs))
    unsupported = sorted(_numbers(answer) - context_numbers)
    groundedness = sum(s.supported for s in support) / len(support)
    return CitationReport(cited_chunk_ids=cited, sentences=support, groundedness=round(groundedness, 2),
                          unsupported_numbers=unsupported)
