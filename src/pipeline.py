"""Public entry point: builds the index, retrievers, LLM and LangGraph workflow, and answers questions.

Also measures latency per pipeline stage (monitoring) by streaming the graph's node updates.
"""
from __future__ import annotations

import logging
import time

from pydantic import BaseModel, Field

from src.graph import build_graph
from src.llm import get_llm
from src.retrieval import build_hybrid_retriever, build_reranker
from src.vectorstore import load_or_build_index

log = logging.getLogger(__name__)


class Passage(BaseModel):
    file: str
    page: int | None = None
    rerank_score: float
    cited: bool
    text: str


class RagAnswer(BaseModel):
    """Structured response returned to the UI, the demo script and the evaluator."""

    question: str
    standalone_question: str
    answer: str
    found: bool
    sources: list[str] = Field(default_factory=list, description="Cited files, best first")
    passages: list[Passage] = Field(default_factory=list, description="Reranked chunks given to the LLM")
    candidates: int = 0
    groundedness: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    latency: dict[str, float] = Field(default_factory=dict, description="Seconds per graph node")

    @property
    def total_seconds(self) -> float:
        return round(sum(self.latency.values()), 2)


class RagAssistant:
    def __init__(self, force_reindex: bool = False, provider: str | None = None):
        store, chunks = load_or_build_index(force=force_reindex)
        self.llm, self.llm_name = get_llm(provider)
        self.graph = build_graph(self.llm, build_hybrid_retriever(store, chunks), build_reranker())
        self.num_chunks = len(chunks)
        self.num_files = len({c.metadata["source"] for c in chunks})
        log.info("Assistant ready: %d files, %d chunks, LLM=%s", self.num_files, self.num_chunks, self.llm_name)

    def ask(self, question: str, thread_id: str) -> RagAnswer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        config = {"configurable": {"thread_id": thread_id}}

        latency: dict[str, float] = {}
        last = time.perf_counter()
        for update in self.graph.stream({"question": question}, config, stream_mode="updates"):
            now = time.perf_counter()
            for node in update:
                latency[node] = round(now - last, 3)
            last = now

        s = self.graph.get_state(config).values
        cited = s.get("cited_chunk_ids", [])
        passages = [
            Passage(file=d.metadata["source"], page=d.metadata.get("page"),
                    rerank_score=round(d.metadata["rerank_score"], 2),
                    cited=d.metadata["chunk_id"] in cited, text=d.page_content)
            for d in s.get("documents", [])
        ]
        by_id = {d.metadata["chunk_id"]: d.metadata["source"] for d in s.get("documents", [])}
        sources = list(dict.fromkeys(by_id[c] for c in cited if c in by_id))
        result = RagAnswer(
            question=question, standalone_question=s.get("standalone_question", question),
            answer=s["answer"], found=s["found"], sources=sources if s["found"] else [],
            passages=passages, candidates=len(s.get("candidates", [])),
            groundedness=s.get("groundedness", 0.0), warnings=s.get("warnings", []), latency=latency,
        )
        log.info("q=%r found=%s sources=%s total=%.2fs", question, result.found, result.sources, result.total_seconds)
        return result

    def history(self, thread_id: str):
        return self.graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", [])
