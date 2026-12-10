"""RAG orchestration: condense -> hybrid retrieve -> rerank -> guard -> LLM(+memory) -> answer + sources."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.llm import get_llm
from src.memory import ConversationMemory
from src.prompts import ANSWER_PROMPT, CONDENSE_PROMPT, NOT_FOUND_MESSAGE, NOT_FOUND_TOKEN, SYSTEM_PROMPT
from src.retrieval import HybridRetriever, ScoredDoc, rerank, tokenize
from src.vectorstore import load_or_build_index

log = logging.getLogger(__name__)


@dataclass
class Source:
    file: str
    page: int | None
    score: float
    origin: str
    snippet: str


@dataclass
class RagAnswer:
    answer: str
    found: bool
    standalone_question: str
    sources: list[Source] = field(default_factory=list)
    candidates_considered: int = 0

    @property
    def source_files(self) -> list[str]:
        return list(dict.fromkeys(s.file for s in self.sources))


class RagPipeline:
    def __init__(self, force_reindex: bool = False, provider: str | None = None):
        store, chunks = load_or_build_index(force=force_reindex)
        self.retriever = HybridRetriever(store, chunks)
        self.llm = get_llm(provider)
        self.num_chunks = len(chunks)
        self.num_files = len({c.metadata["source"] for c in chunks})
        log.info("Pipeline ready: %d files, %d chunks, LLM=%s", self.num_files, self.num_chunks, self.llm.name)

    # -- steps -------------------------------------------------------------------------------
    def condense_question(self, question: str, memory: ConversationMemory) -> str:
        """Use chat memory to turn a follow-up ("what about carry-forward?") into a standalone query."""
        if len(memory) == 0:
            return question
        if not getattr(self.llm, "generative", False):
            prev = memory.last_user_question() or ""
            return f"{prev} {question}".strip()  # crude offline heuristic

        def stems(text: str) -> set[str]:
            return {t[:4] for t in tokenize(text)}  # 4-letter stems: "carry" ~ "carrying"

        own = stems(question)
        previous = set().union(*(stems(str(m.content)) for m in memory.messages if m.type == "human"))
        new = own - previous  # words that introduce a new subject, e.g. "sick"
        need = new or own
        # Question with its own keywords searches well as-is; bare follow-ups need the previous question.
        fallback = question if own else f"{memory.last_user_question() or ''} {question}".strip()
        try:
            out = self.llm.invoke(CONDENSE_PROMPT.format(history=memory.as_text(), question=question))
            rewritten = str(out.content).strip().strip('"').splitlines()[0].strip()
        except Exception as exc:
            log.warning("Question condensing failed (%s); using fallback", exc)
            return fallback
        # Guard against small models drifting: the rewrite must keep the user's own keywords.
        if not rewritten or (need and len(need & stems(rewritten)) * 2 < len(need)):
            log.info("Rejected rewrite %r for %r; using fallback", rewritten, question)
            return fallback
        return rewritten

    def retrieve(self, query: str) -> tuple[list[ScoredDoc], int]:
        candidates = self.retriever.search(query)
        top = rerank(query, candidates)
        # Hallucination guard: if even the best chunk is weak, treat the answer as not found.
        if not top or top[0].score < settings.min_rerank_score:
            relevant = []
        else:
            relevant = [c for c in top if c.score >= settings.support_min_score]
        log.info("query=%r candidates=%d kept=%d top_score=%.2f", query, len(candidates), len(relevant), top[0].score if top else float("nan"))
        return relevant, len(candidates)

    def _generate(self, standalone: str, original: str, contexts: list[ScoredDoc], memory: ConversationMemory) -> str:
        context = "\n\n".join(f"[{c.doc.metadata['source']}]\n{c.doc.page_content}" for c in contexts)
        messages = [SystemMessage(content=SYSTEM_PROMPT), *memory.messages,
                    HumanMessage(content=ANSWER_PROMPT.format(context=context, question=standalone))]
        return str(self.llm.invoke(messages).content).strip()

    # -- public API --------------------------------------------------------------------------
    def ask(self, question: str, memory: ConversationMemory) -> RagAnswer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        standalone = self.condense_question(question, memory)
        contexts, n_candidates = self.retrieve(standalone)

        if not contexts:  # nothing relevant -> do not even call the LLM
            answer = RagAnswer(NOT_FOUND_MESSAGE, False, standalone, [], n_candidates)
        else:
            text = self._generate(standalone, question, contexts, memory)
            if NOT_FOUND_TOKEN in text.upper().replace(" ", "_") and len(text) < 80:
                answer = RagAnswer(NOT_FOUND_MESSAGE, False, standalone, [], n_candidates)
            else:
                text = re.sub(rf"\s*{NOT_FOUND_TOKEN}\s*", " ", text).strip()
                sources = [
                    Source(c.doc.metadata["source"], c.doc.metadata.get("page"), c.score, c.origin, c.doc.page_content)
                    for c in contexts
                ]
                answer = RagAnswer(text, True, standalone, sources, n_candidates)

        memory.add_turn(question, answer.answer)
        return answer
