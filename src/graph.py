"""The RAG workflow as a LangGraph state graph.

    START → rewrite_query → retrieve → rerank
    rerank  ── relevant chunks ──→ generate → verify
    rerank  ── nothing relevant ─→ not_found
    verify  ── grounded ─────────→ save_turn → END
    verify  ── not grounded ─────→ not_found → save_turn → END

Conversation memory is LangGraph's checkpointer (MemorySaver): each chat session is a ``thread_id`` and
the ``messages`` list in the state is kept between turns.
"""
from __future__ import annotations

import logging
from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.citations import build_citations
from src.config import settings
from src.prompts import ANSWER_PROMPT, NOT_FOUND_MESSAGE, NOT_FOUND_TOKEN, REWRITE_PROMPT
from src.retrieval import CrossEncoderReranker, tokenize

log = logging.getLogger(__name__)


class RagState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]  # conversation memory (persisted per thread)
    question: str              # raw user question for this turn
    standalone_question: str   # after query rewriting
    candidates: list[Document]  # stage 1: hybrid search results
    documents: list[Document]   # stage 2: reranked, relevant chunks given to the LLM
    answer: str
    found: bool
    cited_chunk_ids: list[int]
    groundedness: float
    warnings: list[str]


def _stems(text: str) -> set[str]:
    return {t[:4] for t in tokenize(text)}  # 4-letter stems so "carry" matches "carrying"


def build_graph(llm: BaseChatModel, hybrid_retriever, reranker: CrossEncoderReranker):
    rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()
    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    def history(state: RagState) -> list[BaseMessage]:
        return state.get("messages", [])[-2 * settings.memory_turns:]

    # ---- nodes ---------------------------------------------------------------------------
    def rewrite_query(state: RagState) -> dict:
        """Query rewriting with memory. Also resets the per-turn fields kept by the checkpointer."""
        question = state["question"].strip()
        reset = {"candidates": [], "documents": [], "answer": "", "found": False,
                 "cited_chunk_ids": [], "groundedness": 0.0, "warnings": []}
        past = history(state)
        if not past:
            return {**reset, "standalone_question": question}

        rewritten = rewrite_chain.invoke({"history": past, "question": question}).strip().strip('"')
        rewritten = rewritten.splitlines()[0].strip() if rewritten else ""

        # Small local models sometimes drift to an earlier topic. The rewrite must keep at least half of
        # the words that are new in this question (e.g. "sick" in "And sick leave?").
        own = _stems(question)
        earlier = set().union(*(_stems(str(m.content)) for m in past if m.type == "human"))
        need = (own - earlier) or own
        if not rewritten or (need and len(need & _stems(rewritten)) * 2 < len(need)):
            last_user = next((str(m.content) for m in reversed(past) if m.type == "human"), "")
            log.info("Rejected rewrite %r for %r", rewritten, question)
            rewritten = question if own else f"{last_user} {question}"
        return {**reset, "standalone_question": rewritten}

    def retrieve(state: RagState) -> dict:
        """Stage 1: hybrid search (vector + BM25, fused by EnsembleRetriever)."""
        return {"candidates": hybrid_retriever.invoke(state["standalone_question"])}

    def rerank(state: RagState) -> dict:
        """Stage 2: cross-encoder reranking, then the relevance filter."""
        top = reranker.compress_documents(state["candidates"], state["standalone_question"])
        if not top or top[0].metadata["rerank_score"] < settings.min_rerank_score:
            return {"documents": []}  # hallucination guard 1: nothing relevant
        return {"documents": [d for d in top if d.metadata["rerank_score"] >= settings.support_min_score]}

    def generate(state: RagState) -> dict:
        context = "\n\n".join(f"[Source: {d.metadata['source']}]\n{d.page_content}" for d in state["documents"])
        answer = answer_chain.invoke(
            {"history": history(state), "context": context, "question": state["standalone_question"]}
        ).strip()
        return {"answer": answer}

    def verify(state: RagState) -> dict:
        """Citation engine + hallucination guard 2 (LLM said NOT_FOUND) and 3 (no sentence is grounded)."""
        answer = state["answer"]
        if NOT_FOUND_TOKEN in answer.upper().replace(" ", "_") and len(answer) < 80:
            return {"found": False}
        answer = answer.replace(NOT_FOUND_TOKEN, "").strip()
        report = build_citations(answer, state["documents"], state["standalone_question"])
        if report.groundedness == 0:
            return {"found": False}
        return {"answer": answer, "found": True, "cited_chunk_ids": report.cited_chunk_ids,
                "groundedness": report.groundedness, "warnings": report.warnings}

    def not_found(state: RagState) -> dict:
        return {"answer": NOT_FOUND_MESSAGE, "found": False, "cited_chunk_ids": [], "warnings": []}

    def save_turn(state: RagState) -> dict:
        """Write this turn into conversation memory."""
        return {"messages": [HumanMessage(content=state["question"]), AIMessage(content=state["answer"])]}

    # ---- routing -------------------------------------------------------------------------
    def route_after_rerank(state: RagState) -> Literal["generate", "not_found"]:
        return "generate" if state["documents"] else "not_found"

    def route_after_verify(state: RagState) -> Literal["save_turn", "not_found"]:
        return "save_turn" if state["found"] else "not_found"

    g = StateGraph(RagState)
    for name, fn in [("rewrite_query", rewrite_query), ("retrieve", retrieve), ("rerank", rerank),
                     ("generate", generate), ("verify", verify), ("not_found", not_found),
                     ("save_turn", save_turn)]:
        g.add_node(name, fn)
    g.add_edge(START, "rewrite_query")
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_conditional_edges("rerank", route_after_rerank)
    g.add_edge("generate", "verify")
    g.add_conditional_edges("verify", route_after_verify)
    g.add_edge("not_found", "save_turn")
    g.add_edge("save_turn", END)
    return g.compile(checkpointer=MemorySaver())
