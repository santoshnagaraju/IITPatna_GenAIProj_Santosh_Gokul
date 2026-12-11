"""Pipeline tests. Needs Ollama running with the model pulled (see README).   Run: pytest -q"""
import uuid

import pytest
from langchain_core.documents import Document

from src.citations import build_citations
from src.pipeline import RagAssistant


@pytest.fixture(scope="module")
def bot():
    return RagAssistant()


def ask(bot, *questions):
    thread = str(uuid.uuid4())
    return [bot.ask(q, thread) for q in questions][-1]


def test_hybrid_and_rerank_find_leave_policy(bot):
    a = ask(bot, "How many days can be carried forward?")
    assert a.passages and a.passages[0].file == "Leave_Policy.pdf"
    assert a.candidates >= len(a.passages)


def test_answer_is_grounded_and_cited(bot):
    a = ask(bot, "How many days of annual leave do employees get?")
    assert a.found and a.sources == ["Leave_Policy.pdf"] and "24" in a.answer


def test_memory_resolves_follow_up(bot):
    a = ask(bot, "What is the leave policy?", "What about carry-forward?")
    assert a.found and "Leave_Policy.pdf" in a.sources and "10" in a.answer


def test_out_of_scope_is_not_found(bot):
    a = ask(bot, "Who won the cricket world cup?")
    assert not a.found and a.sources == []


def test_new_thread_has_no_memory(bot):
    thread = str(uuid.uuid4())
    bot.ask("What is the leave policy?", thread)
    assert len(bot.history(thread)) == 2
    assert bot.history(str(uuid.uuid4())) == []


def test_citation_guard_flags_invented_facts():
    docs = [Document(page_content="Employees receive 24 days of paid annual leave per calendar year.",
                     metadata={"source": "Leave_Policy.pdf", "chunk_id": 0})]
    ok = build_citations("Employees get 24 days of paid annual leave.", docs)
    assert ok.groundedness == 1 and ok.unsupported_numbers == []
    bad = build_citations("Employees get 45 days of leave. The cafeteria serves pizza on Mondays.", docs)
    assert "45" in bad.unsupported_numbers and bad.groundedness < 1
