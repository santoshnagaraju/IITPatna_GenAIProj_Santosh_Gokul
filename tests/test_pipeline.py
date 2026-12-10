"""Smoke tests: run with `pytest -q` (uses the offline extractive LLM, no network after first model download)."""
import pytest

from src.memory import ConversationMemory
from src.pipeline import RagPipeline


@pytest.fixture(scope="module")
def pipe():
    return RagPipeline(provider="extractive")


def test_hybrid_finds_leave_policy(pipe):
    res = pipe.retriever.search("carry forward unused leave")
    assert res and res[0].doc.metadata["source"] == "Leave_Policy.pdf"


def test_answer_has_sources(pipe):
    a = pipe.ask("How many days of annual leave do employees get?", ConversationMemory())
    assert a.found and "Leave_Policy.pdf" in a.source_files


def test_not_found(pipe):
    a = pipe.ask("Who won the cricket world cup?", ConversationMemory())
    assert not a.found and a.sources == []


def test_memory_followup(pipe):
    m = ConversationMemory()
    pipe.ask("What is the leave policy?", m)
    a = pipe.ask("What about carry-forward?", m)
    assert "Leave_Policy.pdf" in a.source_files


def test_clear_memory():
    m = ConversationMemory()
    m.add_turn("a", "b")
    m.clear()
    assert len(m) == 0
