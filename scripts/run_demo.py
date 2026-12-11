"""Scripted multi-turn demo. Prints the conversations and saves them to sample_output/demo_transcript.md.

Usage:  python scripts/run_demo.py [--reindex] [--provider ollama|openai|gemini]
"""
from __future__ import annotations

import argparse
import logging
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.pipeline import RagAssistant  # noqa: E402

CONVERSATIONS = {
    "Conversation 1 - follow-up questions using memory": [
        "What is the leave policy?",
        "What about carry-forward?",
        "And sick leave?",
    ],
    "Conversation 2 - questions answered from different documents": [
        "How do I reset my VPN password?",
        "What is the hotel limit for metro cities?",
        "How many days do I have to submit an expense claim?",
        "What is the notice period after confirmation?",
    ],
    "Conversation 3 - hallucination handling (not in the documents)": [
        "Who won the cricket world cup?",
        "What is the company's policy on pet insurance?",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reindex", action="store_true")
    ap.add_argument("--provider", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    bot = RagAssistant(force_reindex=args.reindex, provider=args.provider)
    lines = [f"# Sample output - demo transcript\n\nLLM: {bot.llm_name} | documents: {bot.num_files} | "
             f"chunks: {bot.num_chunks}\n"]
    for title, questions in CONVERSATIONS.items():
        thread = str(uuid.uuid4())  # one memory thread per conversation
        lines.append(f"\n## {title}\n")
        for q in questions:
            a = bot.ask(q, thread)
            block = [f"**User:** {q}",
                     f"*retrieval query: {a.standalone_question} | candidates: {a.candidates} → "
                     f"reranked: {len(a.passages)} | groundedness: {a.groundedness:.0%} | "
                     f"time: {a.total_seconds}s*",
                     f"**AI:** {a.answer}"]
            block.append("Sources:\n" + "\n".join(f"- {f}" for f in a.sources) if a.found
                         else "Sources: none (information not found)")
            if a.warnings:
                block.append("Warnings: " + "; ".join(a.warnings))
            lines.append("\n\n".join(block) + "\n")
    text = "\n".join(lines)
    print(text)
    out = ROOT / "sample_output"
    out.mkdir(exist_ok=True)
    (out / "demo_transcript.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
