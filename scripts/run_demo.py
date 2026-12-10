"""Run a scripted multi-turn demo from the command line and save the transcript to sample_output/.

Usage:  python scripts/run_demo.py [--reindex] [--provider ollama|gemini|openai|extractive]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.memory import ConversationMemory  # noqa: E402
from src.pipeline import RagPipeline  # noqa: E402

CONVERSATIONS = {
    "Conversation 1 - follow-up using memory": [
        "What is the leave policy?",
        "What about carry-forward?",
        "And sick leave?",
    ],
    "Conversation 2 - different documents": [
        "How do I reset my VPN password?",
        "What is the hotel limit for metro cities?",
        "How many days do I have to submit an expense claim?",
        "What is the notice period after confirmation?",
    ],
    "Conversation 3 - hallucination handling (not in documents)": [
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

    pipe = RagPipeline(force_reindex=args.reindex, provider=args.provider)
    lines = [f"# Sample output\n\nLLM: {pipe.llm.name} | files: {pipe.num_files} | chunks: {pipe.num_chunks}\n"]
    for title, questions in CONVERSATIONS.items():
        memory = ConversationMemory()
        lines.append(f"\n## {title}\n")
        for q in questions:
            a = pipe.ask(q, memory)
            block = [f"**User:** {q}", f"*(retrieval query: {a.standalone_question})*", f"**AI:** {a.answer}"]
            if a.found:
                block.append("Sources:\n" + "\n".join(f"- {f}" for f in a.source_files))
            else:
                block.append("Sources: none (information not found)")
            lines.append("\n\n".join(block) + "\n")
    text = "\n".join(lines)
    print(text)
    out = ROOT / "sample_output"
    out.mkdir(exist_ok=True)
    (out / "demo_transcript.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
