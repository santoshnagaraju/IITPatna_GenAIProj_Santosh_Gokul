"""Evaluate the assistant on a golden question set and write sample_output/evaluation_report.md.

Always computed (no extra LLM calls):
  retrieval hit rate, citation accuracy, answer keyword accuracy, not-found accuracy, latency per stage.
Optional with --ragas (RAGAS framework, uses the same LLM as judge; slow on a local model):
  faithfulness, context recall.

Usage:  python scripts/evaluate.py [--ragas] [--provider ollama|openai|gemini]
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.pipeline import RagAnswer, RagAssistant  # noqa: E402

GOLDEN = ROOT / "data" / "eval" / "golden_set.json"
OUT = ROOT / "sample_output"


def _norm(text: str) -> str:
    return text.lower().replace(",", "")


def run_questions(bot: RagAssistant, cases: list[dict]) -> list[tuple[dict, RagAnswer]]:
    results = []
    for case in cases:
        thread = str(uuid.uuid4())
        for earlier in case.get("history", []):  # multi-turn cases: ask the earlier questions first
            bot.ask(earlier, thread)
        results.append((case, bot.ask(case["question"], thread)))
        print(".", end="", flush=True)
    print()
    return results


def custom_metrics(results: list[tuple[dict, RagAnswer]]) -> tuple[dict, list[dict]]:
    rows = []
    for case, a in results:
        in_scope = case["source"] is not None
        row = {"question": case["question"], "answer": a.answer, "sources": a.sources, "found": a.found,
               "seconds": a.total_seconds}
        if in_scope:
            row["retrieval_hit"] = case["source"] in {p.file for p in a.passages}
            row["citation_ok"] = a.found and a.sources[:1] == [case["source"]]
            row["answer_ok"] = a.found and all(_norm(k) in _norm(a.answer) for k in case["keywords"])
        else:
            row["not_found_ok"] = not a.found
        rows.append(row)

    def rate(key: str) -> float:
        vals = [r[key] for r in rows if key in r]
        return round(sum(vals) / len(vals), 3) if vals else float("nan")

    stages: dict[str, list[float]] = {}
    for _, a in results:
        for node, sec in a.latency.items():
            stages.setdefault(node, []).append(sec)
    totals = sorted(a.total_seconds for _, a in results)
    summary = {
        "questions": len(rows),
        "retrieval_hit_rate": rate("retrieval_hit"),
        "citation_accuracy": rate("citation_ok"),
        "answer_accuracy": rate("answer_ok"),
        "not_found_accuracy": rate("not_found_ok"),
        "latency_avg_s": round(statistics.mean(totals), 2),
        "latency_p95_s": round(totals[max(0, int(len(totals) * 0.95) - 1)], 2),
        "latency_by_stage_avg_s": {k: round(statistics.mean(v), 3) for k, v in stages.items()},
    }
    return summary, rows


def ragas_metrics(bot: RagAssistant, results: list[tuple[dict, RagAnswer]]) -> dict:
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall

    samples = [
        {"user_input": a.standalone_question, "response": a.answer,
         "retrieved_contexts": [p.text for p in a.passages], "reference": case["reference"]}
        for case, a in results if case["source"] is not None and a.found
    ]
    judge = LangchainLLMWrapper(bot.llm)
    result = evaluate(EvaluationDataset.from_list(samples), metrics=[Faithfulness(), LLMContextRecall()],
                      llm=judge, run_config=RunConfig(timeout=300, max_workers=1), show_progress=True)
    df = result.to_pandas()
    scores = {m: round(float(df[m].mean(skipna=True)), 3) for m in ("faithfulness", "context_recall") if m in df}
    # A small judge model sometimes times out or returns invalid JSON; RAGAS skips those samples.
    scores["judged"] = f"{int(df[list(scores)].notna().sum().sum())}/{len(df) * len(scores)}"
    return scores


def write_report(bot: RagAssistant, summary: dict, rows: list[dict], ragas: dict | None) -> str:
    lines = ["# Evaluation report", "",
             f"LLM: {bot.llm_name} | documents: {bot.num_files} | chunks: {bot.num_chunks} | "
             f"golden questions: {summary['questions']}", "",
             "| Metric | Value |", "|---|---|"]
    for k in ("retrieval_hit_rate", "citation_accuracy", "answer_accuracy", "not_found_accuracy"):
        lines.append(f"| {k} | {summary[k]:.0%} |")
    lines += [f"| latency_avg | {summary['latency_avg_s']} s |", f"| latency_p95 | {summary['latency_p95_s']} s |"]
    for k, v in (ragas or {}).items():
        lines.append(f"| RAGAS {k} | {v if isinstance(v, str) else f'{v:.2f}'} |")
    if ragas:
        lines += ["", f"RAGAS judge: {bot.llm_name}. Judge calls that timed out or returned invalid JSON are "
                      f"skipped by RAGAS ({ragas['judged']} judgements scored)."]
    lines += ["", "Average latency per pipeline stage (seconds):", "",
              "| Stage | Seconds |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary["latency_by_stage_avg_s"].items()]
    lines += ["", "## Per question", "", "| Question | Found | Sources | Result |", "|---|---|---|---|"]
    for r in rows:
        checks = [k for k in ("retrieval_hit", "citation_ok", "answer_ok", "not_found_ok") if k in r]
        result = "PASS" if all(r[k] for k in checks) else "FAIL: " + ", ".join(k for k in checks if not r[k])
        lines.append(f"| {r['question']} | {r['found']} | {', '.join(r['sources']) or '-'} | {result} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ragas", action="store_true", help="also compute RAGAS metrics (slow on a local LLM)")
    ap.add_argument("--provider", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    bot = RagAssistant(provider=args.provider)
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    results = run_questions(bot, cases)
    summary, rows = custom_metrics(results)
    ragas = ragas_metrics(bot, results) if args.ragas else None
    if ragas:
        summary["ragas"] = ragas

    OUT.mkdir(exist_ok=True)
    report = write_report(bot, summary, rows, ragas)
    (OUT / "evaluation_report.md").write_text(report, encoding="utf-8")
    (OUT / "evaluation_results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2),
                                                 encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
