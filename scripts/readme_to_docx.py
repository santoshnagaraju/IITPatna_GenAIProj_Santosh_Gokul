"""Convert README.md to README.docx (README.md is kept).   Usage: python scripts/readme_to_docx.py

Word cannot render Mermaid diagrams, so the Mermaid block is replaced with a plain-text version of the graph.
"""
import re
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]

GRAPH_TEXT = """```
START → rewrite_query → retrieve → rerank
rerank  ── relevant chunks ──→ generate → verify
rerank  ── nothing relevant ─→ not_found
verify  ── grounded ─────────→ save_turn → END
verify  ── not grounded ─────→ not_found → save_turn → END
```"""


def main() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(r"```mermaid.*?```", GRAPH_TEXT, text, flags=re.S)
    out = ROOT / "README.docx"
    pypandoc.convert_text(text, "docx", format="gfm", outputfile=str(out),
                          extra_args=["--toc", "--metadata", "title=Enterprise Knowledge Assistant with Advanced RAG"])
    print("created", out)


if __name__ == "__main__":
    main()
