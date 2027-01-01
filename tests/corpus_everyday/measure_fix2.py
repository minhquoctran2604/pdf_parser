#!/usr/bin/env python3
"""Measure FIX-2 repair rules on the recorded 46c2990 corpus_everyday outputs.

Java is not available in this environment, so OpenDataLoader cannot be
re-run. This script takes each recorded `cases/<id>/output.md` (the latest
real output in the base ZIP) and applies only the new FIX-2 repair functions
from `utils.py`, then compares measurable proxies before/after:

* quadruple-star bold artifacts (`****`)
* Wingdings checkbox glyphs (`£`, `¡`, `Ö`) and empty parenthesized boxes `(☐)`
* orphan trailing pipe lines outside tables
* table blocks / table lines and word recall against the PyMuPDF text layer
* numbered paragraph order on the first page

No number in `results_everyday_fix2.json` comes from a re-run of the engine.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO.parent) not in sys.path:
    sys.path.insert(0, str(REPO.parent))

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils  # noqa: E402

_PATTERNS = {
    "quadruple_stars": re.compile(r"\*{4,}"),
    "wingdings_glyphs": re.compile(r"£|¡|Ö"),
    "parenthesized_empty_check": re.compile(r"\(☐\)"),
    "orphan_trailing_pipe_lines": re.compile(r"(?m)^(?![ \t]*\|)[^\n]*[^\s|]\|[ \t]*$"),
}


def apply_new_rules(md: str, pdf_path: Path) -> str:
    text = utils._clean_inline_formatting(md)
    text = utils._clean_orphan_pipes(text)
    text = utils._rebuild_coordinate_tables(text, str(pdf_path))
    text = utils._demote_word_cut_tables(text, str(pdf_path))
    text = utils._reorder_numbered_paragraphs(text, json_data=None, pdf_path=str(pdf_path))
    return text


def _table_stats(md: str):
    lines = md.splitlines()
    blocks = 0
    table_lines = 0
    i = 0
    in_fence = False
    while i < len(lines):
        if lines[i].strip().startswith("```"):
            in_fence = not in_fence
            i += 1
            continue
        if in_fence or not lines[i].strip().startswith("|"):
            i += 1
            continue
        blocks += 1
        while i < len(lines) and lines[i].strip().startswith("|"):
            table_lines += 1
            i += 1
    return blocks, table_lines


def _words(text: str):
    return re.findall(r"\w+", text, flags=re.UNICODE)


def _word_recall(md: str, pdf_text: str):
    ref = Counter(_words(pdf_text))
    out = Counter(_words(md))
    total = sum(ref.values())
    matched = sum((ref & out).values())
    return {"ref_words": total, "matched_words": matched,
            "recall_%": round(100.0 * matched / total, 2) if total else None}


def _numbered_order(md: str):
    part = md.split("<!-- PAGE 2 -->")[0]
    order = []
    for line in part.splitlines():
        s = line.strip()
        m = re.match(r"^(\d+)[.)]\s+\S", s)
        if m and not s.startswith(("|", "#", "- ", "* ", "+ ")):
            order.append(int(m.group(1)))
    return order


def measure_case(case_dir: Path, pdf_text: str):
    md = (case_dir / "output.md").read_text(encoding="utf-8")
    after = apply_new_rules(md, case_dir / "input.pdf")
    before_counts = {k: len(p.findall(md)) for k, p in _PATTERNS.items()}
    after_counts = {k: len(p.findall(after)) for k, p in _PATTERNS.items()}
    tb_b = _table_stats(md)
    tb_a = _table_stats(after)
    return {
        "before": {
            "chars": len(md),
            "lines": len(md.splitlines()),
            "counts": before_counts,
            "table_blocks": tb_b[0],
            "table_lines": tb_b[1],
            "numbered_order_page1": _numbered_order(md),
            "word_recall": _word_recall(md, pdf_text),
        },
        "after": {
            "chars": len(after),
            "lines": len(after.splitlines()),
            "counts": after_counts,
            "table_blocks": tb_a[0],
            "table_lines": tb_a[1],
            "numbered_order_page1": _numbered_order(after),
            "word_recall": _word_recall(after, pdf_text),
        },
    }


def main() -> int:
    import pymupdf

    cases_root = HERE / "cases"
    results = {
        "method": __doc__.strip(),
        "base": "pdf_parser_current.zip commit 46c2990 (hash/byte verified)",
        "engine_rerun": False,
        "cases": {},
    }
    for case_dir in sorted(p for p in cases_root.iterdir() if p.is_dir()):
        with pymupdf.open(str(case_dir / "input.pdf")) as doc:
            pdf_text = "\n".join(page.get_text("text") or "" for page in doc)
        results["cases"][case_dir.name] = measure_case(case_dir, pdf_text)
    out_path = HERE / "results_everyday_fix2.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    for name, r in results["cases"].items():
        b, a = r["before"], r["after"]
        print(
            name,
            "stars", b["counts"]["quadruple_stars"], "->", a["counts"]["quadruple_stars"],
            "wing", b["counts"]["wingdings_glyphs"], "->", a["counts"]["wingdings_glyphs"],
            "parbox", b["counts"]["parenthesized_empty_check"], "->", a["counts"]["parenthesized_empty_check"],
            "orphan", b["counts"]["orphan_trailing_pipe_lines"], "->", a["counts"]["orphan_trailing_pipe_lines"],
            "tables", b["table_blocks"], "->", a["table_blocks"],
            "order", b["numbered_order_page1"], "->", a["numbered_order_page1"],
            "word%", b["word_recall"]["recall_%"], "->", a["word_recall"]["recall_%"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
