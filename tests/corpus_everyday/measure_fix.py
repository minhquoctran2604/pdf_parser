#!/usr/bin/env python3
"""Measure the new everyday repair rules on the recorded baseline outputs.

Java is not available in this environment, so OpenDataLoader cannot be
re-run. This script takes each recorded `cases/<id>/output.md` (baseline =
OpenDataLoader 2.7.0 + old repair layer) and applies only the new repair
functions from `utils.py`, then compares measurable proxies before/after:

* HTML entity, bold-gap, quadruple-star, Wingdings and leaked <br> counts
* bulleted table-of-contents lines and bulleted Figure/Table captions
* heading lines, consecutive duplicate headings and repeated label headings
* pipe-table blocks / table lines and prose-layout tables
* garbled-case word tokens (aligned with the PDF text layer)
* word recall (case-sensitive multiset overlap) against the PyMuPDF text layer

No number in `results_everyday_fix.json` comes from a re-run of the engine.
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

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils  # noqa: E402

_PATTERNS = {
    "html_entities": re.compile(r"&(?:amp|lt|gt|nbsp|quot|#\d+|#x[0-9a-fA-F]+);"),
    "bold_gap": re.compile(r"\*\*[^*\n]*?:[ \t]+\*\*"),
    "quadruple_stars": re.compile(r"\*{4,}"),
    "wingdings_glyphs": re.compile(r"£|¡|Ö"),
    "leaked_br": re.compile(r"&\s*lt;\s*br\s*&?\s*gt;?|<\s*br\s*/?\s*>", re.IGNORECASE),
    "toc_bullet_lines": re.compile(r"(?m)^[ \t]*[-*+][ \t]+.*(?:\.\s*){4,}\d+\s*$"),
    "caption_bullet_lines": re.compile(r"(?m)^[ \t]*[-*+][ \t]+(?:Figure|Table|FIGURE|TABLE)\s+\d+[.:]"),
}


def _caption_bullets_removed(md: str) -> str:
    out = []
    in_fence = False
    for line in md.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        out.append(line if in_fence else utils._CAPTION_BULLET_RE.sub(r"\1\2", line))
    return "\n".join(out)


def _pre_dedupe(md: str) -> str:
    text = utils._normalize_headings(md)
    text = utils._clean_inline_formatting(text)
    text = utils._clean_toc_list_markers(text)
    text = utils._dedupe_headings(text)
    text = utils._absorb_tab_table_header(text)
    text = utils._normalize_markdown_tables(text)
    text = utils._demote_prose_tables(text)
    return text


def apply_new_rules(md: str, pdf_path: Path) -> str:
    text = _pre_dedupe(md)
    text = utils._drop_duplicate_blocks(text)
    text = utils._align_case_with_pdf(text, str(pdf_path))
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")
    return text + ("\n" if md.endswith("\n") else "")


def _block_count(text: str) -> int:
    return len([b for b in re.split(r"\n{2,}", text) if b.strip()])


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


def _heading_stats(md: str):
    heads = [l for l in md.splitlines() if re.match(r"^#{1,6}\s", l)]
    texts = [re.sub(r"^#{1,6}\s+", "", h).strip() for h in heads]
    consecutive = sum(1 for a, b in zip(texts, texts[1:]) if a == b)
    repeated_labels = sum(1 for t, c in Counter(texts).items() if c >= 3)
    return {"headings": len(heads), "consecutive_duplicates": consecutive,
            "repeated_label_texts": repeated_labels}


def _words(text: str):
    return re.findall(r"\w+", text, flags=re.UNICODE)


def _word_recall(md: str, pdf_text: str):
    ref = Counter(_words(pdf_text))
    out = Counter(_words(md))
    total = sum(ref.values())
    matched = sum((ref & out).values())
    return {"ref_words": total, "matched_words": matched,
            "recall_%": round(100.0 * matched / total, 2) if total else None}


def _garbled_tokens(md: str):
    n = 0
    examples = []
    in_fence = False
    for line in md.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in utils._CASE_TOKEN_RE.finditer(line):
            if utils._looks_case_garbled(m.group(0)):
                n += 1
                if len(examples) < 3:
                    examples.append(m.group(0))
    return n, examples


def measure_case(case_dir: Path, pdf_text: str):
    md = (case_dir / "output.md").read_text(encoding="utf-8")
    after = apply_new_rules(md, case_dir / "input.pdf")
    pre_dedupe = _pre_dedupe(md)
    dedupe_removed = _block_count(pre_dedupe) - _block_count(utils._drop_duplicate_blocks(pre_dedupe))
    before_counts = {k: len(p.findall(md)) for k, p in _PATTERNS.items()}
    after_counts = {k: len(p.findall(after)) for k, p in _PATTERNS.items()}
    tb_b = _table_stats(md)
    tb_a = _table_stats(after)
    gb, gex = _garbled_tokens(md)
    ga, aex = _garbled_tokens(after)
    return {
        "before": {
            "chars": len(md),
            "lines": len(md.splitlines()),
            "counts": before_counts,
            "headings": _heading_stats(md),
            "table_blocks": tb_b[0],
            "table_lines": tb_b[1],
            "garbled_case_tokens": gb,
            "garbled_case_examples": gex,
            "word_recall": _word_recall(md, pdf_text),
            "dedupe_blocks_removed": 0,
        },
        "after": {
            "chars": len(after),
            "lines": len(after.splitlines()),
            "counts": after_counts,
            "headings": _heading_stats(after),
            "table_blocks": tb_a[0],
            "table_lines": tb_a[1],
            "garbled_case_tokens": ga,
            "garbled_case_examples": aex,
            "word_recall": _word_recall(after, pdf_text),
            "dedupe_blocks_removed": dedupe_removed,
        },
    }


def main() -> int:
    import pymupdf

    cases_root = HERE / "cases"
    results = {"method": __doc__.strip(), "cases": {}}
    for case_dir in sorted(p for p in cases_root.iterdir() if p.is_dir()):
        with pymupdf.open(str(case_dir / "input.pdf")) as doc:
            pdf_text = "\n".join(page.get_text("text") or "" for page in doc)
        results["cases"][case_dir.name] = measure_case(case_dir, pdf_text)
    out_path = HERE / "results_everyday_fix.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    for name, r in results["cases"].items():
        b, a = r["before"], r["after"]
        print(name, b["counts"], "->", a["counts"], "tables", b["table_blocks"], "->", a["table_blocks"],
              "headings", b["headings"]["headings"], "->", a["headings"]["headings"],
              "word%", b["word_recall"]["recall_%"], "->", a["word_recall"]["recall_%"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
