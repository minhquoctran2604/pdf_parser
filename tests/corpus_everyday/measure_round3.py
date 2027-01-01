#!/usr/bin/env python3
"""Measure real 1077fdf outputs against round-2 proxy predictions and round-3 rules.

All numbers here are computed from recorded `cases/<id>/output.md` files and
PyMuPDF text-layer/geometry proxies.  No OpenDataLoader engine re-run is done
(Java is not available in this environment).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (str(HERE), str(REPO), str(REPO.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils  # noqa: E402

PATTERNS = {
    "quadruple_stars": re.compile(r"\*{4,}"),
    "wingdings_glyphs": re.compile(r"£|¡|Ö"),
    "parenthesized_empty_check": re.compile(r"\(☐\)"),
    "orphan_trailing_pipe_lines": re.compile(r"(?m)^(?![ \t]*\|)[^\n]*[^\s|]\|[ \t]*$"),
}


def apply_round3(md: str, pdf_path: Path) -> str:
    text = utils._repair_sparse_markdown_tables(md)
    text = utils._clean_table_lead_fragments(text)
    text = utils._rebuild_coordinate_tables(text, str(pdf_path))
    text = utils._demote_word_cut_tables(text, str(pdf_path))
    text, _images = utils.render_vector_figures(text, str(pdf_path), out_dir=None, stem="doc")
    return text


def table_stats(md: str):
    lines = md.splitlines()
    blocks = table_lines = 0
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


def words(text: str):
    return re.findall(r"\w+", text, flags=re.UNICODE)


def word_recall(md: str, pdf_text: str):
    ref = Counter(words(pdf_text))
    out = Counter(words(md))
    total = sum(ref.values())
    matched = sum((ref & out).values())
    return {"ref_words": total, "matched_words": matched,
            "recall_%": round(100.0 * matched / total, 2) if total else None}


def table_signature(md: str):
    """Column widths of every table block, to detect merged/sparse tables."""
    widths = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|"):
            j = i
            w = 0
            while j < len(lines) and lines[j].strip().startswith("|"):
                if not utils._md_table_separator(lines[j]):
                    w = max(w, len(utils._split_pipe_cells(lines[j])))
                j += 1
            widths.append(w)
            i = j
        else:
            i += 1
    return widths


def measure(md: str, pdf_text: str):
    tb = table_stats(md)
    return {
        "chars": len(md),
        "lines": len(md.splitlines()),
        "counts": {k: len(p.findall(md)) for k, p in PATTERNS.items()},
        "table_blocks": tb[0],
        "table_lines": tb[1],
        "table_widths": table_signature(md),
        "word_recall": word_recall(md, pdf_text),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-outputs", type=Path, default=None,
                    help="optional directory with recorded 46c2990 case output.md files")
    ap.add_argument("--out", type=Path, default=HERE / "results_round3_real.json")
    args = ap.parse_args()

    import pymupdf
    cases_root = HERE / "cases"
    fix2_path = HERE / "results_everyday_fix2.json"
    fix2 = json.loads(fix2_path.read_text(encoding="utf-8")) if fix2_path.is_file() else {}
    results = {
        "method": __doc__.strip(),
        "base": "pdf_parser_current.zip commit 1077fdf (bytes/hash verified)",
        "engine_rerun": False,
        "labels": {
            "real_1077fdf": "recorded 1077fdf output.md in the input ZIP (real output)",
            "old_46c2990": "recorded 46c2990 output.md (real output from the previous ZIP)",
            "round2_proxy_prediction": "after block in results_everyday_fix2.json (proxy on 46c2990)",
            "round3_proxy_after": "new round-3 helpers applied to the real 1077fdf output",
        },
        "cases": {},
    }
    for case_dir in sorted(p for p in cases_root.iterdir() if p.is_dir()):
        with pymupdf.open(str(case_dir / "input.pdf")) as doc:
            pdf_text = "\n".join(page.get_text("text") or "" for page in doc)
        real_md = (case_dir / "output.md").read_text(encoding="utf-8")
        old_md = None
        if args.old_outputs and (args.old_outputs / case_dir.name / "output.md").is_file():
            old_md = (args.old_outputs / case_dir.name / "output.md").read_text(encoding="utf-8")
        r3_md = apply_round3(real_md, case_dir / "input.pdf")
        pred = (fix2.get("cases") or {}).get(case_dir.name, {}).get("after")
        rec = {
            "real_1077fdf": measure(real_md, pdf_text),
            "round3_proxy_after": measure(r3_md, pdf_text),
        }
        if old_md is not None:
            rec["old_46c2990"] = measure(old_md, pdf_text)
        if pred:
            rec["round2_proxy_prediction"] = {
                "table_blocks": pred.get("table_blocks"),
                "table_lines": pred.get("table_lines"),
                "counts": pred.get("counts"),
                "word_recall": pred.get("word_recall"),
                "numbered_order_page1": pred.get("numbered_order_page1"),
            }
            # Which round-2 proxy predictions match the real output?
            rec["matches_round2_prediction"] = {
                "table_blocks": pred.get("table_blocks") == rec["real_1077fdf"]["table_blocks"],
                "table_lines": pred.get("table_lines") == rec["real_1077fdf"]["table_lines"],
                "counts": pred.get("counts") == rec["real_1077fdf"]["counts"],
                "word_recall": pred.get("word_recall") == rec["real_1077fdf"]["word_recall"],
            }
        results["cases"][case_dir.name] = rec

    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    for name, rec in results["cases"].items():
        real = rec["real_1077fdf"]
        pred = rec.get("round2_proxy_prediction") or {}
        match = rec.get("matches_round2_prediction") or {}
        print(name,
              "real tables", real["table_blocks"],
              "pred", pred.get("table_blocks"),
              "match", match,
              "real word%", real["word_recall"]["recall_%"],
              "r3 tables", rec["round3_proxy_after"]["table_blocks"],
              "r3 word%", rec["round3_proxy_after"]["word_recall"]["recall_%"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
