#!/usr/bin/env python3
"""Comparative measurement: rule parse vs selective OCR vs OCR-everything.

Uses ONLY existing recorded outputs and clearly labelled mocks:

* normal parse = recorded rule-parse `cases/<id>/output.md` (REAL recorded output)
* recorded Xiaomi-OCR-0 trial outputs in `tests/xiaomi_ocr_trial/outputs/`
  (REAL recorded OCR output from the prior CPU trial, not re-run here)
* MOCK OCR backend for pages with no recorded OCR output: it returns the rule
  page text unchanged.  It measures pipeline behaviour only and makes NO model
  quality claim.
* time values are ESTIMATES built from the prior real trial page times
  (56.39-90.30 s/page, mean 72.275 s/page) and peak RAM 2066.5 MB
  (real measurement from the prior trial; not re-measured here).

No Java and no llama-server/model weights are available here, so no engine or
model run happens in this script.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(REPO), str(REPO.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pymupdf  # noqa: E402

from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import ocr_branch as ob  # noqa: E402

CASES = [
    "lab_report_cbc",
    "cc_stmt_rbc",
    "vn_co_form",
    "datasheet_esp32",
    "bank_stmt_carson",
    "tax_form_w4",
]
RECORDED_OCR = {
    "lab_report_cbc": {1: "lab_report_cbc_p1.md"},
    "cc_stmt_rbc": {1: "cc_stmt_rbc_p1.md"},
    "vn_co_form": {1: "vn_co_form_p1.md", 2: "vn_co_form_p2.md"},
}


def _words(text: str):
    return re.findall(r"\w+", text or "", flags=re.UNICODE)


def _word_recall(md: str, pdf_text: str):
    ref = Counter(_words(pdf_text))
    out = Counter(_words(md))
    total = sum(ref.values())
    matched = sum((ref & out).values())
    return {
        "ref_words": total,
        "matched_words": matched,
        "recall_%": round(100.0 * matched / total, 2) if total else None,
    }


def _diacritic_recall(md: str, pdf_text: str):
    ref_words = [w for w in _words(pdf_text) if ob._VN_DIACRITIC_RE.search(w)]
    out = Counter(_words(md))
    matched = sum(1 for w in ref_words if out[w] > 0)
    return {
        "ref_diacritic_words": len(ref_words),
        "matched_exact": matched,
        "recall_%": round(100.0 * matched / len(ref_words), 2) if ref_words else None,
    }


def _metrics(md: str, pdf_text: str, is_vn: bool):
    data = {
        "chars": len(md),
        "tables": len(ob._md_tables(md)),
        "word_recall": _word_recall(md, pdf_text),
        "ocr_unmatched_markers": md.count(ob.OCR_UNMATCHED_MARKER),
    }
    if is_vn:
        data["diacritic_recall"] = _diacritic_recall(md, pdf_text)
    return data


def _mock_ocr(rule_body: str) -> str:
    """MOCK OCR: returns the rule page text.  Not a model output."""
    return rule_body


def main() -> int:
    trial_dir = HERE
    trial = json.loads((trial_dir / "results.json").read_text(encoding="utf-8"))
    page_seconds = [p["seconds"] for p in trial["pages"]]
    time_low, time_high = min(page_seconds), max(page_seconds)
    time_mean = round(sum(page_seconds) / len(page_seconds), 3)
    peak_rss_mb = trial["peak_rss_mb"]

    results = {
        "method": __doc__.strip(),
        "base": "pdf_parser_current.zip commit 48eb50c (bytes/hash verified)",
        "engine_rerun": False,
        "model_run": False,
        "labels": {
            "normal_parse": "REAL recorded rule output cases/<id>/output.md",
            "selective_ocr": "decision logic (auto) page choice; selected pages use recorded Xiaomi OCR where available, else MOCK",
            "ocr_everything": "all pages use recorded Xiaomi OCR where available, else MOCK",
            "mock": "MOCK returns rule page text unchanged; pipeline behaviour only, NOT model quality",
            "time_estimate": (
                f"ESTIMATE: rule seconds from recorded meta.json + ocr_pages * "
                f"{time_mean}s/page (prior REAL trial range {time_low}-{time_high}s/page)"
            ),
            "ram_estimate": f"ESTIMATE: adds prior REAL trial peak RSS {peak_rss_mb} MB for the OCR server",
        },
        "prior_trial_real_measurements": {
            "source": "tests/xiaomi_ocr_trial/results.json",
            "page_seconds": page_seconds,
            "seconds_per_page_range": [time_low, time_high],
            "seconds_per_page_mean": time_mean,
            "peak_rss_mb": peak_rss_mb,
            "server_boot_seconds": trial.get("server_boot_seconds"),
            "dpi": trial.get("dpi"),
        },
        "decision_logic": {
            "threshold": ob.OCR_THRESHOLD,
            "weights": dict(ob.SIGNAL_WEIGHTS),
            "conditions": dict(ob.SIGNAL_CONDITIONS),
            "trigger_rule": ob.OCR_TRIGGER_RULE,
        },
        "cases": {},
    }

    cases_root = REPO / "tests" / "corpus_everyday" / "cases"
    for case in CASES:
        case_dir = cases_root / case
        normal_md = (case_dir / "output.md").read_text(encoding="utf-8")
        meta = {}
        meta_path = case_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with pymupdf.open(str(case_dir / "input.pdf")) as doc:
            page_texts = [page.get_text("text") or "" for page in doc]
            page_count = len(doc)
            segments = ob._page_segments(normal_md, page_count)
            decisions = []
            for seg in segments:
                pno = int(seg["page"])
                if pno < 1 or pno > page_count:
                    continue
                ev = ob.evaluate_page_signals(seg["body"], doc[pno - 1])
                decisions.append({
                    "page": pno,
                    "score": ev["score"],
                    "triggered": ev["triggered"],
                    "fired": ev["fired"],
                    "signals": [
                        {"name": s["name"], "fired": s["fired"], "weight": s["weight"],
                         "value": s["value"]}
                        for s in ev["signals"]
                    ],
                    "why_not": (
                        None if ev["triggered"]
                        else f"score={ev['score']:.2f} < threshold={ob.OCR_THRESHOLD:.2f}; fired={ev['fired'] or 'none'}"
                    ),
                })
            pdf_text = "\n".join(page_texts)

            def page_body(seg):
                return seg["body"]

            def build_variant(selected_pages):
                parts = []
                sources = {}
                vn_merge = {}
                for idx, seg in enumerate(segments):
                    pno = int(seg["page"])
                    if pno not in selected_pages or pno < 1 or pno > page_count:
                        parts.append(seg)
                        sources[pno] = "RULE"
                        continue
                    ocr_name = (RECORDED_OCR.get(case) or {}).get(pno)
                    if ocr_name:
                        body = (trial_dir / "outputs" / ocr_name).read_text(encoding="utf-8")
                        sources[pno] = "REAL_RECORDED_XIAOMI"
                        if ob.is_vietnamese_text(page_texts[pno - 1]):
                            raw_body = ob.normalize_ocr_output(body)
                            before = _diacritic_recall(raw_body, page_texts[pno - 1])
                            body, info = ob.merge_vietnamese_tables(
                                raw_body, doc[pno - 1], page_texts[pno - 1]
                            )
                            info["page_diacritic_recall_before_%"] = before["recall_%"]
                            info["page_diacritic_recall_after_%"] = _diacritic_recall(
                                body, page_texts[pno - 1]
                            )["recall_%"]
                            info["page_markers_after"] = body.count(ob.OCR_UNMATCHED_MARKER)
                            vn_merge[pno] = info
                        else:
                            body = ob.normalize_ocr_output(body)
                    else:
                        body = _mock_ocr(page_body(seg))
                        sources[pno] = "MOCK"
                    new_seg = dict(seg)
                    new_seg["body"] = "\n\n" + body.strip() + "\n\n"
                    parts.append(new_seg)
                joined = ob._reassemble(parts)
                return joined, sources, vn_merge

            triggered_pages = [d["page"] for d in decisions if d["triggered"]]
            all_pages = [d["page"] for d in decisions]

            selective_md, selective_sources, selective_vn = build_variant(triggered_pages)
            always_md, always_sources, always_vn = build_variant(all_pages)

            is_vn = case == "vn_co_form"
            rule_seconds = meta.get("seconds")
            ocr_pages_selective = len(triggered_pages)

            def estimate(ocr_pages):
                if rule_seconds is None:
                    base = None
                else:
                    base = round(float(rule_seconds), 3)
                extra_mean = round(ocr_pages * time_mean, 2)
                extra_low = round(ocr_pages * time_low, 2)
                extra_high = round(ocr_pages * time_high, 2)
                total_mean = round(base + extra_mean, 2) if base is not None else None
                return {
                    "label": "ESTIMATE",
                    "rule_seconds_recorded": base,
                    "ocr_pages": ocr_pages,
                    "ocr_seconds_mean": extra_mean,
                    "ocr_seconds_range": [extra_low, extra_high],
                    "total_seconds_mean": total_mean,
                    "added_peak_ram_mb": peak_rss_mb,
                }

            results["cases"][case] = {
                "pages": page_count,
                "recorded_ocr_pages": sorted((RECORDED_OCR.get(case) or {}).keys()),
                "decisions": decisions,
                "variants": {
                    "normal_parse": {
                        "source": "REAL recorded rule output",
                        "metrics": _metrics(normal_md, pdf_text, is_vn),
                        "time": estimate(0),
                    },
                    "selective_ocr_auto": {
                        "source": "auto decision logic",
                        "selected_pages": triggered_pages,
                        "page_sources": {str(k): v for k, v in selective_sources.items()},
                        "quality_source": (
                            "REAL recorded OCR where page_sources=REAL_RECORDED_XIAOMI; MOCK elsewhere"
                        ),
                        "vietnamese_merge": {str(k): v for k, v in selective_vn.items()},
                        "metrics": _metrics(selective_md, pdf_text, is_vn),
                        "time": estimate(ocr_pages_selective),
                        "identical_to_normal": selective_md == normal_md,
                    },
                    "ocr_everything_always": {
                        "source": "always mode",
                        "selected_pages": all_pages,
                        "page_sources": {str(k): v for k, v in always_sources.items()},
                        "quality_source": (
                            "REAL recorded OCR where page_sources=REAL_RECORDED_XIAOMI; MOCK elsewhere"
                        ),
                        "vietnamese_merge": {str(k): v for k, v in always_vn.items()},
                        "metrics": _metrics(always_md, pdf_text, is_vn),
                        "time": estimate(len(all_pages)),
                    },
                },
            }

    # off mode must not change any recorded output (all 15 everyday cases).
    off_checks = {}
    all_ok = True
    for case_dir in sorted(p for p in cases_root.iterdir() if p.is_dir()):
        out_md_path = case_dir / "output.md"
        pdf_path = case_dir / "input.pdf"
        if not out_md_path.is_file() or not pdf_path.is_file():
            continue
        original = out_md_path.read_text(encoding="utf-8")
        out, _images, meta = ob.apply_ocr_branch(original, str(pdf_path), mode="off")
        same = (
            out.encode("utf-8") == original.encode("utf-8")
            and hashlib.sha256(out.encode("utf-8")).hexdigest()
            == hashlib.sha256(original.encode("utf-8")).hexdigest()
            and meta is None
        )
        off_checks[case_dir.name] = {"byte_identical": same, "metadata": meta}
        all_ok = all_ok and same
    results["off_mode_regression_check"] = {
        "cases": off_checks,
        "all_byte_identical": all_ok,
        "note": "off mode returns the recorded markdown byte-identical and no OCR metadata",
    }

    out_path = trial_dir / "results_branch_comparison.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    for case in CASES:
        rec = results["cases"][case]
        v = rec["variants"]
        print(
            case,
            "pages", rec["pages"],
            "auto_sel", v["selective_ocr_auto"]["selected_pages"],
            "normal word%", v["normal_parse"]["metrics"]["word_recall"]["recall_%"],
            "selective word%", v["selective_ocr_auto"]["metrics"]["word_recall"]["recall_%"],
            "always word%", v["ocr_everything_always"]["metrics"]["word_recall"]["recall_%"],
        )
    print("off byte-identical:", all_ok)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
