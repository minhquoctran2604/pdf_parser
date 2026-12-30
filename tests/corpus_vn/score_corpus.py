#!/usr/bin/env python3
"""Score the Vietnamese corpus outputs on 4 parts.

Part 1 structure/spelling:
  * word accuracy vs the PDF text layer (PyMuPDF page.get_text)
  * tone-mark / diacritic error tokens; TCVN3 legacy detection
  * heading level accuracy against structural/style heading candidates
Part 2 list/sublist:
  * reference markers vs markdown list items, matching text and nesting level
Part 3 tables:
  * reference tables from PyMuPDF page.find_tables (2-10 columns)
  * markdown tables: count, matched column counts, missing columns,
    merged/irregular cell slots proxy from reference table rows
Part 4 images:
  * raster images in PDF (unique xrefs, meaningful >=32px, tiny <32px)
    vs output images and fragment buckets
  * vector figure pages (>=5 curve/diagonal drawing ops) -> lost as vectors
  * stray numeric/formula lines outside tables (chart/table label leak proxy)

All numbers are automatic proxies measured from the PDF text layer and output
markdown. With no hand-made ground truth, treat them as estimates; see the
report for quoted examples and the exact definitions.

Usage:
    python3 tests/corpus_vn/score_corpus.py --out tests/corpus_vn/results_vn_corpus.json
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore

HERE = Path(__file__).resolve().parent
PAGE_RE = re.compile(r"<!--\s*PAGE\s+\d+\s*-->")
IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
TOKEN_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
LEGACY_CHARS = set("µ×¬®\xad¨¶¹¾²³¼½±÷")
NUMERIC_TOKEN_RE = re.compile(r"[-+()%.,]*\d[\d.,%()\-+]*")

# Finance-number proxies (extended for banking/finance corpus; see Part 5).
FIN_NEG_RE = re.compile(r"\(\s*\d[\d.,]*\s*\)")
FIN_COMMA_DEC_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3})*,\d+(?![\d.,])")
FIN_DOT_DEC_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})*\.\d+(?![\d.,])")
FIN_UNIT = r"(?:VND|VN\u0110|USD|\u0111\u1ed3ng|t\u1ef7|t\u1ec9|tri\u1ec7u|ngh\u00ecn|ng\u00e0n|\u0111)"
FIN_MONEY_RE = re.compile(
    r"(?<![\w.,])\(?\d{1,3}(?:[.,]\d{3})+(?:,\d+)?\)?(?:\s*" + FIN_UNIT + r")?(?![\w.,])"
    r"|(?<![\w.,])\(?\d+(?:,\d+)?\)?\s*" + FIN_UNIT + r"(?![\w])",
    re.I,
)
FIN_WHOLE_CELL_NUM_RE = re.compile(r"^\(?\d[\d.,]*\)?%?$")
FIN_CELL_TOKEN_RE = re.compile(r"\(?\d[\d.,]*\)?%?")
FIN_CELL_UNIT_RE = re.compile(r"\s*" + FIN_UNIT + r"\s*$", re.I)

KW_RE = re.compile(r"^(Phần|Chương|Mục|Điều)\s*(?:[IVXLCDM]+|\d+)\b", re.I)
NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s*\S")
SPECIAL_COMPACT = {
    "TÓMTẮT", "ABSTRACT", "MỤCLỤC", "LỜINÓIĐẦU", "MỞĐẦU", "CAMĐOAN",
    "LỜICẢMƠN", "KẾTLUẬN", "TÀILIỆUTHAMKHẢO",
}
CAPTION_RE = re.compile(r"^(Hình|Bảng|Figure|Table|Listing|Sơ đồ)\b", re.I)
LIST_MARKER_RE = re.compile(r"^(?:[-•*+▪■◦]\s*|\d{1,2}[.)]\s+|[a-zA-ZđĐ][.)]\s+|\([a-zA-Z0-9]+\)\s+)")
REF_LIST_RE = re.compile(
    r"^\s*(?P<marker>(?:\d{1,2}[.)])|(?:\(?[a-zA-ZđĐ][.)])|(?:[ivxlcdm]{1,4}[.)])|[-•*+])\s+(?P<body>\S.*)$"
)
MD_LIST_RE = re.compile(r"^(?P<indent>[ \t]*)(?:[-*+]|\d+[.)])\s+(?P<body>\S.*)$")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", nfc(s)).strip()


def heading_key(s: str) -> str:
    s = IMAGE_REF_RE.sub(" ", s or "")
    s = html.unescape(s)
    s = s.replace("**", "").replace("__", "").replace("*", "").replace("`", "")
    s = nfc(s).lower()
    s = re.sub(r"\s+", "", s)
    return s.strip(".,;:")


def base_letters(s: str) -> str:
    t = unicodedata.normalize("NFD", (s or "").lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return t.replace("đ", "d")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(nfc(text)) if any(c.isalnum() for c in t)]


def md_to_plain(md: str) -> str:
    out = []
    in_fence = False
    for line in (md or "").splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if not s or PAGE_RE.fullmatch(s):
            continue
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            out.append(" ".join(cells))
            continue
        s = IMAGE_REF_RE.sub(" ", s)
        s = re.sub(r"^#{1,6}\s+", "", s)
        s = re.sub(r"^[ \t]*(?:[-*+]|\d+[.)])\s+", "", s)
        s = s.replace("&lt;br&gt;", " ").replace("<br>", " ").replace("<br/>", " ")
        s = html.unescape(s)
        s = s.replace("**", "").replace("__", "").replace("*", "").replace("`", "")
        out.append(s)
    return "\n".join(out)


def md_table_blocks(md: str):
    blocks, cur = [], []
    for line in (md or "").splitlines():
        if line.strip().startswith("|"):
            cur.append(line.strip())
        else:
            if cur:
                blocks.append(cur)
                cur = []
    if cur:
        blocks.append(cur)
    return blocks


def parse_output_tables(md: str):
    """Group pipe lines separated only by blank lines into intended tables.

    OpenDataLoader sometimes puts blank lines inside a table and puts the
    `|---|` separator in the middle of the rows. Grouping keeps such a table as
    one table and records the separator defect instead of dropping the table.
    """
    lines = (md or "").splitlines()
    groups = []
    cur = []

    def cells(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("|"):
            cur.append(s)
            cur_cols = len(cells(s))
            i += 1
            # Allow blank lines inside one table only when the next pipe
            # group has the same width. A neighbouring table with another
            # width is a separate table, not a continuation.
            while i < len(lines):
                nxt = lines[i].strip()
                if nxt.startswith("|"):
                    cur.append(nxt)
                    if "-" not in nxt:
                        cur_cols = len(cells(nxt))
                    i += 1
                elif nxt == "":
                    j = i
                    while j < len(lines) and lines[j].strip() == "":
                        j += 1
                    if (j < len(lines) and lines[j].strip().startswith("|")
                            and len(cells(lines[j].strip())) == cur_cols):
                        i = j
                    else:
                        break
                else:
                    break
            if cur:
                groups.append(cur)
                cur = []
        else:
            i += 1

    sep_re = re.compile(r"\|?[\s:|\-]+\|?")
    tables = []
    for block in groups:
        sep_flags = [bool(sep_re.fullmatch(ln.strip())) and "-" in ln for ln in block]
        nonsep = [ln for ln, is_sep in zip(block, sep_flags) if not is_sep]
        if not nonsep:
            continue
        col_counts = [len(cells(ln)) for ln in nonsep]
        # mode column count (ties -> max)
        cnt = Counter(col_counts)
        cols = max(cnt.items(), key=lambda kv: (kv[1], kv[0]))[0]
        has_sep = any(sep_flags)
        sep_after_header = len(block) >= 2 and sep_flags[1]
        tables.append({
            "cols": cols,
            "rows": max(0, len(nonsep) - 1),
            "pipe_lines": len(block),
            "has_separator": has_sep,
            "separator_after_header": sep_after_header,
            "separator_misplaced": has_sep and not sep_after_header,
            "has_br": any("&lt;br" in ln.lower() or "<br" in ln.lower() for ln in block),
            "first_row": cells(nonsep[0])[:6],
            "empty_cells": sum(1 for ln in nonsep[1:] for c in cells(ln) if not c.strip()),
        })
    return tables


def line_inside_rects(line_bbox, rects) -> bool:
    cx = (line_bbox[0] + line_bbox[2]) / 2.0
    cy = (line_bbox[1] + line_bbox[3]) / 2.0
    for r in rects:
        if r.x0 - 2 <= cx <= r.x1 + 2 and r.y0 - 2 <= cy <= r.y1 + 2:
            return True
    return False


def hf_norm(text: str) -> str:
    s = norm_space(text).lower()
    return re.sub(r"\d+", "#", s)


def extract_reference(pdf_path: Path):
    doc = pymupdf.open(str(pdf_path))
    pages_lines = []
    page_tables = []
    page_rects = []
    sizes = []
    all_pages_text = []
    page_stats = []

    for pno, page in enumerate(doc, 1):
        text = page.get_text("text") or ""
        all_pages_text.append(text)
        rects = []
        tables = []
        try:
            found = page.find_tables()
            for t in found.tables:
                rect = pymupdf.Rect(t.bbox)
                rects.append(rect)
                if 2 <= int(t.col_count) <= 10 and int(t.row_count) >= 2:
                    merged_slots = 0
                    try:
                        for row in t.rows:
                            merged_slots += sum(1 for c in row.cells if c is None)
                    except Exception:
                        pass
                    try:
                        raw_data = t.extract() or []
                        data = [[norm_space(c or "") for c in (row or [])]
                                for row in raw_data]
                    except Exception:
                        data = []
                    tables.append({
                        "page": pno,
                        "rows": int(t.row_count),
                        "cols": int(t.col_count),
                        "merged_slots": merged_slots,
                        "bbox": [round(rect.x0, 1), round(rect.y0, 1),
                                 round(rect.x1, 1), round(rect.y1, 1)],
                        "data": data,
                    })
        except Exception:
            pass
        page_rects.append(rects)
        page_tables.append(tables)

        lines = []
        data = page.get_text("dict")
        for b in data.get("blocks", []):
            if b.get("type") != 0:
                continue
            block_lines = []
            for ln in b.get("lines", []):
                spans = [s for s in ln.get("spans", []) if (s.get("text") or "").strip()]
                if not spans:
                    continue
                txt = "".join(s.get("text") or "" for s in ln["spans"]).strip()
                if not txt:
                    continue
                mx = max(float(s.get("size") or 0) for s in spans)
                bold = any(("bold" in (s.get("font") or "").lower())
                           or (int(s.get("flags") or 0) & 16) for s in spans)
                item = {"text": txt, "size": round(mx, 1), "bold": bold,
                        "bbox": [float(v) for v in ln["bbox"]], "page": pno}
                lines.append(item)
                block_lines.append(item)
                sizes.extend([round(mx, 1)] * min(len(txt), 100))
            if block_lines:
                lines.append({"__block__": True, "blocks": block_lines, "page": pno})
        pages_lines.append(lines)

        # images and vector ops
        placements = page.get_images(full=True)
        unique = {im[0] for im in placements}
        drawings = page.get_drawings()
        curves = diag = 0
        for p in drawings:
            for it in p.get("items") or []:
                op = it[0]
                if op == "c":
                    curves += 1
                elif op == "l":
                    p1, p2 = it[1], it[2]
                    if abs(p1.x - p2.x) > 1 and abs(p1.y - p2.y) > 1:
                        diag += 1
        page_stats.append({
            "page": pno,
            "image_placements": len(placements),
            "unique_xrefs": len(unique),
            "drawings": len(drawings),
            "curves": curves,
            "diagonal_lines": diag,
            "vector_figure": (curves + diag) >= 5,
        })

    body_size = statistics.median(sizes) if sizes else 10.0
    ref_text = "\n".join(all_pages_text)

    # unique image sizes via xref
    xref_info = {}
    for pno, page in enumerate(doc, 1):
        for im in page.get_images(full=True):
            xref = im[0]
            if xref in xref_info:
                continue
            try:
                info = doc.extract_image(xref)
                w, h = int(info.get("width") or 0), int(info.get("height") or 0)
            except Exception:
                w, h = 0, 0
            xref_info[xref] = {"width": w, "height": h, "min_side": min(w, h)}
    ref_raster_tiny = sum(1 for v in xref_info.values() if v["min_side"] < 32)
    ref_raster_meaningful = len(xref_info) - ref_raster_tiny
    placement_total = sum(s["image_placements"] for s in page_stats)

    doc.close()
    return {
        "ref_text": ref_text,
        "pages_lines": pages_lines,
        "page_tables": page_tables,
        "page_rects": page_rects,
        "body_size": body_size,
        "page_stats": page_stats,
        "raster_unique": len(xref_info),
        "raster_meaningful_unique": ref_raster_meaningful,
        "raster_tiny_unique": ref_raster_tiny,
        "raster_placements": placement_total,
        "xref_info": xref_info,
    }


def extract_ref_headings(ref):
    pages_lines = ref["pages_lines"]
    page_rects = ref["page_rects"]
    body = ref["body_size"]
    n_pages = len(pages_lines)

    # repeated running headers/footers (digits normalized)
    hf_counts = Counter()
    for lines in pages_lines:
        seen = set()
        for item in lines:
            if item.get("__block__"):
                continue
            if len(item["text"]) > 12:
                k = hf_norm(item["text"])
                if k not in seen:
                    hf_counts[k] += 1
                    seen.add(k)
    repeated = {k for k, c in hf_counts.items() if c >= max(3, n_pages * 0.4)}

    candidates = []  # dicts: page,text,level,kind,size,bold
    for pno, lines in enumerate(pages_lines, 1):
        rects = page_rects[pno - 1]
        # page 1-2 max size for cover policy
        page_max = 0.0
        for item in lines:
            if item.get("__block__") or line_inside_rects(item["bbox"], rects):
                continue
            if item["size"] >= body * 1.20:
                page_max = max(page_max, item["size"])

        def line_ok(t: str, sz: float, bold: bool, allow_cover: bool = False) -> bool:
            if not t or len(t) < 3 or len(t) > 160:
                return False
            if hf_norm(t) in repeated:
                return False
            if re.search(r"(?:\.\s*){4,}", t):
                return False
            if t.isdigit() or re.fullmatch(r"[ivxlcdm]{1,5}", t, re.I):
                return False
            if CAPTION_RE.match(t) or LIST_MARKER_RE.match(t):
                return False
            toks = t.split()
            if len(toks) < 2 and not re.match(r"^(Phần|Chương|Mục|Điều)\b", t, re.I):
                pass
            if len(toks) >= 2:
                numeric = sum(1 for x in toks if NUMERIC_TOKEN_RE.fullmatch(x))
                if numeric / len(toks) >= 0.3:
                    return False
            if not re.search(r"[A-Za-zÀ-ỹ]{2,}", t):
                return False
            return True

        # block-level candidates (bold/large generic + block patterns)
        for item in lines:
            if not item.get("__block__"):
                continue
            blines = [l for l in item["blocks"] if not line_inside_rects(l["bbox"], rects)]
            if not blines:
                continue
            text = norm_space(" ".join(l["text"] for l in blines))
            sz = max(l["size"] for l in blines)
            bold = any(l["bold"] for l in blines)
            if not line_ok(text, sz, bold):
                continue
            compact = re.sub(r"\s+", "", text).upper()
            is_sp = compact in SPECIAL_COMPACT or compact.startswith("DANHMỤC")
            is_kw = bool(KW_RE.match(text))
            m = NUM_RE.match(text)
            is_num = bool(
                m and len(text) <= 140 and not text.endswith((".", ",", ";", ":"))
                and len(text.split()) <= 18
                and (bold or sz >= body * 1.10)
            )
            generic = (
                (bold or sz >= body * 1.18)
                and len(text) <= (160 if sz >= body * 1.35 else 110)
                and len(text.split()) <= 16
                and not text.endswith((".", ",", ";", ":"))
                and (not text[0].isalpha() or text[0].isupper())
            )
            if pno <= 2:
                generic = generic and sz >= body * 1.20 and sz >= page_max - 0.5
            if not (is_sp or is_kw or is_num or generic):
                continue
            if is_kw:
                key = re.match(r"^(Phần|Chương|Mục|Điều)", text, re.I).group(1).lower()
                level = {"phần": 2, "chương": 2, "mục": 3, "điều": 4}[key]
                kind = "keyword"
            elif is_num:
                level = min(6, 2 + len(m.group(1).split(".")) - 1)
                kind = "numbered"
            elif is_sp:
                level = 2
                kind = "special"
            else:
                level = None
                kind = "bold_large"
            candidates.append({"page": pno, "text": text, "level": level,
                               "kind": kind, "size": sz, "bold": bold})

        # line-level fallback for structural patterns that share a block with body
        for item in lines:
            if item.get("__block__"):
                continue
            if line_inside_rects(item["bbox"], rects):
                continue
            text = norm_space(item["text"])
            sz, bold = item["size"], item["bold"]
            if not line_ok(text, sz, bold):
                continue
            compact = re.sub(r"\s+", "", text).upper()
            m = NUM_RE.match(text)
            is_kw = bool(KW_RE.match(text))
            is_sp = compact in SPECIAL_COMPACT or compact.startswith("DANHMỤC")
            is_num = False
            if m and len(text) <= 140 and not text.endswith((".", ",", ";", ":")):
                rest = text[m.end():]
                all_caps_rest = bool(rest) and rest.upper() == rest and len(rest) >= 4
                is_num = bool(bold or sz >= body * 1.10 or all_caps_rest)
            if not (is_kw or is_sp or is_num):
                continue
            if is_kw:
                key = re.match(r"^(Phần|Chương|Mục|Điều)", text, re.I).group(1).lower()
                level = {"phần": 2, "chương": 2, "mục": 3, "điều": 4}[key]
                kind = "keyword"
            elif is_num:
                level = min(6, 2 + len(m.group(1).split(".")) - 1)
                kind = "numbered"
            else:
                level = 2
                kind = "special"
            candidates.append({"page": pno, "text": text, "level": level,
                               "kind": kind, "size": sz, "bold": bold})

    # assign unnumbered levels: first page-1 title -> 1, rest -> 2
    title_assigned = False
    for c in candidates:
        if c["level"] is None:
            if c["page"] == 1 and not title_assigned:
                c["level"] = 1
                title_assigned = True
            else:
                c["level"] = 2

    # dedupe by key, keep earliest/shortest? keep first occurrence
    out = []
    seen = set()
    for c in candidates:
        k = heading_key(c["text"])
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(c)
    return out


def score_headings(ref_headings, md):
    out = []
    for m in re.finditer(r"(?m)^(#{1,6})\s+(.+)$", md or ""):
        text = m.group(2).strip()
        text = re.sub(r"\s+#+\s*$", "", text).strip()
        out.append({"level": len(m.group(1)), "text": text, "key": heading_key(text)})
    out_by_key = {}
    for h in out:
        out_by_key.setdefault(h["key"], h["level"])
    ref_keys = {heading_key(r["text"]) for r in ref_headings}
    found = 0
    level_correct = 0
    missing = []
    wrong_level = []
    for r in ref_headings:
        k = heading_key(r["text"])
        if k in out_by_key:
            found += 1
            if out_by_key[k] == r["level"]:
                level_correct += 1
            else:
                wrong_level.append({"text": r["text"][:80], "expected": r["level"],
                                    "got": out_by_key[k]})
        else:
            missing.append({"text": r["text"][:80], "expected_level": r["level"],
                            "kind": r["kind"]})
    false_out = [{"level": h["level"], "text": h["text"][:80]}
                 for h in out if h["key"] not in ref_keys]
    n_ref = len(ref_headings)
    return {
        "method": "Structural/style reference headings from PDF lines with table cells, "
                  "running headers and list markers removed; exact match after whitespace "
                  "and case normalization. Proxy/estimate, not hand-labelled ground truth.",
        "ref_headings": n_ref,
        "out_headings": len(out),
        "found": found,
        "level_correct": level_correct,
        "level_accuracy_%": round(100.0 * level_correct / n_ref, 2) if n_ref else None,
        "found_%": round(100.0 * found / n_ref, 2) if n_ref else None,
        "false_output_headings_proxy": len(false_out),
        "false_examples": false_out[:8],
        "missing_examples": missing[:8],
        "wrong_level_examples": wrong_level[:8],
        "ref_examples": [{"page": r["page"], "level": r["level"], "kind": r["kind"],
                          "text": r["text"][:90]} for r in ref_headings[:10]],
    }


def score_spelling(ref, md):
    ref_text = ref["ref_text"]
    ref_tokens = tokenize(md_to_plain(ref_text))
    plain_out = md_to_plain(md)
    out_tokens = tokenize(plain_out)
    rc, oc = Counter(ref_tokens), Counter(out_tokens)
    matched = sum(min(rc[w], oc[w]) for w in rc)
    total_ref = len(ref_tokens)
    total_out = len(out_tokens)
    ref_vocab = set(rc)

    nfd_out = [t for t in out_tokens if t != nfc(t)]
    nfd_match = [t for t in nfd_out if nfc(t) in ref_vocab]
    base_map = {}
    for w in ref_vocab:
        if any(ord(c) > 127 for c in w):
            base_map.setdefault(base_letters(w), set()).add(w)
    wrong_diacritic = []
    for t in out_tokens:
        if t in ref_vocab or t in set(nfd_match):
            continue
        if not any(ord(c) > 127 for c in t):
            continue
        if base_map.get(base_letters(t)):
            wrong_diacritic.append(t)

    legacy_chars = sum(ref_text.count(c) for c in LEGACY_CHARS)
    legacy_tokens_ref = [t for t in ref_tokens if any(c in LEGACY_CHARS for c in t)]
    out_legacy = [t for t in out_tokens if any(c in LEGACY_CHARS for c in t)]
    legacy_ratio = legacy_chars / max(1, len(ref_text))

    if total_ref == 0 and total_out == 0:
        tone_status = "no_text_layer"
        tone_errors = None
    elif total_out == 0 and total_ref > 0:
        tone_status = "all_text_lost"
        tone_errors = None
    elif legacy_ratio > 0.005:
        tone_status = "legacy_source"
        tone_errors = len(nfd_match) + len(wrong_diacritic)
    else:
        tone_status = "measured"
        tone_errors = len(nfd_match) + len(wrong_diacritic)

    return {
        "ref_words": total_ref,
        "output_words": total_out,
        "matched_words": matched,
        "word_accuracy_%": round(100.0 * matched / total_ref, 2) if total_ref else None,
        "word_precision_%": round(100.0 * matched / total_out, 2) if total_out else None,
        "tone_status": tone_status,
        "nfd_output_tokens": len(nfd_out),
        "nfd_tokens_matching_ref": len(nfd_match),
        "nfd_tone_error_tokens": len(nfd_match),
        "diacritic_mismatch_proxy_tokens": len(wrong_diacritic),
        "tone_or_diacritic_error_tokens": tone_errors,
        "diacritic_error_examples": Counter(wrong_diacritic).most_common(5),
        "legacy_char_count_ref": legacy_chars,
        "legacy_char_ratio_ref": round(legacy_ratio, 4),
        "legacy_tokens_ref": len(legacy_tokens_ref),
        "legacy_tokens_output": len(out_legacy),
        "unknown_output_examples": Counter(
            [t for t in out_tokens if t not in ref_vocab]
        ).most_common(8),
        "method": "Word accuracy = multiset overlap of NFC word tokens vs PyMuPDF text layer "
                  "(case-sensitive). NFD tone errors = output tokens still in NFD matching "
                  "reference. Diacritic mismatch proxy = unknown output tokens whose base letters "
                  "match a reference token with different diacritics (inflated by source spacing "
                  "defects/homographs). Legacy detected by TCVN3 mojibake character ratio.",
    }


def extract_ref_lists(ref):
    pages_lines = ref["pages_lines"]
    page_rects = ref["page_rects"]
    items = []
    for pno, lines in enumerate(pages_lines, 1):
        rects = page_rects[pno - 1]
        for item in lines:
            if item.get("__block__"):
                continue
            if line_inside_rects(item["bbox"], rects):
                continue
            text = item["text"]
            if re.search(r"(?:\.\s*){4,}", text):
                continue
            m = REF_LIST_RE.match(text)
            if not m:
                continue
            body = norm_space(m.group("body"))
            if len(body) < 2:
                continue
            items.append({"page": pno, "marker": m.group("marker"),
                          "body": body, "x0": round(item["bbox"][0], 1)})
    # cluster x0 into nesting levels
    xs = sorted({i["x0"] for i in items})
    clusters = []
    for x in xs:
        if clusters and x - clusters[-1][-1] <= 8.0:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    reps = [c[0] for c in clusters]
    for it in items:
        if reps:
            best = min(range(len(reps)), key=lambda i: abs(reps[i] - it["x0"]))
            it["level"] = best + 1 if abs(reps[best] - it["x0"]) <= 8.0 else 1
        else:
            it["level"] = 1
    return items


def parse_output_lists(md):
    items = []
    in_fence = False
    for line in (md or "").splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not s or PAGE_RE.fullmatch(s) or s.startswith("|"):
            continue
        m = MD_LIST_RE.match(line)
        if not m:
            continue
        indent = len(m.group("indent").replace("\t", "    "))
        body = IMAGE_REF_RE.sub(" ", m.group("body"))
        body = re.sub(r"^\[[ xX]\]\s*", "", body.strip())
        body = html.unescape(body).replace("**", "").replace("*", "").replace("`", "")
        items.append({"indent": indent, "body": norm_space(body)})
    indents = sorted({i["indent"] for i in items})
    clusters = []
    for x in indents:
        if clusters and x - clusters[-1][-1] <= 3:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    reps = [c[0] for c in clusters]
    for it in items:
        if reps:
            best = min(range(len(reps)), key=lambda i: abs(reps[i] - it["indent"]))
            it["level"] = best + 1 if abs(reps[best] - it["indent"]) <= 3 else 1
        else:
            it["level"] = 1
    return items


def score_lists(ref_items, out_items):
    used = set()
    matched = 0
    level_correct = 0
    missing_examples = []
    wrong_level = []
    out_norm = [norm_space(o["body"]).lower() for o in out_items]

    for r in ref_items:
        rb = norm_space(r["body"]).lower()
        best_j, best_ratio = None, 0.0
        for j, ob in enumerate(out_norm):
            if j in used:
                continue
            ratio = difflib.SequenceMatcher(None, rb, ob).ratio()
            # Containment helps when the parser joins a wrapped item.
            if len(rb) >= 12 and (rb[:40] in ob or ob[:40] in rb):
                ratio = max(ratio, 0.78)
            if ratio > best_ratio:
                best_ratio, best_j = ratio, j
        if best_j is not None and best_ratio >= 0.62:
            used.add(best_j)
            matched += 1
            if r["level"] == out_items[best_j]["level"]:
                level_correct += 1
            else:
                if len(wrong_level) < 6:
                    wrong_level.append({
                        "text": r["body"][:80], "expected_level": r["level"],
                        "got_level": out_items[best_j]["level"],
                    })
        else:
            if len(missing_examples) < 6:
                missing_examples.append({"text": r["body"][:90], "marker": r["marker"],
                                         "page": r["page"]})
    extra = [{"text": out_items[j]["body"][:90], "level": out_items[j]["level"]}
             for j in range(len(out_items)) if j not in used]
    n_ref = len(ref_items)
    return {
        "method": "Reference markers extracted from PDF lines with x-coordinate indent "
                  "clustering; output items from markdown list lines with indent clustering. "
                  "Match by normalized text similarity >= 0.62. Proxy/estimate.",
        "ref_items": n_ref,
        "output_items": len(out_items),
        "matched": matched,
        "missing": n_ref - matched,
        "extra": len(out_items) - matched,
        "level_correct": level_correct,
        "level_accuracy_%": round(100.0 * level_correct / matched, 2) if matched else None,
        "missing_examples": missing_examples,
        "extra_examples": extra[:6],
        "wrong_level_examples": wrong_level,
    }


def score_tables(ref_tables, out_tables):
    ref_flat = [t for page_tables in ref_tables for t in page_tables]
    used = set()
    matched = 0
    columns_matched = 0
    columns_missing = 0
    unmatched_ref = []
    for r in ref_flat:
        j = next((j for j, o in enumerate(out_tables)
                  if j not in used and o["cols"] >= 2 and o["cols"] == r["cols"]), None)
        if j is not None:
            used.add(j)
            matched += 1
            columns_matched += r["cols"]
        else:
            columns_missing += r["cols"]
            unmatched_ref.append({"page": r["page"], "rows": r["rows"], "cols": r["cols"]})
    return {
        "method": "Reference tables from PyMuPDF page.find_tables (kept 2-10 columns, >=2 rows); "
                  "output pipe lines grouped across blank lines into intended tables; columns "
                  "= mode cell count. Greedy match on identical column count. "
                  "merged_cell_slots_proxy counts None cells in reference table rows.",
        "ref_tables": len(ref_flat),
        "output_tables": len(out_tables),
        "output_tables_ge2cols": sum(1 for t in out_tables if t["cols"] >= 2),
        "output_one_col_blocks": sum(1 for t in out_tables if t["cols"] < 2),
        "output_tables_missing_separator": sum(1 for t in out_tables if not t["has_separator"]),
        "output_tables_misplaced_separator": sum(1 for t in out_tables if t.get("separator_misplaced")),
        "matched_same_columns": matched,
        "columns_expected_total": sum(t["cols"] for t in ref_flat),
        "columns_matched": columns_matched,
        "columns_missing": columns_missing,
        "output_extra_tables": max(0, sum(1 for t in out_tables if t["cols"] >= 2) - matched),
        "ref_rows_total": sum(t["rows"] for t in ref_flat),
        "merged_cell_slots_proxy": sum(t["merged_slots"] for t in ref_flat),
        "output_tables_with_br": sum(1 for t in out_tables if t["has_br"]),
        "output_empty_cells": sum(t["empty_cells"] for t in out_tables),
        "ref_column_counts": [t["cols"] for t in ref_flat],
        "output_column_counts": [t["cols"] for t in out_tables],
        "unmatched_ref_examples": unmatched_ref[:6],
    }


def stray_numeric_lines(md: str):
    stray = []
    in_fence = False
    for line in (md or "").splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not s or s.startswith(("#", "|", "!", "<!--", "- ", "* ", "+ ")):
            continue
        if re.match(r"^\d+[.)]\s", s):
            continue
        if re.match(r"^(Hình|Bảng|Figure|Table|CHƯƠNG|Chương|Điều)\b", s):
            continue
        if len(s) > 100:
            continue
        toks = s.split()
        if len(toks) < 2:
            continue
        num = sum(1 for t in toks if NUMERIC_TOKEN_RE.fullmatch(t))
        if num >= 2 and num / len(toks) >= 0.4:
            stray.append(s)
    return stray


def output_images_by_page(md: str):
    counts = {}
    page = None
    for line in (md or "").splitlines():
        m = PAGE_RE.search(line)
        if m:
            page = int(re.search(r"\d+", line).group(0))
            counts.setdefault(page, 0)
            continue
        if page is not None:
            counts[page] = counts.get(page, 0) + len(
                re.findall(r"!\[[^\]]*\]\([^)]*\)", line))
    return counts


def score_images(ref, md, meta):
    page_stats = ref["page_stats"]
    vector_pages = [s["page"] for s in page_stats if s["vector_figure"]]
    out_by_page = output_images_by_page(md)
    vector_with_out = [p for p in vector_pages if out_by_page.get(p, 0) > 0]
    stray = stray_numeric_lines(md)
    out_images = int(meta.get("image_count") or 0)
    buckets = meta.get("image_buckets") or {
        "lt32": int(meta.get("image_small_lt32") or 0),
        "32_63": 0,
        "ge64": max(0, out_images - int(meta.get("image_small_lt32") or 0)),
    }
    out_meaningful = out_images - buckets["lt32"]
    ref_meaningful = ref["raster_meaningful_unique"]
    recovered = min(out_meaningful, ref_meaningful)
    lost = max(0, ref_meaningful - out_meaningful)
    spurious_tiny = max(0, buckets["lt32"] - ref["raster_tiny_unique"])
    return {
        "method": "Raster unique xrefs from PyMuPDF get_images/extract_image; tiny = min side "
                  "<32px. Output counts from parser images/PIL and markdown image refs. "
                  "Vector figure page = page with >=5 curve or diagonal line drawing ops. "
                  "Stray numeric lines = non-table/non-heading lines with >=2 numeric tokens "
                  "and >=40% numeric tokens. Estimates/proxies.",
        "ref_raster_placements": ref["raster_placements"],
        "ref_raster_unique": ref["raster_unique"],
        "ref_raster_meaningful_unique": ref_meaningful,
        "ref_raster_tiny_unique": ref["raster_tiny_unique"],
        "output_images": out_images,
        "output_image_refs": int(meta.get("image_refs") or md.count("![")),
        "output_image_buckets": buckets,
        "output_meaningful_ge32": out_meaningful,
        "raster_recovered_est": recovered,
        "raster_lost_est": lost,
        "spurious_tiny_images_est": spurious_tiny,
        "vector_figure_pages_ref": len(vector_pages),
        "vector_figure_pages": vector_pages[:20],
        "vector_pages_with_output_images": len(vector_with_out),
        "vector_figures_lost_est": len(vector_pages),
        "stray_numeric_formula_lines": len(stray),
        "stray_examples": stray[:6],
        "per_page_raster": [
            {"page": s["page"], "images": s["image_placements"],
             "vector": s["vector_figure"], "output_images": out_by_page.get(s["page"], 0)}
            for s in page_stats
        ],
    }


def norm_fin_token(t: str) -> str:
    s = unicodedata.normalize("NFC", t or "").strip()
    s = s.replace("\u2212", "-").replace("\u2013", "-")
    s = re.sub(r"\s+", "", s)
    return s


def fin_negatives(text: str) -> list[str]:
    out = []
    for m in FIN_NEG_RE.finditer(text or ""):
        tok = m.group(0)
        inner = re.sub(r"[\s()]", "", tok)
        if re.search(r"[.,]", inner) or len(re.sub(r"\D", "", inner)) >= 3:
            out.append(norm_fin_token(tok))
    return out


def fin_cell_is_numeric(cell: str):
    s = html.unescape(cell or "").strip()
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = FIN_CELL_UNIT_RE.sub("", s).strip()
    s = re.sub(r"\s+", "", s)
    if not s or not FIN_WHOLE_CELL_NUM_RE.fullmatch(s):
        return None
    return norm_fin_token(s)


def fin_table_tokens_from_cells(cells):
    """Numeric tokens in a list of row cell lists (ref table or md table)."""
    toks = []
    for cell in cells:
        s = html.unescape(cell or "")
        s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
        s = FIN_CELL_UNIT_RE.sub("", s)
        for t in FIN_CELL_TOKEN_RE.findall(s):
            if any(ch.isdigit() for ch in t) and re.search(r"\d", t):
                toks.append(norm_fin_token(t))
    return toks


def ref_table_finance(ref_tables):
    all_tokens = []
    money_tokens = []
    money_cols = 0
    money_cells = 0
    for page_tables in ref_tables:
        for t in page_tables:
            data = t.get("data") or []
            if not data:
                continue
            for row in data:
                all_tokens.extend(fin_table_tokens_from_cells(row))
            width = max((len(r) for r in data), default=0)
            if width < 2:
                continue
            # header rows = leading rows that are not mostly numeric
            first_data = 0
            for i, row in enumerate(data):
                numeric = sum(1 for c in row if fin_cell_is_numeric(c))
                if numeric and numeric / max(1, len(row)) >= 0.5:
                    break
                first_data = i + 1
            if first_data >= len(data):
                continue
            data_rows = data[first_data:]
            for ci in range(width):
                col_cells = [r[ci] if ci < len(r) else "" for r in data_rows]
                nonempty = [c for c in col_cells if (c or "").strip()]
                nums = [fin_cell_is_numeric(c) for c in nonempty]
                nums = [n for n in nums if n]
                if len(nums) >= 2 and len(nums) / max(1, len(nonempty)) >= 0.6:
                    money_cols += 1
                    money_cells += len(nums)
                    money_tokens.extend(nums)
    return all_tokens, money_tokens, money_cols, money_cells


def output_table_tokens(md: str):
    toks = []
    sep_re = re.compile(r"\|?[\s:|\-]+\|?")
    for line in (md or "").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        if sep_re.fullmatch(s) and "-" in s:
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        toks.extend(fin_table_tokens_from_cells(cells))
    return toks


def _multiset_overlap(ref, out):
    rc, oc = Counter(ref), Counter(out)
    matched = sum(min(rc[k], oc[k]) for k in rc)
    missing = list((rc - oc).elements())
    return matched, missing


def score_finance_numbers(ref, md, ref_tables, out_tables):
    ref_text = ref.get("ref_text") or ""
    out_text = md_to_plain(md)

    def metric(ref_toks, out_toks):
        matched, missing = _multiset_overlap(ref_toks, out_toks)
        return {
            "ref": len(ref_toks),
            "output": len(out_toks),
            "matched": matched,
            "recall_%": round(100.0 * matched / len(ref_toks), 2) if ref_toks else None,
            "missing_examples": missing[:8],
        }

    neg = metric(fin_negatives(ref_text), fin_negatives(out_text))
    comma = metric(FIN_COMMA_DEC_RE.findall(ref_text), FIN_COMMA_DEC_RE.findall(out_text))
    dot = metric(FIN_DOT_DEC_RE.findall(ref_text), FIN_DOT_DEC_RE.findall(out_text))
    money_ref = [norm_fin_token(m) for m in FIN_MONEY_RE.findall(ref_text)]
    money_out = [norm_fin_token(m) for m in FIN_MONEY_RE.findall(out_text)]
    money = metric(money_ref, money_out)

    ref_all, ref_money_cells, money_cols, money_cell_count = ref_table_finance(ref_tables)
    out_toks = output_table_tokens(md)
    table_nums = metric(ref_all, out_toks)
    money_cells = metric(ref_money_cells, out_toks)
    return {
        "method": "Finance-number proxies measured from PyMuPDF text layer vs output markdown. "
                  "parenthesized_negative: (number) tokens with a separator or >=3 digits, so list "
                  "markers like (1) do not count. comma_decimal: Vietnamese/European decimals such "
                  "as 3,50 or 1.234,56; dot_decimal: English-style 3.50 or 1,234.56. money_tokens: "
                  "thousand-grouped amounts and/or amounts with currency unit (VND, dong, ty, trieu, "
                  "nghin, d). tables_numeric_tokens: numeric tokens in reference PyMuPDF tables vs "
                  "numeric tokens in all output pipe-table cells (multiset recall). money_columns: "
                  "reference table columns whose non-empty data cells are >=60% numeric (>=2 numeric "
                  "cells) and recall of their numeric cell values among output table numeric tokens. "
                  "Proxy/estimate, not hand-labelled ground truth.",
        "parenthesized_negative": neg,
        "comma_decimal": comma,
        "dot_decimal": dot,
        "money_tokens": money,
        "tables_numeric_tokens": table_nums,
        "money_columns": {
            "ref_columns": money_cols,
            "ref_cells": money_cell_count,
            "output_table_numeric_tokens": len(out_toks),
            "matched_cells": money_cells["matched"],
            "recall_%": (round(100.0 * money_cells["matched"] / money_cell_count, 2)
                         if money_cell_count else None),
            "missing_examples": money_cells["missing_examples"],
        },
    }


def grade_from_metrics(sp, li, ta, im, meta):
    """Simple qualitative labels for the summary table (no hidden numbers)."""
    accents = {
        "a_legal": "OK" if (sp["word_accuracy_%"] or 0) >= 95 else "WEAK",
        "b_thesis": "WEAK",
        "c_paper": "WEAK",
        "d_textbook": "WEAK",
        "e_stats": "WEAK",
        "f_scanned": "FAIL",
        "g_legacy_tcvn3": "FAIL",
        "h_slides": "WEAK",
    }
    return accents.get(meta.get("case"), "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    ap.add_argument("--samples-dir", default=str(HERE / "samples"))
    ap.add_argument("--outputs-dir", default=str(HERE / "outputs"))
    ap.add_argument("--out", default=str(HERE / "results_vn_corpus.json"))
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    samples_dir = Path(args.samples_dir)
    outputs_dir = Path(args.outputs_dir)
    results = {}

    for entry in manifest["cases"]:
        case = entry["case"]
        pdf = samples_dir / entry["sample_file"]
        md_path = outputs_dir / f"case_{case}.md"
        meta_path = outputs_dir / f"case_{case}.meta.json"
        if not pdf.is_file() or not md_path.is_file():
            results[case] = {"error": f"missing sample or output for {case}"}
            continue
        md = md_path.read_text(encoding="utf-8")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        ref = extract_reference(pdf)
        ref_headings = extract_ref_headings(ref)
        ref_lists = extract_ref_lists(ref)
        out_lists = parse_output_lists(md)
        out_tables = parse_output_tables(md)
        sp = score_spelling(ref, md)
        hd = score_headings(ref_headings, md)
        li = score_lists(ref_lists, out_lists)
        ta = score_tables(ref["page_tables"], out_tables)
        im = score_images(ref, md, meta)
        fin = score_finance_numbers(ref, md, ref["page_tables"], out_tables)
        results[case] = {
            "case": case,
            "case_label": entry.get("case_label"),
            "doc_type": entry.get("doc_type"),
            "license": entry.get("license"),
            "title": entry.get("title"),
            "pages": entry.get("extracted_pages"),
            "source_url": entry.get("source_url"),
            "original_sha256": entry.get("original_sha256"),
            "output": {
                "chars": meta.get("chars"),
                "lines": meta.get("lines"),
                "engine": meta.get("engine"),
                "processed_by": meta.get("processed_by"),
                "seconds": meta.get("seconds"),
                "error": meta.get("error"),
                "caption_images": meta.get("caption_images"),
            },
            "part1_structure_spelling": {
                "spelling": sp,
                "tone_status": sp["tone_status"],
                "text_layer_chars": len(ref["ref_text"]),
                "headings": hd,
            },
            "part2_list_sublist": li,
            "part3_tables": ta,
            "part4_images": im,
            "part5_finance_numbers": fin,
        }
        mc = fin["money_columns"]
        print(
            f"{case}: words {sp['matched_words']}/{sp['ref_words']} "
            f"({sp['word_accuracy_%']}%) tone={sp['tone_status']} "
            f"headings {hd['level_correct']}/{hd['ref_headings']} "
            f"lists {li['matched']}/{li['ref_items']} "
            f"tables {ta['matched_same_columns']}/{ta['ref_tables']} "
            f"colsMissing={ta['columns_missing']} "
            f"raster {im['raster_recovered_est']}/{im['ref_raster_meaningful_unique']} "
            f"vectorPages={im['vector_figure_pages_ref']} "
            f"stray={im['stray_numeric_formula_lines']} "
            f"fin[neg {fin['parenthesized_negative']['matched']}/{fin['parenthesized_negative']['ref']} "
            f"commaDec {fin['comma_decimal']['matched']}/{fin['comma_decimal']['ref']} "
            f"moneyCols {mc['matched_cells']}/{mc['ref_cells']} "
            f"tabNums {fin['tables_numeric_tokens']['matched']}/{fin['tables_numeric_tokens']['ref']}]",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.write_text(json.dumps({
        "corpus": manifest.get("corpus"),
        "created": manifest.get("created"),
        "notes": [
            "No hand-labelled ground truth exists for these real documents. Metrics are "
            "automatic proxies from the PDF text layer and output markdown; see each part's "
            "'method' field and CORPUS_VN_REPORT.md for definitions and quoted examples.",
            "Qualitative cases: f_scanned has no text layer; g_legacy_tcvn3 is TCVN3 mojibake "
            "and the engine emitted no text at all.",
        ],
        "cases": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
