"""Repair tables from OpenDataLoader using the PDF text/geometry.

OpenDataLoader's local Java table mode can merge right-hand columns, drop a
table completely, or emit numeric rows as bullets.  ``pymupdf.Page.find_tables``
uses word coordinates and gives a second structural signal.  This module:

* matches each PyMuPDF table on a page to an OpenDataLoader table node by
  bounding box and replaces the Markdown table when the PDF table keeps more
  columns / rows (or fixes a defective fragment);
* inserts tables that OpenDataLoader dropped by locating their text region in
  the page Markdown (or by inserting next to the nearest preceding text block);
* writes a clean GitHub Markdown table: header, immediate ``|---|`` separator,
  no blank lines, HTML entities unescaped, ``<br>`` flattened to a space;
* leaves TOC dot-leader tables alone (they are kept as lists).

Merged cells are flattened to empty cells: Markdown pipe tables cannot express
rowspan/colspan.  The remaining merged-cell limitation is documented in
TABLE_HEADING_REPORT.md.
"""
from __future__ import annotations

import html
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_MD_TABLE_RE = re.compile(
    r"(?m)^[ \t]*\|[^\n]*\|[ \t]*\n[ \t]*\|[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)*\|?[ \t]*\n"
    r"(?:[ \t]*\|[^\n]*\|[ \t]*\n?)+"
)
_PAGE_MARK_RE = re.compile(r"<!--\s*PAGE\s+(\d+)\s*-->")
_SEP_RE = re.compile(r"^\s*\|?[\s:|-]*\|?\s*$")
_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_TOC_DOTS_RE = re.compile(r"(?:\.\s*){4,}")
_NUMERIC_TOKEN_RE = re.compile(r"[-+()%.,]*\d[\d.,%()\-+]*")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _clean_cell_text(value: Any) -> str:
    """Unescape entities, flatten <br>, and collapse whitespace in a cell."""
    if value is None:
        return ""
    text = str(value)
    # Two passes catch &amp;lt;br&amp;gt; written by a nested HTML layer.
    text = html.unescape(html.unescape(text))
    text = _BR_RE.sub(" ", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _escape_cell(value: Any) -> str:
    text = _clean_cell_text(value)
    return text.replace("|", "\\|").strip()


def _compact_sparse_rows(cleaned: List[List[str]]) -> List[List[str]]:
    """Collapse spacer/staggered columns from merged-cell geometry.

    PyMuPDF splits a visually 2-column merged table into 6 columns with
    empty spacers and alternating label positions; a wrapped header cell
    also leaves a continuation row (``tháng``) under the header.  Merge
    adjacent columns that data rows never fill together, fold a lone
    continuation cell into the header above it, drop empty columns.
    """
    if len(cleaned) < 2:
        return cleaned
    width = len(cleaned[0])
    empty_cols = [c for c in range(width) if all(not r[c] for r in cleaned)]
    if empty_cols:
        keep = [c for c in range(width) if c not in empty_cols]
        cleaned = [[r[c] for c in keep] for r in cleaned]
    changed = True
    while changed and len(cleaned[0]) > 2:
        changed = False
        w = len(cleaned[0])
        for c in range(w - 1):
            if any(r[c] and r[c + 1] for r in cleaned[1:]):
                continue
            header_right = cleaned[0][c + 1]
            if cleaned[0][c] and header_right:
                if c + 2 >= w or cleaned[0][c + 2]:
                    continue
                cleaned[0][c + 2] = header_right
            for r in cleaned:
                r[c] = r[c] or r[c + 1]
            cleaned = [r[:c + 1] + r[c + 2:] for r in cleaned]
            changed = True
            break
    while len(cleaned[0]) > 2 and all(not r[-1] for r in cleaned):
        cleaned = [r[:-1] for r in cleaned]
    # Sparse merged-cell grids: drop an empty-header spacer column that has
    # almost no data, then fold an empty-header continuation column back into
    # the previous column (the extractor split one visual cell into two).
    header_filled = sum(1 for c in cleaned[0] if str(c).strip()) if cleaned else 0
    if (len(cleaned) > 1 and len(cleaned[0]) >= 4
            and header_filled >= 3 and header_filled >= 0.5 * len(cleaned[0])):
        width = len(cleaned[0])
        data = cleaned[1:]

        def duplicate_only(col):
            for r in data:
                v = r[col].strip()
                if not v:
                    continue
                if not any(v == r[k].strip() for k in range(width) if k != col):
                    return False
            return True

        header_short = all(len(str(t)) <= 30 for t in cleaned[0])
        keep = [
            c for c in range(width)
            if str(cleaned[0][c]).strip() or not header_short or not duplicate_only(c)
        ]
        if len(keep) < width and len(keep) >= 2:
            cleaned = [[r[c] for c in keep] for r in cleaned]
        width = len(cleaned[0])
        c = 1
        while c < width:
            if not str(cleaned[0][c]).strip() and header_short:
                both = punct = 0
                for r in cleaned[1:]:
                    left = str(r[c - 1]).strip()
                    right = str(r[c]).strip()
                    if left and right:
                        both += 1
                        if left.endswith((",", ";")):
                            punct += 1
                if both and punct >= 0.6 * both:
                    for r in cleaned:
                        left = str(r[c - 1]).strip()
                        right = str(r[c]).strip()
                        r[c - 1] = (left + " " + right).strip() if left and right else (left or right)
                    cleaned = [r[:c] + r[c + 1:] for r in cleaned]
                    width -= 1
                    continue
            c += 1
    # Wrapped header: second row holds one dangling cell under a header
    # cell and nothing else -> fold it into that header cell.
    if len(cleaned) > 2:
        filled = [c for c, v in enumerate(cleaned[1]) if v]
        if len(filled) == 1 and cleaned[0][filled[0]]:
            c = filled[0]
            cleaned[0][c] = (cleaned[0][c] + " " + cleaned[1][c]).strip()
            cleaned = [cleaned[0]] + cleaned[2:]
    return cleaned


def _markdown_table(rows: List[List[Any]]) -> str:
    """Render extracted table rows as a clean GitHub-flavoured table."""
    cleaned: List[List[str]] = []
    for row in rows or []:
        cells = [_escape_cell(c) for c in (row or [])]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max((len(row) for row in cleaned), default=0)
    if width < 2:
        return ""
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    cleaned = _compact_sparse_rows(cleaned)
    width = len(cleaned[0])
    header = cleaned[0]
    lines = ["|" + "|".join(header) + "|", "|" + "|".join(["---"] * width) + "|"]
    lines.extend("|" + "|".join(row) + "|" for row in cleaned[1:])
    return "\n".join(lines) + "\n"


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Intersection over union for two (x0, y0, x1, y1) rectangles."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _bbox_containment(a, b) -> float:
    """Intersection over the smaller box's area (1.0 = one contains other)."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    smaller = min(
        max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]),
        max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]),
    )
    return inter / smaller if smaller > 0 else 0.0


def _odl_table_nodes(json_data: Any) -> List[Dict[str, Any]]:
    """Collect table nodes from the OpenDataLoader JSON tree."""
    nodes: List[Dict[str, Any]] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get("type") == "table" and isinstance(obj.get("bounding box"), list):
                nodes.append(obj)
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(json_data)
    return nodes


def _kid_texts(node: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    content = node.get("content")
    if isinstance(content, str) and content.strip():
        out.append(content.strip())
    for kid in node.get("kids") or []:
        if isinstance(kid, dict):
            out.extend(_kid_texts(kid))
    return out


def _odl_table_to_rows(node: Dict[str, Any]) -> List[List[str]]:
    rows: List[List[str]] = []
    for row in node.get("rows") or []:
        cells = row.get("cells") or []
        row_texts: List[str] = []
        for cell in cells:
            parts: List[str] = []
            for kid in cell.get("kids") or []:
                content = kid.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(_clean_cell_text(content))
                elif isinstance(kid, dict):
                    parts.extend(_clean_cell_text(t) for t in _kid_texts(kid))
            row_texts.append(" ".join(p for p in parts if p))
        if any(row_texts):
            rows.append(row_texts)
    return rows


def _page_slices(markdown: str) -> List[Tuple[Optional[int], int, int]]:
    """Return (page number, start, end) slices delimited by PAGE markers."""
    matches = list(_PAGE_MARK_RE.finditer(markdown))
    if not matches:
        return [(None, 0, len(markdown))]
    slices: List[Tuple[Optional[int], int, int]] = []
    if matches[0].start() > 0:
        slices.append((None, 0, matches[0].start()))
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        slices.append((int(match.group(1)), start, end))
    return slices


def _find_table_in_slice(slice_text: str, odl_rows: List[List[str]]) -> Optional[re.Match]:
    """Locate the markdown table matching the ODL row count / first cell."""
    first_cell = (odl_rows[0][0] if odl_rows and odl_rows[0] else "").strip()
    matches = list(_MD_TABLE_RE.finditer(slice_text))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    expected_lines = len(odl_rows) + 2
    for match in matches:
        lines = [l for l in match.group(0).splitlines() if l.strip()]
        if len(lines) == expected_lines and (not first_cell or first_cell in lines[0]):
            return match
    if first_cell:
        for match in matches:
            if first_cell in match.group(0).splitlines()[0]:
                return match
    return matches[0]


def _is_toc_rows(rows: List[List[Any]]) -> bool:
    if not rows:
        return False
    dotted = 0
    for row in rows:
        if any(_TOC_DOTS_RE.search(_clean_cell_text(c)) for c in row or []):
            dotted += 1
    return dotted >= max(1, int(len(rows) * 0.4))


def _pdf_table_quality_ok(rows: List[List[str]], ncols: int) -> bool:
    """Reject sparse merged-cell misdetections from PyMuPDF find_tables."""
    if not rows or ncols < 2:
        return False
    header_idx = 0
    r0 = list(rows[0]) + [""] * (ncols - len(rows[0]))
    r0_filled = sum(1 for c in r0 if str(c).strip())
    # Allow a merged title/banner row above the real column header row
    # (e.g. "TRANSACTIONS" spanning all columns, or title + account metadata).
    if len(rows) >= 3 and ncols >= 3 and (r0_filled == 1 or (r0_filled == 2 and ncols >= 5)):
        r1 = list(rows[1]) + [""] * (ncols - len(rows[1]))
        r1_filled = sum(1 for c in r1 if str(c).strip())
        if r1_filled >= max(2, int(0.6 * ncols + 0.999)):
            header_idx = 1
    header = list(rows[header_idx]) + [""] * (ncols - len(rows[header_idx]))
    header_filled = sum(1 for c in header if str(c).strip())
    if header_filled < max(2, int(0.6 * ncols + 0.999)):
        return False
    if ncols > 4:
        data = rows[header_idx + 1:]
        if not data:
            return False
        filled = sum(
            1 for r in data for c in range(ncols)
            if c < len(r) and str(r[c]).strip()
        )
        if filled / float(ncols * len(data)) < 0.45:
            return False
        empty_cols = sum(
            1 for c in range(ncols)
            if all(not (c < len(r) and str(r[c]).strip()) for r in data)
        )
        if empty_cols > 0.25 * ncols:
            return False
    return True


def _extract_pdf_tables(page) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        found = page.find_tables()
    except Exception as exc:
        logger.debug("PyMuPDF find_tables failed: %s", exc)
        return out
    for ft in getattr(found, "tables", []) or []:
        try:
            raw_rows = ft.extract() or []
        except Exception:
            continue
        rows = []
        for row in raw_rows:
            cells = [_clean_cell_text(c) for c in (row or [])]
            if any(cells):
                rows.append(cells)
        if len(rows) < 2:
            continue
        ncols = max((len(r) for r in rows), default=0)
        # Allow wide tables (datasheets) up to 16 columns, but only when the
        # extraction looks like a real table: a mostly-filled header row and
        # enough filled data cells. Merged-cell misdetections come back as a
        # wide grid with empty header cells and sparse columns; those must not
        # replace a coherent engine table.
        if ncols < 2 or ncols > 16:
            continue
        if not _pdf_table_quality_ok(rows, ncols):
            continue
        if _is_toc_rows(rows):
            continue
        out.append({
            "bbox": tuple(float(v) for v in ft.bbox),
            "rows": rows,
            "ncols": ncols,
        })
    return out


def _split_cells(line: str) -> List[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", body)]


def _is_sep(line: str) -> bool:
    return bool(_SEP_RE.fullmatch(line.strip())) and "-" in line


def _md_table_blocks(page_text: str) -> List[Dict[str, Any]]:
    """Return pipe-table blocks in page_text with character offsets."""
    lines = page_text.splitlines(keepends=True)
    offsets = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    blocks: List[Dict[str, Any]] = []
    i = 0
    n = len(lines)
    while i < n:
        if not lines[i].strip().startswith("|"):
            i += 1
            continue
        start_line = i
        group = [lines[i]]
        width = len(_split_cells(lines[i]))
        i += 1
        while i < n:
            if lines[i].strip().startswith("|"):
                group.append(lines[i])
                if not _is_sep(lines[i]):
                    width = len(_split_cells(lines[i]))
                i += 1
                continue
            if lines[i].strip() == "":
                j = i
                while j < n and lines[j].strip() == "":
                    j += 1
                if j < n and lines[j].strip().startswith("|"):
                    # A blank line only continues the same table. A following
                    # pipe table with a different width is a separate table
                    # (for example a 2-column note next to a 15-column rate
                    # table); merging them would make the repair layer delete
                    # the wider table when it replaces the smaller one.
                    next_width = len(_split_cells(lines[j]))
                    if next_width == width:
                        group.extend(lines[i:j])
                        group.append(lines[j])
                        i = j + 1
                        continue
            break
        end_line = i - 1
        while end_line >= start_line and lines[end_line].strip() == "":
            end_line -= 1
        raw = "".join(lines[start_line:end_line + 1])
        start = offsets[start_line]
        end = offsets[end_line] + len(lines[end_line])
        rows = []
        for ln in raw.splitlines():
            if ln.strip().startswith("|") and not _is_sep(ln):
                cells = [_clean_cell_text(c) for c in _split_cells(ln)]
                if any(cells):
                    rows.append(cells)
        blocks.append({"start": start, "end": end, "raw": raw, "rows": rows})
    return blocks


def _tokens(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(html.unescape(text or ""))]


def _block_overlap_score(block_rows: List[List[str]], needle_rows: List[List[str]]) -> float:
    btxt = " ".join(c for r in block_rows for c in r)
    ntxt = " ".join(c for r in needle_rows for c in r)
    bt, nt = set(_tokens(btxt)), set(_tokens(ntxt))
    if not nt:
        return 0.0
    return len(bt & nt) / len(nt)


def _find_block_for_rows(blocks: List[Dict[str, Any]], needle_rows: List[List[str]]) -> Optional[Dict[str, Any]]:
    best = None
    best_score = 0.0
    for block in blocks:
        score = _block_overlap_score(block["rows"], needle_rows)
        if score > best_score:
            best, best_score = block, score
    if best is not None and best_score >= 0.35:
        return best
    return None


def _find_text_run(page_text: str, rows: List[List[str]]) -> Optional[Tuple[int, int]]:
    """Find a contiguous Markdown text region that holds this PDF table."""
    corpus_tokens = set()
    corpus_numeric = set()
    for row in rows:
        for cell in row:
            toks = _tokens(cell)
            corpus_tokens.update(toks)
            corpus_numeric.update(t for t in toks if _NUMERIC_TOKEN_RE.fullmatch(t))
    if not corpus_tokens:
        return None

    lines = page_text.splitlines(keepends=True)
    offsets = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    matched = []
    for idx, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith(("|", "!", "<!--", "```")):
            matched.append(False)
            continue
        s = re.sub(r"^[ \t]*#{1,6}[ \t]+", "", s)
        s = re.sub(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+", "", s)
        toks = _tokens(s)
        if len(toks) < 2:
            matched.append(False)
            continue
        overlap = sum(1 for t in toks if t in corpus_tokens) / len(toks)
        nums = [t for t in toks if _NUMERIC_TOKEN_RE.fullmatch(t)]
        num_in = sum(1 for t in nums if t in corpus_numeric)
        is_match = (
            (overlap >= 0.8 and (len(toks) - len(nums) >= 1 or num_in >= 2))
            or (len(nums) >= 2 and num_in == len(nums) and overlap >= 0.6)
        )
        matched.append(is_match)

    runs = []
    i = 0
    n = len(lines)
    while i < n:
        if not matched[i]:
            i += 1
            continue
        start = i
        end = i
        j = i + 1
        while j < n:
            if matched[j]:
                end = j
                j += 1
                continue
            if lines[j].strip() == "":
                k = j
                while k < n and lines[k].strip() == "":
                    k += 1
                if k < n and matched[k]:
                    j = k
                    continue
            break
        run_text = " ".join(_tokens("".join(lines[start:end + 1])))
        run_tokens = set(run_text.split())
        matched_rows = 0
        for row in rows:
            rt = set(_tokens(" ".join(c for c in row)))
            if rt and len(rt & run_tokens) / len(rt) >= 0.5:
                matched_rows += 1
        run_toks = _tokens("".join(lines[start:end + 1]))
        single_numeric = (
            end == start and len(run_toks) >= 2
            and all(_NUMERIC_TOKEN_RE.fullmatch(t) for t in run_toks)
            and all(t in corpus_numeric for t in run_toks)
        )
        if ((end - start + 1) >= 2 and matched_rows >= max(2, int(len(rows) * 0.4))) or single_numeric:
            runs.append((max(matched_rows, 2 if single_numeric else 0), end - start + 1, start, end))
        i = max(j, end + 1)
    if not runs:
        return None
    runs.sort(reverse=True)
    _, _, start, end = runs[0]
    return offsets[start], offsets[end] + len(lines[end])


def _norm_key(text: str) -> str:
    text = html.unescape(text or "").lower()
    return re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)


def _anchor_offset(page_text: str, page, bbox: Tuple[float, float, float, float]) -> int:
    """Find a Markdown insertion offset near the table's vertical position."""
    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        blocks = []
    before = []
    for b in blocks:
        if len(b) < 5:
            continue
        x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], b[4]
        if not isinstance(text, str) or not text.strip():
            continue
        if y1 <= bbox[1] + 1.0 and y0 >= 0:
            before.append((y1, text))
    before.sort(reverse=True)
    lines = page_text.splitlines(keepends=True)
    offsets = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    line_keys = [_norm_key(ln) for ln in lines]
    for _, text in before[:12]:
        for cand in reversed([t.strip() for t in text.splitlines() if t.strip()]):
            ck = _norm_key(cand)
            if len(ck) < 4:
                continue
            for idx, lk in enumerate(line_keys):
                if lk and (ck in lk or lk in ck):
                    return offsets[idx] + len(lines[idx])
    return len(page_text)


def _apply_edits(page_text: str, edits: List[Dict[str, Any]]) -> str:
    if not edits:
        return page_text
    # Drop edits that overlap a replacement already chosen; apply from the end.
    edits = sorted(edits, key=lambda e: (e["start"], e.get("y", 0.0)), reverse=True)
    text = page_text
    last_start = len(text) + 1
    for edit in edits:
        start, end, repl = edit["start"], edit["end"], edit["replacement"]
        if end > last_start:
            continue
        if start == end and repl:
            if not repl.startswith("\n"):
                repl = "\n\n" + repl
            if not repl.endswith("\n"):
                repl += "\n"
        text = text[:start] + repl + text[end:]
        last_start = start
    return text


def _do_page_tables(
    markdown: str,
    page_text: str,
    page_no: int,
    page,
    odl_nodes: List[Dict[str, Any]],
    page_height: float,
) -> Tuple[str, int]:
    pdf_tables = _extract_pdf_tables(page)
    blocks = _md_table_blocks(page_text)
    used_blocks: set = set()
    edits: List[Dict[str, Any]] = []
    repaired = 0
    odl_used: set = set()

    image_ref_re = re.compile(r"!\[[^\]]*\]\([^)]*\)")

    def with_lost_images(md: str, old_text: str) -> str:
        refs = [r for r in image_ref_re.findall(old_text or "") if r not in md]
        if refs:
            md = md.rstrip("\n") + "\n\n" + "\n".join(dict.fromkeys(refs)) + "\n"
        return md

    def bbox_in_pdf(node: Dict[str, Any], bbox: Tuple[float, float, float, float]) -> float:
        ob = node.get("bounding box")
        if not isinstance(ob, list) or len(ob) != 4:
            return 0.0
        x0, y0, x1, y1 = (float(v) for v in ob)
        conv = (x0, page_height - y1, x1, page_height - y0)
        iou = _bbox_iou(conv, bbox)
        if iou >= 0.5 or (iou >= 0.3 and _bbox_containment(conv, bbox) >= 0.7):
            return iou
        return 0.0

    # Sort PDF tables top-to-bottom so anchor insertions at the same offset
    # keep the page's vertical order.
    for pdf_table in sorted(pdf_tables, key=lambda t: t["bbox"][1]):
        rows = pdf_table["rows"]
        bbox = pdf_table["bbox"]
        odl_match = None
        best_iou = 0.0
        for idx, node in enumerate(odl_nodes):
            if idx in odl_used:
                continue
            iou = bbox_in_pdf(node, bbox)
            if iou > best_iou:
                best_iou, odl_match = iou, (idx, node)
        if odl_match is None:
            # Bounding boxes can differ when the engine merges/splits a table.
            # Fall back to row-token overlap so the table can still match.
            best_overlap = 0.0
            for idx, node in enumerate(odl_nodes):
                if idx in odl_used:
                    continue
                odl_rows = _odl_table_to_rows(node)
                if not odl_rows:
                    continue
                overlap = _block_overlap_score(rows, odl_rows)
                if overlap > best_overlap:
                    best_overlap, odl_match = overlap, (idx, node)
            if best_overlap < 0.5:
                odl_match = None
        use_odl = None
        if odl_match is not None:
            idx, node = odl_match
            odl_rows = _odl_table_to_rows(node)
            odl_cols = int(node.get("number of columns") or 0) or max((len(r) for r in odl_rows), default=0)
            odl_nrows = int(node.get("number of rows") or len(odl_rows))
            # Replace only when the PDF table recovers columns/rows that the
            # engine lost. If the engine table already has as many columns
            # (for example the wide ACB rate tables), keep it untouched.
            needs_pdf = (
                pdf_table["ncols"] > odl_cols
                or len(rows) > max(1, odl_nrows + 1)
            )
            if needs_pdf:
                use_odl = (idx, node, odl_rows)
            else:
                odl_used.add(idx)
                continue
        if use_odl is not None:
            idx, node, odl_rows = use_odl
            odl_used.add(idx)
            block = _find_block_for_rows(blocks, odl_rows)
            if block is None:
                block = _find_block_for_rows(blocks, rows)
            if block is not None and id(block) not in used_blocks:
                md = _markdown_table(rows)
                if md:
                    md = with_lost_images(md, block["raw"])
                    used_blocks.add(id(block))
                    edits.append({"start": block["start"], "end": block["end"],
                                  "replacement": "\n" + md, "y": bbox[1]})
                    repaired += 1
                    continue
        # Missing ODL node (engine dropped the table) or unmatched node.
        # If a markdown table with these rows already exists and already has
        # as many columns as the PDF table, do not replace or duplicate it.
        existing = _find_block_for_rows(blocks, rows)
        if existing is not None and id(existing) not in used_blocks:
            existing_cols = max((len(r) for r in existing["rows"]), default=0)
            if pdf_table["ncols"] <= existing_cols:
                used_blocks.add(id(existing))
                continue
            md = _markdown_table(rows)
            if md:
                md = with_lost_images(md, existing["raw"])
                used_blocks.add(id(existing))
                edits.append({"start": existing["start"], "end": existing["end"],
                              "replacement": "\n" + md, "y": bbox[1]})
                repaired += 1
                continue
        span = _find_text_run(page_text, rows)
        if span is not None:
            start, end = span
            md = _markdown_table(rows)
            if md:
                md = with_lost_images(md, page_text[start:end])
                edits.append({"start": start, "end": end,
                              "replacement": "\n" + md, "y": bbox[1]})
                repaired += 1
                continue
        anchor = _anchor_offset(page_text, page, bbox)
        md = _markdown_table(rows)
        if md:
            edits.append({"start": anchor, "end": anchor,
                          "replacement": "\n\n" + md, "y": bbox[1]})
            repaired += 1

    if not edits:
        return page_text, 0
    new_text = _apply_edits(page_text, edits)
    return new_text, repaired


def repair_merged_tables(
    markdown: str,
    pdf_path: Path,
    json_data: Optional[Dict[str, Any]],
    min_iou: float = 0.80,
) -> Tuple[str, int]:
    """Repair merged/dropped ODL tables with PDF-coordinate tables.

    Returns (updated_markdown, number_of_repaired_or_inserted_tables).
    """
    if not markdown:
        return markdown, 0
    try:
        import pymupdf
    except ImportError:
        logger.debug("pymupdf not installed; skipping table repair.")
        return markdown, 0
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            nodes = _odl_table_nodes(json_data or {})
            by_page: Dict[int, List[Dict[str, Any]]] = {}
            for node in nodes:
                try:
                    pno = int(node.get("page number") or 0)
                except (TypeError, ValueError):
                    continue
                if 1 <= pno <= len(doc):
                    by_page.setdefault(pno, []).append(node)

            slices = _page_slices(markdown)
            # With no page markers, try page 1's tables against the whole doc.
            if len(slices) == 1 and slices[0][0] is None:
                page_items = [(1, slices[0][1], slices[0][2])]
            else:
                page_items = [(p, s, e) for p, s, e in slices if p is not None]
            out_parts: List[str] = []
            cursor = 0
            repaired_total = 0
            # Keep any preface and the page markers exactly where they were.
            for pno, start, end in page_items:
                if start < cursor:
                    continue
                page_text = markdown[start:end]
                new_page, count = _do_page_tables(
                    markdown, page_text, pno, doc[pno - 1],
                    by_page.get(pno, []), float(doc[pno - 1].rect.height),
                )
                out_parts.append(markdown[cursor:start] + new_page)
                cursor = end
                repaired_total += count
            out_parts.append(markdown[cursor:])
            new_markdown = "".join(out_parts)
            if repaired_total:
                logger.info("Table repair: %d table(s) replaced/inserted.", repaired_total)
            return new_markdown, repaired_total
    except Exception as exc:
        logger.warning("Table repair skipped: %s", exc)
        return markdown, 0


def _replace_in_page(
    markdown: str,
    page_no: int,
    odl_rows: List[List[str]],
    repaired: str,
    replaced_spans: Optional[set] = None,
) -> str:
    slices = _page_slices(markdown)
    if len(slices) == 1 and slices[0][0] is None:
        slices = [(page_no, slices[0][1], slices[0][2])]
    for pno, start, end in slices:
        if pno != page_no:
            continue
        match = _find_table_in_slice(markdown[start:end], odl_rows)
        if match is None:
            continue
        if replaced_spans is not None:
            key = (page_no, (odl_rows[0][0] if odl_rows and odl_rows[0] else ""))
            if key in replaced_spans:
                continue
            replaced_spans.add(key)
        return (
            markdown[: start + match.start()]
            + repaired.rstrip("\n")
            + markdown[start + match.end():]
        )
    return markdown
