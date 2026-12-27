"""Repair tables whose columns were merged by OpenDataLoader's local Java mode.

OpenDataLoader's ``table_method="cluster"`` detects booktabs LaTeX tables
(no vertical rules) correctly in row count and bounding box, but can merge
several right-hand columns into one cell. ``pymupdf.Page.find_tables()``
uses word coordinates and separates those columns correctly.

This module matches each ODL table node (from its JSON output) against a
PyMuPDF table in the same bounding box and replaces only that markdown
table when PyMuPDF yields strictly more columns with compatible rows.
It is optional: if PyMuPDF is missing or no better table is found, the
original OpenDataLoader markdown is returned unchanged.
"""
from __future__ import annotations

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


def _escape_cell(value: Any) -> str:
    text = "" if value is None else str(value).replace("\r", " ")
    text = " ".join(line.strip() for line in text.splitlines() if line.strip())
    return text.replace("|", "\\|").strip()


def _markdown_table(rows: List[List[Any]]) -> str:
    """Render extracted table rows as a GitHub-flavoured markdown table."""
    cleaned = [[_escape_cell(c) for c in row] for row in rows]
    width = max((len(row) for row in cleaned), default=0)
    if width == 0 or len(cleaned) == 0:
        return ""
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    header = cleaned[0]
    body = cleaned[1:]
    lines = ["|" + "|".join(header) + "|", "|" + "|".join(["---"] * width) + "|"]
    lines.extend("|" + "|".join(row) + "|" for row in body)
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
                    parts.append(content.strip())
                elif isinstance(kid, dict):
                    parts.extend(_kid_texts(kid))
            row_texts.append(" ".join(parts))
        if any(row_texts):
            rows.append(row_texts)
    return rows


def _kid_texts(node: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    content = node.get("content")
    if isinstance(content, str) and content.strip():
        out.append(content.strip())
    for kid in node.get("kids") or []:
        if isinstance(kid, dict):
            out.extend(_kid_texts(kid))
    return out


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
    # Prefer row count and header match when a page has several tables.
    expected_lines = len(odl_rows) + 2  # header + separator + data rows
    for match in matches:
        lines = [l for l in match.group(0).splitlines() if l.strip()]
        if len(lines) == expected_lines and (not first_cell or first_cell in lines[0]):
            return match
    if first_cell:
        for match in matches:
            if first_cell in match.group(0).splitlines()[0]:
                return match
    return matches[0]


def repair_merged_tables(
    markdown: str,
    pdf_path: Path,
    json_data: Optional[Dict[str, Any]],
    min_iou: float = 0.80,
) -> Tuple[str, int]:
    """Replace ODL tables with better-column PyMuPDF tables, in place.

    Returns (updated_markdown, number_of_repaired_tables).
    """
    if not json_data:
        return markdown, 0
    nodes = _odl_table_nodes(json_data)
    if not nodes:
        return markdown, 0
    try:
        import pymupdf
    except ImportError:
        logger.debug("pymupdf not installed; skipping table column repair.")
        return markdown, 0

    repaired_count = 0
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            page_tables: Dict[int, List[Any]] = {}
            replaced_spans: set = set()
            for node in nodes:
                pno = int(node.get("page number") or 0) - 1
                if pno < 0 or pno >= len(doc):
                    continue
                if pno not in page_tables:
                    try:
                        page_tables[pno] = list(doc[pno].find_tables().tables)
                    except Exception as exc:
                        logger.debug("PyMuPDF find_tables failed on page %d: %s", pno + 1, exc)
                        page_tables[pno] = []

                odl_bbox = node["bounding box"]
                if len(odl_bbox) != 4:
                    continue
                x0, y0, x1, y1 = (float(v) for v in odl_bbox)
                # ODL JSON bbox uses PDF bottom-left origin; PyMuPDF top-left.
                # Use this page's height: mixed-size documents differ per page.
                page_height = float(doc[pno].rect.height)
                converted = (x0, page_height - y1, x1, page_height - y0)
                odl_rows = _odl_table_to_rows(node)
                odl_cols = int(node.get("number of columns") or 0)
                odl_row_count = int(node.get("number of rows") or len(odl_rows))
                if not odl_rows:
                    continue

                best = None
                for pdf_table in page_tables[pno]:
                    pdf_bbox = tuple(float(v) for v in pdf_table.bbox)
                    iou = _bbox_iou(converted, pdf_bbox)
                    # ODL bbox may include the caption, shrinking IoU even for
                    # the right table; accept strong containment of the
                    # smaller box as a match too.
                    if iou < min_iou and not (
                        iou >= 0.5 and _bbox_containment(converted, pdf_bbox) >= 0.8
                    ):
                        continue
                    extracted = pdf_table.extract()
                    if not extracted:
                        continue
                    ncols = max(len(r) for r in extracted)
                    nrows = len(extracted)
                    # Need more columns and roughly the same number of rows.
                    if ncols <= odl_cols:
                        continue
                    if abs(nrows - odl_row_count) > max(2, int(odl_row_count * 0.15)):
                        continue
                    score = (ncols, iou)
                    if best is None or score > best[0]:
                        best = (score, extracted)
                if best is None:
                    continue

                repaired = _markdown_table(best[1])
                if not repaired:
                    continue
                # Apply to the matching markdown table on this page.
                replaced = _replace_in_page(
                    markdown, pno + 1, odl_rows, repaired, replaced_spans
                )
                if replaced is not markdown:
                    markdown = replaced
                    repaired_count += 1
                    logger.info(
                        "Table column repair: page %d, %d -> %d columns (%d rows)",
                        pno + 1, odl_cols, best[0][0], len(best[1]),
                    )
    except Exception as exc:
        logger.warning("Table column repair skipped: %s", exc)
        return markdown, repaired_count
    return markdown, repaired_count


def _replace_in_page(
    markdown: str,
    page_no: int,
    odl_rows: List[List[str]],
    repaired: str,
    replaced_spans: Optional[set] = None,
) -> str:
    slices = _page_slices(markdown)
    # Without PAGE markers the whole document is one unnumbered slice;
    # still repair there instead of silently doing nothing.
    if len(slices) == 1 and slices[0][0] is None:
        slices = [(page_no, slices[0][1], slices[0][2])]
    for pno, start, end in slices:
        if pno != page_no:
            continue
        match = _find_table_in_slice(markdown[start:end], odl_rows)
        if match is None:
            continue
        if replaced_spans is not None:
            # Key by page + header cell: offsets shift after each repair.
            key = (page_no, (odl_rows[0][0] if odl_rows and odl_rows[0] else ""))
            if key in replaced_spans:
                continue
            replaced_spans.add(key)
        return (
            markdown[: start + match.start()]
            + repaired.rstrip("\n")
            + markdown[start + match.end() :]
        )
    return markdown
