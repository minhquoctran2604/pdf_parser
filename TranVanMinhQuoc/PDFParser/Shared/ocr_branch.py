"""Selective OCR branch (Xiaomi-OCR-0 via local llama-server).

Three environment modes (``PDF_PARSER_OCR``):

* ``off`` (default) - do nothing.  The rule-parse path stays byte-identical.
* ``auto`` - score every page with the decision logic below.  OCR a page only
  when its score reaches ``OCR_THRESHOLD`` (0.75).
* ``always`` - OCR every page.  Used to measure the quality/time ceiling.

Per-page decision signals and weights (all conditions are general rules; no
file name, case name or page number is special-cased):

==================== ===== =====================================================
signal               weight condition (fires when)
==================== ===== =====================================================
empty_text_layer     1.00  page text layer has < 20 characters OR < 3 words
                           (scanned / empty text layer page)
unusual_fonts        0.85  >= 5% of page characters are in a symbol/dingbat/
                           Type3 font or in a Private Use / replacement glyph,
                           OR >= 5% of markdown characters are PUA/replacement
garbled_text         0.80  >= 10% of alphabetic tokens (at least 3 tokens)
                           look case-garbled (>= 3 lower/upper alternations)
sparse_or_missing    0.80  a markdown pipe table (< 8 cols) is sparse (header
_table                      fill < 0.60 with >= 3 cols, OR data fill < 0.45
                            with > 4 cols, OR > 25% empty cols with > 4 cols)
                            OR PyMuPDF ruled table detection finds more tables
                            than markdown OR >= 2 lines contain interleaved
                            numbered form fields
merged_columns       0.80  a 3..7-column markdown table has an empty header
                           cell in a column holding significant data, OR >= 2
                           packed multi-row cells (many numbers collapsed into
                           one cell)
reversed_reading     0.80  >= 3 numbered markers (``1.`` / ``1)``) on the page
_order                      and >= 2 true descents (excluding list restarts
                            back to ``1.`` after an ascending run)
false_headings       0.60  >= 1 markdown heading (``#`` .. ``######``) is a
                           false heading (numeric row, long sentence, TOC dot
                           leader, page header/footer, code/math fragment)
==================== ===== =====================================================

``score = min(1.0, sum(weights of fired signals))``; ``action = ocr`` when
``score >= OCR_THRESHOLD`` (0.75).  A single borderline signal below 0.75
(for example ``unusual_fonts`` 0.70 or ``false_headings`` 0.60) is logged but
does not trigger OCR unless another signal adds weight.  Every page decision (fired signals, score, reasons, and
for rule pages the reason OCR did not fire) is stored in output metadata under
``ocr_branch.pages``.

The local client talks only to a local llama-server URL (localhost / 127.0.0.1
/ ::1).  External URLs are rejected.  On timeout, client error, empty output
or an over-budget page the rule parse is kept and the fallback is recorded.
Model weights are never bundled and no external API is called.
"""
from __future__ import annotations

from collections import Counter
import base64
import difflib
import io
import json
import logging
import os
import re
import socket
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants
ENV_MODE = "PDF_PARSER_OCR"
ENV_URL = "PDF_PARSER_OCR_URL"
ENV_TIMEOUT = "PDF_PARSER_OCR_TIMEOUT"
ENV_MAX_SECONDS = "PDF_PARSER_OCR_MAX_SECONDS"
ENV_DPI = "PDF_PARSER_OCR_DPI"
DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_TIMEOUT = 180.0
DEFAULT_DPI = 150

MODES = ("off", "auto", "always")
DEFAULT_MODE = "off"
OCR_THRESHOLD = 0.75

SIGNAL_WEIGHTS: Dict[str, float] = {
    "empty_text_layer": 1.0,
    "unusual_fonts": 0.85,
    "garbled_text": 0.8,
    "sparse_or_missing_table": 0.8,
    "merged_columns": 0.8,
    "reversed_reading_order": 0.8,
    "false_headings": 0.6,
}

# Conditions used by the scorer.  Kept here so the report and the code agree.
SIGNAL_CONDITIONS: Dict[str, str] = {
    "empty_text_layer": "text_chars < 20 OR text_words < 3",
    "unusual_fonts": (
        "symbol/dingbat/type3 or PUA/replacement glyph chars >= 5% of page "
        "chars (PDF spans) OR PUA/replacement >= 5% of markdown chars"
    ),
    "garbled_text": (
        ">=3 alphabetic tokens and >=10% of tokens have >=3 case alternations"
    ),
    "sparse_or_missing_table": (
        "markdown table (3..7 cols): header_fill < 0.60 OR data_fill < 0.45 "
        "(cols>4) OR empty_cols > 25% (cols>4); OR ruled pdf_tables > md_tables; "
        "OR >=2 interleaved numbered form lines"
    ),
    "merged_columns": (
        "md table 3..7 cols and (empty header cell with significant data OR "
        ">=2 packed multi-row cells)"
    ),
    "reversed_reading_order": (
        ">=3 numbered markers on page and >=2 true descents (excluding list restarts)"
    ),
    "false_headings": (
        ">=1 markdown heading is false (numeric row, long sentence, TOC dots, "
        "page header/footer, code/math fragment) and false >= 34% of headings"
    ),
}
OCR_TRIGGER_RULE = "sum(fired weights) capped at 1.0 >= 0.75"
WIDE_TABLE_SKIP_COLS = 8

OCR_PROMPT = (
    "Extract all information from the document image and represent it in "
    "markdown format, preserving header blocks, metadata fields, and "
    "signature blocks (ignore only standalone running page numbers). "
    "Tables should be expressed in OTSL format, formulas in the document "
    "should be represented using LATEX format, and the parsing should be "
    "organized according to the reading order."
)

TABLE_OCR_PROMPT = (
    "Extract this table image accurately in OTSL format (or Markdown table), "
    "preserving every row, column, number, and LaTeX formula/superscript. "
    "Do not omit any rows or columns."
)

OCR_UNMATCHED_MARKER = "[OCR-UNMATCHED]"
VN_MERGE_THRESHOLD = 0.78
VN_PROSE_MERGE_THRESHOLD = 0.80
VN_MIN_DIACRITICS = 5
VN_MIN_STOPWORDS = 2

_INTERLEAVED_FORM_RE = re.compile(r"(?:^|\s)\d{1,2}\.\s+[A-ZÀ-Ỹ]")
_DOT_LEADER_STRIP_RE = re.compile(r"(?:\.{2,}|…+|_+)")

_PAGE_MARKER_SPLIT_RE = re.compile(r"(<!--\s*PAGE\s+\d+\s*-->)")
_PAGE_MARKER_FULL_RE = re.compile(r"^<!--\s*PAGE\s+(\d+)\s*-->$")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_OTSL_TAG_RE = re.compile(r"<(fcel|ecel|lcel|ucel|rspan|ched|nl)>")
_NUMBERED_RE = re.compile(r"^(?:#{1,6}\s+|[-*+]\s+)?(\d+)[.)]\s+\S", re.MULTILINE)
_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_NUMERIC_TOKEN_RE = re.compile(r"^[-+()%$.,]*\d[\d.,%$-]*\)?$")
_TOC_DOTS_RE = re.compile(r"(?:\.\s*){4,}")
_PUA_RE = re.compile(r"[\ue000-\uf8ff\ufffd]")
_SYMBOL_FONT_RE = re.compile(
    r"(symbol|wingdings|dingbat|webdings|type3|marlett|zapf)", re.IGNORECASE
)
_VN_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợ"
    r"úùủũụứừửữựýỳỷỹỵ]"
)
_VN_STOPWORDS = {
    "của", "và", "các", "ngày", "số", "người", "tại", "theo", "không",
    "được", "trong", "cho", "với", "này", "đơn", "hàng",
}
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


# ------------------------------------------------------------------ environment
def get_ocr_mode() -> str:
    """Return ``off``, ``auto`` or ``always``.  Unknown values fall back to off."""
    raw = os.environ.get(ENV_MODE, DEFAULT_MODE)
    mode = str(raw or DEFAULT_MODE).strip().lower()
    if mode not in MODES:
        logger.warning("Unknown %s=%r; expected one of %s. Using 'off'.", ENV_MODE, raw, MODES)
        return "off"
    return mode


def is_active() -> bool:
    """True when the OCR branch is enabled (``auto`` or ``always``)."""
    return get_ocr_mode() != "off"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r; using %s.", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r; using %s.", name, raw, default)
        return default


def get_timeout() -> float:
    return max(0.001, _env_float(ENV_TIMEOUT, DEFAULT_TIMEOUT))


def get_max_seconds() -> float:
    default = get_timeout()
    return max(0.0, _env_float(ENV_MAX_SECONDS, default))


def get_dpi() -> int:
    return max(72, _env_int(ENV_DPI, DEFAULT_DPI))


# ------------------------------------------------------------------ local client
class OcrError(RuntimeError):
    """Base error for the OCR branch."""


class OcrTimeout(OcrError):
    """The local OCR server did not answer within the timeout."""


class OcrConfigError(OcrError):
    """The OCR client configuration is invalid (for example a non-local URL)."""


def _validate_local_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url or "")
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme not in ("http", "https") or host not in _LOCAL_HOSTS:
        raise OcrConfigError(
            "OCR branch only calls a local llama-server "
            f"({sorted(_LOCAL_HOSTS)}); refusing URL {url!r}."
        )
    return url.rstrip("/")


class LlamaServerClient:
    """Minimal local llama-server client for Xiaomi-OCR-0.

    Sends one page image to ``<url>/v1/chat/completions`` with a request
    timeout.  Only local URLs are accepted.  No weights are loaded or
    downloaded here; the server must already be running locally.
    """

    def __init__(self, url: Optional[str] = None, timeout: Optional[float] = None):
        self.url = _validate_local_url(url or os.environ.get(ENV_URL) or DEFAULT_URL)
        self.timeout = float(timeout) if timeout is not None else get_timeout()

    def ocr_image(self, png_bytes: bytes, prompt: str = OCR_PROMPT) -> str:
        payload = {
            "model": "xiaomi-ocr",
            "temperature": 0.0,
            "max_tokens": 3072,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + base64.b64encode(png_bytes).decode("ascii")
                            },
                        },
                    ],
                }
            ],
        }
        request = urllib.request.Request(
            self.url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        raw = ""
        for attempt in (0, 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode("utf-8")
                break
            except (socket.timeout, TimeoutError) as exc:
                raise OcrTimeout(f"OCR request timed out after {self.timeout}s") from exc
            except urllib.error.HTTPError as exc:
                if exc.code in (500, 502, 503) and attempt == 0:
                    logger.warning(
                        "OCR server HTTP %d on attempt 1; retrying once after 0.5s.",
                        exc.code,
                    )
                    time.sleep(0.5)
                    continue
                raise OcrError(f"OCR server HTTP error {exc.code}") from exc
            except urllib.error.URLError as exc:
                reason = getattr(exc, "reason", None)
                if isinstance(reason, (socket.timeout, TimeoutError)) or "timed out" in str(reason).lower():
                    raise OcrTimeout(f"OCR request timed out after {self.timeout}s") from exc
                raise OcrError(f"OCR server unavailable: {reason}") from exc
            except OSError as exc:
                raise OcrError(f"OCR client error: {exc}") from exc
        try:
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise OcrError("OCR server returned an unexpected response") from exc
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return str(content or "").strip()


def _default_client() -> LlamaServerClient:
    return LlamaServerClient()


# ------------------------------------------------------------------ OTSL parsing
def otsl_to_markdown(text: str) -> str:
    """Convert Xiaomi-OCR-0 OTSL table blocks in ``text`` to Markdown tables.

    Plain markdown outside OTSL tags is kept unchanged.  Tags
    ``<fcel>``/``<ched>`` carry text, ``<ecel>``/``<lcel>``/``<ucel>``/
    ``<rspan>`` are empty cells (merged cells are flattened), ``<nl>`` ends a
    row.
    """
    if not text or "<" not in text:
        return text or ""
    lines = text.splitlines()
    out: List[str] = []
    group: List[str] = []
    in_group = False
    for line in lines:
        has_tag = bool(_OTSL_TAG_RE.search(line))
        if has_tag:
            group.append(line)
            in_group = True
        elif not line.strip() and in_group:
            # A blank line may sit inside one OTSL block; keep it pending and
            # let the next line decide.
            group.append(line)
        else:
            if in_group:
                out.extend(_otsl_group_to_lines(group))
                group = []
                in_group = False
            out.append(line)
    if in_group:
        out.extend(_otsl_group_to_lines(group))
    return "\n".join(out)


def _otsl_group_to_lines(group: Sequence[str]) -> List[str]:
    joined = "\n".join(group)
    if not _OTSL_TAG_RE.search(joined):
        return list(group)
    rows = _parse_otsl_rows(joined)
    table = _render_md_table(rows)
    if not table:
        return list(group)
    return table.splitlines()


def _parse_otsl_rows(text: str) -> List[List[str]]:
    matches = list(_OTSL_TAG_RE.finditer(text))
    rows: List[List[str]] = []
    row: List[str] = []
    for idx, match in enumerate(matches):
        kind = match.group(1)
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        content = text[match.end():end].strip()
        if kind == "nl":
            if row:
                rows.append(row)
                row = []
        elif kind in ("fcel", "ched"):
            row.append(re.sub(r"\s+", " ", content).strip())
        else:
            row.append("")
    if row:
        rows.append(row)
    return [r for r in rows if any(c.strip() for c in r)]


def _escape_cell(value: Any) -> str:
    return str(value or "").replace("|", "\\|").strip()


def _render_md_table(rows: Sequence[Sequence[str]]) -> str:
    cleaned = [[_escape_cell(c) for c in row] for row in rows if row]
    cleaned = [row for row in cleaned if any(c for c in row)]
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    if width < 2:
        return ""
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    header = cleaned[0]
    lines = (
        ["| " + " | ".join(header) + " |"]
        + ["|" + "|".join(["---"] * width) + "|"]
        + ["| " + " | ".join(row) + " |" for row in cleaned[1:]]
    )
    return "\n".join(lines)


def normalize_ocr_output(text: str) -> str:
    """Normalize raw OCR text: strip fences and convert OTSL tables."""
    value = (text or "").strip()
    if not value:
        return ""
    value = re.sub(r"^```[a-zA-Z0-9_-]*\s*$", "", value, flags=re.MULTILINE)
    value = re.sub(r"^```\s*$", "", value, flags=re.MULTILINE)
    value = otsl_to_markdown(value)
    value = re.sub(r"\n{3,}", "\n\n", value).strip()
    return value


# ------------------------------------------------------------------ signals
def _text_word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _md_tables(page_md: str) -> List[List[List[str]]]:
    """Return pipe tables from page markdown as lists of row cell lists."""
    lines = page_md.splitlines()
    tables: List[List[List[str]]] = []
    i = 0
    while i < len(lines):
        if not lines[i].strip().startswith("|"):
            i += 1
            continue
        group: List[str] = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            group.append(lines[i].strip())
            i += 1
        rows: List[List[str]] = []
        for line in group:
            if re.fullmatch(r"\|?[\s:|-]+\|?", line) and "-" in line:
                continue
            body = line.strip("|")
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", body)]
            if any(cells):
                rows.append(cells)
        if rows:
            tables.append(rows)
    return tables


def _effective_table_header_and_data(
    rows: List[List[str]],
) -> Tuple[int, List[str], List[List[str]]]:
    """Return ``(width, header, data)``, skipping a single-cell banner row."""
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    if (
        len(padded) >= 3
        and sum(1 for c in padded[0] if c) == 1
        and sum(1 for c in padded[1] if c) >= 2
    ):
        return width, padded[1], padded[2:]
    return width, padded[0], padded[1:]


def _table_sparse_or_missing_rows(rows: List[List[str]]) -> Optional[str]:
    if not rows:
        return None
    width, header, data = _effective_table_header_and_data(rows)
    if width < 3 or width >= WIDE_TABLE_SKIP_COLS:
        return None
    header_fill = sum(1 for c in header if c) / float(width)
    if header_fill < 0.60:
        return f"header_fill={header_fill:.2f}<0.60 (cols={width})"
    if width > 4 and data:
        fill = sum(1 for r in data for c in r if c) / float(width * len(data))
        if fill < 0.45:
            return f"data_fill={fill:.2f}<0.45 (cols={width})"
        empty_cols = sum(
            1 for col in range(width) if all(not r[col] for r in data)
        )
        if empty_cols > 0.25 * width:
            return f"empty_cols={empty_cols}>{int(0.25 * width)} (cols={width})"
    return None


def _table_merged_columns_reason(rows: List[List[str]]) -> Optional[str]:
    if not rows:
        return None
    width, header, data = _effective_table_header_and_data(rows)
    if width < 3 or width >= WIDE_TABLE_SKIP_COLS or not data:
        return None
    packed = 0
    for r in data:
        for c in r:
            if len(c) > 30 and len(re.findall(r"\b\d+(?:\.\d+)?\b", c)) >= 4:
                packed += 1
    if packed >= 2:
        return f"packed_multi_row_cells(count={packed})"
    for col in range(width):
        col_data = [r[col] for r in data]
        filled = sum(1 for c in col_data if c)
        if not header[col] and filled > 0:
            ratio = filled / float(len(data))
            if ratio >= 0.35 or col < width - 1:
                return f"empty_header_with_data(col={col}, filled={filled}/{len(data)})"
    return None


def _pdf_text_table_count(page) -> int:
    try:
        found = page.find_tables(strategy="lines")
    except Exception:
        return 0
    tables = getattr(found, "tables", None) or []
    page_rect = getattr(page, "rect", None)
    page_height = float(getattr(page_rect, "height", 0.0) or 0.0)
    count = 0
    for table in tables:
        try:
            rows = table.extract() or []
        except Exception:
            continue
        ne_rows = [
            [str(c or "").strip() for c in (r or [])]
            for r in rows
            if any(str(c or "").strip() for c in (r or []))
        ]
        if len(ne_rows) < 3:
            continue
        total_cols = max((len(r) for r in ne_rows), default=0)
        if total_cols < 2:
            continue
        # Count genuinely active data columns (ignore sparse borders and 1-char
        # form marker/currency columns such as "$", "-", "a", "b").
        active_cols = 0
        for col in range(total_cols):
            vals = [r[col] for r in ne_rows if col < len(r) and r[col]]
            if len(vals) < 0.5 * len(ne_rows):
                continue
            meaningful = sum(
                1 for v in vals if len(v) >= 2 or any(ch.isdigit() for ch in v)
            )
            if meaningful >= 0.5 * len(vals):
                active_cols += 1
        if active_cols < 2 or (active_cols / float(total_cols)) < 0.50:
            continue
        bbox = getattr(table, "bbox", None)
        if total_cols == 2 and page_height > 0.0 and bbox is not None and len(bbox) == 4:
            bbox_h = float(bbox[3]) - float(bbox[1])
            if (bbox_h / page_height) > 0.72:
                continue
        count += 1
    return count


def _interleaved_form_line_count(page_md: str) -> int:
    return sum(
        1 for ln in (page_md or "").splitlines()
        if len(_INTERLEAVED_FORM_RE.findall(ln)) >= 2
    )


def _numbered_order_reversed(page_md: str) -> Optional[str]:
    numbers = [int(m.group(1)) for m in _NUMBERED_RE.finditer(page_md or "")]
    if len(numbers) < 3:
        return None
    descents = 0
    for idx in range(1, len(numbers)):
        a, b = numbers[idx - 1], numbers[idx]
        if b < a:
            # Treat a jump back to "1." immediately after an ascending list
            # (e.g. 1, 2, 3, 1, 2, 3) as a fresh list restart, not reversed order.
            if b == 1 and idx >= 2 and numbers[idx - 1] > numbers[idx - 2]:
                continue
            descents += 1
    if descents >= 2:
        return f"numbered={numbers[:12]} descents={descents}"
    return None


def _garbled_token(token: str) -> bool:
    if not token.isalpha() or len(token) < 3:
        return False
    flips = sum(
        1
        for a, b in zip(token, token[1:])
        if a.islower() != b.islower() and (a.isalpha() and b.isalpha())
    )
    return flips >= 3


def _font_signals(page, page_md: str) -> Tuple[Optional[str], Optional[str]]:
    unusual_reason: Optional[str] = None
    garbled_reason: Optional[str] = None
    total_chars = 0
    bad_chars = 0
    try:
        page_dict = page.get_text("dict")
    except Exception:
        page_dict = {}
    for block in page_dict.get("blocks", []) or []:
        for line in block.get("lines", []) or []:
            for span in line.get("spans", []) or []:
                text = span.get("text") or ""
                if not text:
                    continue
                font = str(span.get("font") or "")
                total_chars += len(text)
                if _SYMBOL_FONT_RE.search(font):
                    bad_chars += len(text)
                else:
                    bad_chars += len(_PUA_RE.findall(text))
    if total_chars > 0 and bad_chars / float(total_chars) >= 0.05:
        unusual_reason = f"bad_font_chars={bad_chars}/{total_chars}"
    md_chars = len(page_md or "")
    md_bad = len(_PUA_RE.findall(page_md or ""))
    if md_chars > 0 and md_bad / float(md_chars) >= 0.05:
        unusual_reason = unusual_reason or f"md_pua_chars={md_bad}/{md_chars}"

    tokens = [t for t in re.findall(r"[^\W\d_]+", page_md or "", flags=re.UNICODE) if len(t) >= 3]
    if len(tokens) >= 3:
        bad = sum(1 for t in tokens if _garbled_token(t))
        if bad >= 3 and bad / float(len(tokens)) >= 0.10:
            garbled_reason = f"garbled_tokens={bad}/{len(tokens)}"
    return unusual_reason, garbled_reason


def _false_heading_reason(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t:
        return "empty"
    if re.match(r"^(?:Page\s+)?\d+\s+of\s+\d+\b", t, re.IGNORECASE):
        return "page_header"
    if _TOC_DOTS_RE.search(t) or re.search(r"\.{2,}\s*\d+\s*$", t):
        return "toc_dots"
    if t.endswith("{") or t.startswith("\\"):
        return "code_or_math"
    tokens = t.split()
    numeric = sum(1 for tok in tokens if _NUMERIC_TOKEN_RE.match(tok))
    if tokens and ((len(tokens) == 1 and numeric == 1) or (len(tokens) >= 2 and numeric >= 2 and numeric / len(tokens) >= 0.3)):
        return "numeric_row"
    if len(t) > 80 and len(tokens) >= 8:
        return "long_sentence"
    return None


def _false_headings_reason(page_md: str) -> Tuple[Optional[str], List[Dict[str, str]]]:
    headings = [m.group(1).strip() for m in _HEADING_RE.finditer(page_md or "")]
    if not headings:
        return None, []
    false_ones: List[Dict[str, str]] = []
    for heading in headings:
        reason = _false_heading_reason(heading)
        if reason:
            false_ones.append({"heading": heading[:80], "why": reason})
    if not false_ones:
        return None, []
    ratio = len(false_ones) / float(len(headings))
    if ratio >= 0.34:
        sample = false_ones[0]["why"]
        return f"false_headings={len(false_ones)}/{len(headings)} ({sample})", false_ones
    return None, false_ones


def evaluate_page_signals(page_md: str, page=None) -> Dict[str, Any]:
    """Score one page.  ``page`` is a PyMuPDF page or ``None`` in pure tests."""
    signals: List[Dict[str, Any]] = []
    table_regions: List[Dict[str, Any]] = []

    text = page.get_text("text") if page is not None else (page_md or "")
    chars = len((text or "").strip())
    words = _text_word_count(text or "")
    empty_fired = chars < 20 or words < 3
    signals.append({
        "name": "empty_text_layer",
        "weight": SIGNAL_WEIGHTS["empty_text_layer"],
        "fired": bool(empty_fired),
        "value": {"chars": chars, "words": words},
        "condition": SIGNAL_CONDITIONS["empty_text_layer"],
    })

    tables = _md_tables(page_md or "")
    sparse_reason: Optional[str] = None
    merged_reason: Optional[str] = None
    for idx, rows in enumerate(tables):
        sp = _table_sparse_or_missing_rows(rows)
        mg = _table_merged_columns_reason(rows)
        if sp:
            sparse_reason = sparse_reason or f"table#{idx}: {sp}"
        if mg:
            merged_reason = merged_reason or f"table#{idx}: {mg}"
        reasons = [r for r in (sp, mg) if r]
        if reasons:
            table_regions.append({"kind": "table", "index": idx, "reasons": reasons})
    pdf_tables = _pdf_text_table_count(page) if page is not None else 0
    if pdf_tables > len(tables):
        sparse_reason = sparse_reason or (
            f"pdf_text_tables={pdf_tables} > md_tables={len(tables)}"
        )
    if len(tables) == 0:
        interleaved = _interleaved_form_line_count(page_md or "")
        if interleaved >= 2:
            sparse_reason = sparse_reason or (
                f"interleaved_form_columns(lines={interleaved})"
            )
    signals.append({
        "name": "sparse_or_missing_table",
        "weight": SIGNAL_WEIGHTS["sparse_or_missing_table"],
        "fired": bool(sparse_reason),
        "value": {"reason": sparse_reason, "md_tables": len(tables), "pdf_text_tables": pdf_tables},
        "condition": SIGNAL_CONDITIONS["sparse_or_missing_table"],
    })
    signals.append({
        "name": "merged_columns",
        "weight": SIGNAL_WEIGHTS["merged_columns"],
        "fired": bool(merged_reason),
        "value": {"reason": merged_reason},
        "condition": SIGNAL_CONDITIONS["merged_columns"],
    })

    reversed_reason = _numbered_order_reversed(page_md or "")
    signals.append({
        "name": "reversed_reading_order",
        "weight": SIGNAL_WEIGHTS["reversed_reading_order"],
        "fired": bool(reversed_reason),
        "value": {"reason": reversed_reason},
        "condition": SIGNAL_CONDITIONS["reversed_reading_order"],
    })

    if page is not None:
        unusual_reason, garbled_reason = _font_signals(page, page_md or "")
    else:
        unusual_reason, garbled_reason = (None, None)
        md_chars = len(page_md or "")
        md_bad = len(_PUA_RE.findall(page_md or ""))
        if md_chars and md_bad / float(md_chars) >= 0.05:
            unusual_reason = f"md_pua_chars={md_bad}/{md_chars}"
    signals.append({
        "name": "unusual_fonts",
        "weight": SIGNAL_WEIGHTS["unusual_fonts"],
        "fired": bool(unusual_reason),
        "value": {"reason": unusual_reason},
        "condition": SIGNAL_CONDITIONS["unusual_fonts"],
    })
    signals.append({
        "name": "garbled_text",
        "weight": SIGNAL_WEIGHTS["garbled_text"],
        "fired": bool(garbled_reason),
        "value": {"reason": garbled_reason},
        "condition": SIGNAL_CONDITIONS["garbled_text"],
    })

    false_reason, false_heads = _false_headings_reason(page_md or "")
    signals.append({
        "name": "false_headings",
        "weight": SIGNAL_WEIGHTS["false_headings"],
        "fired": bool(false_reason),
        "value": {"reason": false_reason, "headings": false_heads[:5]},
        "condition": SIGNAL_CONDITIONS["false_headings"],
    })

    fired = [s["name"] for s in signals if s["fired"]]
    raw_score = sum(s["weight"] for s in signals if s["fired"])
    score = min(1.0, round(raw_score, 4))
    triggered = score >= OCR_THRESHOLD
    return {
        "signals": signals,
        "fired": fired,
        "raw_score": raw_score,
        "score": score,
        "threshold": OCR_THRESHOLD,
        "triggered": triggered,
        "table_regions": table_regions,
    }


# ------------------------------------------------------------------ Vietnamese merge
def _norm_vn(text: str) -> str:
    value = unicodedata.normalize("NFKD", str(text or ""))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.replace("đ", "d").replace("Đ", "D")
    value = value.lower()
    return re.sub(r"\s+", " ", value).strip()


def _norm_vn_for_match(text: str) -> str:
    value = _norm_vn(text)
    if re.search(r"[^\W\d_]", value, flags=re.UNICODE):
        value = _DOT_LEADER_STRIP_RE.sub(" ", value)
        value = re.sub(r"\s*:\s*$", "", value)
        value = re.sub(r"\s+", " ", value).strip()
    return value


def is_vietnamese_text(text: str) -> bool:
    diacritics = len(_VN_DIACRITIC_RE.findall((text or "").lower()))
    if diacritics >= VN_MIN_DIACRITICS:
        return True
    words = re.findall(r"[^\W\d_]+", (text or "").lower(), flags=re.UNICODE)
    hits = sum(1 for w in words if w in _VN_STOPWORDS)
    return hits >= VN_MIN_STOPWORDS


def _pdf_page_candidates(page) -> List[str]:
    """Collect text-layer strings from one PyMuPDF page for diacritic matching."""
    candidates: List[str] = []
    seen = set()

    def add(value: Any) -> None:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if text and text not in seen:
            seen.add(text)
            candidates.append(text)

    def add_line_parts(raw_line: str) -> None:
        add(raw_line)
        for part in re.split(r"\s{2,}", raw_line):
            add(part)
        # Split multi-field form lines by dot leaders and numbered field starts.
        for chunk in re.split(r"(?:\.{3,}|…+)", raw_line):
            add(chunk)
        for seg in re.split(r"(?=(?:^|\s)\d{1,2}\.\s+[A-ZÀ-Ỹ])", raw_line):
            add(seg)

    try:
        found = page.find_tables()
        for table in getattr(found, "tables", None) or []:
            for row in table.extract() or []:
                for cell in row or []:
                    if cell:
                        for line in str(cell).splitlines():
                            add_line_parts(line)
    except Exception:
        pass
    try:
        for line in (page.get_text("text") or "").splitlines():
            add_line_parts(line)
    except Exception:
        pass
    return candidates


def _best_pdf_match(
    ocr_text: str,
    candidates: Sequence[str],
    threshold: float = VN_MERGE_THRESHOLD,
) -> Tuple[Optional[str], float]:
    key = _norm_vn_for_match(ocr_text)
    if len(key) < 2:
        return None, 0.0
    best: Optional[str] = None
    best_ratio = 0.0
    key_has_alpha = bool(re.search(r"[^\W\d_]", key, flags=re.UNICODE))
    for candidate in candidates:
        cand_key = _norm_vn_for_match(candidate)
        if not cand_key:
            continue
        if cand_key == key:
            return candidate, 1.0
        # Numeric/punctuation-only cells (for example "12.5" vs "125") must
        # match exactly; fuzzy similarity is only for alphabetic text.
        cand_has_alpha = bool(re.search(r"[^\W\d_]", cand_key, flags=re.UNICODE))
        if not (key_has_alpha and cand_has_alpha):
            continue
        len_ratio = len(cand_key) / float(len(key))
        if len_ratio < 0.6 or len_ratio > 1.65:
            continue
        # Avoid replacing a longer multi-word OCR cell with a truncated PDF fragment.
        if len(key.split()) >= 3 and len_ratio < 0.82:
            if (len(cand_key.split()) / float(len(key.split()))) < 0.80:
                continue
        ratio = difflib.SequenceMatcher(None, key, cand_key).ratio()
        if ratio > best_ratio:
            best, best_ratio = candidate, ratio
    if best is not None and best_ratio >= threshold:
        return best, best_ratio
    return None, best_ratio


_VN_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)


def _build_vn_page_lexicon(pdf_text: str) -> Tuple[Dict[str, set], Dict[Tuple[str, str], Tuple[str, str]]]:
    """Build folded-word and folded-bigram maps from the page's digital text."""
    word_map: Dict[str, set] = {}
    bigram_map: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for line in (pdf_text or "").splitlines():
        tokens = _VN_WORD_TOKEN_RE.findall(line)
        folded = [_norm_vn(t) for t in tokens]
        for tok, f in zip(tokens, folded):
            if f:
                word_map.setdefault(f, set()).add(tok)
        for i in range(len(tokens) - 1):
            key = (folded[i], folded[i + 1])
            if key[0] and key[1]:
                bigram_map.setdefault(key, (tokens[i], tokens[i + 1]))
    return word_map, bigram_map


def _restore_vn_cell_from_pdf_text(
    cell: str,
    word_map: Dict[str, set],
    bigram_map: Dict[Tuple[str, str], Tuple[str, str]],
) -> Optional[str]:
    """Restore Vietnamese diacritics word-by-word using page text + bigrams.

    Accepts the restored cell only if >= 80% of its alphabetic words are
    verified/restored against the page's own digital text layer.
    """
    matches = list(_VN_WORD_TOKEN_RE.finditer(cell or ""))
    if len(matches) < 2 or not word_map:
        return None
    vocab = list(word_map.keys())
    folded = [_norm_vn(m.group(0)) for m in matches]
    resolved: List[Optional[str]] = [None] * len(matches)

    # Pass 1: exact bigram matches (context-disambiguated diacritics).
    for i in range(len(matches) - 1):
        pair = (folded[i], folded[i + 1])
        if pair in bigram_map:
            t1, t2 = bigram_map[pair]
            if resolved[i] is None:
                resolved[i] = t1
            if resolved[i + 1] is None:
                resolved[i + 1] = t2

    # Pass 2: unique single-word folded matches.
    for i, f in enumerate(folded):
        if resolved[i] is not None:
            continue
        forms = word_map.get(f)
        if forms and len(forms) == 1:
            resolved[i] = next(iter(forms))

    # Pass 3: small OCR glyph typo (e.g. dùyc->được) ONLY when adjacent word
    # confirms a bigram in the page text layer.
    for i, f in enumerate(folded):
        if resolved[i] is not None or len(f) < 3:
            continue
        best_tok: Optional[str] = None
        best_ratio = 0.0
        for cand_f in vocab:
            if abs(len(cand_f) - len(f)) > 2:
                continue
            confirmed = False
            if i > 0 and (folded[i - 1], cand_f) in bigram_map:
                confirmed = True
            elif i + 1 < len(folded) and (cand_f, folded[i + 1]) in bigram_map:
                confirmed = True
            if not confirmed:
                continue
            ratio = difflib.SequenceMatcher(None, f, cand_f).ratio()
            if ratio >= 0.72 and ratio > best_ratio:
                best_ratio = ratio
                if i > 0 and (folded[i - 1], cand_f) in bigram_map:
                    best_tok = bigram_map[(folded[i - 1], cand_f)][1]
                else:
                    best_tok = bigram_map[(cand_f, folded[i + 1])][0]
        if best_tok is not None:
            resolved[i] = best_tok

    matched_count = sum(1 for r in resolved if r is not None)
    if (matched_count / float(len(matches))) < 0.80:
        return None

    parts: List[str] = []
    pos = 0
    for m, rep in zip(matches, resolved):
        parts.append(cell[pos:m.start()])
        if rep is not None:
            orig = m.group(0)
            if orig.isupper():
                parts.append(rep.upper())
            elif orig[0].isupper() and rep[0].islower():
                parts.append(rep[0].upper() + rep[1:])
            else:
                parts.append(rep)
        else:
            parts.append(m.group(0))
        pos = m.end()
    parts.append(cell[pos:])
    return "".join(parts)


def _split_row(line: str) -> List[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", body)]


def _is_sep_row(line: str) -> bool:
    cells = _split_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c or "") for c in cells)


def merge_vietnamese_tables(
    ocr_md: str, page, pdf_text: Optional[str] = None
) -> Tuple[str, Dict[str, Any]]:
    """Use OCR layout + PDF text-layer characters when they match.

    For every non-empty pipe-table cell: normalize diacritics away (NFKD,
    combining marks removed, đ -> d, lower case, strip dot leaders for alpha
    text) and look for a PDF text-layer candidate with similarity >=
    ``VN_MERGE_THRESHOLD``. Match -> use the PDF text (correct diacritics).
    No match -> keep the OCR text and append ``[OCR-UNMATCHED]``.  For prose
    lines outside tables, restore exact PDF text lines when similarity >=
    ``VN_PROSE_MERGE_THRESHOLD`` and length ratio is tight (without injecting
    unmatched markers into prose).  Numbers/punctuation are kept exact.
    """
    candidates = _pdf_page_candidates(page) if page is not None else []
    if pdf_text and not candidates:
        candidates = [ln.strip() for ln in pdf_text.splitlines() if ln.strip()]
    prose_candidates = [
        re.sub(r"\s+", " ", ln).strip()
        for ln in (pdf_text or "").splitlines()
        if ln.strip()
    ]
    if not prose_candidates:
        prose_candidates = candidates
    word_map, bigram_map = _build_vn_page_lexicon(pdf_text or "")
    info: Dict[str, Any] = {
        "applied": True,
        "threshold": VN_MERGE_THRESHOLD,
        "candidates": len(candidates),
        "cells_total": 0,
        "cells_matched": 0,
        "cells_unmatched": 0,
        "cells_phrase_restored": 0,
        "prose_total": 0,
        "prose_matched": 0,
        "unmatched_examples": [],
        "matched_examples": [],
    }
    lines = (ocr_md or "").splitlines()
    out: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out.append(line)
            continue
        if _is_sep_row(stripped):
            out.append(line)
            continue
        if not stripped.startswith("|"):
            if re.search(r"[^\W\d_]", stripped, flags=re.UNICODE) and not stripped.startswith("!["):
                prefix_m = re.match(r"^(#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)", stripped)
                prefix = prefix_m.group(1) if prefix_m else ""
                body = stripped[len(prefix):].strip()
                if len(body) >= 4:
                    info["prose_total"] += 1
                    match, _ = _best_pdf_match(
                        body, prose_candidates, threshold=VN_PROSE_MERGE_THRESHOLD
                    )
                    if match is not None:
                        b_len = max(1, len(_norm_vn_for_match(body)))
                        m_len = len(_norm_vn_for_match(match))
                        if 0.70 <= (m_len / float(b_len)) <= 1.35:
                            info["prose_matched"] += 1
                            out.append(f"{prefix}{match}")
                            continue
            out.append(line)
            continue
        cells = _split_row(stripped)
        new_cells: List[str] = []
        for cell in cells:
            if not cell or OCR_UNMATCHED_MARKER in cell:
                new_cells.append(cell)
                continue
            # Skip non-alphanumeric symbol/placeholder cells (e.g. "...", "☐", "-").
            if not re.search(r"[A-Za-z0-9À-ỹ]", cell):
                new_cells.append(cell)
                continue
            info["cells_total"] += 1
            match, ratio = _best_pdf_match(cell, candidates)
            if match is not None:
                info["cells_matched"] += 1
                if len(info["matched_examples"]) < 3:
                    info["matched_examples"].append(
                        {"ocr": cell, "pdf": match, "ratio": round(ratio, 3)}
                    )
                new_cells.append(match.replace("|", "\\|"))
                continue
            restored = _restore_vn_cell_from_pdf_text(cell, word_map, bigram_map)
            if restored is not None:
                info["cells_matched"] += 1
                info["cells_phrase_restored"] += 1
                if len(info["matched_examples"]) < 3:
                    info["matched_examples"].append(
                        {"ocr": cell, "pdf": restored, "ratio": "phrase"}
                    )
                new_cells.append(restored.replace("|", "\\|"))
            else:
                info["cells_unmatched"] += 1
                if len(info["unmatched_examples"]) < 5:
                    info["unmatched_examples"].append(
                        {"ocr": cell, "best_ratio": round(ratio, 3)}
                    )
                new_cells.append(f"{cell} {OCR_UNMATCHED_MARKER}")
        out.append("| " + " | ".join(new_cells) + " |")
    info["ok"] = info["cells_unmatched"] == 0
    return "\n".join(out), info


# ------------------------------------------------------------------ post-OCR quality gate
_LATEX_SUP_NUM_RE = re.compile(r"\{?(\d+)\}?\s*\^\s*\{?(\d+)\}?")


def _fold_latex_sup_nums(text: str) -> str:
    # Normalize LaTeX numeric superscripts (e.g. "{10}^{20}" -> "1020") on a
    # temporary copy so quality-gate scoring matches flattened PDF text layers.
    # Actual markdown output keeps its LaTeX intact.
    return _LATEX_SUP_NUM_RE.sub(r"\1\2", text or "")


def _word_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9À-ỹ]+", _fold_latex_sup_nums(text).lower())


def _numeric_tokens(text: str) -> List[str]:
    return re.findall(r"\d+(?:[.,]\d+)*", _fold_latex_sup_nums(text))


def _token_recall(ref_tokens: Sequence[str], cand_tokens: Sequence[str]) -> float:
    if not ref_tokens:
        return 1.0
    ref_c = Counter(ref_tokens)
    cand_c = Counter(cand_tokens)
    hit = sum((ref_c & cand_c).values())
    return round(hit / float(len(ref_tokens)), 4)


def _max_table_cols(markdown: str) -> int:
    tables = _md_tables(markdown or "")
    return max((max(len(r) for r in rows) for rows in tables if rows), default=0)


def evaluate_ocr_quality_gate(
    rule_body: str,
    ocr_body: str,
    pdf_text: str,
    *,
    empty_text_layer: bool,
    vn_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare OCR output against the digital PDF text layer and rule parse.

    Returns ``{"passed": bool, "reason": str, ...}``.  On scanned / empty
    text-layer pages there is no digital reference, so the gate passes.
    """
    ref_words = _word_tokens(pdf_text)
    if empty_text_layer or len(ref_words) < 5:
        return {
            "passed": True,
            "reason": "no_text_layer_reference",
            "ref_words": len(ref_words),
        }

    ref_nums = _numeric_tokens(pdf_text)
    rule_w = _token_recall(ref_words, _word_tokens(rule_body))
    ocr_w = _token_recall(ref_words, _word_tokens(ocr_body))
    rule_n = _token_recall(ref_nums, _numeric_tokens(rule_body))
    ocr_n = _token_recall(ref_nums, _numeric_tokens(ocr_body))
    rule_cols = _max_table_cols(rule_body)
    ocr_cols = _max_table_cols(ocr_body)

    metrics: Dict[str, Any] = {
        "ref_words": len(ref_words),
        "ref_nums": len(ref_nums),
        "rule_word_recall": rule_w,
        "ocr_word_recall": ocr_w,
        "rule_num_recall": rule_n,
        "ocr_num_recall": ocr_n,
        "rule_max_cols": rule_cols,
        "ocr_max_cols": ocr_cols,
    }

    if len(ref_nums) >= 5 and ocr_n < rule_n - 0.05:
        return {
            "passed": False,
            "reason": f"numeric_recall_drop:{ocr_n:.2f}<{rule_n:.2f}",
            **metrics,
        }
    if ocr_w < rule_w - 0.08:
        return {
            "passed": False,
            "reason": f"word_recall_drop:{ocr_w:.2f}<{rule_w:.2f}",
            **metrics,
        }
    if vn_info and vn_info.get("applied"):
        cells_total = int(vn_info.get("cells_total", 0))
        cells_unmatched = int(vn_info.get("cells_unmatched", 0))
        if cells_total >= 4 and (cells_unmatched / float(cells_total)) > 0.30:
            return {
                "passed": False,
                "reason": f"vn_unmatched_ratio:{cells_unmatched}/{cells_total}",
                **metrics,
            }
    if rule_cols >= 3 and ocr_cols == 0:
        return {
            "passed": False,
            "reason": f"table_lost:{rule_cols}->0",
            **metrics,
        }
    if rule_cols >= 6 and ocr_cols < int(rule_cols * 0.6):
        return {
            "passed": False,
            "reason": f"table_col_collapse:{ocr_cols}<{rule_cols}",
            **metrics,
        }
    return {"passed": True, "reason": "ok", **metrics}


# ------------------------------------------------------------------ page splitting
def _page_segments(markdown: str, page_count: int) -> List[Dict[str, Any]]:
    """Split markdown into page segments while keeping the page markers."""
    parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
    segments: List[Dict[str, Any]] = []
    if len(parts) == 1:
        segments.append({"page": 1, "marker": "", "body": markdown or "", "has_marker": False})
        for page_no in range(2, page_count + 1):
            segments.append({"page": page_no, "marker": "", "body": "", "has_marker": False})
        return segments
    pending_marker = ""
    for part in parts:
        match = _PAGE_MARKER_FULL_RE.match((part or "").strip())
        if match:
            pending_marker = part
            continue
        if pending_marker:
            page_no = int(_PAGE_MARKER_FULL_RE.match(pending_marker.strip()).group(1))
            segments.append({
                "page": page_no,
                "marker": pending_marker,
                "body": part or "",
                "has_marker": True,
            })
            pending_marker = ""
        elif part and part.strip():
            segments.append({"page": 1, "marker": "", "body": part, "has_marker": False})
    return segments


def _reassemble(segments: Sequence[Dict[str, Any]]) -> str:
    # If the original text had page markers, keep the exact marker layout.
    if any(seg["has_marker"] for seg in segments):
        out: List[str] = []
        for idx, seg in enumerate(segments):
            if seg["has_marker"]:
                out.append(seg["marker"])
                out.append(seg["body"])
            elif idx == 0:
                out.append(seg["body"])
            elif seg["body"].strip():
                out.append("\n\n<!-- PAGE %d -->\n\n" % seg["page"] + seg["body"])
        return "".join(out)
    out_text = segments[0]["body"] if segments else ""
    for seg in segments[1:]:
        if seg["body"].strip():
            out_text = (
                out_text.rstrip("\n")
                + "\n\n<!-- PAGE %d -->\n\n" % seg["page"]
                + seg["body"].strip()
                + "\n"
            )
    return out_text


def _lost_image_refs(rule_body: str, new_body: str) -> List[str]:
    return [
        ref for ref in _MD_IMAGE_RE.findall(rule_body or "") if ref not in (new_body or "")
    ]


def _render_page_png(page, dpi: int) -> bytes:
    import pymupdf

    matrix = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    return pixmap.tobytes("png")


def _md_table_spans(page_md: str) -> List[Tuple[int, int]]:
    """Return ``(start, end_exclusive)`` line spans matching ``_md_tables``."""
    lines = (page_md or "").splitlines()
    spans: List[Tuple[int, int]] = []
    i = 0
    while i < len(lines):
        if not lines[i].strip().startswith("|"):
            i += 1
            continue
        start = i
        while i < len(lines) and lines[i].strip().startswith("|"):
            i += 1
        group = [ln.strip() for ln in lines[start:i]]
        has_row = False
        for line in group:
            if re.fullmatch(r"\|?[\s:|-]+\|?", line) and "-" in line:
                continue
            body = line.strip("|")
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", body)]
            if any(cells):
                has_row = True
                break
        if has_row:
            spans.append((start, i))
    return spans


def _replace_md_table_spans(page_md: str, replacements: Dict[int, str]) -> str:
    """Replace only selected pipe-table line spans, leaving surrounding text untouched."""
    lines = (page_md or "").splitlines()
    spans = _md_table_spans(page_md)
    if not spans or not replacements:
        return page_md
    out: List[str] = []
    cursor = 0
    for idx, (start, end) in enumerate(spans):
        out.extend(lines[cursor:start])
        if idx in replacements:
            out.extend(replacements[idx].strip().splitlines())
        else:
            out.extend(lines[start:end])
        cursor = end
    out.extend(lines[cursor:])
    return "\n".join(out)


def _match_table_crop_bboxes(
    page,
    md_tables: Sequence[Any],
    table_regions: Sequence[Dict[str, Any]],
) -> Optional[Dict[int, Tuple[float, float, float, float]]]:
    """Return ``{table_idx: bbox}`` only when ruled PDF tables map 1-to-1 to markdown tables."""
    if not md_tables or not table_regions:
        return None
    page_rect = getattr(page, "rect", None)
    page_height = float(getattr(page_rect, "height", 0.0) or 0.0)
    if page_height <= 0.0:
        return None
    try:
        found = page.find_tables(strategy="lines")
    except Exception:
        return None
    raw_tables = getattr(found, "tables", None) or []
    ruled: List[Tuple[float, float, float, float]] = []
    for table in raw_tables:
        bbox = getattr(table, "bbox", None)
        if bbox is None or len(bbox) != 4:
            continue
        try:
            rows = table.extract() or []
        except Exception:
            continue
        ne = [r for r in rows if any(str(c or "").strip() for c in (r or []))]
        if len(ne) < 2:
            continue
        height = float(bbox[3]) - float(bbox[1])
        if height <= 0 or (height / page_height) >= 0.65:
            continue
        ruled.append((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])))
    if len(ruled) != len(md_tables):
        return None
    ruled.sort(key=lambda b: (b[1], b[0]))
    mapping: Dict[int, Tuple[float, float, float, float]] = {}
    for reg in table_regions:
        idx = int(reg.get("index", -1))
        if 0 <= idx < len(ruled):
            mapping[idx] = ruled[idx]
    return mapping or None


def _render_bbox_png(
    page,
    bbox: Tuple[float, float, float, float],
    dpi: int,
    pad: float = 14.0,
) -> bytes:
    import pymupdf

    r = page.rect
    clip = pymupdf.Rect(
        max(r.x0, bbox[0] - pad),
        max(r.y0, bbox[1] - pad),
        min(r.x1, bbox[2] + pad),
        min(r.y1, bbox[3] + pad),
    )
    matrix = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
    pixmap = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
    return pixmap.tobytes("png")


# ------------------------------------------------------------------ main entry
def apply_ocr_branch(
    markdown: str,
    pdf_path: str,
    *,
    images: Optional[Dict[str, Any]] = None,
    out_dir: Optional[str] = None,
    stem: Optional[str] = None,
    client: Optional[Any] = None,
    mode: Optional[str] = None,
    max_seconds: Optional[float] = None,
    dpi: Optional[int] = None,
) -> Tuple[str, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Apply the OCR branch to one document.

    Returns ``(markdown, images, metadata)``.  With mode ``off`` (and no
    explicit mode) the input markdown/images are returned unchanged and
    metadata is ``None`` so the rule-parse path stays byte-identical.
    """
    images = images if images is not None else {}
    resolved_mode = str(mode).strip().lower() if mode is not None else get_ocr_mode()
    if resolved_mode not in MODES:
        logger.warning("Unknown OCR mode %r; using 'off'.", resolved_mode)
        resolved_mode = "off"
    if resolved_mode == "off":
        return markdown, images, None

    try:
        import pymupdf
    except ImportError as exc:
        logger.warning("OCR branch skipped: pymupdf not available (%s).", exc)
        return markdown, images, {
            "mode": resolved_mode,
            "threshold": OCR_THRESHOLD,
            "weights": dict(SIGNAL_WEIGHTS),
            "conditions": dict(SIGNAL_CONDITIONS),
            "pages": [],
            "pages_ocr": [],
            "pages_rule": [],
            "pages_fallback": [],
            "skipped": f"pymupdf missing: {exc}",
        }

    timeout = get_timeout()
    budget = max_seconds if max_seconds is not None else get_max_seconds()
    render_dpi = int(dpi) if dpi is not None else get_dpi()
    if client is None:
        client = _default_client()
    client_name = type(client).__name__

    with pymupdf.open(str(pdf_path)) as doc:
        page_count = len(doc)
        segments = _page_segments(markdown, page_count)
        page_meta: List[Dict[str, Any]] = []
        for seg in segments:
            page_no = int(seg["page"])
            if page_no < 1 or page_no > page_count:
                page_meta.append({
                    "page": page_no,
                    "region": "page",
                    "action": "rule",
                    "score": 0.0,
                    "threshold": OCR_THRESHOLD,
                    "reasons": [],
                    "why_not": "page number outside PDF",
                    "signals": [],
                })
                continue
            page = doc[page_no - 1]
            rule_body = seg["body"]
            evaluation = evaluate_page_signals(rule_body, page)
            mode_triggered = resolved_mode == "always"
            decision_triggered = mode_triggered or evaluation["triggered"]
            entry: Dict[str, Any] = {
                "page": page_no,
                "region": "page",
                "mode": resolved_mode,
                "score": evaluation["score"],
                "threshold": OCR_THRESHOLD,
                "signals": evaluation["signals"],
                "reasons": ["mode_always"] if mode_triggered else list(evaluation["fired"]),
                "table_regions": evaluation["table_regions"],
                "action": "rule",
                "ocr_seconds": None,
                "dpi": render_dpi,
                "client": client_name,
            }
            if not decision_triggered:
                fired = evaluation["fired"]
                entry["why_not"] = (
                    f"score={evaluation['score']:.2f} < threshold={OCR_THRESHOLD:.2f}; "
                    f"fired={fired or 'none'}"
                )
                page_meta.append(entry)
                continue

            # Decide region-level table crop OCR vs full-page OCR.
            pdf_text = page.get_text("text") or ""
            empty_text_layer = "empty_text_layer" in evaluation["fired"]
            fired_set = set(evaluation["fired"])
            page_level_reasons = {
                "empty_text_layer",
                "unusual_fonts",
                "garbled_text",
                "reversed_reading_order",
            }
            sparse_reason_val = next(
                (s["value"].get("reason") for s in evaluation["signals"] if s["name"] == "sparse_or_missing_table"),
                None,
            ) or ""
            has_missing_or_form = (
                "pdf_text_tables=" in sparse_reason_val
                or "interleaved_form_columns" in sparse_reason_val
            )
            crop_map: Optional[Dict[int, Tuple[float, float, float, float]]] = None
            if (
                resolved_mode == "auto"
                and not (fired_set & page_level_reasons)
                and not has_missing_or_form
                and evaluation["table_regions"]
            ):
                crop_map = _match_table_crop_bboxes(
                    page, _md_tables(rule_body), evaluation["table_regions"]
                )

            # OCR cropped table(s) or full page; any error/timeout/too-slow/empty result falls back.
            started = time.monotonic()
            fallback_reason: Optional[str] = None
            normalized = ""
            vn_info: Optional[Dict[str, Any]] = None
            if crop_map:
                entry["region"] = "table"
                entry["crop_bboxes"] = {str(k): [round(v, 1) for v in b] for k, b in crop_map.items()}
                replacements: Dict[int, str] = {}
                try:
                    for tbl_idx, bbox in crop_map.items():
                        png = _render_bbox_png(page, bbox, render_dpi)
                        raw_tbl = client.ocr_image(png, prompt=TABLE_OCR_PROMPT) or ""
                        norm_tbl = normalize_ocr_output(raw_tbl)
                        if not norm_tbl.strip():
                            fallback_reason = "empty_output"
                            break
                        if is_vietnamese_text(pdf_text) or is_vietnamese_text(norm_tbl):
                            norm_tbl, tbl_vn = merge_vietnamese_tables(norm_tbl, page, pdf_text)
                            if vn_info is None:
                                vn_info = tbl_vn
                            else:
                                vn_info["cells_total"] += tbl_vn.get("cells_total", 0)
                                vn_info["cells_matched"] += tbl_vn.get("cells_matched", 0)
                                vn_info["cells_unmatched"] += tbl_vn.get("cells_unmatched", 0)
                                vn_info["ok"] = vn_info["cells_unmatched"] == 0
                        replacements[tbl_idx] = norm_tbl
                except (OcrTimeout, TimeoutError, socket.timeout) as exc:
                    fallback_reason = f"timeout:{exc}"
                except OcrConfigError as exc:
                    fallback_reason = f"config_error:{exc}"
                except Exception as exc:
                    fallback_reason = f"client_error:{type(exc).__name__}:{exc}"
                elapsed = round(time.monotonic() - started, 4)
                entry["ocr_seconds"] = elapsed
                if fallback_reason is None and elapsed > budget:
                    fallback_reason = f"too_slow:{elapsed}s>{budget}s"
                if fallback_reason is None:
                    normalized = _replace_md_table_spans(rule_body, replacements)
            else:
                raw_output = ""
                try:
                    png = _render_page_png(page, render_dpi)
                    raw_output = client.ocr_image(png) or ""
                except (OcrTimeout, TimeoutError, socket.timeout) as exc:
                    fallback_reason = f"timeout:{exc}"
                except OcrConfigError as exc:
                    fallback_reason = f"config_error:{exc}"
                except Exception as exc:
                    fallback_reason = f"client_error:{type(exc).__name__}:{exc}"
                elapsed = round(time.monotonic() - started, 4)
                entry["ocr_seconds"] = elapsed
                if fallback_reason is None and elapsed > budget:
                    fallback_reason = f"too_slow:{elapsed}s>{budget}s"
                normalized = normalize_ocr_output(raw_output) if fallback_reason is None else ""
                if fallback_reason is None and not normalized.strip():
                    fallback_reason = "empty_output"
                if fallback_reason is None and (is_vietnamese_text(pdf_text) or is_vietnamese_text(normalized)):
                    normalized, vn_info = merge_vietnamese_tables(normalized, page, pdf_text)

            if fallback_reason is not None:
                entry["action"] = "rule_fallback"
                entry["fallback_reason"] = fallback_reason
                entry["why_not"] = f"OCR fell back to rule parse: {fallback_reason}"
                page_meta.append(entry)
                continue

            if vn_info is not None:
                entry["vietnamese_merge"] = vn_info
            gate = evaluate_ocr_quality_gate(
                rule_body,
                normalized,
                pdf_text,
                empty_text_layer=empty_text_layer,
                vn_info=vn_info,
            )
            entry["quality_gate"] = gate
            if resolved_mode == "auto" and not gate["passed"]:
                entry["action"] = "rule_fallback"
                entry["fallback_reason"] = f"quality_gate:{gate['reason']}"
                entry["why_not"] = f"OCR rejected by quality gate: {gate['reason']}"
                page_meta.append(entry)
                continue
            lost_refs = _lost_image_refs(rule_body, normalized)
            if lost_refs:
                normalized = normalized.rstrip("\n") + "\n\n" + "\n".join(dict.fromkeys(lost_refs))
            entry["action"] = "ocr"
            seg["body"] = "\n\n" + normalized.strip() + "\n\n"
            page_meta.append(entry)

        new_markdown = _reassemble(segments)

    metadata = {
        "mode": resolved_mode,
        "threshold": OCR_THRESHOLD,
        "trigger_rule": OCR_TRIGGER_RULE,
        "weights": dict(SIGNAL_WEIGHTS),
        "conditions": dict(SIGNAL_CONDITIONS),
        "timeout_seconds": timeout,
        "max_seconds_per_page": budget,
        "dpi": render_dpi,
        "client": client_name,
        "pages": page_meta,
        "pages_ocr": [p["page"] for p in page_meta if p.get("action") == "ocr"],
        "pages_rule": [p["page"] for p in page_meta if p.get("action") == "rule"],
        "pages_fallback": [
            p["page"] for p in page_meta if p.get("action") == "rule_fallback"
        ],
    }
    return new_markdown, images, metadata
