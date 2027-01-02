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
sparse_or_missing    0.80  a markdown pipe table is sparse (header fill < 0.60
_table                      with >= 3 columns, OR data fill < 0.45 with > 4
                            columns, OR > 25% empty columns with > 4 columns)
                            OR PyMuPDF borderless/text table detection finds
                            more tables on the page than the markdown has
merged_columns       0.80  a >= 3-column markdown table has an empty header
                           cell in a column that holds data, OR a column whose
                           data cells are >= 50% empty (merged/split columns)
reversed_reading     0.80  >= 3 numbered markers (``1.`` / ``1)``) on the page
_order                      and >= 2 descents in their order (reversed order)
unusual_fonts        0.70  >= 5% of page characters are in a symbol/dingbat/
                           Type3 font or in a Private Use / replacement glyph,
                           OR >= 5% of markdown characters are PUA/replacement
garbled_text         0.50  >= 10% of alphabetic tokens (at least 3 tokens)
                           look case-garbled (>= 3 lower/upper alternations)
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
    "sparse_or_missing_table": 0.8,
    "merged_columns": 0.8,
    "reversed_reading_order": 0.8,
    "unusual_fonts": 0.7,
    "garbled_text": 0.5,
    "false_headings": 0.6,
}

# Conditions used by the scorer.  Kept here so the report and the code agree.
SIGNAL_CONDITIONS: Dict[str, str] = {
    "empty_text_layer": "text_chars < 20 OR text_words < 3",
    "sparse_or_missing_table": (
        "markdown table: header_fill < 0.60 (cols>=3) OR data_fill < 0.45 "
        "(cols>4) OR empty_cols > 25% (cols>4); OR pdf_text_tables > md_tables"
    ),
    "merged_columns": (
        "md table cols>=3 and (empty header cell in a column with data OR "
        "data cells >= 50% empty in a column)"
    ),
    "reversed_reading_order": (
        ">=3 numbered markers on page and >=2 descents in their sequence"
    ),
    "unusual_fonts": (
        "symbol/dingbat/type3 or PUA/replacement glyph chars >= 5% of page "
        "chars (PDF spans) OR PUA/replacement >= 5% of markdown chars"
    ),
    "garbled_text": (
        ">=3 alphabetic tokens and >=10% of tokens have >=3 case alternations"
    ),
    "false_headings": (
        ">=1 markdown heading is false (numeric row, long sentence, TOC dots, "
        "page header/footer, code/math fragment) and false >= 34% of headings"
    ),
}
OCR_TRIGGER_RULE = "sum(fired weights) capped at 1.0 >= 0.75"

OCR_PROMPT = (
    "Extract all information from the main body of the document image and "
    "represent it in markdown format, ignoring headers and footers. Tables "
    "should be expressed in OTSL format, formulas in the document should be "
    "represented using LATEX format, and the parsing should be organized "
    "according to the reading order."
)

OCR_UNMATCHED_MARKER = "[OCR-UNMATCHED]"
VN_MERGE_THRESHOLD = 0.85
VN_MIN_DIACRITICS = 5
VN_MIN_STOPWORDS = 2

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
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except (socket.timeout, TimeoutError) as exc:
            raise OcrTimeout(f"OCR request timed out after {self.timeout}s") from exc
        except urllib.error.HTTPError as exc:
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


def _table_sparse_or_missing_rows(rows: List[List[str]]) -> Optional[str]:
    if not rows:
        return None
    width = max(len(r) for r in rows)
    if width < 3:
        return None
    padded = [r + [""] * (width - len(r)) for r in rows]
    header = padded[0]
    header_fill = sum(1 for c in header if c) / float(width)
    if header_fill < 0.60:
        return f"header_fill={header_fill:.2f}<0.60 (cols={width})"
    data = padded[1:]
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
    width = max(len(r) for r in rows)
    if width < 3:
        return None
    padded = [r + [""] * (width - len(r)) for r in rows]
    header, data = padded[0], padded[1:]
    if not data:
        return None
    for col in range(width):
        col_data = [r[col] for r in data]
        filled = sum(1 for c in col_data if c)
        if not header[col] and filled > 0:
            return f"empty_header_with_data(col={col}, filled={filled})"
        if filled > 0 and filled <= 0.5 * len(data):
            return f"mostly_empty_column(col={col}, fill={filled}/{len(data)})"
    return None


def _pdf_text_table_count(page) -> int:
    try:
        found = page.find_tables(strategy="text")
    except Exception:
        return 0
    tables = getattr(found, "tables", None) or []
    count = 0
    for table in tables:
        try:
            rows = table.extract() or []
        except Exception:
            continue
        nonempty = [r for r in rows if any(str(c or "").strip() for c in (r or []))]
        if len(nonempty) >= 2 and max((len(r or []) for r in nonempty), default=0) >= 2:
            count += 1
    return count


def _numbered_order_reversed(page_md: str) -> Optional[str]:
    numbers = [int(m.group(1)) for m in _NUMBERED_RE.finditer(page_md or "")]
    if len(numbers) < 3:
        return None
    descents = sum(1 for a, b in zip(numbers, numbers[1:]) if b < a)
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

    try:
        found = page.find_tables()
        for table in getattr(found, "tables", None) or []:
            for row in table.extract() or []:
                for cell in row or []:
                    if cell:
                        for line in str(cell).splitlines():
                            add(line)
    except Exception:
        pass
    try:
        for line in (page.get_text("text") or "").splitlines():
            add(line)
            for part in re.split(r"\s{2,}", line):
                add(part)
    except Exception:
        pass
    return candidates


def _best_pdf_match(ocr_text: str, candidates: Sequence[str]) -> Tuple[Optional[str], float]:
    key = _norm_vn(ocr_text)
    if len(key) < 2:
        return None, 0.0
    best: Optional[str] = None
    best_ratio = 0.0
    key_has_alpha = bool(re.search(r"[^\W\d_]", key, flags=re.UNICODE))
    for candidate in candidates:
        cand_key = _norm_vn(candidate)
        if not cand_key:
            continue
        if cand_key == key:
            return candidate, 1.0
        # Numeric/punctuation-only cells (for example "12.5" vs "125") must
        # match exactly; fuzzy similarity is only for alphabetic text.
        cand_has_alpha = bool(re.search(r"[^\W\d_]", cand_key, flags=re.UNICODE))
        if not (key_has_alpha and cand_has_alpha):
            continue
        ratio = difflib.SequenceMatcher(None, key, cand_key).ratio()
        if ratio > best_ratio:
            best, best_ratio = candidate, ratio
    if best is not None and best_ratio >= VN_MERGE_THRESHOLD:
        return best, best_ratio
    return None, best_ratio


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
    """Use OCR table structure + PDF text-layer characters when they match.

    For every non-empty pipe-table cell: normalize diacritics away (NFKD,
    combining marks removed, đ -> d, lower case) and look for a PDF text-layer
    candidate with similarity >= ``VN_MERGE_THRESHOLD`` (0.85, 1.0 = exact).
    Match -> use the PDF text (correct diacritics).  No match -> keep the OCR
    text and append ``[OCR-UNMATCHED]`` to the cell.  Nothing is mixed
    silently.  Numbers/punctuation are kept in the normalized key, so
    ``12.5`` never matches ``125``.
    """
    candidates = _pdf_page_candidates(page) if page is not None else []
    if pdf_text and not candidates:
        candidates = [ln.strip() for ln in pdf_text.splitlines() if ln.strip()]
    info: Dict[str, Any] = {
        "applied": True,
        "threshold": VN_MERGE_THRESHOLD,
        "candidates": len(candidates),
        "cells_total": 0,
        "cells_matched": 0,
        "cells_unmatched": 0,
        "unmatched_examples": [],
        "matched_examples": [],
    }
    lines = (ocr_md or "").splitlines()
    out: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|") or _is_sep_row(stripped):
            out.append(line)
            continue
        cells = _split_row(stripped)
        new_cells: List[str] = []
        for cell in cells:
            if not cell or OCR_UNMATCHED_MARKER in cell:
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
    if not markdown:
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

            # OCR this page; any error/timeout/too-slow/empty result falls back.
            started = time.monotonic()
            fallback_reason: Optional[str] = None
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

            if fallback_reason is not None:
                entry["action"] = "rule_fallback"
                entry["fallback_reason"] = fallback_reason
                entry["why_not"] = f"OCR fell back to rule parse: {fallback_reason}"
                page_meta.append(entry)
                continue

            pdf_text = page.get_text("text") or ""
            vn_info: Optional[Dict[str, Any]] = None
            if is_vietnamese_text(pdf_text) or is_vietnamese_text(normalized):
                normalized, vn_info = merge_vietnamese_tables(normalized, page, pdf_text)
            if vn_info is not None:
                entry["vietnamese_merge"] = vn_info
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
