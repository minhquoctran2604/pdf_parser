"""Recover inline bold/italic emphasis for paragraphs from the source PDF.

OpenDataLoader markdown has no inline emphasis: a paragraph that mixes normal,
bold and italic words is written as plain text. PyMuPDF exposes the font of each
text span. This helper matches a markdown paragraph to its source PDF block by
normalized text and puts **bold** / *italic* markers around the styled spans.

It is local and deterministic, needs no model, and leaves the markdown
unchanged when PyMuPDF is missing or a block does not match exactly.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _span_style(span: dict):
    font = str(span.get("font") or "").lower()
    try:
        flags = int(span.get("flags") or 0)
    except (TypeError, ValueError):
        flags = 0
    bold = bool(flags & 16) or any(k in font for k in ("bold", "black", "heavy"))
    italic = bool(flags & 2) or any(k in font for k in ("italic", "oblique"))
    return bold, italic


def _emphasize_spans(spans) -> str:
    parts = []
    for span in spans:
        text = span.get("text") or ""
        if not text:
            continue
        bold, italic = _span_style(span)
        if not (bold or italic) or not text.strip():
            parts.append(text)
            continue
        lead = text[:len(text) - len(text.lstrip())]
        trail = text[len(text.rstrip()):]
        core = text.strip()
        if bold and italic:
            core = f"***{core}***"
        elif bold:
            core = f"**{core}**"
        else:
            core = f"*{core}*"
        parts.append(lead + core + trail)
    return "".join(parts)


def _build_emphasis_map(pdf_path: str) -> Dict[str, str]:
    try:
        import pymupdf
    except ImportError:
        return {}
    mapping: Dict[str, str] = {}
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception:
        return {}
    try:
        for page in doc:
            try:
                blocks = page.get_text("dict").get("blocks", [])
            except Exception:
                continue
            for block in blocks:
                if block.get("type") != 0:
                    continue
                plain_lines, rich_lines = [], []
                styles = []
                for line in block.get("lines") or []:
                    spans = line.get("spans") or []
                    plain_line = "".join(s.get("text") or "" for s in spans)
                    if not plain_line.strip():
                        continue
                    plain_lines.append(plain_line)
                    rich_lines.append(_emphasize_spans(spans))
                    for span in spans:
                        if (span.get("text") or "").strip():
                            styles.append(_span_style(span))
                if not plain_lines:
                    continue
                has_style = any(b or i for b, i in styles)
                has_normal = any(not b and not i for b, i in styles)
                if not (has_style and has_normal):
                    continue
                plain = _norm(" ".join(plain_lines))
                rich = _norm(" ".join(rich_lines))
                if plain and rich and plain != rich:
                    mapping.setdefault(plain, rich)
    finally:
        doc.close()
    return mapping


def _is_plain_paragraph(raw: str) -> bool:
    s = (raw or "").strip()
    if not s or len(s) < 20:
        return False
    if s.startswith(("<!--", "```", "|", "#", "![", "- ", "* ", "+ ")):
        return False
    if re.match(r"^\d+[.)]\s", s):
        return False
    return True


def restore_inline_emphasis(markdown: str, pdf_path: str) -> str:
    """Return markdown with matched paragraph emphasis restored from the PDF."""
    if not markdown:
        return markdown
    mapping = _build_emphasis_map(pdf_path)
    if not mapping:
        return markdown
    parts = re.split(r"(\n[ \t]*\n+)", markdown)
    for i in range(0, len(parts), 2):
        raw = parts[i]
        if not _is_plain_paragraph(raw):
            continue
        plain = _norm(raw)
        rich = mapping.get(plain)
        if not rich:
            continue
        lead = raw[:len(raw) - len(raw.lstrip())]
        trail = raw[len(raw.rstrip()):]
        parts[i] = lead + rich + trail
    return "".join(parts)
