import hashlib
import html
import re
import statistics
import unicodedata
from collections import Counter

from PIL import Image as PILImage

# Characters that count as real text or code and must never be removed by
# clean_garbage_text: Latin/Vietnamese, CJK (Han, Hiragana, Katakana, Hangul),
# Arabic, formulas, code and markdown punctuation.
_GARBAGE_CATEGORIES = {"Cc", "Cn", "Co", "Cs"}

# Optional directory prefix in a markdown image destination, e.g. "foo_images/".
_MD_DIR_PREFIX = r"(?:[^()<>]*[/\\])?"
_LOGO_KEYWORDS = ("logo", "biểu trưng")
_LOGO_STOPWORDS = {
    "của", "là", "và", "cho", "trên", "trong", "một", "các", "với", "có",
    "bởi", "thuộc", "này", "được", "tại", "the", "of", "a", "an", "and", "for",
}


def _is_garbage_char(char: str) -> bool:
    """True only for invalid/broken characters: U+FFFD, control, private-use."""
    if char == "\ufffd":
        return True
    return unicodedata.category(char) in _GARBAGE_CATEGORIES


def clean_garbage_text(text: str, garbage_ratio: float = 0.3) -> str:
    """Remove only genuine garbage lines (replacement/control/private-use chars).

    The old version dropped every line where Latin letters were less than 50%,
    which deleted CJK text, formulas and code. This version keeps all real text:
    Vietnamese, other Latin scripts, CJK, Arabic, LaTeX formulas, code and
    markdown. A line is removed only when at least `garbage_ratio` of its
    non-space characters are garbage characters (U+FFFD, control characters,
    unassigned or private-use code points).
    """
    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        if not line.strip():
            cleaned_lines.append(line)
            continue
        # Never drop a Markdown table row: formula/PUA glyphs inside a cell are
        # table content, not garbage.
        if line.lstrip().startswith("|"):
            cleaned_lines.append(line)
            continue

        nonspace = [char for char in line if not char.isspace()]
        bad = sum(1 for char in nonspace if _is_garbage_char(char))
        if nonspace and bad / len(nonspace) >= garbage_ratio:
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def _md_image_pattern(img_name: str) -> re.Pattern:
    """Match ![alt](img_name), ![alt](dir/img_name) and ![alt](<dir/img name>)."""
    escaped = re.escape(img_name)
    return re.compile(
        r"!\[[^\]]*\]\(\s*(?:<" + _MD_DIR_PREFIX + escaped + r">|" + _MD_DIR_PREFIX + escaped + r")\s*\)"
    )


def contains_md_image_ref(full_text: str, img_name: str) -> bool:
    """True if the markdown has an image reference to img_name."""
    return _md_image_pattern(img_name).search(full_text) is not None


def replace_md_image_refs(
    full_text: str,
    img_name: str,
    first: str,
    later: str,
    keep_original: bool = True,
) -> str:
    """Put the caption below each markdown image reference.

    By default (keep_original=True) the original ![alt](img) stays in the
    markdown and the caption block is added below it. The first occurrence
    gets `first`, later occurrences get `later`. With keep_original=False the
    old behaviour returns: the image ref is replaced by the caption.
    """
    pattern = _md_image_pattern(img_name)
    seen = {"n": 0}

    def _repl(match):
        seen["n"] += 1
        caption = first if seen["n"] == 1 else later
        if keep_original:
            return f"{match.group(0)}{caption}"
        return caption

    return pattern.sub(_repl, full_text)


def collapse_repeated_words(text: str, max_repeat: int = 2) -> str:
    """
    Reduces word repetitions, e.g., 'abc abc abc abc' -> 'abc abc'.
    """
    tokens = text.split()
    out = []
    run_word = None
    run_len = 0
    for w in tokens:
        if w == run_word:
            run_len += 1
        else:
            run_word = w
            run_len = 1
        if run_len <= max_repeat:
            out.append(w)
    return " ".join(out)


def clean_caption(caption: str) -> str:
    """
    Cleans and standardizes an image caption.
    """
    caption = caption.strip()
    # Normalize whitespace
    caption = re.sub(r"\s+", " ", caption)
    # Truncate long captions to avoid model looping
    if len(caption) > 600:
        caption = caption[:600].rsplit(" ", 1)[0] + "..."
    # Reduce word repetitions
    caption = collapse_repeated_words(caption, max_repeat=2)
    # Shorten if unique word ratio is low (heavy repetition)
    words = caption.split()
    if words:
        uniq_ratio = len(set(words)) / max(1, len(words))
        if uniq_ratio < 0.35 and len(words) > 25:
            caption = " ".join(words[:25]) + "..."
    return caption


def shorten_logo_caption(caption: str, max_len: int = 100) -> str:
    """Shorten a caption only when it really describes a logo.

    Non-logo captions are returned unchanged, even when they are longer than
    max_len characters (the old version truncated every caption > 100 chars).
    """
    if not caption:
        return caption
    caption_lower = caption.lower()

    if not any(keyword in caption_lower for keyword in _LOGO_KEYWORDS):
        return caption

    # It is a logo: simplify to "Logo <Name>" when a clear name is present.
    match = re.search(r"logo\s+([\w.-]+)", caption, re.IGNORECASE)
    result = "Logo"
    if match and match.group(1).lower() not in _LOGO_STOPWORDS:
        result = f"Logo {match.group(1)}"
    if len(result) > max_len:
        result = result[:max_len].rsplit(" ", 1)[0] + "..."
    return result


def image_content_hash(image) -> str:
    """SHA-256 of the visible RGB content plus size, for deduplication."""
    rgb = image.convert("RGB")
    hasher = hashlib.sha256()
    hasher.update(f"{rgb.size[0]}x{rgb.size[1]}:".encode("ascii"))
    hasher.update(rgb.tobytes())
    return hasher.hexdigest()


def resize_image_to_pixel_limit(image, max_pixels: int = 1024 * 1024):
    """Downscale an image when width * height exceeds max_pixels.

    The aspect ratio is kept and small images are never upscaled. A value of
    0 or None disables resizing.
    """
    if not max_pixels or max_pixels <= 0:
        return image
    width, height = image.size
    if width * height <= max_pixels:
        return image

    scale = (max_pixels / float(width * height)) ** 0.5
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    while new_width * new_height > max_pixels:
        if new_width >= new_height:
            new_width -= 1
        else:
            new_height -= 1
    resample = getattr(getattr(PILImage, "Resampling", PILImage), "LANCZOS")
    return image.resize((new_width, new_height), resample)


# ------------------------------------------------- OpenDataLoader markdown cleanup
# An empty markdown table written by OpenDataLoader for chart labels:
#     | |
#     |---|
_EMPTY_MD_TABLE_RE = re.compile(
    r"(?m)^[ \t]*\|[ \t|:*-]*\|[ \t]*\n(?:[ \t]*\|[ \t|:*-]*\|[ \t]*\n?)+"
)
# A one-column table whose cell contains HTML <br> tags (code blocks).
_ONE_COL_MD_TABLE_RE = re.compile(
    r"(?m)^[ \t]*\|([^|\n]*)\|[ \t]*\n[ \t]*\|[ \t]*:?-{3,}:?[ \t]*\|[ \t]*$"
)
# A numbered subsection heading left at the end of a paragraph, e.g.
#     "... setup in [15]. 5.4. Case Studies"
_INLINE_SUBSECTION_RE = re.compile(
    r"(?m)^(?P<body>[^\n#|>][^\n]{40,}?[.!?。”\"])\s+"
    r"(?P<num>\d+\.\d+(?:\.\d+)*\.)\s+(?P<title>[A-Z][^.\n]{1,70})$"
)
_CAPTION_BULLET_RE = re.compile(
    r"^(\s*)- (Figure \d+[.:]|FIGURE \d+[.:]|Table \d+[.:]|TABLE \d+[.:]|Algorithm \d+[.:])"
)


def _guess_code_language(code: str) -> str:
    if "package " in code or ":=" in code:
        return "go"
    if re.search(r"\bdef \w+\(|\bimport \w+", code):
        return "python"
    if "char *" in code or "printf(" in code or "#include" in code:
        return "c"
    return ""


def _code_table_to_fence(markdown: str) -> str:
    """Turn single-column tables into fences only when they hold real code.

    A prose one-column table (cover text, slide title) is unwrapped to plain
    lines instead, so slide/cover titles do not end up inside code fences.
    """

    def _repl(match: re.Match) -> str:
        cell = match.group(1)
        if "<br" not in cell.lower() and "&lt;br" not in cell.lower():
            return match.group(0)
        cell = re.sub(r"&lt;br\s*/?&gt;", "<br>", cell, flags=re.IGNORECASE)
        cell = html.unescape(cell)
        code = re.sub(r"<br\s*/?>", "\n", cell, flags=re.IGNORECASE)
        code = code.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        code = code.replace("&quot;", '"').replace("&#39;", "'")
        code_lines = [line.strip() for line in code.splitlines() if line.strip()]
        if not code_lines:
            return ""
        code_like = sum(1 for ln in code_lines if _CODE_LINE_RE.search(ln))
        if code_like and (code_like >= max(1, len(code_lines) // 4)
                          or _guess_code_language("\n".join(code_lines))):
            return f"```{_guess_code_language(chr(10).join(code_lines))}\n{chr(10).join(code_lines)}\n```"
        return "\n\n".join(code_lines)

    return _ONE_COL_MD_TABLE_RE.sub(_repl, markdown)


_MD_TABLE_SEP_RE = re.compile(r"^[ \t]*\|?[ \t:|-]*\|[ \t:|-]*$")
_INLINE_MD_TABLE_SEP_RE = re.compile(
    r"\|[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)+\|?"
)
_BULLET_GLYPH_CLASS = "•◦▪■□●○◆◇➢➤\uf0a2\uf0b7\uf0d8\uf0fc\uf058\uf0a7\uf0b7"
_BULLET_GLYPH_RE = re.compile(rf"^[ \t]*[{_BULLET_GLYPH_CLASS}]\s*")
_PUA_RE = re.compile(r"[\ue000-\uf8ff]")
_CAPTION_HEADING_RE = re.compile(
    r"^(?:Hình|Bảng|Figure|Table|Listing|Sơ đồ|Chart|Biểu đồ)\b", re.IGNORECASE
)
_CODE_HEADING_RE = re.compile(
    r"^(?:def|class|import|from|return|function|var|let|const|SELECT|INSERT|UPDATE|DELETE|CREATE)\b"
    r"|(?:\w+\s*=\s*[\"\'\[{\w]|\w+\.\w+\(|=>|===?|\{.*\})"
)
_NUMERIC_ROW_TOKEN_RE = re.compile(r"[-+()%.,]*\d[\d.,%()\-+]*")
_TOC_DOTS_RE = re.compile(r"(?:\.\s*){4,}")
_SPECIAL_COMPACT = {
    "TÓMTẮT", "ABSTRACT", "MỤCLỤC", "LỜINÓIĐẦU", "MỞĐẦU", "CAMĐOAN",
    "LỜICẢMƠN", "KẾTLUẬN", "TÀILIỆUTHAMKHẢO",
}


def _clean_md_table_cell(value) -> str:
    text = "" if value is None else str(value)
    text = html.unescape(html.unescape(text))
    text = re.sub(r"<\s*br\s*/?\s*>", " ", text, flags=re.IGNORECASE)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"\s+", " ", text.replace("\r", " ").replace("\n", " ")).strip()
    return text.replace("|", "\\|")


def _split_md_table_row(line: str):
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", body)]


def _md_table_separator(line: str) -> bool:
    s = line.strip()
    return "-" in s and bool(_MD_TABLE_SEP_RE.fullmatch(s))


def _md_table_line(line: str) -> bool:
    """True for a Markdown pipe-table row or separator (even if indented)."""
    s = (line or "").strip()
    if not s:
        return False
    if s.startswith("|") and s.count("|") >= 2:
        return True
    return _md_table_separator(s) and s.count("|") >= 1


def _repair_collapsed_md_tables(markdown: str) -> str:
    """Restore pipe-table rows that were squashed onto a single line.

    Some PDFs make OpenDataLoader emit a table whose row breaks were lost, e.g.
    ``tháng||||| | Dưới 10 lượt | ... |---|---|---| | ...``. Splitting at the
    inline separator and re-chunking cells by the separator width rebuilds a
    real Markdown table before paragraph re-joining can destroy it.
    """
    lines = []
    for line in (markdown or "").splitlines():
        sep = _INLINE_MD_TABLE_SEP_RE.search(line)
        if not sep:
            lines.append(line)
            continue
        ncols = sep.group(0).count("|") - 1
        before = line[:sep.start()].rstrip()
        after = line[sep.end():].strip()
        prose = ""
        # Keep a prose sentence glued to the front of the collapsed table.
        if before and "|" in before:
            head = before.split("|", 1)[0]
            if head.rstrip().endswith((".", ":", "!", "?")) and len(head) > 20:
                prose, before = head.rstrip(), before[len(head):]
        elif before and "|" not in before:
            prose, before = before, ""
        cells_by_chunk = []
        for chunk in (before, after):
            chunk = chunk.strip()
            if not chunk:
                continue
            lead = chunk.startswith("|")
            trail = chunk.endswith("|")
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", chunk)]
            if lead:
                cells = cells[1:]
            if trail:
                cells = cells[:-1]
            cells_by_chunk.append(cells)
        flat = [c for cells in cells_by_chunk for c in cells]
        if ncols < 2 or len(flat) < ncols:
            lines.append(line)
            continue
        rows = [flat[i:i + ncols] for i in range(0, len(flat), ncols)]
        rows = [r + [""] * (ncols - len(r)) for r in rows]
        rows = [r for r in rows if any(c for c in r)]
        if not rows:
            lines.append(line)
            continue
        rebuilt = "| " + " | ".join(rows[0]) + " |\n"
        rebuilt += "|" + "|".join(["---"] * ncols) + "|\n"
        rebuilt += "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
        if prose:
            lines.append(prose)
        lines.append(rebuilt)
    return "\n".join(lines)


def _compact_spacer_rows(rows) -> list:
    """Drop empty spacer columns and merge staggered merged-cell columns.

    OpenDataLoader sometimes splits a visually merged 2-column table into
    six columns with empty spacers and alternating label positions:
    ``| Dưới 10 lượt |  |  | 30.000 VND/lượt |  |  |`` followed by
    ``|  | Từ 10 đến dưới 20 lượt |  |  | 40.000 VND/lượt |  |``.
    """
    width = len(rows[0])
    empty_cols = [c for c in range(width) if all(not r[c] for r in rows)]
    if len(empty_cols) < max(1, width // 3):
        return rows
    keep = [c for c in range(width) if c not in empty_cols]
    compacted = [[r[c] for c in keep] for r in rows]
    changed = True
    while changed and len(compacted[0]) > 2:
        changed = False
        w = len(compacted[0])
        for c in range(w - 1):
            # Data rows decide: staggered merged cells never fill both
            # columns in the same row. The header may fill both (absorbed
            # tab header); its right cell belongs to the next visual
            # column, so shift it right instead of blocking the merge.
            if any(r[c] and r[c + 1] for r in compacted[1:]):
                continue
            header_right = compacted[0][c + 1]
            if compacted[0][c] and header_right:
                if c + 2 >= w or compacted[0][c + 2]:
                    continue
                compacted[0][c + 2] = header_right
            for r in compacted:
                r[c] = r[c] or r[c + 1]
            compacted = [r[:c + 1] + r[c + 2:] for r in compacted]
            changed = True
            break
    # Drop trailing columns that ended up fully empty.
    while len(compacted[0]) > 2 and all(not r[-1] for r in compacted):
        compacted = [r[:-1] for r in compacted]
    return compacted


def _absorb_tab_table_header(markdown: str) -> str:
    """Use a tab-aligned header line above a sparse pipe table as its header.

    A header split across a text line (``Số lượt giới thiệu trong\\t\\tMức tặng``)
    and a dangling first table cell (``tháng``) is merged into one header row.
    """
    lines = (markdown or "").splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        parts = [p.strip() for p in re.split(r"\t+", line.strip()) if p.strip()]
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if len(parts) >= 2 and "|" not in line and j < len(lines) and lines[j].lstrip().startswith("|"):
            k = j
            while k < len(lines) and (lines[k].lstrip().startswith("|") or not lines[k].strip()):
                k += 1
            rows = []
            for bl in lines[j:k]:
                if _md_table_separator(bl):
                    continue
                cells = [_clean_md_table_cell(c) for c in _split_md_table_row(bl)]
                if any(cells):
                    rows.append(cells)
            if rows and sum(1 for c in rows[0] if c) <= 1:
                width = max(len(r) for r in rows)
                dangling = next((c for c in rows[0] if c), "")
                header = [parts[0] + (" " + dangling if dangling else "")] + parts[1:]
                header = (header + [""] * width)[:width]
                out.append("| " + " | ".join(header) + " |")
                out.append("|" + "|".join(["---"] * width) + "|")
                out.extend("| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in rows[1:])
                i = k
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _normalize_markdown_tables(markdown: str) -> str:
    """Make every Markdown table valid and clean."""
    raw_lines = (markdown or "").splitlines()
    lines = []
    for line in raw_lines:
        st = line.strip()
        # Repair a table row that lost its leading pipe (e.g. "2020|2021|").
        if st and not st.startswith("|") and st.endswith("|") and st.count("|") >= 2 and re.match(r"^\d", st):
            cells = [c.strip() for c in st[:-1].split("|")]
            line = "| " + " | ".join(cells) + " |"
        lines.append(line)
    out = []
    in_fence = False
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if in_fence or not line.strip().startswith("|"):
            out.append(line)
            i += 1
            continue
        group = [line]
        i += 1
        while i < n:
            if lines[i].strip().startswith("|"):
                group.append(lines[i])
                i += 1
                continue
            if lines[i].strip() == "":
                j = i
                while j < n and lines[j].strip() == "":
                    j += 1
                if j < n and lines[j].strip().startswith("|"):
                    cur_cols = len(_split_md_table_row(group[0]))
                    nxt_cols = len(_split_md_table_row(lines[j]))
                    if nxt_cols == cur_cols or _md_table_separator(lines[j]):
                        i = j
                        continue
            break
        rows = []
        for gl in group:
            if _md_table_separator(gl):
                continue
            cells = [_clean_md_table_cell(c) for c in _split_md_table_row(gl)]
            if any(c for c in cells):
                rows.append(cells)
        if not rows:
            continue
        if len(rows) == 1 and sum(1 for c in rows[0] if c) <= 1:
            continue
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        if width >= 4:
            rows = _compact_spacer_rows(rows)
            width = len(rows[0])
        indent = re.match(r"^[ \t]*", group[0]).group(0)
        out.append(indent + "| " + " | ".join(rows[0]) + " |")
        out.append(indent + "|" + "|".join(["---"] * width) + "|")
        out.extend(indent + "| " + " | ".join(r) + " |" for r in rows[1:])
        if i < n and lines[i].strip():
            out.append("")
    return "\n".join(out)


def _clean_inline_formatting(markdown: str) -> str:
    """Normalize inline HTML leftovers, bold spacing and form checkbox glyphs.

    * Decode HTML entities in prose and table cells outside code fences and
      inline code (``&amp;``, ``&lt;``, ``&gt;``, ``&nbsp;``).
    * Turn leaked ``<br>`` / ``&lt; br&gt;`` tags into spaces.
    * Repair malformed bold delimiters: ``****Text****`` -> ``**Text**``,
      ``**Text****`` -> ``**Text**``, ``**Label: **`` -> ``**Label:**``, and
      drop leftover empty ``****`` runs (nested/empty bold artifacts).
    * Map Wingdings checkbox glyphs to ``☐`` only in checkbox positions: a
      standalone ``£`` not followed by a digit, a standalone ``Ö`` cell, or a
      leading ``¡ `` in a cell/line. A parenthesized glyph ``(Ö)``/``(☐)``
      inside an instructional sentence (prose on both sides plus an
      instruction verb such as mark/tick/check/select/đánh/chọn) is a check
      mark and becomes ``✓``; standalone/table checkboxes stay ``☐``.
    """
    out = []
    in_fence = False
    for line in (markdown or "").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        segments = line.split("`")
        for i in range(0, len(segments), 2):
            seg = segments[i]
            if not seg:
                continue
            seg = html.unescape(seg)
            seg = seg.replace("\u00a0", " ")
            seg = re.sub(r"<\s*br\s*/?\s*>", " ", seg, flags=re.IGNORECASE)
            seg = _clean_nested_bold(seg)
            seg = re.sub(r"(\*\*(?!\s)[^*\n]+?[^\s*])\s+(\*\*)", r"\1\2", seg)
            seg = _map_parenthesized_checkboxes(seg)
            seg = re.sub(r"(?<![A-Za-z0-9])£(?=\s*[^\d\s|]|\s*\||\s*$)", "☐", seg)
            seg = re.sub(r"(^|\|\s*)¡(?=\s+\S)", r"\1☐", seg)
            seg = re.sub(r"(^|\|\s*)Ö(?=\s*(?:\||$))", r"\1☐", seg)
            segments[i] = seg
        out.append("`".join(segments))
    return "\n".join(out)


def _clean_nested_bold(seg: str) -> str:
    """Normalize nested/empty bold ``****`` artifacts to a single bold run."""
    seg = re.sub(r"\*{4,}([^*\n]+?)\*{4,}", r"**\1**", seg)
    seg = re.sub(r"(\*\*[^*\n]+?)\*{4,}", r"\1**", seg)
    seg = re.sub(r"\*{4,}(\*\*[^*\n]+?\*\*)", r"\1", seg)
    seg = re.sub(r"\*{4,}", "", seg)
    return seg


_INSTRUCTION_VERB_RE = re.compile(
    r"(?:\b(?:mark|tick|check|select|choose|indicate)\b|(?:đánh|chọn|khoanh|ghi))",
    re.IGNORECASE,
)


def _map_parenthesized_checkboxes(seg: str) -> str:
    """Map parenthesized Wingdings box glyphs by context.

    A glyph in parentheses that sits inside prose (text on both sides) and a
    nearby instruction verb is a check mark (``✓``). Everything else keeps the
    empty checkbox ``☐`` so real checkboxes and form cells do not change.
    """
    def repl(m: re.Match) -> str:
        start, end = m.span()
        before = seg[max(0, start - 80):start]
        after = seg[end:end + 80]
        ctx = seg[max(0, start - 70):min(len(seg), end + 70)]
        has_left = bool(re.search(r"[A-Za-zÀ-ỹ]{2,}", before[-35:]))
        has_right = bool(re.search(r"[A-Za-zÀ-ỹ]{2,}", after[:35]))
        if has_left and has_right and _INSTRUCTION_VERB_RE.search(ctx):
            return "(✓)"
        return "(☐)"

    return re.sub(r"\((?:Ö|☐)\)", repl, seg)


def _clean_orphan_pipes(markdown: str) -> str:
    """Remove a single orphan trailing pipe outside real markdown tables.

    A line that does not start with ``|`` and has exactly one ``|`` at its end
    is broken table/layout residue (for example a stray checkbox line). Real
    table rows start with ``|``; inline ``A | B`` text has two pipes, so both
    stay unchanged.
    """
    out = []
    in_fence = False
    for line in (markdown or "").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence or line.lstrip().startswith("|"):
            out.append(line)
            continue
        if line.count("|") == 1 and line.rstrip().endswith("|"):
            line = re.sub(r"[ \t]*\|[ \t]*$", "", line)
        out.append(line)
    return "\n".join(out)


def _clean_toc_list_markers(markdown: str) -> str:
    """Drop list bullets from table-of-contents lines with dot leaders."""
    out = []
    in_fence = False
    for line in (markdown or "").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        m = re.match(r"^([ \t]*)[-*+]\s+(.*)$", line)
        if m and _TOC_DOTS_RE.search(m.group(2)) and re.search(r"\d+\s*$", m.group(2)):
            out.append(m.group(1) + m.group(2))
        else:
            out.append(line)
    return "\n".join(out)


def _dedupe_headings(markdown: str) -> str:
    """Drop consecutive duplicate headings and demote repeated labels.

    OpenDataLoader emits the same heading twice in a row for some lists
    (``## List of Tables`` twice). Headings without a section number that
    repeat three or more times in the document are figure/diagram labels
    (for example chart axis titles), so they become plain text.
    """
    lines = (markdown or "").splitlines()
    counts = {}
    for line in lines:
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if m:
            key = re.sub(r"\s+", " ", m.group(1)).strip()
            counts[key] = counts.get(key, 0) + 1
    repeated_labels = {
        k for k, c in counts.items()
        if c >= 3 and not re.match(r"^(?:\d|[IVXLCDM]+[.)]\s|(?:Phần|Chương|Mục|Điều)\s)", k, re.IGNORECASE)
    }
    out = []
    prev_heading = None
    in_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            prev_heading = None
            continue
        if in_fence:
            out.append(line)
            continue
        m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if not m:
            if line.strip():
                prev_heading = None
            out.append(line)
            continue
        text = re.sub(r"\s+", " ", m.group(2)).strip()
        if text == prev_heading:
            continue
        prev_heading = text
        if text in repeated_labels:
            out.append(text)
            continue
        out.append(line)
    return "\n".join(out)


def _prose_like_cell(cell: str) -> bool:
    c = (cell or "").strip()
    if not c:
        return False
    return len(c) >= 55 and len(c.split()) >= 8


def _demote_prose_tables(markdown: str) -> str:
    """Turn layout tables full of prose back into text.

    OpenDataLoader sometimes wraps a whole CV/form page in a pipe table when
    dates or labels are right-aligned. Such a table has a high share of long
    sentence-like cells. Data tables (datasheets, statements) keep short
    cells, so the rule only fires when at least 45% of non-empty cells are
    prose-like and the table has at most 6 columns.
    """
    lines = (markdown or "").splitlines()
    out = []
    i = 0
    n = len(lines)
    in_fence = False
    while i < n:
        line = lines[i]
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if in_fence or not line.strip().startswith("|"):
            out.append(line)
            i += 1
            continue
        group = [line]
        i += 1
        while i < n and lines[i].strip().startswith("|"):
            group.append(lines[i])
            i += 1
        rows = []
        for gl in group:
            if _md_table_separator(gl):
                continue
            cells = [_clean_md_table_cell(c) for c in _split_md_table_row(gl)]
            if any(cells):
                rows.append(cells)
        cells = [c for r in rows for c in r if c]
        width = max((len(r) for r in rows), default=0)
        prose = sum(1 for c in cells if _prose_like_cell(c))
        if rows and cells and width <= 6 and prose / len(cells) >= 0.45:
            blocks = []
            for r in rows:
                parts = []
                for c in r:
                    if not c:
                        continue
                    if _BULLET_GLYPH_RE.match(c):
                        c = "- " + _BULLET_GLYPH_RE.sub("", c)
                    parts.append(c)
                if parts:
                    blocks.append(" ".join(parts))
            out.append("\n\n".join(blocks))
        else:
            out.extend(group)
    return "\n".join(out)


def _block_tokens(raw: str):
    # Same word tokens as the corpus word-recall proxy, case-sensitive.
    return re.findall(r"\w+", raw or "", flags=re.UNICODE)


def _drop_duplicate_blocks(markdown: str) -> str:
    """Remove a block that repeats another block on the same page.

    Duplicates come from the engine writing a text block and then a table with
    the same content, or from form text repeated inside a layout table. Only
    blocks with at least 10 words are compared. When one block is contained in
    the other (90% token overlap), the larger block is kept; a table wins over
    prose of similar size because it keeps the column structure.
    """
    from collections import Counter
    parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
    out = []
    for part in parts:
        if not part:
            out.append(part)
            continue
        if _PAGE_MARKER_FULL_RE.match(part.strip()):
            out.append("\n\n" + part.strip() + "\n\n")
            continue
        blocks = [b for b in re.split(r"\n{2,}", part) if b.strip()]
        kept = []  # (raw, tokens list, is_table)
        result = []
        for blk in blocks:
            raw = blk.strip("\n")
            toks = _block_tokens(raw)
            is_table = any(l.strip().startswith("|") for l in raw.splitlines())
            has_heading = any(l.lstrip().startswith("#") for l in raw.splitlines())
            if len(toks) < 10 or has_heading or raw.lstrip().startswith(("```", "<!--")):
                kept.append((raw, toks, is_table))
                result.append(raw)
                continue
            tok_counter = Counter(toks)
            duplicate_idx = None
            drop_new = False
            for idx, (eraw, etoks, etable) in enumerate(kept):
                if len(etoks) < 10 or is_table == etable:
                    continue
                if any(l.lstrip().startswith("#") for l in eraw.splitlines()):
                    continue
                ecount = Counter(etoks)
                # Only a text block that is contained in a table block is a
                # duplicate echo. A prose block with extra words (or a table
                # block in a prose block) is kept so no unique text is lost.
                if is_table:
                    if all(tok_counter[w] >= c for w, c in ecount.items()):
                        duplicate_idx = idx  # replace earlier prose with table
                        break
                else:
                    if all(ecount[w] >= c for w, c in tok_counter.items()):
                        duplicate_idx = idx  # table came first; drop this prose
                        drop_new = True
                        break
            if duplicate_idx is None:
                kept.append((raw, toks, is_table))
                result.append(raw)
                continue
            if drop_new:
                continue
            eraw, etoks, etable = kept[duplicate_idx]
            kept[duplicate_idx] = (raw, toks, is_table)
            try:
                pos = result.index(eraw)
                result[pos] = raw
            except ValueError:
                result.append(raw)
        out.append("\n\n" + "\n\n".join(result) + "\n\n")
    text = re.sub(r"\n{3,}", "\n\n", "".join(out))
    if not (markdown or "").endswith("\n"):
        text = text.rstrip("\n")
    return text


_CASE_TOKEN_RE = re.compile(r"[A-Za-z0-9À-ỹ][A-Za-zÀ-ỹ0-9'’\-_]*")


def _looks_case_garbled(token: str) -> bool:
    for part in re.split(r"[-'’_]", token):
        letters = "".join(ch for ch in part if ch.isalpha())
        if len(letters) < 2:
            continue
        if letters.islower() or letters.isupper():
            continue
        if not (letters[0].isupper() and letters[1:].islower()):
            return True
    return False


def _align_case_with_pdf(markdown: str, pdf_path) -> str:
    """Fix mixed-case noise by reading the same word from the PDF text layer.

    Some PDFs encode mixed case with per-character fonts; OpenDataLoader then
    emits ``HeatHer SmitH`` while PyMuPDF reads ``Heather Smith``. For every
    word whose case looks garbled, the majority surface form of the same
    case-insensitive word in the PDF text layer is used. When a document shows
    clear per-character case corruption (>= 3 distinct garbled alpha tokens
    that differ from the PDF), multi-character tokens whose PDF surface form is
    100% unanimous (e.g. postal codes ``2e6`` -> ``2E6`` or acronyms ``atm`` ->
    ``ATM``) are also aligned.
    """
    if not pdf_path:
        return markdown
    try:
        import pymupdf
        from collections import Counter
        counts = {}
        with pymupdf.open(str(pdf_path)) as doc:
            for page in doc:
                for m in _CASE_TOKEN_RE.finditer(page.get_text("text") or ""):
                    tok = m.group(0)
                    if not any(ch.isalpha() for ch in tok):
                        continue
                    key = tok.lower()
                    bucket = counts.setdefault(key, Counter())
                    bucket[tok] += 1
    except Exception:
        return markdown
    if not counts:
        return markdown
    preferred = {k: c.most_common(1)[0][0] for k, c in counts.items()}
    unanimous = {k: next(iter(c)) for k, c in counts.items() if len(c) == 1}
    if not preferred:
        return markdown

    # Count distinct pure-alpha garbled tokens so normal documents with
    # camelCase identifiers or hyphenated Title-Case are never touched.
    garbled_keys = set()
    for m in _CASE_TOKEN_RE.finditer(markdown or ""):
        tok = m.group(0)
        if tok.isalpha() and _looks_case_garbled(tok):
            want = preferred.get(tok.lower())
            if want and want != tok:
                garbled_keys.add(tok.lower())
                if len(garbled_keys) >= 3:
                    break
    doc_is_garbled = len(garbled_keys) >= 3

    def _replace_token(m: re.Match) -> str:
        tok = m.group(0)
        if _looks_case_garbled(tok):
            want = preferred.get(tok.lower())
            if want and want != tok:
                return want
            return tok
        if doc_is_garbled and len(tok) >= 2 and any(ch.isalpha() for ch in tok):
            want = unanimous.get(tok.lower())
            if want and want != tok:
                return want
        return tok

    out = []
    in_fence = False
    for line in (markdown or "").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        segments = line.split("`")
        for i in range(0, len(segments), 2):
            segments[i] = _CASE_TOKEN_RE.sub(_replace_token, segments[i])
        out.append("`".join(segments))
    return "\n".join(out)


def _is_false_heading_text(text: str, *, page_no: int = 0) -> str:
    """Return a non-empty reason when text must not be a Markdown heading."""
    t = (text or "").strip()
    if not t:
        return "empty"
    if re.match(r"^(?:Page\s+)?\d+\s+of\s+\d+\b", t, re.IGNORECASE):
        return "page_header"
    if re.search(r"\bCat\.\s*No\.\s*\w+|\bsee page \d+", t, re.IGNORECASE):
        return "page_footer"
    if t.startswith(")") or (("=" in t or "^" in t) and re.search(r"[A-Za-z]", t) and len(t) < 80):
        return "math_label"
    if re.match(r"^(?:Bên|Party)\s+[A-Z]\b", t):
        return "signature_label"
    toks = t.split()
    if len(toks) >= 2 and all(0 < sum(c.islower() for c in tok) <= 1 and any(c.isupper() for c in tok)
                             for tok in toks if tok.isalpha()):
        if any(any(c.isupper() for c in tok) and any(c.islower() for c in tok) for tok in toks):
            return "diagram_label"
    if len(toks) == 1 and len(toks[0]) >= 18:
        changes = sum(1 for a, b in zip(toks[0], toks[0][1:]) if a.islower() and b.isupper())
        if changes >= 3:
            return "diagram_label"
    if t.endswith("{"):
        return "code"
    if _BULLET_GLYPH_RE.match(t) or _PUA_RE.search(t):
        return "bullet_glyph"
    if _TOC_DOTS_RE.search(t) or re.search(r"\.{2,}\s*\d+\s*$", t):
        return "toc_dots"
    if _CAPTION_HEADING_RE.match(t):
        return "caption"
    if _CODE_HEADING_RE.search(t):
        return "code"
    if re.match(r"^(?:[a-zA-ZđĐ][.)]|\(\d+\))\s+", t):
        return "list_marker"
    toks = t.split()
    if toks:
        numeric = sum(1 for x in toks if _NUMERIC_ROW_TOKEN_RE.fullmatch(x))
        if len(toks) == 1 and (t.isdigit() or _NUMERIC_ROW_TOKEN_RE.fullmatch(t)):
            return "numeric_row"
        if len(toks) >= 2 and numeric >= 2 and numeric / len(toks) >= 0.3:
            return "numeric_row"
    if re.match(r"^\d+\.\s+\S", t) and (len(t) > 60 or len(toks) > 10):
        return "long_numbered"
    letters = [c for c in t if c.isalpha()]
    if (len(t) > 80 and letters
            and sum(1 for c in letters if c.isupper()) / len(letters) > 0.75
            and t.count(" ") < len(t) * 0.10):
        return "merged_cover"
    if t.startswith("-") and not t.startswith("- "):
        return "list_marker"
    return ""


def _split_merged_vn_keyword_heading(text: str):
    """Split 'Phần II ... Chương I ...' into separate heading entries."""
    t = _BULLET_GLYPH_RE.sub("", _PUA_RE.sub("", (text or "").strip()))
    kw_iter = list(re.finditer(r"(?i)(?<!\w)(Phần|Chương|Mục|Điều)\s*(?:[IVXLCDM]+|\d+)\b", t))
    if not kw_iter:
        return None
    parts = []
    if kw_iter[0].start() > 0:
        pre = t[:kw_iter[0].start()].strip()
        if pre:
            parts.append((None, pre))
    for i, m in enumerate(kw_iter):
        end = kw_iter[i + 1].start() if i + 1 < len(kw_iter) else len(t)
        seg = t[m.start():end].strip()
        kw = m.group(1).lower()
        level = _VN_KEYWORD_LEVELS.get(kw)
        after = seg[m.end() - m.start():].strip(" .:-")
        label = seg[:m.end() - m.start()].strip()
        after_letters = [c for c in after if c.isalpha()]
        all_caps_after = bool(after_letters) and all(c.isupper() for c in after_letters)
        if after and kw != "điều" and all_caps_after:
            parts.append((level, label))
            parts.append((level, after))
        else:
            parts.append((level, seg))
    if len(parts) < 2:
        return None
    return parts


def _normalize_headings(markdown: str) -> str:
    """Make heading levels follow section numbers and demote arXiv metadata.

    Title -> #, "1. Introduction" -> ##, "3.1. ..." -> ###, "3.1.1. ..." -> ####.
    Unnumbered headings after the title (for example "References") -> ##.
    False headings (TOC dot leaders, numeric rows, code, captions, bullet
    glyphs, long body clauses) are demoted to plain/list text.
    """
    out = []
    seen_heading = False
    in_fence = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        line = _CAPTION_BULLET_RE.sub(r"\1\2", line)
        match = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if not match:
            out.append(line)
            continue
        text = match.group(2).strip()
        if re.match(r"^arXiv:\S+", text) or re.match(
            r"^(Algorithm \d+:|Figure \d+:|FIGURE \d+:|Table \d+:|TABLE \d+:|Listing \d+:)", text
        ):
            out.append(text)
            continue
        reason = _is_false_heading_text(text)
        if reason:
            if reason == "bullet_glyph":
                clean = _BULLET_GLYPH_RE.sub("", _PUA_RE.sub("", text)).strip()
                out.append("- " + clean if clean else "")
            else:
                out.append(text)
            continue
        split = _split_merged_vn_keyword_heading(text)
        if split:
            for lvl, part in split:
                if lvl is None:
                    out.append(part)
                else:
                    out.append("#" * lvl + " " + part)
                    seen_heading = True
            continue
        numbered = re.match(r"^(\d+(?:\.\d+)*)\.?\s+\S", text)
        vn_level = _vn_keyword_heading_level(text)
        if vn_level is not None:
            level = vn_level
        elif numbered:
            level = min(6, 2 + numbered.group(1).count("."))
        else:
            level = 1 if not seen_heading else 2
        seen_heading = True
        out.append("#" * level + " " + text)
    return "\n".join(out)


# ------------------------------------------------- OpenDataLoader list repair
# The engine JSON has real "list"/"list item" nodes with bounding boxes, but
# the markdown output flattens every marker to "- ", drops nesting on some
# items, and writes list item bodies as separate paragraphs. These helpers use
# the JSON boxes (x = indent, y = order) to rebuild a clean, nested markdown
# list. Rules are local and deterministic; no model or API is used.
_PAGE_MARKER_SPLIT_RE = re.compile(r"(<!--\s*PAGE\s+\d+\s*-->)")
_PAGE_MARKER_FULL_RE = re.compile(r"^<!--\s*PAGE\s+(\d+)\s*-->$")
_MD_LIST_LINE_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+\.)[ \t]+")
_MD_LIST_CONTENT_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+\.)[ \t]+(.*)$")
_EMBEDDED_MARKER_SPLIT_RE = re.compile(
    r"(?<=[.:;!?])\s+(?=(?:\d+\.|[a-zA-Z]\.|[ivxlcdm]+\.)\s+[A-Z])"
)
_SENTENCE_END_CHARS = ".!?:;。！？：；"
_MONO_FONT_TOKENS = ("mono", "courier", "code")
# Prefix on a rebuilt list block inside the pipeline; removed before output.
_REBUILT_LIST_SENTINEL = "\x00"


def _norm_for_match(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", " ", text).strip().lower()


_DOC_HYPHEN_COMPOUNDS = set()

# Vietnamese syllable test used to undo line-end hyphenation. A soft hyphen
# inside one syllable (do-\nanh -> doanh) is removed; a hyphen between two
# complete Vietnamese syllables (công-\nnghiệp) becomes a space; foreign words
# (In-\nternet) are joined without the hyphen.
_VN_VOWELS = (
    "aàáảãạăằắẳẵặâầấẩẫậ"
    "eèéẻẽẹêềếểễệ"
    "iìíỉĩị"
    "oòóỏõọôồốổỗộơờớởỡợ"
    "uùúủũụưừứửữự"
    "yỳýỷỹỵ"
)
_VN_ONSET_RE = r"(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?"
_VN_CODA_RE = r"(?:ch|ng|nh|[cmnpt])?"
_VN_SYLLABLE_RE = re.compile(rf"^{_VN_ONSET_RE}[{_VN_VOWELS}]{{1,3}}{_VN_CODA_RE}$")
# Positional Vietnamese letters accepted in lettered list markers (a) ... đ)).
_VN_LETTER = "a-zà-ỹ"


def _is_vietnamese_syllable(word: str) -> bool:
    w = (word or "").strip().lower()
    return bool(w) and _VN_SYLLABLE_RE.match(w) is not None


def _join_wrapped_lines(lines) -> str:
    """Join PDF line breaks inside one paragraph and undo line-end hyphenation.

    A line-end hyphen is kept only when the joined compound word also occurs
    as a hyphenated word elsewhere in the same document (for example
    "black-box"). A hyphen between two Vietnamese syllables is handled with
    the syllable rule above. Otherwise it is treated as a soft hyphen.
    """
    out = ""
    for raw in lines or []:
        line = (raw or "").strip()
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-") and len(out) > 1 and out[-2].isalnum():
            prev_match = re.search(r"([^\W\d_]+)-$", out, re.UNICODE)
            next_match = re.match(r"([^\W\d_]+)", line, re.UNICODE)
            prev_word = prev_match.group(1) if prev_match else ""
            next_word = next_match.group(1) if next_match else ""
            compound = f"{prev_word}-{next_word}".lower() if prev_word and next_word else ""
            if compound and compound in _DOC_HYPHEN_COMPOUNDS:
                out += line
            elif (_is_vietnamese_syllable(prev_word)
                  and _is_vietnamese_syllable(next_word)):
                if _is_vietnamese_syllable(prev_word + next_word):
                    out = out[:-1] + line
                else:
                    out = out[:-1] + " " + line
            else:
                out = out[:-1] + line
        else:
            out += " " + line
    return out


def _join_text_into_paragraphs(text: str):
    """Split JSON text into paragraphs; a sentence end + Capital starts a new one."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    paras, cur = [], []
    for line in lines:
        if (
            cur
            and cur[-1]
            and cur[-1][-1] in _SENTENCE_END_CHARS
            and (line[0].isupper() or line[0].isdigit())
        ):
            paras.append(_join_wrapped_lines(cur))
            cur = []
        cur.append(line)
    if cur:
        paras.append(_join_wrapped_lines(cur))
    return paras


_CHECKBOX_CHARS = "☐☑☒"
_BULLET_GLYPHS = "•◦▪▫■□–—"
_MARKER_CHARS = _CHECKBOX_CHARS + _BULLET_GLYPHS


def _json_marker(content):
    """Parse a list marker from a JSON content string. None if no marker."""
    if not content:
        return None
    lines = str(content).strip().splitlines()
    if not lines:
        return None
    first = lines[0].strip()
    if not first:
        return None
    if first[0] in _CHECKBOX_CHARS:
        rest = first[1:]
        if rest[:1].isspace():
            rest = rest.lstrip()
        return {
            "kind": "checkbox", "checked": first[0] in "☑☒",
            "number": None, "rest": rest.strip(),
        }
    m = re.match(r"^([•◦▪▫■□–—])\s*(.*)$", first, re.S)
    if m:
        return {"kind": "bullet", "number": None, "rest": m.group(2).strip()}
    m = re.match(r"^[-*+]\s+(.*)$", first, re.S)
    if m:
        return {"kind": "bullet", "number": None, "rest": m.group(1).strip()}
    m = re.match(r"^o\s+([A-Z0-9\"'(\[].*)$", first, re.S)
    if m:
        return {"kind": "bullet", "number": None, "rest": m.group(1).strip()}
    m = re.match(r"^(\d+)[.)](?:\s+(.*))?$", first, re.S)
    if m:
        return {
            "kind": "numbered", "number": int(m.group(1)),
            "rest": (m.group(2) or "").strip(),
        }
    m = re.match(r"^\((\d+)\)(?:\s+(.*))?$", first, re.S)
    if m:
        return {
            "kind": "numbered", "number": int(m.group(1)),
            "rest": (m.group(2) or "").strip(),
        }
    m = re.match(rf"^([{_VN_LETTER}]|[ivxlcdm]+)\.(?:\s+(.*))?$", first, re.S)
    if m:
        rest = (m.group(2) or "").strip()
        if rest == "" or rest[0].isupper() or rest[0].isdigit() or rest[0] in "\"'([":
            return {"kind": "other", "number": None, "rest": rest}
    m = re.match(rf"^([{_VN_LETTER}]|[ivxlcdm]+)\)(?:\s+(.*))?$", first, re.S)
    if m:
        rest = (m.group(2) or "").strip()
        if rest == "" or rest[0].isupper() or rest[0].isdigit() or rest[0] in "\"'([":
            return {"kind": "other", "number": None, "rest": rest}
    return None


def _pseudo_marker(content):
    """Marker for a paragraph node that is really a list marker (pure or bullet+text)."""
    if not content:
        return None
    first = str(content).strip().splitlines()[0].strip()
    if not first:
        return None
    if first[0] in _CHECKBOX_CHARS:
        rest = first[1:]
        if rest[:1].isspace():
            rest = rest.lstrip()
        return {
            "kind": "checkbox", "checked": first[0] in "☑☒",
            "number": None, "rest": rest.strip(),
        }
    m = re.match(r"^([•◦▪▫■□–—])(?:\s+(.*))?$", first, re.S)
    if m:
        return {"kind": "bullet", "number": None, "rest": (m.group(2) or "").strip()}
    m = re.match(r"^-\s+(.*)$", first, re.S)
    if m:
        return {"kind": "bullet", "number": None, "rest": m.group(1).strip()}
    m = re.match(r"^o\s+([A-Z0-9\"'(\[].*)$", first, re.S)
    if m:
        return {"kind": "bullet", "number": None, "rest": m.group(1).strip()}
    if re.fullmatch(r"\d+[.)]", first):
        return {"kind": "numbered", "number": int(first[:-1]), "rest": ""}
    if re.fullmatch(r"\(\d+\)", first):
        return {"kind": "numbered", "number": int(first[1:-1]), "rest": ""}
    if re.fullmatch(rf"(?:[{_VN_LETTER}]|[ivxlcdm]+)[.)]", first):
        return {"kind": "other", "number": None, "rest": ""}
    m = re.match(r"^(\d+)[.)]\s+(.+)$", first, re.S)
    if m:
        return {"kind": "numbered", "number": int(m.group(1)), "rest": m.group(2).strip()}
    m = re.match(r"^\((\d+)\)\s+(.+)$", first, re.S)
    if m:
        return {"kind": "numbered", "number": int(m.group(1)), "rest": m.group(2).strip()}
    m = re.match(rf"^([{_VN_LETTER}]|[ivxlcdm]+)[.)]\s+(.+)$", first, re.S)
    if m:
        rest = m.group(2).strip()
        if rest[:1].isupper() or rest[:1].isdigit() or rest[:1] in "\"'([":
            return {"kind": "other", "number": None, "rest": rest}
    return None


def _node_bbox(node):
    """Return (x0, top, x1, bottom) from an engine JSON bounding box."""
    b = node.get("bounding box") if isinstance(node, dict) else None
    if not isinstance(b, (list, tuple)) or len(b) < 4:
        return (0.0, 0.0, 0.0, 0.0)
    try:
        x0, y0, x1, y1 = [float(v) for v in b[:4]]
    except (TypeError, ValueError):
        return (0.0, 0.0, 0.0, 0.0)
    return (x0, max(y0, y1), x1, min(y0, y1))


def _is_mono_font(font: str) -> bool:
    f = str(font or "").lower()
    return any(tok in f for tok in _MONO_FONT_TOKENS)


def _looks_like_term(text: str) -> bool:
    """Short Title Case label, e.g. "Cache Key" (definition-list term)."""
    t = (text or "").strip()
    if not t or len(t) > 60:
        return False
    if t[-1] in _SENTENCE_END_CHARS:
        return False
    if t[0] in _MARKER_CHARS or re.match(r"^(?:[-*+]|\d+[.)]|\(\d+\)|[a-zA-Z][.)]|o\s)\s", t):
        return False
    words = t.split()
    if not (1 <= len(words) <= 5):
        return False
    alpha = [w for w in words if any(ch.isalpha() for ch in w)]
    if not alpha or not t[0].isupper():
        return False
    capped = sum(1 for w in alpha if w[0].isupper())
    return capped >= max(1, len(alpha) - 1)


def _make_x_level(xs):
    """Map a marker x coordinate to a 1-based nesting level (x clusters)."""
    clusters = []
    for x in sorted({round(float(v), 1) for v in xs if v is not None}):
        if clusters and x - clusters[-1][-1] <= 6.0:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    reps = [c[0] for c in clusters]

    def level(x):
        if x is None or not reps:
            return 1
        best = min(range(len(reps)), key=lambda i: abs(reps[i] - float(x)))
        return best + 1 if abs(reps[best] - float(x)) <= 8.0 else 1

    return level


def _allocate_lines(lines, targets, para_top, para_bottom):
    """Split paragraph lines across markers using their vertical extents."""
    n = len(targets or [])
    if n == 0:
        return []
    lines = list(lines or [])
    if n == 1:
        return [lines]
    L = len(lines)
    if L == 0:
        return [[] for _ in range(n)]
    line_h = (para_top - para_bottom) / max(L, 1) or 1.0
    extents = []
    for k, t in enumerate(targets):
        nxt = targets[k + 1]["top"] if k + 1 < n else para_bottom
        extents.append(max(t["top"] - nxt, 1.0))
    counts = [max(1, int(round(e / line_h))) for e in extents]
    while sum(counts) > L:
        i = max(range(n), key=lambda i: counts[i])
        if counts[i] <= 1:
            break
        counts[i] -= 1
    while sum(counts) < L:
        i = max(range(n), key=lambda i: extents[i] / line_h - counts[i])
        counts[i] += 1
    out, pos = [], 0
    for c in counts:
        out.append(lines[pos:pos + c])
        pos += c
    return out


def _make_entry(level, kind, number, paras, code=None, checked=False):
    return {
        "level": level, "kind": kind, "number": number, "checked": bool(checked),
        "paras": list(paras or []), "code": list(code or []),
        "tables": [], "children": [], "raw_contents": [],
    }


def _build_entry_from_text(text, level):
    parsed = _json_marker(text)
    if parsed is None:
        return None
    content = str(text or "")
    lines = content.splitlines()
    first = lines[0].strip() if lines else ""
    marker = _build_marker_prefix(first)
    rest_first = first[len(marker):].strip() if marker else first
    full = rest_first + ("\n" + "\n".join(lines[1:]) if len(lines) > 1 else "")
    entry = _make_entry(level, parsed["kind"], parsed["number"],
                        _join_text_into_paragraphs(full),
                        checked=parsed.get("checked", False))
    entry["raw_contents"].append(content)
    _split_embedded_into_children(entry)
    return entry


def _build_marker_prefix(first: str) -> str:
    """Return the exact marker prefix at the start of a line ("" if none)."""
    first = (first or "").strip()
    if not first:
        return ""
    if first[0] in _MARKER_CHARS:
        return first[0]
    if first[0] == "o" and re.match(r"^o\s+[A-Z0-9\"'(\[]", first):
        return "o"
    for pat in (
        r"^-\s+", r"^\*\s+", r"^\+\s+", r"^\d+[.)]\s*", r"^\(\d+\)\s*",
        rf"^[{_VN_LETTER}][.)]\s*", r"^[ivxlcdm]+\.\s*",
    ):
        m = re.match(pat, first)
        if m:
            return m.group(0)
    return ""


def _split_marker_chunks(content: str):
    """Split one JSON item text into chunks; each chunk starts with a marker."""
    lines = [ln for ln in str(content or "").splitlines() if ln.strip()]
    chunks = []
    for line in lines:
        if chunks:
            stripped = line.strip()
            pm = _json_marker(stripped)
            if pm and (pm["kind"] == "checkbox" or pm["rest"] or stripped[:1] in _MARKER_CHARS):
                chunks.append([line])
            else:
                chunks[-1].append(line)
        else:
            chunks.append([line])
    return ["\n".join(c) for c in chunks]


def _split_embedded_into_children(entry):
    """Split "parent text. a. nested item" inside one JSON item into children."""
    paras = entry.get("paras") or []
    if not paras:
        return
    text = paras[0]
    parts, last = [], 0
    for m in _EMBEDDED_MARKER_SPLIT_RE.finditer(text):
        if m.start() < 12:
            continue
        parts.append(text[last:m.start()].strip())
        last = m.start()
    if last == 0:
        return
    parts.append(text[last:].strip())
    children = []
    for chunk in parts[1:]:
        child = _build_entry_from_text(chunk, entry["level"] + 1)
        if child is None:
            return
        children.append(child)
    entry["paras"] = [parts[0]] + paras[1:]
    entry["children"] = children + entry["children"]


def _merge_item_body(entry, text: str) -> None:
    if not text:
        return
    if entry["paras"]:
        entry["paras"][0] = (entry["paras"][0] + " " + text).strip()
    else:
        entry["paras"].append(text)


def _append_continuation(entry, text: str) -> None:
    """Append a child paragraph; merge it when it continues the last sentence."""
    text = (text or "").strip()
    if not text:
        return
    paras = entry.setdefault("paras", [])
    if paras and paras[-1] and paras[-1][-1] not in _SENTENCE_END_CHARS:
        paras[-1] = paras[-1] + " " + text
    else:
        paras.append(text)


def _render_entry_lines(entry, out_lines) -> None:
    level = max(1, int(entry.get("level") or 1))
    indent = "    " * (level - 1)
    if entry.get("kind") == "checkbox":
        marker = "- [x] " if entry.get("checked") else "- [ ] "
    elif entry.get("kind") == "numbered" and entry.get("number") is not None:
        marker = f"{entry['number']}. "
    else:
        marker = "- "
    paras = entry.get("paras") or [""]
    out_lines.append(indent + marker + (paras[0] or ""))
    cont_indent = "    " * level
    for para in paras[1:]:
        out_lines.append("")
        out_lines.append(cont_indent + para)
    for code in entry.get("code") or []:
        out_lines.append("")
        out_lines.append(cont_indent + "```")
        for line in str(code).splitlines():
            out_lines.append(cont_indent + line)
        out_lines.append(cont_indent + "```")
    for table_md in entry.get("tables") or []:
        out_lines.append("")
        for line in table_md.splitlines():
            out_lines.append(cont_indent + line)
        out_lines.append("")
    children = entry.get("children") or []
    if children and (len(paras) > 1 or entry.get("code") or entry.get("tables")):
        out_lines.append("")
    for child in children:
        _render_entry_lines(child, out_lines)


def _render_entries(entries) -> str:
    lines = []
    for entry in entries:
        _render_entry_lines(entry, lines)
    return "\n".join(lines)


def _table_cell_text(node) -> str:
    parts = []

    def collect(cur):
        if isinstance(cur, dict):
            content = cur.get("content")
            if isinstance(content, str) and content.strip():
                parts.append(re.sub(r"\s+", " ", content).strip())
            for kid in cur.get("kids") or []:
                collect(kid)
        elif isinstance(cur, list):
            for kid in cur:
                collect(kid)

    collect(node)
    return " ".join(parts).strip()


def _json_table_to_markdown(table_node):
    """Render a JSON table node as a GitHub markdown table; return (md, cells)."""
    rows = table_node.get("rows") or []
    grid = []
    cells = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        texts = []
        for cell in row.get("cells") or []:
            text = _clean_md_table_cell(_table_cell_text(cell))
            texts.append(text)
            if text:
                cells.append(text)
        if any(texts):
            grid.append(texts)
    if not grid:
        return "", []
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    lines = ["|" + "|".join(grid[0]) + "|",
             "|" + "|".join(["---"] * width) + "|"]
    for row in grid[1:]:
        lines.append("|" + "|".join(row) + "|")
    return "\n".join(lines), cells


def _collect_marker_xs(node, xs):
    if not isinstance(node, dict):
        return
    ntype = node.get("type")
    if ntype == "list":
        items = node.get("list items") or []
        if not items or any(_json_marker(it.get("content")) is None for it in items
                            if isinstance(it, dict)):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            xs.append(_node_bbox(item)[0])
            for kid in item.get("kids") or []:
                if not isinstance(kid, dict):
                    continue
                if kid.get("type") == "list":
                    _collect_marker_xs(kid, xs)
                elif kid.get("type") == "paragraph":
                    kc = (kid.get("content") or "").strip()
                    if kc and _pseudo_marker(kc):
                        xs.append(_node_bbox(kid)[0])
    elif ntype == "paragraph":
        content = (node.get("content") or "").strip()
        if content and _pseudo_marker(content):
            xs.append(_node_bbox(node)[0])


def _build_list_node_group(page, nodes, idx, node, consumed, x_level):
    items = node.get("list items") or []
    if not items or any(_json_marker(it.get("content")) is None for it in items):
        return None
    lx0, ltop, lright, lbottom = _node_bbox(node)
    base_level = x_level(lx0)
    group = {
        "page": page, "anchor": idx, "list_frags": [], "para_frags": [],
        "table_frags": [], "entries": [],
    }
    slots = []

    def walk(items_list, level):
        out_entries = []
        for it in items_list:
            if not isinstance(it, dict):
                continue
            content = it.get("content") or ""
            chunks = _split_marker_chunks(content)
            parsed_chunks = [_json_marker(c) for c in chunks]
            top_entries = []
            parent = None
            first_kind = parsed_chunks[0]["kind"] if parsed_chunks and parsed_chunks[0] else None
            for ci, (chunk, pmark) in enumerate(zip(chunks, parsed_chunks)):
                # A later marker of a different kind embedded in the same item
                # text (e.g. "2. ...\na. ...") is a sublist of that item.
                is_child = (ci > 0 and parent is not None and pmark is not None
                            and first_kind is not None and pmark["kind"] != first_kind)
                built_entry = _build_entry_from_text(chunk, level + 1 if is_child else level)
                if built_entry is None:
                    continue
                if ci == 0:
                    parent = built_entry
                    top_entries.append(built_entry)
                elif is_child:
                    parent["children"].append(built_entry)
                else:
                    top_entries.append(built_entry)
                    parent = built_entry
            if not top_entries:
                continue
            entry = top_entries[-1]
            out_entries.extend(top_entries)
            group["list_frags"].append(content)
            slots.append({"entry": entry, "top": _node_bbox(it)[1],
                          "x0": _node_bbox(it)[0]})
            sub_markers, kid_text_paras = [], []
            for kid in it.get("kids") or []:
                if not isinstance(kid, dict):
                    continue
                ktype = kid.get("type")
                if ktype == "list":
                    sub_items = [x for x in (kid.get("list items") or [])
                                 if isinstance(x, dict)]
                    if sub_items and any(_json_marker(x.get("content")) is None
                                         for x in sub_items):
                        # A markerless nested list is a wrapped continuation
                        # of the parent item, not a real sublist. Collect it
                        # with the other child paragraphs so vertical order is
                        # kept when the text is appended.
                        for sub in sub_items:
                            for subkid in sub.get("kids") or []:
                                if (isinstance(subkid, dict)
                                        and subkid.get("type") == "paragraph"):
                                    sc = (subkid.get("content") or "").strip()
                                    sx, stop, sr, sbottom = _node_bbox(subkid)
                                    group["para_frags"].append(sc)
                                    kid_text_paras.append({"content": sc, "top": stop,
                                                           "bottom": sbottom})
                            sc = (sub.get("content") or "").strip()
                            sx, stop, sr, sbottom = _node_bbox(sub)
                            group["para_frags"].append(sc)
                            kid_text_paras.append({"content": sc, "top": stop,
                                                   "bottom": sbottom})
                    else:
                        entry["children"].extend(walk(sub_items, level + 1))
                elif ktype == "table":
                    table_md, table_cells = _json_table_to_markdown(kid)
                    if table_md:
                        entry["tables"].append(table_md)
                        group["table_frags"].append(table_cells)
                elif ktype == "paragraph":
                    kcontent = (kid.get("content") or "").strip()
                    if not kcontent:
                        continue
                    group["para_frags"].append(kcontent)
                    klines = [l.strip() for l in kcontent.splitlines() if l.strip()]
                    kx0, ktop, kr, kbottom = _node_bbox(kid)
                    if klines and all(re.fullmatch(r"[•◦]", l) for l in klines):
                        n = len(klines)
                        step = max((ktop - kbottom) / n, 6.0) if n > 1 else 0.0
                        for i2 in range(n):
                            sub_markers.append({"top": ktop - i2 * step, "x0": kx0})
                    elif _is_mono_font(kid.get("font")):
                        entry["code"].append(kcontent)
                    elif _pseudo_marker(kcontent):
                        child = _build_entry_from_text(kcontent, level + 1)
                        if child:
                            entry["children"].append(child)
                    else:
                        kid_text_paras.append({"content": kcontent, "top": ktop,
                                               "bottom": kbottom})
            if sub_markers:
                sub_markers.sort(key=lambda m: -m["top"])
                if kid_text_paras:
                    kid_text_paras.sort(key=lambda p: -p["top"])
                    for tp in kid_text_paras:
                        lines = [l.strip() for l in tp["content"].splitlines() if l.strip()]
                        covered = [m for m in sub_markers
                                   if (tp["bottom"] - 2.0) <= m["top"] <= (tp["top"] + 3.5)]
                        if not covered:
                            continue
                        alloc = _allocate_lines(lines, covered, tp["top"], tp["bottom"])
                        for m, chunk in zip(covered, alloc):
                            txt = _join_wrapped_lines(chunk)
                            child = _make_entry(level + 1, "bullet", None,
                                                [txt] if txt else [])
                            entry["children"].append(child)
                            m["used"] = True
            elif kid_text_paras:
                kid_text_paras.sort(key=lambda p: -p["top"])
                for tp in kid_text_paras:
                    txt = _join_wrapped_lines(tp["content"].splitlines())
                    if txt:
                        _append_continuation(entry, txt)
        return out_entries

    group["entries"] = walk(items, base_level)
    if not group["entries"]:
        return None

    body_paras = []
    for jidx, jn in nodes:
        if jidx == idx or jidx in consumed or jn.get("type") != "paragraph":
            continue
        content = (jn.get("content") or "").strip()
        if not content:
            continue
        px0, ptop, pright, pbottom = _node_bbox(jn)
        # Continuation paragraphs may hang left of the marker (common in
        # justified Vietnamese legal text) or sit slightly to its right.
        if not (lx0 - 60.0 <= px0 <= lx0 + 45.0):
            continue
        overlaps = not (ptop < lbottom - 3.0 or pbottom > ltop + 3.0)
        below_near = (ptop <= ltop + 3.0 and ptop >= lbottom - 30.0)
        if not (overlaps or below_near):
            continue
        pm = _pseudo_marker(content)
        if pm:
            lvl = x_level(px0)
            entry = _build_entry_from_text(content, lvl)
            if entry is None:
                continue
            group["entries"].append(entry)
            group["para_frags"].append(content)
            consumed.add(jidx)
        elif overlaps and ptop <= ltop + 3.0 and not _is_mono_font(jn.get("font")):
            body_paras.append((jidx, jn, content))

    if body_paras:
        body_paras.sort(key=lambda t: -_node_bbox(t[1])[1])
        slots.sort(key=lambda s: -s["top"])
        for jidx, jn, content in body_paras:
            px0, ptop, pright, pbottom = _node_bbox(jn)
            covered = [s for s in slots
                       if (s["x0"] - 60.0 <= px0 <= s["x0"] + 14.0)
                       and (pbottom - 2.0) <= s["top"] <= (ptop + 3.5)]
            if not covered:
                continue
            lines = [l.strip() for l in content.splitlines() if l.strip()]
            alloc = _allocate_lines(lines, covered, ptop, pbottom)
            for slot, chunk in zip(covered, alloc):
                txt = _join_wrapped_lines(chunk)
                if txt:
                    _merge_item_body(slot["entry"], txt)
            group["para_frags"].append(content)
            consumed.add(jidx)

    # An indented paragraph directly below the list continues the last item.
    list_entries = [s["entry"] for s in sorted(slots, key=lambda s: -s["top"])]
    if list_entries:
        for jidx, jn in nodes:
            if jidx == idx or jidx in consumed or jn.get("type") != "paragraph":
                continue
            content = (jn.get("content") or "").strip()
            if not content or _pseudo_marker(content) or _is_mono_font(jn.get("font")):
                continue
            px0, ptop, pright, pbottom = _node_bbox(jn)
            if not (lbottom - 16.0 <= ptop < lbottom - 1.0):
                continue
            if not (lx0 + 6.0 <= px0 <= lx0 + 34.0):
                continue
            txt = _join_wrapped_lines(content.splitlines())
            if not txt:
                continue
            list_entries[-1]["paras"].append(txt)
            group["para_frags"].append(content)
            consumed.add(jidx)
    return group


def _build_pseudo_groups(page, nodes, consumed, x_level):
    """Recover lists whose markers the engine emitted as paragraph nodes."""
    groups = []
    # Checklist paragraphs ("☐ task", "☑ task") are complete items by themselves.
    check_groups = []
    for idx, node in nodes:
        if idx in consumed or node.get("type") != "paragraph":
            continue
        content = (node.get("content") or "").strip()
        first = content.splitlines()[0].strip() if content else ""
        pm = _json_marker(first)
        if not content or not pm or pm["kind"] != "checkbox":
            continue
        x0, top, x1, bottom = _node_bbox(node)
        chunks = _split_marker_chunks(content) or [content]
        entries = [e for e in (_build_entry_from_text(c, x_level(x0)) for c in chunks) if e]
        if not entries:
            continue
        if (check_groups and top <= check_groups[-1]["_bottom"] + 2.0
                and abs(x0 - check_groups[-1]["_x0"]) <= 6.0):
            g = check_groups[-1]
            g["entries"].extend(entries)
            g["para_frags"].append(content)
            g["_bottom"] = bottom
        else:
            check_groups.append({
                "page": page, "anchor": idx, "list_frags": [],
                "para_frags": [content], "entries": list(entries),
                "_bottom": bottom, "_x0": x0,
            })
        consumed.add(idx)
    for g in check_groups:
        g.pop("_bottom", None)
        g.pop("_x0", None)
    groups.extend(check_groups)
    marker_paras = []
    for idx, node in nodes:
        if idx in consumed or node.get("type") != "paragraph":
            continue
        content = (node.get("content") or "").strip()
        if not content:
            continue
        pm = _pseudo_marker(content)
        if pm:
            x0, top, x1, bottom = _node_bbox(node)
            marker_paras.append({"idx": idx, "content": content, "pm": pm,
                                 "x0": x0, "top": top, "bottom": bottom,
                                 "used": False})
    for body_idx, body_node in nodes:
        if body_idx in consumed or body_node.get("type") != "paragraph":
            continue
        bcontent = (body_node.get("content") or "").strip()
        if not bcontent or _pseudo_marker(bcontent):
            continue
        bx0, btop, br, bbottom = _node_bbox(body_node)
        is_code = _is_mono_font(body_node.get("font"))
        plain_cands = []
        for mp in marker_paras:
            if mp["used"] or mp["idx"] in consumed:
                continue
            if not (mp["x0"] + 4.0 <= bx0 <= mp["x0"] + 24.0):
                continue
            if is_code:
                if mp["pm"]["rest"] and btop <= mp["top"] and mp["top"] - btop <= 45.0:
                    plain_cands.append(mp)
            elif (bbottom - 3.0) <= mp["top"] <= (btop + 3.5):
                plain_cands.append(mp)
        cands = []
        if is_code:
            cands = plain_cands
        elif plain_cands:
            # the body paragraph must start at the row of its first marker
            if min(abs(m["top"] - btop) for m in plain_cands) <= 4.5:
                cands = plain_cands
        else:
            # a pure marker on its own line directly above the body paragraph
            for mp in marker_paras:
                if mp["used"] or mp["idx"] in consumed or mp["pm"]["rest"]:
                    continue
                if mp["x0"] + 4.0 <= bx0 <= mp["x0"] + 24.0 and abs(btop - mp["bottom"]) <= 4.5:
                    cands = [mp]
                    break
        if not cands:
            continue
        cands.sort(key=lambda m: -m["top"])
        base_x = cands[0]["x0"]
        cands = [m for m in cands if abs(m["x0"] - base_x) <= 6.0]
        entries = [_build_entry_from_text(m["content"], x_level(m["x0"])) for m in cands]
        if any(e is None for e in entries):
            continue
        group = {"page": page, "anchor": min(m["idx"] for m in cands),
                 "list_frags": [], "para_frags": [], "entries": entries}
        for m in cands:
            group["para_frags"].append(m["content"])
            m["used"] = True
            consumed.add(m["idx"])
        group["para_frags"].append(bcontent)
        consumed.add(body_idx)
        if is_code and len(entries) == 1:
            entries[0]["code"].append(bcontent)
        else:
            lines = [l.strip() for l in bcontent.splitlines() if l.strip()]
            targets = [{"top": m["top"]} for m in cands]
            alloc = _allocate_lines(lines, targets, btop, bbottom)
            for entry, chunk in zip(entries, alloc):
                txt = _join_wrapped_lines(chunk)
                if not txt:
                    continue
                if len(entries) == 1 and not entry["paras"][0]:
                    # pure marker on its own line directly above the body
                    entry["paras"][0] = txt
                else:
                    _merge_item_body(entry, txt)
        groups.append(group)
    return groups


def _build_definition_groups(page, nodes, consumed, x_level):
    """Recover definition-style lists: bold term + indented description."""
    groups = []
    for pos, (idx, node) in enumerate(nodes):
        if idx in consumed or node.get("type") != "paragraph":
            continue
        content = (node.get("content") or "").strip()
        if "bold" not in str(node.get("font") or "").lower():
            continue
        if not _looks_like_term(content):
            continue
        chain = []
        for j in range(pos + 1, len(nodes)):
            jidx, jn = nodes[j]
            if jidx in consumed or jn.get("type") != "paragraph":
                if jn.get("type") != "paragraph":
                    break
                continue
            c = (jn.get("content") or "").strip()
            if not c or _pseudo_marker(c) or _json_marker(c):
                break
            chain.append((jidx, jn, c))
            if len(chain) >= 8:
                break
        if not chain:
            continue
        tx0 = _node_bbox(node)[0]
        fx0 = _node_bbox(chain[0][1])[0]
        first_lines = [l.strip() for l in chain[0][2].splitlines() if l.strip()]
        indented = fx0 >= tx0 + 8.0
        inner_term = (
            len(first_lines) >= 2
            and first_lines[-1][-1] not in _SENTENCE_END_CHARS
            and _looks_like_term(first_lines[-1])
            and first_lines[-2][-1] in _SENTENCE_END_CHARS
        )
        if not (indented or inner_term):
            continue
        defs = []
        cur_term, cur_desc = content, []
        used_nodes = [(idx, content)]
        for cidx, cn, cc in chain:
            used_nodes.append((cidx, cc))
            for line in [l.strip() for l in cc.splitlines() if l.strip()]:
                if cur_desc and _looks_like_term(line) and line[-1] not in _SENTENCE_END_CHARS:
                    defs.append((cur_term, cur_desc))
                    cur_term, cur_desc = line, []
                else:
                    cur_desc.append(line)
        defs.append((cur_term, cur_desc))
        if len(defs) < 2:
            # a single bold lead-in + indented paragraph is not a definition list
            continue
        term_level = x_level(tx0)
        entries = []
        for term, dlines in defs:
            desc = _join_wrapped_lines(dlines).strip()
            child = _make_entry(term_level + 1, "bullet", None, [desc] if desc else [])
            entry = _make_entry(term_level, "bullet", None, [f"**{term}**"])
            entry["children"].append(child)
            entries.append(entry)
        group = {"page": page, "anchor": idx, "list_frags": [],
                 "para_frags": [u[1] for u in used_nodes], "entries": entries}
        for cidx, _ in used_nodes:
            consumed.add(cidx)
        groups.append(group)
    return groups


def _collect_repair_groups(doc):
    """Return {page: [group, ...]} rebuilt from the OpenDataLoader JSON."""
    result = {}
    if not isinstance(doc, dict) or not isinstance(doc.get("kids"), list):
        return result
    by_page = {}
    for idx, node in enumerate(doc["kids"]):
        if not isinstance(node, dict):
            continue
        try:
            page = int(node.get("page number", 1))
        except (TypeError, ValueError):
            page = 1
        by_page.setdefault(page, []).append((idx, node))
    for page, nodes in by_page.items():
        consumed = set()
        xs = []
        for _, node in nodes:
            _collect_marker_xs(node, xs)
        x_level = _make_x_level(xs)
        groups = []
        for idx, node in nodes:
            if node.get("type") == "list":
                group = _build_list_node_group(page, nodes, idx, node, consumed, x_level)
                if group:
                    groups.append(group)
        groups.extend(_build_pseudo_groups(page, nodes, consumed, x_level))
        groups.extend(_build_definition_groups(page, nodes, consumed, x_level))
        groups.sort(key=lambda g: g["anchor"])
        if groups:
            result[page] = groups
    return result


def _split_md_blocks(text):
    blocks, cur = [], []
    for line in text.split("\n"):
        if line.strip() == "":
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append(cur)
    out = []
    for lines in blocks:
        # A tab-indented header or prose line can sit directly above pipe-table
        # rows with no blank line between them. Split such blocks so the table
        # lines never get soft-wrapped into one paragraph.
        def _line_kind(line: str) -> str:
            if _md_table_line(line):
                return "table"
            s = (line or "").strip()
            if s and "|" not in s and s.count("\t") >= 2:
                return "tab_header"
            return "text"

        chunks = []
        chunk, cur_kind = [], None
        for line in lines:
            lk = _line_kind(line)
            if chunk and lk != cur_kind:
                chunks.append((chunk, cur_kind))
                chunk = []
            cur_kind = lk
            chunk.append(line)
        if chunk:
            chunks.append((chunk, cur_kind))
        for sub_lines, sub_kind in chunks:
            lines = sub_lines
            raw = "\n".join(lines)
            first = next((l.strip() for l in lines if l.strip()), "")
            if first.startswith(_REBUILT_LIST_SENTINEL) or sub_kind == "tab_header":
                kind = "protected"
            elif first.startswith("```"):
                kind = "code"
            elif sub_kind == "table" or first.startswith("|"):
                kind = "table"
            elif re.match(r"^#{1,6}\s", first):
                kind = "heading"
            elif _MD_LIST_LINE_RE.match(lines[0]):
                kind = "list"
            elif lines[0][:1] in (" ", "\t"):
                kind = "indented"
            else:
                kind = "para"
            list_contents = []
            for line in lines:
                m = _MD_LIST_CONTENT_RE.match(line)
                if m:
                    list_contents.append(_norm_for_match(m.group(1)))
            out.append({"lines": lines, "raw": raw, "kind": kind,
                        "norm": _norm_for_match(raw), "list_contents": list_contents})
    return out


def _block_matches_para(block, frag):
    frag_norm = _norm_for_match(frag)
    if not frag_norm:
        return False
    if block["kind"] == "para" and block["norm"] == frag_norm:
        return True
    if block["kind"] == "list":
        if frag_norm in block["list_contents"]:
            return True
        pm = _pseudo_marker(frag) or _json_marker(frag)
        if pm:
            rest_norm = _norm_for_match(pm["rest"])
            if rest_norm and rest_norm in block["list_contents"]:
                return True
    return False


def _repair_page_lists(text, groups):
    blocks = _split_md_blocks(text)
    if not blocks:
        return text
    consumed = set()
    actions = []
    for order, group in enumerate(groups):
        idxs = set()
        for frag in group["list_frags"]:
            if not frag:
                continue
            first_line = frag.strip().splitlines()[0]
            needles = [_norm_for_match(first_line)]
            parsed = _json_marker(first_line)
            if parsed and parsed["rest"]:
                needles.append(_norm_for_match(parsed["rest"]))
            needles = [n for n in needles if n]
            if not needles:
                continue
            for bi, blk in enumerate(blocks):
                if bi in idxs or blk["kind"] != "list":
                    continue
                if any(n in blk["list_contents"] for n in needles):
                    idxs.add(bi)
                    break
        for frag in group["para_frags"]:
            for bi, blk in enumerate(blocks):
                if bi in idxs:
                    continue
                if blk["kind"] not in ("para", "list"):
                    continue
                if _block_matches_para(blk, frag):
                    idxs.add(bi)
                    break
        for cells in group.get("table_frags") or []:
            need = [_norm_for_match(c) for c in cells if _norm_for_match(c)]
            if not need:
                continue
            for bi, blk in enumerate(blocks):
                if bi in idxs or blk["kind"] != "table":
                    continue
                if all(n in blk["norm"] for n in need):
                    idxs.add(bi)
                    break
        if not idxs:
            continue
        consumed |= idxs
        rebuilt_md = _render_entries(group["entries"])
        rebuilt_md = "\n\n".join(
            _REBUILT_LIST_SENTINEL + part for part in rebuilt_md.split("\n\n")
        )
        actions.append((min(idxs), order, rebuilt_md))
    if not actions:
        return text
    actions_by_first = {}
    for first, order, md in sorted(actions):
        actions_by_first.setdefault(first, []).append(md)
    out_blocks = []
    for bi, blk in enumerate(blocks):
        if bi in actions_by_first:
            out_blocks.extend(actions_by_first[bi])
        if bi in consumed:
            continue
        out_blocks.append(blk["raw"])
    return "\n\n".join(out_blocks)


def _repair_opendataloader_lists(markdown: str, json_data) -> str:
    groups_by_page = _collect_repair_groups(json_data)
    if not groups_by_page:
        return markdown
    parts = _PAGE_MARKER_SPLIT_RE.split(markdown)
    page = 1
    out = []
    for part in parts:
        m = _PAGE_MARKER_FULL_RE.match(part.strip()) if part else None
        if m:
            out.append(part)
            page = int(m.group(1))
            continue
        groups = groups_by_page.get(page)
        if groups and part.strip():
            out.append(_repair_page_lists(part, groups))
        else:
            out.append(part)
    return "".join(out)


def _join_list_block_lines(lines) -> str:
    """Join wrapped continuation lines of an engine list block into their item."""
    out = []
    prev_num = None
    first_raw = next(((l or "") for l in lines or [] if (l or "").strip()), "")
    starts_bullet = bool(re.match(r"^[ \t]*[-*+][ \t]+", first_raw))
    for raw in lines or []:
        raw = (raw or "").rstrip()
        line = raw.strip()
        if not line:
            continue
        bullet_m = re.match(r"^[ \t]*[-*+][ \t]+", raw)
        num_m = re.match(r"^[ \t]*(\d+)\.[ \t]+", raw)
        is_new = not out or bool(bullet_m)
        if num_m and not is_new:
            num = int(num_m.group(1))
            if not starts_bullet and (prev_num is None or num == prev_num + 1):
                is_new = True
        if is_new:
            out.append(raw)
            prev_num = int(num_m.group(1)) if num_m else None
        else:
            indent = re.match(r"[ \t]*", out[-1]).group(0)
            out[-1] = indent + _join_wrapped_lines([out[-1], line])
    return "\n".join(out)


def _rejoin_soft_wrapped_paragraphs(markdown: str) -> str:
    """Join PDF line breaks in normal paragraphs and unwrap engine list items.

    Rebuilt list blocks (marked with _REBUILT_LIST_SENTINEL) and code/table/
    indented blocks keep their exact line structure.
    """
    parts = _PAGE_MARKER_SPLIT_RE.split(markdown)
    out = []
    for part in parts:
        if not part:
            out.append(part)
            continue
        m = _PAGE_MARKER_FULL_RE.match(part.strip())
        if m:
            out.append("\n\n" + part.strip() + "\n\n")
            continue
        blocks = _split_md_blocks(part)
        raw_blocks = []
        for blk in blocks:
            if blk["kind"] == "protected":
                raw_blocks.append(blk["raw"].lstrip(_REBUILT_LIST_SENTINEL))
            elif blk["kind"] in ("para", "heading"):
                lines = [l.strip() for l in blk["lines"] if l.strip()]
                raw_blocks.append(_join_wrapped_lines(lines))
            elif blk["kind"] == "list":
                raw_blocks.append(_join_list_block_lines(blk["lines"]))
            elif blk["kind"] == "indented":
                indent = re.match(r"[ \t]*", blk["lines"][0]).group(0)
                lines = [l.strip() for l in blk["lines"] if l.strip()]
                raw_blocks.append(indent + _join_wrapped_lines(lines))
            else:
                raw_blocks.append(blk["raw"])
        out.append("\n\n".join(raw_blocks))
    return "".join(out)


# ------------------------------------------------- Vietnamese structure cleanup
_LIGATURE_MAP = str.maketrans({
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
})
_VN_KEYWORD_RE = re.compile(r"^(Phần|Chương|Mục|Điều)\s+(?:[IVXLCDM]+|\d+)\b", re.IGNORECASE)
_VN_KEYWORD_LEVELS = {"phần": 2, "chương": 2, "mục": 3, "điều": 4}


def _vn_keyword_heading_level(text: str):
    """Heading level for Vietnamese administrative headings (Chương/Mục/Điều)."""
    m = _VN_KEYWORD_RE.match((text or "").strip())
    if not m:
        return None
    return _VN_KEYWORD_LEVELS.get(m.group(1).lower())


def _normalize_ligatures_and_unicode(text: str) -> str:
    """Expand presentation ligatures and compose Vietnamese to NFC."""
    text = (text or "").translate(_LIGATURE_MAP)
    return unicodedata.normalize("NFC", text)


def _hf_key(line: str) -> str:
    s = unicodedata.normalize("NFC", (line or "").strip()).lower()
    s = re.sub(r"\s+", " ", s)
    return re.sub(r"\d+", "#", s)


def _hf_candidate(line: str) -> bool:
    s = (line or "").strip()
    if not s or len(s) > 140:
        return False
    if s.startswith(("<!--", "```", "|", "#", "![")):
        return False
    if _MD_LIST_LINE_RE.match(s):
        return False
    return True


def _strip_repeated_headers_footers(markdown: str) -> str:
    """Remove repeated header/footer lines at page tops and bottoms.

    A line is removed only when its digit-masked text repeats on at least 60%
    of pages (minimum 2 pages) and occurs in the first or last two non-empty
    lines of those pages. Page numbers such as "Trang 3 / 7" mask to one key.
    """
    parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
    page_idxs = []
    page_lines = {}
    candidates = {}
    for pi, part in enumerate(parts):
        if not part or _PAGE_MARKER_FULL_RE.match(part.strip()):
            continue
        lines = part.split("\n")
        nonempty = [i for i, ln in enumerate(lines) if ln.strip()]
        if not nonempty:
            continue
        page_idxs.append(pi)
        page_lines[pi] = lines
        band = set(nonempty[:2] + nonempty[-2:])
        found = set()
        for li in band:
            line = lines[li]
            if _hf_candidate(line):
                found.add(_hf_key(line))
        candidates[pi] = (band, found)
    n_pages = len(page_idxs)
    if n_pages < 2:
        return markdown
    counts = {}
    for pi in page_idxs:
        for key in candidates[pi][1]:
            counts[key] = counts.get(key, 0) + 1
    threshold = max(2, int(0.6 * n_pages + 0.999))
    repeated = {k for k, c in counts.items() if c >= threshold and k}
    if not repeated:
        return markdown
    for pi in page_idxs:
        lines = page_lines[pi]
        band, _ = candidates[pi]
        kept = []
        for li, line in enumerate(lines):
            if li in band and _hf_candidate(line) and _hf_key(line) in repeated:
                continue
            kept.append(line)
        parts[pi] = "\n".join(kept)
    return "".join(parts)


def _can_join_continuation(kind: str, cur_raw: str, nxt_kind: str, nxt_raw: str) -> bool:
    if kind != "para" or nxt_kind != "para":
        return False
    a, b = (cur_raw or "").strip(), (nxt_raw or "").strip()
    if len(a) < 20 or not b:
        return False
    if a.startswith(("<!--", "```", "|", "#", "![", "- ", "* ")):
        return False
    if b.startswith(("<!--", "```", "|", "#", "![", "- ", "* ")):
        return False
    last = a[-1]
    if last in ".!?:;…":
        return False
    if last in "”’)]":
        inner = a[:-1].rstrip()
        if inner and inner[-1] in ".!?:;…":
            return False
    first = b[:1]
    return bool(first) and first.islower()


def _rejoin_continuation_paragraphs(markdown: str) -> str:
    """Join a paragraph that continues across a page break or column break.

    The rule uses only text shape: the previous paragraph has no sentence end
    and the next starts with a lowercase letter. Only the page marker between
    the joined halves is removed; all other page markers stay.
    """
    parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
    tokens = []
    for part in parts:
        if part and _PAGE_MARKER_FULL_RE.match(part.strip()):
            tokens.append(("page", part.strip()))
            continue
        for blk in _split_md_blocks(part or ""):
            if blk["raw"].strip():
                tokens.append(("block", blk["kind"], blk["raw"].strip("\n")))
    out = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok[0] != "block":
            out.append(tok)
            i += 1
            continue
        kind, cur_raw = tok[1], tok[2]
        j = i + 1
        while True:
            k = j
            while k < len(tokens) and tokens[k][0] == "page":
                k += 1
            if k >= len(tokens) or tokens[k][0] != "block":
                break
            nxt_kind, nxt_raw = tokens[k][1], tokens[k][2]
            if _can_join_continuation(kind, cur_raw, nxt_kind, nxt_raw):
                cur_raw = cur_raw.strip() + " " + nxt_raw.strip()
                kind = "para"
                j = k + 1
            else:
                break
        out.append(("block", kind, cur_raw))
        i = j
    rendered = []
    for tok in out:
        if tok[0] == "page":
            rendered.append(tok[1])
        elif tok[2].strip():
            rendered.append(tok[2])
    text = "\n\n".join(rendered)
    if (markdown or "").endswith("\n"):
        text += "\n"
    return text


def _normalize_vietnamese_punctuation(markdown: str) -> str:
    """Normalize spaces around punctuation, curly quotes and em dashes."""
    out = []
    in_fence = False
    for line in (markdown or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if (in_fence or not stripped or stripped.startswith("|")
                or stripped.startswith("<!--")):
            out.append(line)
            continue
        new = line
        new = re.sub(r"[ \t]*—[ \t]*", " — ", new)
        new = re.sub(r"([““‘])\s+", r"\1", new)
        new = re.sub(r"\s+([”’])", r"\1", new)
        new = re.sub(r"[ \t]+([,.;:!?])", r"\1", new)
        new = re.sub(r"([,;:!?])(?=[^\s\d/\\)\]}\[\(*_`~])", r"\1 ", new)
        new = re.sub(r"(?<=[a-zà-ỹ])\.(?=[A-ZÀ-Ỹ](?![A-ZÀ-Ỹ]))", ". ", new)
        lead = re.match(r"^[ \t]*", new).group(0)
        body = re.sub(r"[ \t]{2,}", " ", new[len(lead):]).rstrip()
        out.append(lead + body)
    return "\n".join(out)


def _split_keyword_heading_body(text: str):
    """Split "Điều 3. Giải thích từ ngữ Trong Thông tư..." into title and body.

    The split point is the first capitalized word after a lowercase word, and
    only when the remainder is a real sentence (25+ chars and punctuation or
    more than five words). A short proper name in a title is not split.
    """
    m = _VN_KEYWORD_RE.match((text or "").strip())
    if not m:
        return None
    prefix = text[:m.end()].strip()
    after = text[m.end():]
    if after[:1] and after[:1] in ".:":
        prefix += after[0]
        after = after[1:]
    rest = after.strip()
    words = rest.split()
    if len(words) < 4:
        return None
    title_words = []
    for idx, word in enumerate(words):
        if idx > 0 and word[:1].isupper() and words[idx - 1][-1:].islower():
            suffix = " ".join(words[idx:])
            if len(suffix) >= 25 and (any(c in suffix for c in ",;:") or len(words[idx:]) > 5):
                title = " ".join(words[:idx])
                if title:
                    return f"{prefix} {title}", suffix
        title_words.append(word)
    return None


def _promote_vietnamese_headings(markdown: str) -> str:
    """Turn standalone Vietnamese heading lines (paragraph nodes) into headings."""
    parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
    out_blocks = []
    for part in parts:
        if not part or not part.strip():
            continue
        if _PAGE_MARKER_FULL_RE.match(part.strip()):
            out_blocks.append(part.strip())
            continue
        blocks = _split_md_blocks(part)
        rendered = []
        for blk in blocks:
            raw = blk["raw"]
            if blk["kind"] == "para":
                lines = [l.strip() for l in blk["lines"] if l.strip()]
                text = " ".join(lines)
                level = _vn_keyword_heading_level(text)
                if level is None and 1 <= len(lines) <= 2:
                    m = re.match(r"^(\d+(?:\.\d+)+)\.?\s+\S", text)
                    if m and len(text) <= 120:
                        level = min(6, 2 + m.group(1).count("."))
                if level is not None and len(text) <= 140:
                    split = _split_keyword_heading_body(text)
                    if split:
                        head, body = split
                        rendered.append("#" * level + " " + head)
                        rendered.append(body)
                    else:
                        raw = "#" * level + " " + text
                        rendered.append(raw)
                    continue
            rendered.append(raw)
        if rendered:
            out_blocks.append("\n\n".join(rendered))
    text = "\n\n".join(out_blocks)
    if (markdown or "").endswith("\n"):
        text += "\n"
    return text


_FENCE_BLOCK_RE = re.compile(r"```([^\n]*)\n(.*?)\n```", re.DOTALL)
_CODE_LINE_RE = re.compile(
    r"^\s*(?:def|class|import|from|return|function|var|let|const|for|while|if|elif|else|switch|case|SELECT|INSERT|UPDATE|DELETE|CREATE|#include|package|public|private)\b"
    r"|[{};]\s*$|=>|===?|\w+\.\w+\(|^\s*[A-Za-z_][\w]*\s*=\s*[^=]"
)


def _unwrap_non_code_fences(markdown: str) -> str:
    """Unwrap text fences that hold prose/cover pages, not code.

    OpenDataLoader sometimes wraps cover text and slide titles in a code fence
    only because of a large font or a rotated text block. A fence with a
    language tag or real code syntax stays unchanged.
    """
    def repl(match: re.Match) -> str:
        lang = (match.group(1) or "").strip().lower()
        body = match.group(2) or ""
        if lang and lang not in ("text", "txt", "plain", "markdown", "md"):
            return match.group(0)
        lines = [ln for ln in body.splitlines() if ln.strip()]
        if not lines:
            return match.group(0)
        code_like = sum(1 for ln in lines if _CODE_LINE_RE.search(ln))
        if code_like:
            return match.group(0)
        if any(re.match(r"^\s*(?:def|class|import|from|function|#include|SELECT|CREATE)\b", ln) for ln in lines):
            return match.group(0)
        return body

    return _FENCE_BLOCK_RE.sub(repl, markdown or "")


def _heading_match_key(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    for token in ("**", "__", "*", "`"):
        s = s.replace(token, "")
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"\s+", "", s)
    return s.strip(".,;:")


def _inside_any_rect(bbox, rects) -> bool:
    cx = (float(bbox[0]) + float(bbox[2])) / 2.0
    cy = (float(bbox[1]) + float(bbox[3])) / 2.0
    for r in rects:
        if (float(r[0]) - 2 <= cx <= float(r[2]) + 2
                and float(r[1]) - 2 <= cy <= float(r[3]) + 2):
            return True
    return False


def _classify_pdf_heading(text, size, bold, body_size, page_no, page_max, repeated):
    t = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()
    if len(t) < 3 or len(t) > 160:
        return None
    if _BULLET_GLYPH_RE.match(t) or _PUA_RE.search(t):
        return None
    if _TOC_DOTS_RE.search(t) or _CAPTION_HEADING_RE.match(t):
        return None
    if _hf_key(t) in repeated:
        return None
    if not re.search(r"[A-Za-zÀ-ỹ]{2,}", t):
        return None
    toks = t.split()
    if toks:
        numeric = sum(1 for x in toks if _NUMERIC_ROW_TOKEN_RE.fullmatch(x))
        if numeric >= 2 and numeric / len(toks) >= 0.3:
            return None
    m = _VN_KEYWORD_RE.match(t)
    if m:
        return (_VN_KEYWORD_LEVELS.get(m.group(1).lower()), "keyword")
    if re.match(r"^§\s*\d+", t):
        return (2, "section")
    m = re.match(r"^(\d+(?:\.\d+)+)[.)]?\s*\S", t)
    if m and len(t) <= 140 and len(toks) <= 18 and not t.endswith((".", ",", ";", ":")):
        rest = t[m.end():]
        styled = bold or size >= body_size * 1.10 or (bool(rest) and rest.upper() == rest and len(rest) >= 4)
        if styled and re.search(r"[A-Za-zÀ-ỹ]{2,}", t):
            return (min(6, 2 + m.group(1).count(".")), "numbered")
    compact = re.sub(r"\s+", "", t).upper()
    if compact in _SPECIAL_COMPACT or compact.startswith("DANHMỤC") or compact == "AUTHORINFORMATION":
        return (2, "special")
    styled = bold or size >= body_size * 1.18
    if not styled:
        return None
    max_len = 160 if size >= body_size * 1.35 else 110
    if (len(t) <= max_len and len(toks) <= 16
            and not t.endswith((".", ",", ";", ":"))
            and (not t[0].isalpha() or t[0].isupper())):
        if page_no <= 2 and not (size >= body_size * 1.20 and size >= page_max - 0.5):
            return None
        return (None, "bold_large")
    return None


def _pdf_heading_data(doc):
    """Extract PDF style candidates: map key -> (level,text), per-page line candidates, all keys."""
    page_blocks = []
    sizes = []
    hf_counts = {}
    for pno, page in enumerate(doc, 1):
        rects = []
        try:
            for ft in page.find_tables().tables:
                rects.append(tuple(float(v) for v in ft.bbox))
        except Exception:
            rects = []
        blocks = []
        seen_keys = set()
        data = page.get_text("dict") or {}
        for b in data.get("blocks", []):
            if b.get("type") != 0:
                continue
            lines = []
            for ln in b.get("lines", []):
                spans = [s for s in ln.get("spans", []) if (s.get("text") or "").strip()]
                if not spans:
                    continue
                txt = "".join(s.get("text") or "" for s in spans).strip()
                if not txt:
                    continue
                sz = max(float(s.get("size") or 0) for s in spans)
                bold = any("bold" in (s.get("font") or "").lower()
                           or (int(s.get("flags") or 0) & 16) for s in spans)
                item = {"text": txt, "size": round(sz, 1), "bold": bold,
                        "bbox": [float(v) for v in ln.get("bbox", [0, 0, 0, 0])],
                        "page": pno}
                lines.append(item)
                sizes.extend([round(sz, 1)] * min(len(txt), 100))
                if len(txt) > 12:
                    k = _hf_key(txt)
                    if k not in seen_keys:
                        hf_counts[k] = hf_counts.get(k, 0) + 1
                        seen_keys.add(k)
            if lines:
                blocks.append(lines)
        page_blocks.append((page, blocks, rects))
    body_size = statistics.median(sizes) if sizes else 10.0
    n_pages = len(doc)
    repeated = {k for k, c in hf_counts.items() if c >= max(3, int(0.4 * n_pages + 0.999))}

    ordered = []
    line_cands = {}
    all_keys = {}
    block_keys_by_page = {}
    for pno, (_page, blocks, rects) in enumerate(page_blocks, 1):
        page_max = 0.0
        for lines in blocks:
            for ln in lines:
                if _inside_any_rect(ln["bbox"], rects):
                    continue
                if ln["size"] >= body_size * 1.20:
                    page_max = max(page_max, ln["size"])
        pcands = []
        for lines in blocks:
            valid = [ln for ln in lines if not _inside_any_rect(ln["bbox"], rects)]
            if len(valid) >= 2:
                btxt = " ".join(ln["text"].strip() for ln in valid if ln["text"].strip())
                bsize = max(ln["size"] for ln in valid)
                bbold = any(ln["bold"] for ln in valid)
                cls = _classify_pdf_heading(btxt, bsize, bbold, body_size, pno, page_max, repeated)
                if cls:
                    lvl, kind = cls
                    ordered.append({"page": pno, "text": btxt, "level": lvl,
                                    "kind": kind, "block": True})
                    bkey = _heading_match_key(btxt)
                    if bkey:
                        block_keys_by_page.setdefault(pno, set()).add(bkey)
            for ln in lines:
                key = _heading_match_key(ln["text"])
                if key:
                    all_keys.setdefault(key, False)
                if _inside_any_rect(ln["bbox"], rects):
                    continue
                cls = _classify_pdf_heading(ln["text"], ln["size"], ln["bold"],
                                            body_size, pno, page_max, repeated)
                if not cls:
                    continue
                lvl, kind = cls
                item = {"page": pno, "text": ln["text"].strip(), "level": lvl,
                        "kind": kind, "block": False}
                ordered.append(item)
                pcands.append(item)
                if key:
                    all_keys[key] = True
        line_cands[pno] = pcands

    title_assigned = False
    for item in ordered:
        if item["level"] is None:
            if item["page"] == 1 and not title_assigned:
                item["level"] = 1
                title_assigned = True
            else:
                item["level"] = 2
    cand_map = {}
    for item in ordered:
        key = _heading_match_key(item["text"])
        if key:
            cand_map.setdefault(key, (int(item["level"]), item["text"]))
            all_keys[key] = True
    return cand_map, line_cands, all_keys, block_keys_by_page


def _split_by_pdf_candidates(text, key, page_line_cands):
    if len(text) > 120 or not page_line_cands:
        return None
    keys = [_heading_match_key(c["text"]) for c in page_line_cands]
    for i in range(len(page_line_cands)):
        for length in (2, 3, 4):
            if i + length > len(page_line_cands):
                break
            seq = page_line_cands[i:i + length]
            bad = False
            for c in seq:
                ct = c["text"].strip()
                words = [w for w in ct.split() if re.search(r"[A-Za-zÀ-ỹ]", w)]
                if len(words) >= 3:
                    continue
                # A short ALL-CAPS title line (e.g. "DOANH NGHIỆP") is still a
                # heading; a parenthetical subtitle is not split off.
                if len(words) >= 2 and ct.isupper() and not ct.startswith("("):
                    continue
                bad = True
                break
            if bad:
                continue
            if "".join(keys[i:i + length]) == key:
                return [(int(c["level"] or 2), c["text"]) for c in seq]
    return None


def _page_looks_like_toc(page_text: str) -> bool:
    """True when a page contains a table-like list of titles with page numbers."""
    numbered_rows = 0
    for line in (page_text or "").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) >= 2 and re.fullmatch(r"\d{1,4}", cells[-1] or ""):
            numbered_rows += 1
    return numbered_rows >= 3


_MD_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")


def _merge_pdf_block_headings(lines, page_block_keys, cand_map):
    """Join adjacent Markdown heading lines that are one PDF text block.

    OpenDataLoader emits every visual line of a two- or three-line heading as
    its own heading. When the joined text matches a PDF block-level heading
    candidate on the same page, the lines are one heading and are merged.
    A short following title line (no sentence end) is also merged when the
    combined text is a PDF block heading, for example a title whose second
    line the engine left as a paragraph.
    """
    if not page_block_keys:
        return lines
    out = []
    i = 0
    n = len(lines)
    while i < n:
        m = _MD_HEADING_LINE_RE.match(lines[i].strip())
        if not m or _is_false_heading_text(m.group(2).strip()):
            out.append(lines[i])
            i += 1
            continue
        parts = [(i, m.group(2).strip(), len(m.group(1)))]
        j = i + 1
        while j < n and len(parts) < 4:
            s = lines[j].strip()
            if not s:
                j += 1
                continue
            m2 = _MD_HEADING_LINE_RE.match(s)
            if m2:
                t2 = m2.group(2).strip()
                if _is_false_heading_text(t2):
                    break
                parts.append((j, t2, len(m2.group(1))))
                j += 1
                continue
            if (s.startswith(("|", "![", "<!--", "```", ">"))
                    or _MD_LIST_LINE_RE.match(lines[j])
                    or len(s) > 80 or s[-1] in ".!?:;,"):
                break
            if not re.search(r"[A-Za-zÀ-ỹ]{2,}", s):
                break
            parts.append((j, s, None))
            j += 1
        best = 0
        for k in range(len(parts), 1, -1):
            combined = " ".join(p[1] for p in parts[:k])
            if _heading_match_key(combined) in page_block_keys:
                best = k
                break
        if best:
            combined = " ".join(p[1] for p in parts[:best])
            ckey = _heading_match_key(combined)
            lvl = (cand_map.get(ckey, (parts[0][2] or 2, None))[0]
                   or parts[0][2] or 2)
            out.append("#" * int(lvl) + " " + combined)
            i = parts[best - 1][0] + 1
            continue
        out.append(lines[i])
        i += 1
    return out


def _split_heading_prefix_candidate(text: str, key: str, page_cands):
    """Split a heading that absorbed its body when a PDF heading is a prefix.

    Example: an engine heading "1.2. Lạm phát Lạm phát là yếu tố..." starts
    with the PDF heading candidate "1.2. Lạm phát". Only a structural (numbered
    or keyword) candidate, or a short ALL-CAPS candidate, is used, and the
    remainder must be substantial so ordinary wrapped headings are not split.
    """
    if not text or not key or len(text) < 60:
        return None
    ranked = []
    for cand in page_cands or []:
        ctext = (cand.get("text") or "").strip()
        ck = _heading_match_key(ctext)
        if len(ck) >= 4 and key.startswith(ck) and len(ck) < len(key):
            ranked.append((len(ck), cand, ctext, ck))
    ranked.sort(key=lambda item: -item[0])
    for _, cand, ctext, ck in ranked:
        if len(key) - len(ck) < 20:
            continue
        structural = bool(re.match(r"^\d+(?:\.\d+)+[.)]?\s+\S", ctext)
                          or re.match(r"(?i)^(Phần|Chương|Mục|Điều)\s", ctext))
        letters = [ch for ch in ctext if ch.isalpha()]
        all_caps = bool(letters) and len(ctext) <= 60 and all(ch.isupper() for ch in letters)
        if not (structural or all_caps):
            continue
        words = text.split()
        acc = []
        for wi, word in enumerate(words):
            acc.append(word)
            if _heading_match_key(" ".join(acc)) == ck:
                body = " ".join(words[wi + 1:]).strip()
                if len(body) < 10:
                    return None
                level = int(cand.get("level") or 2)
                return (ctext or " ".join(acc), body, level)
    return None


def _repair_headings_with_pdf(markdown: str, pdf_path) -> str:
    """Align headings with PDF font-size/bold/position style candidates."""
    try:
        import pymupdf
        with pymupdf.open(str(pdf_path)) as doc:
            cand_map, line_cands, all_keys, block_keys_by_page = _pdf_heading_data(doc)
    except Exception:
        return markdown
    if not cand_map and not all_keys:
        return markdown

    parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
    out = []
    page = 1
    for part in parts:
        if not part:
            out.append(part)
            continue
        pm = _PAGE_MARKER_FULL_RE.match(part.strip())
        if pm:
            out.append(part)
            page = int(pm.group(1))
            continue
        lines = _merge_pdf_block_headings(
            part.split("\n"), block_keys_by_page.get(page, set()), cand_map)
        toc_page = _page_looks_like_toc(part)
        new_lines = []
        in_fence = False
        for raw in lines:
            s = raw.strip()
            if s.startswith("```"):
                in_fence = not in_fence
                new_lines.append(raw)
                continue
            if in_fence or not s or s.startswith(("|", "![", "<!--", ">")):
                new_lines.append(raw)
                continue
            hm = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", raw)
            if hm:
                text = hm.group(2).strip()
                reason = _is_false_heading_text(text, page_no=page)
                if reason:
                    if reason == "bullet_glyph":
                        clean = _BULLET_GLYPH_RE.sub("", _PUA_RE.sub("", text)).strip()
                        new_lines.append(("- " + clean) if clean else "")
                    else:
                        new_lines.append(text)
                    continue
                num_m = re.match(r"^(.*?)\s+(\d{1,4})$", text)
                if num_m:
                    base = num_m.group(1).strip()
                    bkey = _heading_match_key(base)
                    if (base and re.search(r"[A-Za-zÀ-ỹ]{2,}", base)
                            and (bkey in cand_map or toc_page)):
                        text = base
                key = _heading_match_key(text)
                split_prefix = _split_heading_prefix_candidate(text, key, line_cands.get(page, []))
                if split_prefix:
                    head, body, lvl = split_prefix
                    new_lines.append("#" * lvl + " " + head)
                    new_lines.append("")
                    new_lines.append(body)
                    continue
                if key in block_keys_by_page.get(page, set()):
                    # The whole line is one PDF text block (e.g. a two-line
                    # heading that was merged above); do not split it back
                    # into visual lines.
                    lvl = int(cand_map.get(key, (len(hm.group(1)), None))[0]
                              or len(hm.group(1)))
                    new_lines.append("#" * lvl + " " + text)
                    continue
                split = _split_by_pdf_candidates(text, key, line_cands.get(page, []))
                if split:
                    new_lines.extend("#" * lvl + " " + txt for lvl, txt in split)
                    continue
                if key in cand_map:
                    lvl = int(cand_map[key][0])
                    new_lines.append("#" * lvl + " " + text)
                    continue
                if all_keys.get(key) is False:
                    new_lines.append(text)
                    continue
                if text != hm.group(2).strip():
                    new_lines.append("#" * len(hm.group(1)) + " " + text)
                else:
                    new_lines.append(raw)
                continue
            lm = re.match(r"^[ \t]*([-*+]|\d+[.)])[ \t]+(.*)$", raw)
            if lm:
                content = lm.group(2).strip()
                if _is_false_heading_text(content, page_no=page):
                    new_lines.append(raw)
                    continue
                key = _heading_match_key(content)
                structural = bool(re.match(r"(?i)^(Phần|Chương|Mục|Điều)\s*(?:[IVXLCDM]+|\d+)\b", content)
                                  or re.match(r"^\d+(?:\.\d+)+[.)]?\s+\S", content))
                if structural and len(content) <= 140:
                    if key in cand_map:
                        lvl = int(cand_map[key][0])
                    else:
                        lvl = _vn_keyword_heading_level(content)
                        if lvl is None:
                            mnum = re.match(r"^(\d+(?:\.\d+)+)", content)
                            lvl = min(6, 2 + mnum.group(1).count(".")) if mnum else 2
                    split = _split_by_pdf_candidates(content, key, line_cands.get(page, []))
                    if split:
                        new_lines.extend("#" * l2 + " " + t2 for l2, t2 in split)
                    else:
                        new_lines.append("#" * lvl + " " + content)
                    continue
                new_lines.append(raw)
                continue
            key = _heading_match_key(s)
            if key in cand_map and len(s) <= 160 and not _is_false_heading_text(s, page_no=page):
                lvl = int(cand_map[key][0])
                new_lines.append("#" * lvl + " " + s)
                continue
            split = _split_by_pdf_candidates(s, key, line_cands.get(page, []))
            if split:
                new_lines.extend("#" * lvl + " " + txt for lvl, txt in split)
                continue
            new_lines.append(raw)
        out.append("\n".join(new_lines))
    return "".join(out)


def _word_keys(text: str):
    """Normalized case-folded word keys (NFC, letters/digits only)."""
    s = unicodedata.normalize("NFC", text or "").casefold()
    return re.findall(r"[^\W_]+", s)


def _split_pipe_cells(line: str):
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", body)]


def _join_cut_fragments(left: str, right: str, pdf_keys):
    """Join two adjacent table cells when they split one PDF word.

    Returns (joined_text, was_cut). A split is accepted only when the merged
    token exists in the PDF page word set and at least one fragment is not a
    word by itself (including a one-to-three character overlap that ODL cell
    boxes sometimes duplicate).
    """
    if not left.strip() or not right.strip():
        return left + (" " if left and right else "") + right, False
    ltok = left.rstrip().split()[-1]
    rtok = right.lstrip().split()[0]
    lkeys = _word_keys(ltok)
    rkeys = _word_keys(rtok)
    if not lkeys or not rkeys:
        return left + " " + right, False
    lkey, rkey = lkeys[-1], rkeys[0]
    # Word cuts are alphabetic words only. Numeric/currency boundaries such as
    # "131 | $1,845.80" can concatenate into another number by chance and must
    # never trigger table demotion.
    if not (lkey.isalpha() and rkey.isalpha()):
        return left + " " + right, False
    if len(lkey) + len(rkey) < 3:
        return left + " " + right, False
    strong = lkey not in pdf_keys or rkey not in pdf_keys
    if not strong:
        return left + " " + right, False
    merged = lkey + rkey
    if merged.isalpha() and merged in pdf_keys:
        return left + right, True
    for k in range(1, min(3, len(lkey), len(rkey)) + 1):
        if lkey[-k:] == rkey[:k] and (lkey + rkey[k:]) in pdf_keys:
            return left + right[k:], True
    return left + " " + right, False


def _demote_word_cut_tables(markdown: str, pdf_path) -> str:
    """Demote pipe tables that cut words across cell boundaries to text.

    Uses the PDF page word set as the signal: a row boundary is cut when the
    last token of a cell and the first token of the next cell merge into a PDF
    word while at least one fragment is not a word. Such tables are demoted to
    plain text with the fragments rejoined, so no content is lost. Tables with
    normal cell boundaries are left unchanged.
    """
    if not markdown or not pdf_path:
        return markdown
    try:
        import pymupdf
        with pymupdf.open(str(pdf_path)) as doc:
            page_keys = {}

            def keys_for(page_no: int):
                if page_no not in page_keys:
                    idx = max(0, min(page_no - 1, len(doc) - 1))
                    page_keys[page_no] = set(
                        _word_keys(doc[idx].get_text("text") or "")
                    )
                return page_keys[page_no]

            parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
            out = []
            page = 1
            for part in parts:
                m = _PAGE_MARKER_FULL_RE.match(part.strip()) if part else None
                if m:
                    out.append(part)
                    page = int(m.group(1))
                    continue
                if not part.strip():
                    out.append(part)
                    continue
                keys = keys_for(page)
                lines = part.splitlines()
                new_lines = []
                changed = False
                i = 0
                in_fence = False
                while i < len(lines):
                    line = lines[i]
                    if line.strip().startswith("```"):
                        in_fence = not in_fence
                        new_lines.append(line)
                        i += 1
                        continue
                    if in_fence or not line.strip().startswith("|"):
                        new_lines.append(line)
                        i += 1
                        continue
                    block = []
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        block.append(lines[i])
                        i += 1
                    rows = [_split_pipe_cells(ln) for ln in block
                            if not _md_table_separator(ln)]
                    cut_count = 0
                    joined_rows = []
                    for cells in rows:
                        nonempty = [c for c in cells if c]
                        if not nonempty:
                            continue
                        acc = nonempty[0]
                        row_cut = False
                        for cell in nonempty[1:]:
                            acc, cut = _join_cut_fragments(acc, cell, keys)
                            row_cut = row_cut or cut
                        if row_cut:
                            cut_count += 1
                        joined_rows.append(acc)
                    if cut_count and joined_rows:
                        new_lines.extend(joined_rows)
                        changed = True
                    else:
                        new_lines.extend(block)
                if not changed:
                    out.append(part)
                    continue
                joined = "\n".join(new_lines)
                if part.endswith("\n") and not joined.endswith("\n"):
                    joined += "\n"
                out.append(joined)
            result = "".join(out)
            if markdown.endswith("\n") and not result.endswith("\n"):
                result += "\n"
            return result
    except Exception:
        return markdown


def _extract_lane_rows(page):
    """Group PyMuPDF words into text rows inside horizontal layout lanes."""
    words = [w for w in (page.get_text("words") or [])
             if str(w[4]).strip()]
    if not words:
        return [], 12.0
    heights = sorted(float(w[3]) - float(w[1]) for w in words)
    med_h = heights[len(heights) // 2] or 12.0

    # Group words by their PDF block number; drop very tall (watermark) blocks.
    blocks = {}
    for w in words:
        bid = w[5] if len(w) > 5 else 0
        blocks.setdefault(bid, []).append(w)
    block_info = []
    for bid, ws in blocks.items():
        x0 = min(float(w[0]) for w in ws)
        x1 = max(float(w[2]) for w in ws)
        y0 = min(float(w[1]) for w in ws)
        y1 = max(float(w[3]) for w in ws)
        # Drop giant-font watermark/signature words; multi-line table blocks
        # keep normal-height words so their tall bbox is not mistaken for one.
        wh = sorted(float(w[3]) - float(w[1]) for w in ws)
        if wh[len(wh) // 2] > 2.2 * med_h:
            continue
        block_info.append({"bid": bid, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                           "words": ws})

    # Merge blocks that overlap horizontally AND are vertically adjacent into
    # one lane. Vertical adjacency stops a far-away spanning footer from
    # bridging two side-by-side columns into a single lane.
    lanes = []
    for blk in sorted(block_info, key=lambda b: b["y0"]):
        placed = False
        for lane in lanes:
            overlap = min(lane["x1"], blk["x1"]) - max(lane["x0"], blk["x0"])
            width = max(1.0, min(lane["x1"] - lane["x0"], blk["x1"] - blk["x0"]))
            vgap = max(0.0, blk["y0"] - lane["y1"], lane["y0"] - blk["y1"])
            if overlap >= 0.3 * width and vgap <= 3.0 * med_h:
                lane["x0"] = min(lane["x0"], blk["x0"])
                lane["x1"] = max(lane["x1"], blk["x1"])
                lane["y0"] = min(lane["y0"], blk["y0"])
                lane["y1"] = max(lane["y1"], blk["y1"])
                lane["blocks"].append(blk)
                placed = True
                break
        if not placed:
            lanes.append({"x0": blk["x0"], "x1": blk["x1"],
                          "y0": blk["y0"], "y1": blk["y1"], "blocks": [blk]})

    lane_rows = []
    for lane in lanes:
        lane_words = [w for blk in lane["blocks"] for w in blk["words"]]
        if not lane_words:
            continue
        # Column gap: the median small intra-row word gap, inflated a little.
        # Words in one row come from a block's own lines; gaps are measured
        # after sorting by y/x below.
        lane_rows.append(lane_words)
    return lane_rows, med_h


def _rows_from_words(words, med_h):
    """Cluster words into y-rows and split rows into x-gap cells."""
    ws = sorted(words, key=lambda w: ((float(w[1]) + float(w[3])) / 2.0, float(w[0])))
    rows = []
    for w in ws:
        yc = (float(w[1]) + float(w[3])) / 2.0
        if rows and abs(yc - rows[-1]["y"]) <= med_h * 0.6:
            rows[-1]["words"].append(w)
            rows[-1]["y"] = (rows[-1]["y"] * (len(rows[-1]["words"]) - 1) + yc) / len(rows[-1]["words"])
        else:
            rows.append({"y": yc, "words": [w]})
    for row in rows:
        row["words"].sort(key=lambda w: float(w[0]))
    all_gaps = []
    for row in rows:
        ws2 = row["words"]
        for a, b in zip(ws2, ws2[1:]):
            gap = float(b[0]) - float(a[2])
            if 0.5 < gap < 18.0:
                all_gaps.append(gap)
    all_gaps.sort()
    med_gap = all_gaps[len(all_gaps) // 2] if all_gaps else 2.5
    col_gap = max(6.0, 1.8 * med_gap)
    for row in rows:
        cells = []
        for w in row["words"]:
            if cells and float(w[0]) - cells[-1]["x1"] <= col_gap:
                cells[-1]["words"].append(w)
                cells[-1]["x1"] = float(w[2])
            else:
                cells.append({"x0": float(w[0]), "x1": float(w[2]), "words": [w]})
        row["cells"] = [
            {"x0": c["x0"], "x1": c["x1"],
             "text": " ".join(str(w[4]).strip() for w in c["words"])}
            for c in cells
        ]
    return rows


def _render_coord_table(header_cells, data_rows):
    width = len(header_cells)
    if width < 3:
        return ""
    def esc(value):
        value = _clean_inline_formatting(value or "")
        return re.sub(r"\s+", " ", value).strip().replace("|", "\\|")
    lines = ["| " + " | ".join(esc(c) for c in header_cells) + " |",
             "|" + "|".join(["---"] * width) + "|"]
    nrows = 0
    for row in data_rows:
        if any(row):
            lines.append("| " + " | ".join(esc(c) for c in row) + " |")
            nrows += 1
    if nrows < 1:
        return ""
    return "\n".join(lines)


def _coordinate_tables_for_page(page):
    """Build tables from whitespace-gap column/row bands on one PDF page."""
    lanes, med_h = _extract_lane_rows(page)
    tables = []
    for lane_words in lanes:
        rows = _rows_from_words(lane_words, med_h)
        i = 0
        n = len(rows)
        while i < n:
            if len(rows[i]["cells"]) < 3:
                i += 1
                continue
            start = i
            j = i + 1
            while j < n:
                gap = rows[j]["y"] - rows[j - 1]["y"]
                cells = rows[j]["cells"]
                if len(cells) >= 2:
                    if gap <= 4.0 * med_h:
                        j += 1
                        continue
                    break
                if (len(cells) == 1 and gap <= 2.6 * med_h
                        and len(rows[j]["cells"][0]["text"].strip()) <= 45):
                    j += 1
                    continue
                break
            if j - start >= 3:
                header = rows[start]["cells"]
                width = len(header)
                data_rows = rows[start + 1:j]
                multi_data = [r for r in data_rows if len(r["cells"]) >= 2]
                full_rows = [r for r in data_rows if len(r["cells"]) >= width]
                numeric_tokens = sum(
                    1 for r in data_rows for c in r["cells"]
                    if any(ch.isdigit() for ch in c["text"])
                )
                cell_texts = [c["text"].strip() for r in data_rows for c in r["cells"]]
                lengths = sorted(len(t) for t in cell_texts)
                med_len = lengths[len(lengths) // 2] if lengths else 0
                long_cells = sum(1 for n in lengths if n > 60)
                punct_cells = sum(
                    1 for t in cell_texts
                    if t and not any(ch.isalnum() for ch in t)
                )
                # Prose columns and dotted-leader form lines can align into x-bands
                # by accident; real table cells are short and mostly alphanumeric.
                fill_ratio = (
                    sum(len(r["cells"]) for r in data_rows)
                    / float(width * len(data_rows))
                    if data_rows else 0.0
                )
                # The first row must look like a header: short label cells,
                # mostly alphabetic words, not a data row of numbers or a
                # wrapped prose sentence that happened to align into bands.
                header_texts_all = [c["text"].strip() for c in header]
                header_label_cells = [
                    t for t in header_texts_all
                    if any(len(w) >= 3 and w.isalpha() for w in _word_keys(t))
                ]
                header_alpha_words = {
                    w for t in header_texts_all for w in _word_keys(t)
                    if len(w) >= 3 and w.isalpha()
                }
                numeric_header_cells = [
                    t for t in header_texts_all
                    if _BARE_NUMERIC_CELL_RE.fullmatch(t)
                ]
                # A genuine header can be all numeric labels (years, rates,
                # quarters). Accept that only when every header cell is a
                # short bare number and there are no prose/range cells, so
                # range rows such as "1 - < 200" and prose headers stay out.
                header_numeric_ok = (
                    len(header_texts_all) >= 3
                    and all(len(t) <= 15 for t in header_texts_all)
                    and len(numeric_header_cells) >= 0.6 * width
                    and len(set(numeric_header_cells)) >= 2
                )
                header_ok = (
                    all(len(t) <= 30 for t in header_texts_all)
                    and ((len(header_label_cells) >= 0.6 * width
                          and len(header_alpha_words) >= 2)
                         or header_numeric_ok)
                )
                looks_like_table = (
                    bool(cell_texts)
                    and fill_ratio >= 0.7
                    and header_ok
                    and med_len <= 30
                    and long_cells <= 0.1 * len(cell_texts)
                    and punct_cells <= 0.25 * len(cell_texts)
                )
                if (width >= 3 and len(multi_data) >= 2
                        and len(full_rows) >= 0.5 * len(data_rows)
                        and numeric_tokens >= 2 and looks_like_table):
                    anchors = [c["x0"] for c in header]
                    header_texts = [c["text"] for c in header]
                    data = []
                    for row in data_rows:
                        vals = [""] * width
                        for cell in row["cells"]:
                            col = min(range(width),
                                      key=lambda k: abs(cell["x0"] - anchors[k]))
                            vals[col] = (vals[col] + " " + cell["text"]).strip()
                        data.append(vals)
                    table_md = _render_coord_table(header_texts, data)
                    if table_md:
                        toks = []
                        for line in table_md.splitlines():
                            if _md_table_separator(line):
                                continue
                            for cell in _split_pipe_cells(line):
                                toks.extend(_word_keys(cell))
                        tables.append({"y": rows[start]["y"], "md": table_md,
                                       "header": header_texts,
                                       "tokens": set(toks), "counter": dict(Counter(toks))})
            i = max(j, start + 1)
    tables.sort(key=lambda t: t["y"])
    return tables


def _apply_coordinate_table(part: str, table) -> str:
    lines = part.splitlines(keepends=True)
    offsets = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    def alpha_tokens(tokens):
        return {t for t in tokens if len(t) >= 2 and any(ch.isalpha() for ch in t)}

    existing = set()
    for ln in lines:
        if ln.strip().startswith("|"):
            for cell in _split_pipe_cells(ln):
                existing.update(_word_keys(cell))
    existing_alpha = alpha_tokens(existing)
    table_alpha = alpha_tokens(table["tokens"])
    if existing_alpha and table_alpha:
        if len(existing_alpha & table_alpha) / len(table_alpha) >= 0.6:
            return part
    if existing and table["tokens"]:
        if len(existing & table["tokens"]) / len(table["tokens"]) >= 0.6:
            return part

    def match_line(ln: str):
        s = ln.strip()
        if not s or s.startswith(("|", "#", "![", "```", "<!--")):
            return False, 0
        if re.match(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+", ln):
            return False, 0
        toks = _word_keys(s)
        if len(toks) < 2:
            return False, 0
        matched = [t for t in toks if t in table["tokens"]]
        ratio = len(matched) / len(toks)
        numeric = any(ch.isdigit() for t in matched for ch in t)
        ok = ratio >= 0.7 and (numeric or ratio >= 0.85)
        return ok, len(matched)

    runs = []
    cur = None
    gap_lines = 0
    for idx, ln in enumerate(lines):
        ok, score = match_line(ln)
        if ok:
            if cur is None:
                cur = {"start": idx, "end": idx, "score": score}
            else:
                cur["end"] = idx
                cur["score"] += score
            gap_lines = 0
        elif ln.strip() == "":
            continue
        elif cur is not None:
            gap_lines += 1
            if gap_lines > 3:
                runs.append(cur)
                cur = None
                gap_lines = 0
    if cur is not None:
        runs.append(cur)
    if not runs:
        return part
    # The markdown must contain a line that matches this table's header row;
    # otherwise the table is a different region that merely shares words with
    # surrounding prose, and replacing the prose would corrupt it.
    header_alpha = alpha_tokens({t for c in table.get("header", [])
                                 for t in _word_keys(c)})
    header_idxs = set()
    if header_alpha:
        for idx, ln in enumerate(lines):
            ok, _ = match_line(ln)
            if not ok:
                continue
            ltoks = set(_word_keys(ln))
            if len(header_alpha & ltoks) / len(header_alpha) >= 0.8:
                header_idxs.add(idx)
        if not header_idxs:
            return part
        runs = [r for r in runs if any(r["start"] <= i <= r["end"] for i in header_idxs)]
        if not runs:
            return part
    best = max(runs, key=lambda r: (r["score"], r["end"] - r["start"]))
    if best["end"] - best["start"] < 1:
        return part
    # Keep unmatched lines inside the span (for example a watermark) so the
    # rebuild does not lose words; drop only short duplicate labels already in
    # the table (for example a "Calculated" line).
    extra_lines = []
    for idx in range(best["start"], best["end"] + 1):
        ok, _ = match_line(lines[idx])
        if ok or not lines[idx].strip():
            continue
        toks = _word_keys(lines[idx])
        if toks and all(t in table["tokens"] for t in toks):
            continue
        if lines[idx].strip().startswith(("#", "![", "```", "<!--")):
            extra_lines.append(lines[idx].strip())
        else:
            extra_lines.append(lines[idx].strip())
    replacement = table["md"] + "\n"
    if extra_lines:
        replacement += "\n".join(extra_lines) + "\n"
    # Safety: the replacement must keep (almost) all words of the replaced
    # text and must not import a large unrelated PDF region.
    span_text = "".join(lines[best["start"]:best["end"] + 1])
    span_count = Counter(_word_keys(span_text))
    repl_count = Counter(_word_keys(replacement))
    table_count = table.get("counter") or Counter(table["tokens"])
    span_total = sum(span_count.values())
    table_total = sum(table_count.values())
    if span_total and table_total:
        kept = sum(min(c, repl_count.get(t, 0)) for t, c in span_count.items())
        covered = sum(min(c, span_count.get(t, 0)) for t, c in table_count.items())
        if kept / span_total < 0.97 or covered / table_total < 0.6:
            return part
    start = offsets[best["start"]]
    end = offsets[best["end"]] + len(lines[best["end"]])
    # Never swallow a structural markdown line (heading, list item, existing
    # table/image) into a rebuilt table span.
    for idx in range(best["start"], best["end"] + 1):
        st = lines[idx].strip()
        if not st:
            continue
        if st.startswith(("#", "|", "![", "```", "<!--")):
            return part
        if re.match(r"^(?:[-*+]|\d+[.)])[ \t]+", st):
            return part
    return part[:start] + replacement + part[end:]


_BARE_NUMERIC_CELL_RE = re.compile(r"^\(?[-+]?\d[\d.,]*%?\)?$")


def _repair_sparse_markdown_tables(markdown: str) -> str:
    """Repair table columns from merged-cell / split-cell engine output.

    Two general signals are used on an existing markdown table:
    * a column with an empty header cell and almost no data is a spacer that
      came from a merged-cell geometry and is dropped;
    * a column with an empty header cell but real data is a continuation of
      the previous column (the engine split one cell into two columns) and is
      appended back to the previous cell.
    Unmatched bold ``**`` markers inside a cell are also removed. Tables that
    do not show these signals are returned byte-identical.
    """
    if not markdown:
        return markdown
    lines = markdown.splitlines(keepends=True)
    out = []
    i = 0
    n = len(lines)
    in_fence = False
    while i < n:
        line = lines[i]
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if in_fence or not line.strip().startswith("|"):
            out.append(line)
            i += 1
            continue
        j = i
        while j < n and lines[j].strip().startswith("|"):
            j += 1
        block = lines[i:j]
        if len(block) >= 3 and _md_table_separator(block[1].rstrip("\r\n")):
            rows = [_split_pipe_cells(raw) for idx, raw in enumerate(block) if idx != 1]
            width = max((len(r) for r in rows), default=0)
            if width >= 2 and len(rows) >= 2:
                rows = [r + [""] * (width - len(r)) for r in rows]
                changed = False
                for r in rows:
                    for ci, cell in enumerate(r):
                        fixed = cell
                        while fixed.count("**") % 2 == 1:
                            if fixed.rstrip().endswith("**"):
                                fixed = fixed.rstrip()[:-2].rstrip()
                            elif fixed.lstrip().startswith("**"):
                                fixed = fixed.lstrip()[2:].lstrip()
                            else:
                                break
                        if fixed != cell:
                            r[ci] = fixed
                            changed = True
                data = rows[1:]
                header_filled = sum(1 for c in rows[0] if c.strip())
                if False and width >= 4 and header_filled >= 3 and header_filled >= 0.5 * width:
                    def duplicate_only(col):
                        for r in data:
                            v = r[col].strip()
                            if not v:
                                continue
                            if not any(v == r[k].strip() for k in range(width) if k != col):
                                return False
                        return True

                    header_short = all(len(t) <= 30 for t in rows[0])
                    keep = [
                        c for c in range(width)
                        if rows[0][c].strip() or not header_short or not duplicate_only(c)
                    ]
                    if len(keep) < width and len(keep) >= 2:
                        rows = [[r[c] for c in keep] for r in rows]
                        width = len(rows[0])
                        data = rows[1:]
                        changed = True
                    c = 1
                    while c < width:
                        if not rows[0][c].strip() and header_short:
                            both = punct = 0
                            for r in data:
                                left = r[c - 1].strip()
                                right = r[c].strip()
                                if left and right:
                                    both += 1
                                    if left.endswith((",", ";")):
                                        punct += 1
                            if both and punct >= 0.6 * both:
                                for r in rows:
                                    left = r[c - 1].strip()
                                    right = r[c].strip()
                                    r[c - 1] = (left + " " + right).strip() if left and right else (left or right)
                                rows = [r[:c] + r[c + 1:] for r in rows]
                                width -= 1
                                data = rows[1:]
                                changed = True
                                continue
                        c += 1
                # Split a data row where every cell packs two identically-typed
                # atomic values (number, currency, or short date) stacked on one
                # line, e.g. "| 1.99 3.99 | $6,000.00 $1,000.00 | Aug 10/09 Sep 20/09 |".
                if width >= 3 and len(rows) >= 3:
                    _atom_patterns = (
                        re.compile(r"^([+-]?\$?\d[\d,]*(?:\.\d+)?%?)\s+([+-]?\$?\d[\d,]*(?:\.\d+)?%?)$"),
                        re.compile(r"^([A-Z][a-z]{2}\s+\d{1,2}/\d{2,4})\s+([A-Z][a-z]{2}\s+\d{1,2}/\d{2,4})$"),
                        re.compile(r"^(\d{1,2}/\d{1,2}/\d{2,4})\s+(\d{1,2}/\d{1,2}/\d{2,4})$"),
                    )

                    def _split_pair(cell_val: str):
                        s = cell_val.strip()
                        if not s:
                            return None
                        for pat in _atom_patterns:
                            m = pat.match(s)
                            if m:
                                return (m.group(1), m.group(2))
                        return None

                    expanded = [rows[0]]
                    for r in rows[1:]:
                        pairs = [_split_pair(c) for c in r]
                        if all(p is not None for p in pairs):
                            expanded.append([p[0] for p in pairs])
                            expanded.append([p[1] for p in pairs])
                            changed = True
                        else:
                            expanded.append(r)
                    if changed:
                        rows = expanded
                if changed:
                    out.append("| " + " | ".join(rows[0]) + " |\n")
                    out.append("|" + "|".join(["---"] * width) + "|\n")
                    out.extend("| " + " | ".join(r) + " |\n" for r in rows[1:])
                    i = j
                    continue
        out.extend(block)
        i = j
    return "".join(out)


def _clean_table_lead_fragments(markdown: str) -> str:
    """Drop heading/list fragments that duplicate the table right after them.

    Broken headers often come out as a short list block (for example a table
    title and its column labels as bullets) or a numeric heading line right
    before the reconstructed table. When most lines in that directly adjacent
    block are short and their words already occur in the following table, the
    block is a fragment of the table and is removed. Normal captions and lists
    whose content is not in the table stay unchanged.
    """
    if not markdown:
        return markdown
    lines = markdown.splitlines()
    out = []
    i = 0
    n = len(lines)
    in_fence = False
    list_re = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
    while i < n:
        line = lines[i]
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if (in_fence or not line.strip().startswith("|")
                or i + 1 >= n or not _md_table_separator(lines[i + 1])):
            out.append(line)
            i += 1
            continue
        j = i
        table_tokens = set()
        while j < n and lines[j].strip().startswith("|"):
            if not _md_table_separator(lines[j]):
                for cell in _split_pipe_cells(lines[j]):
                    table_tokens.update(_word_keys(cell))
            j += 1
        if not table_tokens:
            out.append(line)
            i += 1
            continue
        changed = False
        # 1) Numeric/short heading line right above the table.
        k = len(out)
        while k > 0 and out[k - 1].strip() == "":
            k -= 1
        if k > 0:
            hm = re.match(r"^#{1,6}\s+(.*)$", out[k - 1].strip())
            if hm:
                htext = hm.group(1)
                htoks = _word_keys(htext)
                if (len(htoks) >= 2 and len(htext.split()) <= 6
                        and all(t in table_tokens for t in htoks)
                        and any(ch.isdigit() for ch in htext)):
                    del out[k - 1]
                    changed = True
        # 2) Contiguous short list block right above the table.
        k = len(out)
        while k > 0 and out[k - 1].strip() == "":
            k -= 1
        start = k
        while start > 0 and list_re.match(out[start - 1]):
            start -= 1
        if 3 <= k - start <= 8:
            block = out[start:k]
            tok_lists = [_word_keys(list_re.sub("", b.strip())) for b in block]
            dup = sum(
                1 for toks in tok_lists
                if toks and sum(1 for t in toks if t in table_tokens) / len(toks) >= 0.6
            )
            short = sum(1 for toks in tok_lists if len(toks) <= 5)
            if dup >= 0.6 * len(block) and short >= 0.6 * len(block):
                # Keep a non-duplicate title line as plain caption text so no
                # word from the PDF is lost; drop the duplicate fragment lines.
                kept = []
                for raw_line, toks in zip(block, tok_lists):
                    ratio = (sum(1 for t in toks if t in table_tokens) / len(toks)) if toks else 1.0
                    if ratio < 0.6 and any(w.isalpha() for w in toks):
                        plain = list_re.sub("", raw_line.strip())
                        plain = plain.replace("**", "").strip()
                        if plain:
                            kept.append(plain)
                del out[start:k]
                out.extend(kept)
                changed = True
        if changed:
            while out and out[-1].strip() == "":
                out.pop()
            if out:
                out.append("")
        out.extend(lines[i:j])
        i = j
    return "\n".join(out) + ("\n" if markdown.endswith("\n") else "")


def _vector_figure_rect(page):
    """Return a clip rect when a page holds a real vector figure.

    Signal: at least five curve or diagonal line drawing ops and a drawing
    cluster that is at least 80x60 pt and does not cover the whole page.
    """
    try:
        drawings = page.get_drawings() or []
    except Exception:
        return None
    ops = 0
    rects = []
    page_area = float(page.rect.width * page.rect.height)
    for d in drawings:
        for item in d.get("items") or []:
            op = item[0] if item else None
            if op == "c":
                ops += 1
            elif op == "l" and len(item) >= 3:
                p1, p2 = item[1], item[2]
                if abs(p2.x - p1.x) > 2 and abs(p2.y - p1.y) > 2:
                    ops += 1
        rect = d.get("rect")
        if rect is None:
            continue
        area = float(rect.width * rect.height)
        if rect.width >= 3 and rect.height >= 3 and (page_area <= 0 or area <= 0.7 * page_area):
            rects.append(rect)
    if ops < 5 or not rects:
        return None
    x0 = min(r.x0 for r in rects)
    y0 = min(r.y0 for r in rects)
    x1 = max(r.x1 for r in rects)
    y1 = max(r.y1 for r in rects)
    if (x1 - x0) < 80 or (y1 - y0) < 60:
        return None
    if page_area > 0 and (x1 - x0) * (y1 - y0) > 0.85 * page_area:
        return None
    try:
        import pymupdf
        return pymupdf.Rect(x0, y0, x1, y1)
    except Exception:
        return None


def render_vector_figures(markdown: str, pdf_path, out_dir=None, stem: str = "document"):
    """Render vector-figure page regions to PNG images and embed them.

    Pages with a strong vector-figure signal and no markdown image reference
    get a rendered clip image appended at the end of that page's markdown.
    Pages without the signal, and pages that already contain an image, stay
    byte-identical. Returns ``(markdown, images)`` where ``images`` maps the
    new file name to a PIL image.
    """
    if not markdown or not pdf_path:
        return markdown, {}
    try:
        import io
        import pymupdf
        with pymupdf.open(str(pdf_path)) as doc:
            parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
            out = []
            images = {}
            page = 1
            for part in parts:
                m = _PAGE_MARKER_FULL_RE.match(part.strip()) if part else None
                if m:
                    out.append(part)
                    page = int(m.group(1))
                    continue
                if not part.strip() or page < 1 or page > len(doc):
                    out.append(part)
                    continue
                if re.search(r"!\[[^\]]*\]\([^)]*\)", part):
                    out.append(part)
                    continue
                rect = _vector_figure_rect(doc[page - 1])
                if rect is None:
                    out.append(part)
                    continue
                try:
                    pix = doc[page - 1].get_pixmap(
                        clip=rect, matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                    img = PILImage.open(io.BytesIO(pix.tobytes("png")))
                    img.load()
                    img = img.copy()
                except Exception:
                    out.append(part)
                    continue
                name = f"{stem}_figure_p{page}.png"
                if out_dir is not None:
                    try:
                        from pathlib import Path
                        Path(out_dir).mkdir(parents=True, exist_ok=True)
                        img.save(Path(out_dir) / name)
                    except Exception:
                        pass
                images[name] = img
                out.append(part.rstrip("\n") + f"\n\n![Figure page {page}]({name})\n\n")
            return "".join(out), images
    except Exception:
        return markdown, {}


def _rebuild_coordinate_tables(markdown: str, pdf_path) -> str:
    """Rebuild borderless tables from PyMuPDF coordinate whitespace gaps.

    A table needs at least three consistent x-band columns and at least two
    consecutive y-band rows; existing markdown tables with the same tokens are
    left alone. Flat text matching the table cells is replaced by a markdown
    table. Pages with no sufficient coordinate signal stay unchanged.
    """
    if not markdown or not pdf_path:
        return markdown
    try:
        import pymupdf
        with pymupdf.open(str(pdf_path)) as doc:
            parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
            out = []
            page = 1
            for part in parts:
                m = _PAGE_MARKER_FULL_RE.match(part.strip()) if part else None
                if m:
                    out.append(part)
                    page = int(m.group(1))
                    continue
                if not part.strip() or page < 1 or page > len(doc):
                    out.append(part)
                    continue
                tables = _coordinate_tables_for_page(doc[page - 1])
                new_part = part
                for table in reversed(tables):
                    new_part = _apply_coordinate_table(new_part, table)
                out.append(new_part)
            return "".join(out)
    except Exception:
        return markdown


def _json_numbered_coords(json_data, page_no: int):
    coords = {}
    if not isinstance(json_data, dict):
        return coords

    def walk(node, page_hint=None):
        if not isinstance(node, dict):
            return
        try:
            pno = int(node.get("page number", page_hint or 1))
        except (TypeError, ValueError):
            pno = page_hint or 1
        content = str(node.get("content") or "").strip()
        if pno == page_no and content:
            first = content.splitlines()[0].strip()
            m = re.match(r"^(\d+)[.)]\s+\S", first)
            if m:
                bbox = _node_bbox(node)
                if bbox[3] or bbox[1]:
                    # Engine JSON y grows upward (larger top = earlier line).
                    coords.setdefault(int(m.group(1)), -bbox[1])
        for kid in node.get("kids") or []:
            walk(kid, pno)
        for item in node.get("list items") or []:
            walk(item, pno)
        for row in node.get("rows") or []:
            for cell in row.get("cells") or []:
                walk(cell, pno)

    walk(json_data)
    return coords


def _pdf_numbered_coords(pdf_path, page_no: int):
    coords = {}
    try:
        import pymupdf
        with pymupdf.open(str(pdf_path)) as doc:
            if page_no < 1 or page_no > len(doc):
                return coords
            data = doc[page_no - 1].get_text("dict") or {}
            for block in data.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    text = "".join(s.get("text") or "" for s in line.get("spans", [])).strip()
                    m = re.match(r"^(\d+)[.)]\s+\S", text)
                    if m:
                        coords.setdefault(int(m.group(1)), float(line["bbox"][1]))
    except Exception:
        return {}
    return coords


def _reorder_numbered_paragraphs(markdown: str, json_data=None, pdf_path=None) -> str:
    """Reorder out-of-order numbered paragraphs when coordinate signal is clear.

    Coordinates come from engine JSON nodes when present, otherwise from the
    PDF text layer. A page is reordered only when at least three numbered
    paragraph blocks are present, every one maps to a unique y coordinate, the
    geometry-only order is strictly increasing by number, and the markdown
    order differs. Insufficient signal leaves the text unchanged.
    """
    if not markdown or (json_data is None and not pdf_path):
        return markdown
    try:
        parts = _PAGE_MARKER_SPLIT_RE.split(markdown or "")
        out = []
        page = 1
        for part in parts:
            m = _PAGE_MARKER_FULL_RE.match(part.strip()) if part else None
            if m:
                out.append(part)
                page = int(m.group(1))
                continue
            if not part.strip():
                out.append(part)
                continue
            coords = _json_numbered_coords(json_data, page)
            if not coords and pdf_path:
                coords = _pdf_numbered_coords(pdf_path, page)
            if len(coords) < 3:
                out.append(part)
                continue
            lines = part.splitlines(keepends=True)
            blocks = []
            i = 0
            while i < len(lines):
                if not lines[i].strip():
                    i += 1
                    continue
                start = i
                while i < len(lines) and lines[i].strip():
                    i += 1
                end = i - 1
                first = lines[start].strip()
                nm = re.match(r"^(\d+)[.)]\s+\S", first)
                if nm and not first.startswith(("|", "#", "- ", "* ", "+ ", "```")):
                    num = int(nm.group(1))
                    if num in coords:
                        blocks.append({"start": start, "end": end, "num": num,
                                       "y": coords[num],
                                       "raw": "".join(lines[start:end + 1])})
            if len(blocks) < 3:
                out.append(part)
                continue
            by_y = sorted(blocks, key=lambda b: b["y"])
            nums_by_y = [b["num"] for b in by_y]
            if any(nums_by_y[k] >= nums_by_y[k + 1] for k in range(len(nums_by_y) - 1)):
                out.append(part)
                continue
            if [b["num"] for b in blocks] == nums_by_y:
                out.append(part)
                continue
            new_lines = list(lines)
            for slot, src in zip(blocks, by_y):
                old = lines[slot["start"]:slot["end"] + 1]
                new_chunk = src["raw"].splitlines(keepends=True)
                new_lines[slot["start"]:slot["end"] + 1] = new_chunk
                # Adjust following slot spans if line counts differ.
                delta = len(new_chunk) - len(old)
                if delta:
                    for later in blocks:
                        if later["start"] > slot["start"]:
                            later["start"] += delta
                            later["end"] += delta
            out.append("".join(new_lines))
        return "".join(out)
    except Exception:
        return markdown


def postprocess_opendataloader_markdown(markdown: str, json_data=None, pdf_path=None) -> str:
    """Clean up OpenDataLoader markdown without removing real content.

    * Repair lists from the engine JSON when json_data is given: normalize
      markers (bullets to "- ", numbers keep their value), infer nesting from
      the JSON x-indent and list-item tree, rejoin item bodies that the engine
      split into paragraphs, keep code blocks and definition-style lists.
    * Compose Vietnamese to NFC and expand presentation ligatures.
    * Remove repeated headers/footers and page numbers by repetition and line
      position.
    * Join soft line breaks in normal paragraphs (keep_line_breaks=True), undo
      line-end hyphenation (Vietnamese syllable rule) and rejoin paragraphs
      split across pages or columns.
    * Normalize spaces around punctuation, curly quotes and em dashes.
    * Remove empty tables that the engine writes for chart labels.
    * Convert one-column code tables with <br> tags to fenced code blocks.
    * Promote standalone Vietnamese headings (Chương/Mục/Điều/1.1.1) and set
      their levels (Chương ##, Mục ###, Điều ####).
    * Move a numbered subsection heading that sits at the end of a paragraph
      to its own heading line (e.g. "5.4. Case Studies").
    * Normalize heading levels: title #, sections ##, subsections ###.
    * Demote the arXiv stamp from a heading to plain text.
    * Remove the list bullet in front of figure/table/algorithm captions and
      table-of-contents lines.
    * Clean HTML entities, leaked <br> tags, malformed bold markers and
      Wingdings checkbox glyphs.
    * Demote repeated diagram labels and prose tables, and drop duplicate
      text/table blocks on the same page.
    * Align garbled word casing with the PDF text layer when pdf_path is given.
    """
    if not markdown:
        return markdown
    global _DOC_HYPHEN_COMPOUNDS
    _DOC_HYPHEN_COMPOUNDS = {
        m.group(0).lower() for m in re.finditer(r"[A-Za-z]+-[A-Za-z]+", markdown)
    }
    trailing_newline = "\n" if markdown.endswith("\n") else ""
    text = _normalize_ligatures_and_unicode(markdown)
    text = _unwrap_non_code_fences(text)
    text = _repair_collapsed_md_tables(text)
    # Absorb tab-aligned table headers before paragraph rejoining eats the
    # tabs that mark the column split.
    text = _absorb_tab_table_header(text)
    text = _code_table_to_fence(text)
    text = _EMPTY_MD_TABLE_RE.sub("", text)
    text = _clean_inline_formatting(text)
    text = _clean_orphan_pipes(text)
    if json_data is not None:
        text = _repair_opendataloader_lists(text, json_data)
        # The list renderer can re-emit bold markers coming from engine JSON.
        text = _clean_inline_formatting(text)
        text = _clean_orphan_pipes(text)
    text = _strip_repeated_headers_footers(text)
    text = _rejoin_soft_wrapped_paragraphs(text)
    text = _rejoin_continuation_paragraphs(text)
    text = _normalize_vietnamese_punctuation(text)
    text = _promote_vietnamese_headings(text)
    text = _INLINE_SUBSECTION_RE.sub(
        lambda m: f"{m.group('body')}\n\n### {m.group('num')} {m.group('title')}",
        text,
    )
    text = _normalize_headings(text)
    if pdf_path:
        text = _repair_headings_with_pdf(text, pdf_path)
    text = _dedupe_headings(text)
    text = _clean_toc_list_markers(text)
    text = _absorb_tab_table_header(text)
    text = _normalize_markdown_tables(text)
    text = _repair_sparse_markdown_tables(text)
    text = _clean_table_lead_fragments(text)
    text = _demote_prose_tables(text)
    if pdf_path:
        text = _rebuild_coordinate_tables(text, pdf_path)
        text = _demote_word_cut_tables(text, pdf_path)
    if json_data is not None or pdf_path:
        text = _reorder_numbered_paragraphs(text, json_data=json_data, pdf_path=pdf_path)
    text = _drop_duplicate_blocks(text)
    if pdf_path:
        text = _align_case_with_pdf(text, pdf_path)
    # Tidy whitespace that the removals can leave behind.
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")
    return text + trailing_newline
