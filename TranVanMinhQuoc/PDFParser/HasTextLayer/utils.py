import hashlib
import re
import unicodedata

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
    r"^(\s*)- (Figure \d+:|FIGURE \d+:|Table \d+:|TABLE \d+:|Algorithm \d+:)"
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
    """Turn single-column tables that hold code with <br> into fenced blocks."""

    def _repl(match: re.Match) -> str:
        cell = match.group(1)
        if "<br" not in cell.lower():
            return match.group(0)
        code = re.sub(r"<br\s*/?>", "\n", cell, flags=re.IGNORECASE)
        code = code.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        code = code.replace("&quot;", '"').replace("&#39;", "'")
        code_lines = [line.strip() for line in code.splitlines()]
        code = "\n".join(line for line in code_lines if line)
        if not code:
            return ""
        return f"```{_guess_code_language(code)}\n{code}\n```"

    return _ONE_COL_MD_TABLE_RE.sub(_repl, markdown)


def _normalize_headings(markdown: str) -> str:
    """Make heading levels follow section numbers and demote arXiv metadata.

    Title -> #, "1. Introduction" -> ##, "3.1. ..." -> ###, "3.1.1. ..." -> ####.
    Unnumbered headings after the title (for example "References") -> ##.
    The arXiv margin stamp is not a heading and becomes plain text.
    """
    out = []
    seen_heading = False
    for line in markdown.splitlines():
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
        numbered = re.match(r"^(\d+(?:\.\d+)*)\.?\s+\S", text)
        if numbered:
            level = min(6, 2 + numbered.group(1).count("."))
        else:
            level = 1 if not seen_heading else 2
        seen_heading = True
        out.append("#" * level + " " + text)
    return "\n".join(out)


def postprocess_opendataloader_markdown(markdown: str) -> str:
    """Clean up OpenDataLoader markdown without removing real content.

    * Remove empty tables that the engine writes for chart labels.
    * Convert one-column code tables with <br> tags to fenced code blocks.
    * Move a numbered subsection heading that sits at the end of a paragraph
      to its own heading line (e.g. "5.4. Case Studies").
    * Normalize heading levels: title #, sections ##, subsections ###.
    * Demote the arXiv stamp from a heading to plain text.
    * Remove the list bullet in front of figure/table/algorithm captions.
    """
    if not markdown:
        return markdown
    trailing_newline = "\n" if markdown.endswith("\n") else ""
    text = _code_table_to_fence(markdown)
    text = _EMPTY_MD_TABLE_RE.sub("", text)
    text = _INLINE_SUBSECTION_RE.sub(
        lambda m: f"{m.group('body')}\n\n### {m.group('num')} {m.group('title')}",
        text,
    )
    text = _normalize_headings(text)
    # Tidy whitespace that the removals can leave behind.
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")
    return text + trailing_newline
