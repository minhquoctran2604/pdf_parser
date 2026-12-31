#!/usr/bin/env python3
"""Automatic scoring for the pdf_parser Golden Test Suite (round 1).

Metrics
-------
* NID        Normalised Levenshtein similarity on word tokens (reading order).
* MHS        Heading F1: a heading matches when text AND level (``#`` count)
             match, in order.
* List       List exact-level F1: a list item matches when text AND nesting
             level match, in order.
* TEDS       Tree-Edit-Distance Similarity between table trees parsed from
             Markdown pipe tables or HTML ``<table>`` (colspan/rowspan aware).
* TEDS-Struct  Same tree edit distance but cell text is ignored (structure only).
* LaTeX      Fraction of extracted ``$...$`` / ``$$...$$`` / ``\\(...\\)`` /
             ``\\[...\\]`` expressions accepted by KaTeX (real parser via the
             ``katex`` CLI / npx).  If KaTeX is unavailable, a balanced-brace
             fallback is used and the limitation is reported.
* Images     Mechanical image reference recall / precision (GT refs vs output
             refs, optional alias map) plus chart axis-label leakage into body
             text.

This module only measures.  It does not parse PDFs and does not change any
parse logic.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import unquote

# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[\w\u00C0-\u1EF9]+", re.UNICODE)
_IMAGE_RE = re.compile(
    r"!\[([^\]]*)\]\(\s*(?:<([^>]+)>|([^)\s]+))(?:\s+\"[^\"]*\")?\s*\)"
)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def normalize_text(text: str) -> str:
    """Normalise markdown text for comparison (NFC, lower, no markup)."""
    text = nfc(text)
    text = _COMMENT_RE.sub(" ", text)
    text = _IMAGE_RE.sub(" ", text)
    # table delimiter rows
    text = re.sub(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", " ", text, flags=re.M)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("|", " ")
    text = re.sub(r"[#>*_`~\\]+", " ", text)
    text = text.lower()
    text = _WS_RE.sub(" ", text).strip()
    return text


def word_tokens(text: str) -> List[str]:
    return _WORD_RE.findall(normalize_text(text))


def levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Classic Wagner-Fischer edit distance (substitution cost 1)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        cur = [i]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def nid(pred: str, gt: str) -> float:
    """Normalised indel distance on word tokens: 1 - lev / max(len)."""
    pa, pb = word_tokens(pred), word_tokens(gt)
    if not pa and not pb:
        return 1.0
    if not pa or not pb:
        return 0.0
    return max(0.0, 1.0 - levenshtein(pa, pb) / max(len(pa), len(pb)))


def _lcs_matches(seq_a: List[Any], seq_b: List[Any]) -> int:
    """Length of the longest common subsequence of two item sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 0
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        a = seq_a[i - 1]
        for j in range(1, m + 1):
            if a == seq_b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[m]


def _f1(matched: int, n_pred: int, n_gt: int) -> Tuple[float, float, float]:
    precision = matched / n_pred if n_pred else (1.0 if n_gt == 0 else 0.0)
    recall = matched / n_gt if n_gt else (1.0 if n_pred == 0 else 0.0)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


# --------------------------------------------------------------------------- #
# Fenced-code aware line iterator
# --------------------------------------------------------------------------- #
def _non_fence_lines(markdown: str) -> Iterable[str]:
    in_fence = False
    for line in (markdown or "").splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            yield line


# --------------------------------------------------------------------------- #
# Headings / MHS
# --------------------------------------------------------------------------- #
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")


def extract_headings(markdown: str) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for line in _non_fence_lines(markdown):
        m = _HEADING_RE.match(line)
        if m:
            text = normalize_text(m.group(2))
            if text:
                out.append((len(m.group(1)), text))
    return out


def score_mhs(pred_md: str, gt_md: str) -> Dict[str, Any]:
    pred = extract_headings(pred_md)
    gt = extract_headings(gt_md)
    matched = _lcs_matches(pred, gt)
    precision, recall, f1 = _f1(matched, len(pred), len(gt))
    if not pred and not gt:
        f1 = 1.0
    return {
        "gt": len(gt),
        "pred": len(pred),
        "matched": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# --------------------------------------------------------------------------- #
# Lists / sublists
# --------------------------------------------------------------------------- #
_BULLET = r"[-*+•◦▪▫■□–—]"
_LIST_RE = re.compile(
    rf"^(\s*)((?:{_BULLET}|\d+(?:\.\d+)*[.)]|[a-zA-ZđĐ][.)]|[IVXLCivxlc]+[.)]))\s+(.*)$"
)


def _indent_width(prefix: str) -> int:
    return len(prefix.replace("\t", "    "))


def extract_list_items(markdown: str) -> List[Tuple[int, str]]:
    """Return [(level, normalised_text)] with level from indentation nesting."""
    items: List[Tuple[int, str]] = []
    stack: List[int] = []
    last: Optional[List[Any]] = None
    for line in _non_fence_lines(markdown):
        if not line.strip():
            last = None
            continue
        m = _LIST_RE.match(line)
        if not m:
            # continuation line of a multi-line item
            if last is not None and line[:1].isspace():
                indent = _indent_width(line[: len(line) - len(line.lstrip())])
                if indent > last[2] and not line.lstrip().startswith(("#", "|", "!", "<")):
                    last[1] = last[1] + " " + normalize_text(line)
                    items[-1] = (last[0], last[1])
                    continue
            last = None
            if not line[:1].isspace():
                stack = []
            continue
        indent = _indent_width(m.group(1))
        while stack and indent < stack[-1]:
            stack.pop()
        if not stack or indent > stack[-1]:
            stack.append(indent)
        level = len(stack) - 1
        text = normalize_text(m.group(3))
        if text:
            items.append((level, text))
            last = [level, text, indent]
        else:
            last = None
    return items


def score_lists(pred_md: str, gt_md: str) -> Dict[str, Any]:
    pred = extract_list_items(pred_md)
    gt = extract_list_items(gt_md)
    matched = _lcs_matches(pred, gt)
    precision, recall, f1 = _f1(matched, len(pred), len(gt))
    if not pred and not gt:
        f1 = 1.0
    return {
        "gt": len(gt),
        "pred": len(pred),
        "matched": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# --------------------------------------------------------------------------- #
# Tables: markdown/HTML -> table tree -> TEDS / TEDS-Struct
# --------------------------------------------------------------------------- #
Node = Dict[str, Any]


def _node(tag: str, text: str = "", colspan: int = 1, rowspan: int = 1,
          children: Optional[List[Node]] = None) -> Node:
    return {
        "tag": tag,
        "text": text,
        "colspan": max(1, int(colspan or 1)),
        "rowspan": max(1, int(rowspan or 1)),
        "children": children or [],
    }


def _clean_cell(text: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", text or "", flags=re.I)
    text = re.sub(r"\\(?:\||_)", " ", text)
    return _WS_RE.sub(" ", normalize_text(text)).strip()


class _TableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: List[Node] = []
        self.stack: List[Node] = []
        self.cell_text: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if tag == "table":
            node = _node("table")
            self.tables.append(node)
            self.stack.append(node)
            return
        if not self.stack:
            return
        if tag == "tr":
            node = _node("tr")
            self.stack[-1]["children"].append(node)
            self.stack.append(node)
        elif tag in ("td", "th"):
            attr = dict(attrs)
            try:
                colspan = int(attr.get("colspan") or 1)
            except ValueError:
                colspan = 1
            try:
                rowspan = int(attr.get("rowspan") or 1)
            except ValueError:
                rowspan = 1
            node = _node("td", colspan=colspan, rowspan=rowspan)
            self.stack[-1]["children"].append(node)
            self.stack.append(node)
            self.cell_text.append("")
        elif tag == "br" and self.stack[-1]["tag"] == "td":
            self.cell_text[-1] += " "

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() == "br" and self.stack and self.stack[-1]["tag"] == "td":
            self.cell_text[-1] += " "
        else:
            self.handle_starttag(tag, attrs)
            if tag.lower() not in ("br", "img", "hr"):
                self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self.stack and self.stack[-1]["tag"] == "td":
            self.cell_text[-1] += data

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "table" and self.stack and self.stack[-1]["tag"] == "table":
            self.stack.pop()
        elif tag == "tr" and self.stack and self.stack[-1]["tag"] == "tr":
            self.stack.pop()
        elif tag in ("td", "th") and self.stack and self.stack[-1]["tag"] == "td":
            node = self.stack.pop()
            text = self.cell_text.pop() if self.cell_text else ""
            node["text"] = text
        elif tag == "br" and self.stack and self.stack[-1]["tag"] == "td":
            self.cell_text[-1] += " "


def _finalize_cell_text(node: Node) -> Node:
    """Normalise raw cell text (after HTML entity decoding) once."""
    if node["tag"] == "td":
        node["text"] = _clean_cell(node.get("text", ""))
    for child in node["children"]:
        _finalize_cell_text(child)
    return node


def _parse_html_tables(markdown: str) -> List[Node]:
    tables: List[Node] = []
    for m in re.finditer(r"<table\b[^>]*>.*?</table>", markdown or "", flags=re.I | re.S):
        parser = _TableHTMLParser()
        try:
            parser.feed(m.group(0))
            parser.close()
        except Exception:
            continue
        for table in parser.tables:
            _finalize_cell_text(table)
            tables.append(table)
    return tables


_DELIM_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _split_md_row(line: str) -> List[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    cells: List[str] = []
    buf: List[str] = []
    i = 0
    while i < len(row):
        ch = row[i]
        if ch == "\\" and i + 1 < len(row) and row[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def _md_table_tree(rows: List[List[str]]) -> Node:
    tr_nodes = []
    for row in rows:
        cells = [_node("td", text=_clean_cell(c)) for c in row]
        tr_nodes.append(_node("tr", children=cells))
    return _node("table", children=tr_nodes)


def _parse_md_tables(markdown: str) -> List[Node]:
    lines = (markdown or "").splitlines()
    tables: List[Node] = []
    i = 0
    while i < len(lines) - 1:
        line = lines[i]
        nxt = lines[i + 1]
        if "|" in line and _DELIM_RE.match(nxt) and "|" in nxt:
            rows = [_split_md_row(line)]
            i += 2
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                if _DELIM_RE.match(lines[i]):
                    i += 1
                    continue
                rows.append(_split_md_row(lines[i]))
                i += 1
            ncols = max(len(r) for r in rows)
            rows = [r + [""] * (ncols - len(r)) for r in rows]
            tables.append(_md_table_tree(rows))
        else:
            i += 1
    return tables


def extract_tables(markdown: str) -> List[Node]:
    """Extract HTML tables and GFM pipe tables, in document order."""
    markdown = markdown or ""
    html_spans: List[Tuple[int, str, Node]] = []
    for m in re.finditer(r"<table\b[^>]*>.*?</table>", markdown, flags=re.I | re.S):
        for table in _parse_html_tables(m.group(0)):
            html_spans.append((m.start(), "html", table))
    # Remove HTML tables before scanning for pipe tables.
    cleaned = re.sub(r"<table\b[^>]*>.*?</table>", "\n", markdown, flags=re.I | re.S)
    md_tables = _parse_md_tables(cleaned)
    tables = [t for _, _, t in sorted(html_spans, key=lambda x: x[0])] + md_tables
    return tables


# ---- Zhang-Shasha tree edit distance --------------------------------------- #
def _postorder(root: Node) -> List[Node]:
    order: List[Node] = []

    def visit(node: Node) -> None:
        for child in node["children"]:
            visit(child)
        order.append(node)

    visit(root)
    return order


def _index_tree(root: Node) -> Tuple[List[Node], List[int], List[int], Dict[int, int]]:
    nodes = _postorder(root)
    n = len(nodes)
    idx = {id(node): i + 1 for i, node in enumerate(nodes)}
    leftmost = [0] * (n + 1)
    for i, node in enumerate(nodes, start=1):
        if not node["children"]:
            leftmost[i] = i
        else:
            leftmost[i] = leftmost[idx[id(node["children"][0])]]
    keyroots: List[int] = []
    seen: set[int] = set()
    for i in range(n, 0, -1):
        if leftmost[i] not in seen:
            seen.add(leftmost[i])
            keyroots.append(i)
    keyroots.sort()
    return nodes, leftmost, keyroots, idx


def tree_edit_distance(
    tree_a: Node,
    tree_b: Node,
    label_fn: Optional[Callable[[Node], Any]] = None,
) -> int:
    """Ordered tree edit distance (Zhang-Shasha), unit insertion/deletion/relabel."""
    if label_fn is None:
        label_fn = _default_label
    nodes_a, l_a, kr_a, _ = _index_tree(tree_a)
    nodes_b, l_b, kr_b, _ = _index_tree(tree_b)
    n, m = len(nodes_a), len(nodes_b)
    td = [[0] * (m + 1) for _ in range(n + 1)]
    fd = [[0] * (m + 1) for _ in range(n + 1)]
    for i in kr_a:
        for j in kr_b:
            li, lj = l_a[i], l_b[j]
            fd[li - 1][lj - 1] = 0
            for di in range(li, i + 1):
                fd[di][lj - 1] = fd[di - 1][lj - 1] + 1
            for dj in range(lj, j + 1):
                fd[li - 1][dj] = fd[li - 1][dj - 1] + 1
            for di in range(li, i + 1):
                for dj in range(lj, j + 1):
                    if l_a[di] == li and l_b[dj] == lj:
                        cost = 0 if label_fn(nodes_a[di - 1]) == label_fn(nodes_b[dj - 1]) else 1
                        val = min(
                            fd[di - 1][dj - 1] + cost,
                            fd[di - 1][dj] + 1,
                            fd[di][dj - 1] + 1,
                        )
                        fd[di][dj] = val
                        td[di][dj] = val
                    else:
                        val = min(
                            fd[di - 1][dj] + 1,
                            fd[di][dj - 1] + 1,
                            fd[l_a[di] - 1][l_b[dj] - 1] + td[di][dj],
                        )
                        fd[di][dj] = val
    return td[n][m]


def _default_label(node: Node) -> Any:
    if node["tag"] == "td":
        return ("td", node["colspan"], node["rowspan"], node["text"])
    return (node["tag"],)


def _struct_label(node: Node) -> Any:
    if node["tag"] == "td":
        return ("td", node["colspan"], node["rowspan"])
    return (node["tag"],)


def teds(pred_table: Node, gt_table: Node, structural: bool = False) -> float:
    """TEDS (or TEDS-Struct) in [0, 1]."""
    n_pred, n_gt = len(_postorder(pred_table)), len(_postorder(gt_table))
    if n_pred == 0 and n_gt == 0:
        return 1.0
    dist = tree_edit_distance(
        pred_table, gt_table, _struct_label if structural else _default_label
    )
    return max(0.0, 1.0 - dist / max(n_pred, n_gt))


def score_tables(pred_md: str, gt_md: str) -> Dict[str, Any]:
    pred_tables = extract_tables(pred_md)
    gt_tables = extract_tables(gt_md)
    used: set[int] = set()
    rows: List[Dict[str, Any]] = []
    for gt in gt_tables:
        best_idx, best = -1, 0.0
        for idx, pred in enumerate(pred_tables):
            if idx in used:
                continue
            val = teds(pred, gt)
            if val > best:
                best_idx, best = idx, val
        if best_idx >= 0:
            used.add(best_idx)
            pred = pred_tables[best_idx]
            rows.append({
                "teds": best,
                "teds_struct": teds(pred, gt, structural=True),
                "matched": True,
            })
        else:
            rows.append({"teds": 0.0, "teds_struct": 0.0, "matched": False})
    mean_teds = sum(r["teds"] for r in rows) / len(rows) if rows else 1.0
    mean_struct = sum(r["teds_struct"] for r in rows) / len(rows) if rows else 1.0
    return {
        "gt": len(gt_tables),
        "pred": len(pred_tables),
        "extra": max(0, len(pred_tables) - len(gt_tables)),
        "teds": mean_teds,
        "teds_struct": mean_struct,
        "tables": rows,
    }


# --------------------------------------------------------------------------- #
# LaTeX extraction + validation
# --------------------------------------------------------------------------- #
_BLOCK_LATEX_RE = re.compile(
    r"\$\$(.+?)\$\$"                      # $$...$$
    r"|\\\[(.+?)\\\]"                     # \[...\]
    r"|\\begin\{(equation\*?|align\*?|gather\*?|multline\*?)\}(.*?)\\end\{\3\}",
    re.DOTALL,
)
_INLINE_LATEX_RE = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)|\\\((.+?)\\\)")


def extract_latex(markdown: str) -> List[Tuple[str, str]]:
    """Return [(mode, expression)] with mode 'block' or 'inline'."""
    text = re.sub(r"```.*?```", " ", markdown or "", flags=re.S)
    found: List[Tuple[int, str, str]] = []

    def _blank(match: re.Match) -> str:
        if match.group(1) is not None:
            expr = match.group(1)
        elif match.group(2) is not None:
            expr = match.group(2)
        else:
            env, body = match.group(3), match.group(4)
            expr = f"\\begin{{{env}}}{body}\\end{{{env}}}"
        found.append((match.start(), "block", expr.strip()))
        return " " * (match.end() - match.start())

    text = _BLOCK_LATEX_RE.sub(_blank, text)

    def _inline(match: re.Match) -> str:
        expr = match.group(1) if match.group(1) is not None else match.group(2)
        found.append((match.start(), "inline", expr.strip()))
        return " " * (match.end() - match.start())

    _INLINE_LATEX_RE.sub(_inline, text)
    found.sort(key=lambda item: item[0])
    return [(mode, expr) for _, mode, expr in found]


def brace_check(expr: str) -> bool:
    """Balanced braces + matched \\begin/\\end fallback validator."""
    depth = 0
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    if depth != 0:
        return False
    begins = re.findall(r"\\begin\{([^}]+)\}", expr)
    ends = re.findall(r"\\end\{([^}]+)\}", expr)
    return begins == ends


_KATEX_METHOD: Optional[str] = None


def katex_method() -> Optional[str]:
    """Detect a real KaTeX CLI (katex binary or npx katex)."""
    global _KATEX_METHOD
    if _KATEX_METHOD is not None:
        return _KATEX_METHOD or None
    binary = shutil.which("katex")
    if binary:
        _KATEX_METHOD = f"katex-cli:{binary}"
        return _KATEX_METHOD
    npx = shutil.which("npx")
    if npx:
        try:
            proc = subprocess.run(
                [npx, "--yes", "katex", "--version"],
                capture_output=True, text=True, timeout=90, check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                _KATEX_METHOD = f"katex-cli-npx:{proc.stdout.strip().splitlines()[-1]}"
                return _KATEX_METHOD
        except Exception:
            pass
    _KATEX_METHOD = ""
    return None


def katex_valid(expr: str, timeout: int = 60) -> bool:
    binary = shutil.which("katex")
    cmd = [binary] if binary else [shutil.which("npx") or "npx", "--yes", "katex"]
    try:
        proc = subprocess.run(
            cmd, input=expr, capture_output=True, text=True, timeout=timeout, check=False
        )
    except Exception:
        return False
    if proc.returncode != 0:
        return False
    return "ParseError" not in (proc.stderr or "")


def validate_latex(expressions: List[str], method: str = "auto") -> Dict[str, Any]:
    """Validate expressions with KaTeX if possible, else brace fallback."""
    used = method
    if method == "auto":
        used = "katex" if katex_method() else "brace-fallback"
    results: List[Dict[str, Any]] = []
    for expr in expressions:
        if used == "brace":
            ok = brace_check(expr)
        elif used == "katex" or used == "auto":
            ok = katex_valid(expr)
        else:
            ok = brace_check(expr)
            used = "brace-fallback"
        results.append({"expr": expr, "valid": bool(ok)})
    total = len(results)
    valid = sum(1 for r in results if r["valid"])
    if used == "auto":
        used = "katex" if katex_method() else "brace-fallback"
    limitation = (
        "balanced-brace check only (KaTeX not available); does not prove "
        "LaTeX semantics"
        if used != "katex" else ""
    )
    return {
        "method": used,
        "total": total,
        "valid": valid,
        "rate": (valid / total) if total else 1.0,
        "limitation": limitation,
        "items": results,
    }


def score_latex(pred_md: str, gt_md: str, method: str = "auto") -> Dict[str, Any]:
    gt_exprs = extract_latex(gt_md)
    pred_exprs = extract_latex(pred_md)
    gt_expr_strings = [expr for _, expr in gt_exprs]
    pred_expr_strings = [expr for _, expr in pred_exprs]
    # Valid rate on predicted formulas (GT formula presence is reported separately).
    validation = validate_latex(pred_expr_strings, method=method)
    matched = _lcs_matches(pred_expr_strings, gt_expr_strings)
    validation.update({
        "gt": len(gt_expr_strings),
        "pred": len(pred_expr_strings),
        "matched": matched,
        "recall": matched / len(gt_expr_strings) if gt_expr_strings else 1.0,
    })
    return validation


# --------------------------------------------------------------------------- #
# Images + leakage
# --------------------------------------------------------------------------- #
def extract_image_refs(markdown: str) -> List[Dict[str, str]]:
    refs: List[Dict[str, str]] = []
    for m in _IMAGE_RE.finditer(markdown or ""):
        alt = _WS_RE.sub(" ", nfc(m.group(1))).strip()
        raw_ref = m.group(2) or m.group(3) or ""
        ref = unquote(raw_ref).replace("\\", "/").rstrip("/").split("/")[-1]
        refs.append({"alt": alt, "ref": ref})
    return refs


def score_images(
    pred_md: str,
    gt_md: str,
    aliases: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Mechanical recall/precision on image references (file basenames)."""
    aliases = {k.lower(): v.lower() for k, v in (aliases or {}).items()}
    pred_refs = extract_image_refs(pred_md)
    gt_refs = extract_image_refs(gt_md)

    def canon(ref: str) -> str:
        low = ref.lower()
        return aliases.get(low, low)

    pred = [canon(r["ref"]) for r in pred_refs]
    gt = [canon(r["ref"]) for r in gt_refs]
    matched = _lcs_matches(sorted(pred), sorted(gt))
    recall = matched / len(gt) if gt else (1.0 if not pred else 0.0)
    precision = matched / len(pred) if pred else (1.0 if not gt else 0.0)
    return {
        "gt": len(gt),
        "pred": len(pred),
        "matched": matched,
        "recall": recall,
        "precision": precision,
        "pred_refs": pred,
        "gt_refs": gt,
    }


def check_axis_leakage(pred_md: str, axis_labels: Sequence[str]) -> Dict[str, Any]:
    """Count chart axis labels that leak into non-image body text."""
    body_lines = [
        line for line in (pred_md or "").splitlines()
        if not _IMAGE_RE.search(line)
    ]
    body = nfc("\n".join(body_lines)).lower()
    labels = [nfc(label).lower() for label in axis_labels if label and label.strip()]
    leaked = [label for label in labels if label in body]
    return {
        "labels": len(labels),
        "leaked": len(leaked),
        "leaked_labels": leaked,
        "zero_leakage": len(leaked) == 0,
    }


# --------------------------------------------------------------------------- #
# Case + suite scoring
# --------------------------------------------------------------------------- #
def evaluate_case(pred_md: str, gt_md: str, case: Dict[str, Any], method: str = "auto") -> Dict[str, Any]:
    result: Dict[str, Any] = {"case_id": case.get("case_id")}
    result["nid"] = nid(pred_md, gt_md)
    result["mhs"] = score_mhs(pred_md, gt_md)
    result["list"] = score_lists(pred_md, gt_md)
    result["tables"] = score_tables(pred_md, gt_md)
    result["table_group"] = case.get("table_group")
    result["latex"] = score_latex(pred_md, gt_md, method=method)
    result["images"] = score_images(pred_md, gt_md, case.get("image_aliases"))
    result["leakage"] = check_axis_leakage(pred_md, case.get("axis_labels", []))
    return result


THRESHOLDS = {
    "NID": 0.95,
    "MHS": 0.85,
    "List exact-level": 0.90,
    "TEDS simple tables": 0.90,
    "TEDS merged/multi-page tables": 0.82,
    "LaTeX valid": 0.98,
    "Image recall": 0.95,
}


def aggregate(results: List[Dict[str, Any]], cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_id = {r["case_id"]: r for r in results}
    meta = {c.get("case_id"): c for c in cases}

    def case_ids(pred: Callable[[Dict[str, Any]], bool]) -> List[str]:
        return [cid for cid in by_id if pred(by_id[cid])]

    nid_vals = [r["nid"] for r in results]
    mhs_ids = [r["case_id"] for r in results if r["mhs"]["gt"] > 0]
    list_ids = [r["case_id"] for r in results if r["list"]["gt"] > 0]
    simple_ids = [cid for cid in by_id if meta.get(cid, {}).get("table_group") == "simple"]
    merged_ids = [cid for cid in by_id if meta.get(cid, {}).get("table_group") in ("merged", "multipage")]
    latex_ids = [r["case_id"] for r in results if r["latex"]["gt"] > 0]
    image_ids = [
        r["case_id"] for r in results
        if r["images"]["gt"] > 0 or r["leakage"]["labels"] > 0
    ]

    def mean(values: List[float]) -> float:
        return sum(values) / len(values) if values else 1.0

    def group_teds(ids: List[str], key: str) -> float:
        vals = []
        for cid in ids:
            vals.append(sum(t[key] for t in by_id[cid]["tables"]["tables"]) /
                        max(1, len(by_id[cid]["tables"]["tables"])))
        return mean(vals)

    latex_total = sum(by_id[cid]["latex"]["total"] for cid in latex_ids)
    latex_valid = sum(by_id[cid]["latex"]["valid"] for cid in latex_ids)
    img_gt = sum(by_id[cid]["images"]["gt"] for cid in image_ids)
    img_pred = sum(by_id[cid]["images"]["pred"] for cid in image_ids)
    img_matched = sum(by_id[cid]["images"]["matched"] for cid in image_ids)
    leaked = sum(by_id[cid]["leakage"]["leaked"] for cid in image_ids)

    metrics = {
        "NID": {"value": mean(nid_vals), "n": len(nid_vals), "cases": nid_vals},
        "MHS": {
            "value": mean([by_id[c]["mhs"]["f1"] for c in mhs_ids]),
            "n": len(mhs_ids), "cases": mhs_ids,
        },
        "List exact-level": {
            "value": mean([by_id[c]["list"]["f1"] for c in list_ids]),
            "n": len(list_ids), "cases": list_ids,
        },
        "TEDS simple tables": {
            "value": group_teds(simple_ids, "teds"),
            "teds_struct": group_teds(simple_ids, "teds_struct"),
            "n": len(simple_ids), "cases": simple_ids,
        },
        "TEDS merged/multi-page tables": {
            "value": group_teds(merged_ids, "teds"),
            "teds_struct": group_teds(merged_ids, "teds_struct"),
            "n": len(merged_ids), "cases": merged_ids,
        },
        "LaTeX valid": {
            "value": (latex_valid / latex_total) if latex_total else 1.0,
            "valid": latex_valid, "total": latex_total,
            "n": len(latex_ids), "cases": latex_ids,
        },
        "Image recall": {
            "value": (img_matched / img_gt) if img_gt else 1.0,
            "precision": (img_matched / img_pred) if img_pred else (1.0 if img_gt == 0 else 0.0),
            "gt": img_gt, "pred": img_pred, "matched": img_matched,
            "n": len(image_ids), "cases": image_ids,
        },
        "Chart axis-label leakage": {
            "value": leaked,
            "labels": sum(by_id[c]["leakage"]["labels"] for c in image_ids),
        },
    }

    scorecard = []
    for name, threshold in THRESHOLDS.items():
        if name == "Chart axis-label leakage":
            continue
        entry = metrics[name]
        passed = entry["value"] >= threshold
        scorecard.append({
            "metric": name,
            "value": round(entry["value"], 4),
            "threshold": threshold,
            "result": "PASS" if passed else "FAIL",
            "n_cases": entry["n"],
        })
    return {"metrics": metrics, "scorecard": scorecard}


def _load_cases(cases_path: Path) -> List[Dict[str, Any]]:
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    return data["cases"] if isinstance(data, dict) else data


def evaluate_suite(
    pred_dir: Path,
    gt_dir: Path,
    cases_path: Path,
    method: str = "auto",
) -> Dict[str, Any]:
    cases = _load_cases(cases_path)
    results: List[Dict[str, Any]] = []
    for case in cases:
        cid = case["case_id"]
        gt_path = gt_dir / case["ground_truth_file"]
        pred_path = pred_dir / f"{cid}.md"
        gt_md = gt_path.read_text(encoding="utf-8")
        if pred_path.is_file():
            pred_md = pred_path.read_text(encoding="utf-8")
            missing = False
        else:
            pred_md = ""
            missing = True
        res = evaluate_case(pred_md, gt_md, case, method=method)
        res["prediction_missing"] = missing
        results.append(res)
    agg = aggregate(results, cases)
    return {
        "meta": {
            "cases_file": str(cases_path),
            "pred_dir": str(pred_dir),
            "gt_dir": str(gt_dir),
            "latex_method": (
                "katex" if (method == "auto" and katex_method()) else method
            ),
        },
        "cases": results,
        "metrics": agg["metrics"],
        "scorecard": agg["scorecard"],
    }


def format_scorecard(evaluation: Dict[str, Any], label: str = "") -> str:
    lines: List[str] = []
    if label:
        lines.append(label)
    lines.append(f"{'Metric':<34} {'Value':>8} {'Threshold':>10} {'Result':>7} {'Cases':>6}")
    lines.append("-" * 70)
    for row in evaluation["scorecard"]:
        lines.append(
            f"{row['metric']:<34} {row['value']:>8.4f} {row['threshold']:>10.2f} "
            f"{row['result']:>7} {row['n_cases']:>6}"
        )
    leak = evaluation["metrics"].get("Chart axis-label leakage", {})
    lines.append(
        f"{'Chart axis-label leakage (labels)':<34} {leak.get('value', 0):>8} "
        f"{'0':>10} {'PASS' if leak.get('value', 0) == 0 else 'FAIL':>7}"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--gt-dir", default=str(here / "ground_truth"))
    ap.add_argument("--cases", default=str(here / "synthetic_cases.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--latex-method", default="auto", choices=["auto", "katex", "brace"])
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)

    evaluation = evaluate_suite(
        Path(args.pred_dir), Path(args.gt_dir), Path(args.cases), method=args.latex_method
    )
    evaluation["meta"]["label"] = args.label
    text = format_scorecard(evaluation, args.label)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
