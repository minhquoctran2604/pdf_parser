"""Render the matrix / system-of-equations formulas that matplotlib mathtext
cannot typeset (\\begin{pmatrix}, \\begin{cases}, ...).

Layout is drawn with PIL: brackets/braces as lines, each cell or row typeset
with matplotlib mathtext at 200 dpi.  Output: images_typeset/<id>.png
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
OUT = HERE / "images_typeset"
DPI = 200
FS = 20

MATRICES = {
    "case_h_04": ("pmatrix", [["A = (", "1", "2", ")", "3", "4"]]),
}
# Structured spec: kind -> rows of cells
SPECS = {
    "case_h_04": ("matrix", "paren", [["1", "2"], ["3", "4"]]),
    "h_matrix_2x2": ("matrix", "paren", [["a", "b"], ["c", "d"]]),
    "h_matrix_3x3": ("matrix", "vbar", [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "10"]]),
    "h_matrix_sum": ("matrix", "bracket", [["a_i", "b_i"], ["c_i", "d_i"]]),
    "h_system_1": ("cases", "brace", [["2x + 3y = 7"], ["x - y = 1"]]),
    "h_system_2": ("cases", "brace", [["x_1 + x_2 + x_3 = 6"], ["2x_1 - x_2 + x_3 = 3"], ["x_1 + 2x_2 - x_3 = 2"]]),
    "h_system_3": ("cases", "align", [["y = mx + c"], ["x^2 + y^2 = r^2"]]),
}
PREFIX = {"case_h_04": r"A = ", "h_matrix_3x3": r"\det ", "h_matrix_sum": r"\sum_{i=1}^{m} "}
SUFFIX = {"case_h_04": r" \begin{pmatrix} x \\ y \end{pmatrix} = \begin{pmatrix} ax+by \\ cx+dy \end{pmatrix}"}
# For case_h_04 / h_matrix_2x2 the full formula needs more than one matrix;
# keep it simple: render the leading matrix only for those two compound ones.
SIMPLE_GT = {
    "case_h_04": r"A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}",
    "h_matrix_2x2": r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}",
    "h_matrix_3x3": r"\det \begin{vmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 10 \end{vmatrix} = -3",
    "h_matrix_sum": r"\sum_{i=1}^{m} \begin{bmatrix} a_i & b_i \\ c_i & d_i \end{bmatrix}",
    "h_system_1": r"\begin{cases} 2x + 3y = 7 \\ x - y = 1 \end{cases}",
    "h_system_2": r"\begin{cases} x_1 + x_2 + x_3 = 6 \\ 2x_1 - x_2 + x_3 = 3 \\ x_1 + 2x_2 - x_3 = 2 \end{cases}",
    "h_system_3": r"\begin{aligned} y &= mx + c \\ x^2 + y^2 &= r^2 \end{aligned}",
}


def tex_img(tex: str, fs: int = FS) -> Image.Image:
    fig = plt.figure(figsize=(0.01, 0.01), dpi=DPI)
    fig.text(0, 0, "$" + tex + "$", fontsize=fs, color="black")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def compose(spec) -> Image.Image:
    kind, style, rows = spec
    ncols = max(len(r) for r in rows)
    cells = [[tex_img(c) if c else Image.new("RGB", (30, 40), "white") for c in r] for r in rows]
    cw = [max(cells[r][c].width for r in range(len(rows))) for c in range(ncols)]
    rh = [max(cells[r][c].height for c in range(len(rows[r]))) for r in range(len(rows))]
    gapx, gapy, pad = 14, 8, 10
    bw = 8
    W = pad * 2 + sum(cw) + gapx * (ncols - 1) + (2 * bw + 16 if style != "align" else 0)
    H = pad * 2 + sum(rh) + gapy * (len(rows) - 1)
    # account for prefix
    pre = PREFIX.get("", None)
    out = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(out)
    x0 = pad
    if style in ("paren", "bracket", "vbar"):
        bx = x0
        d.line([(bx, pad), (bx, H - pad)], fill="black", width=bw)
        d.line([(bx, pad), (bx + 8, pad)], fill="black", width=bw)
        d.line([(bx, H - pad), (bx + 8, H - pad)], fill="black", width=bw)
        bx2 = W - pad - bw
        d.line([(bx2, pad), (bx2, H - pad)], fill="black", width=bw)
        d.line([(bx2, pad), (bx2 - 8, pad)], fill="black", width=bw)
        d.line([(bx2, H - pad), (bx2 - 8, H - pad)], fill="black", width=bw)
        x0 = bx + bw + 10
    elif style == "brace":
        bx = x0 + 6
        d.arc([bx, pad, bx + 22, (H // 2) + 4], 90, 270, fill="black", width=bw)
        d.arc([bx, (H // 2) - 4, bx + 22, H - pad], 90, 270, fill="black", width=bw)
        x0 = bx + 30
    y = pad
    for r, row in enumerate(cells):
        x = x0
        for c, im in enumerate(row):
            out.paste(im, (x + (cw[c] - im.width) // 2, y + (rh[r] - im.height) // 2))
            x += cw[c] + gapx
        y += rh[r] + gapy
    return out


def main() -> None:
    for fid, spec in SPECS.items():
        im = compose(spec)
        p = PREFIX.get(fid)
        if p:
            pre = tex_img(p.strip(), FS)
            full = Image.new("RGB", (pre.width + im.width, max(pre.height, im.height)), "white")
            full.paste(pre, (0, (full.height - pre.height) // 2))
            full.paste(im, (pre.width, (full.height - im.height) // 2))
            im = full
        im.save(OUT / f"{fid}.png")
    print("rendered", len(SPECS))


if __name__ == "__main__":
    main()
