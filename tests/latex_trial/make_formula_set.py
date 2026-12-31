"""Build the formula image set for the LaTeX model trial.

Sources
-------
1. case_h_latex: formula regions are rendered from the synthetic PDF
   (tests/golden_suite/synthetic/case_h_latex.pdf) with PyMuPDF at 200 dpi.
   Ground truth comes from tests/golden_suite/ground_truth/case_h_latex.md:
   inline formulas (inside `$...$` in a Vietnamese sentence) and display
   formulas (inside `$$...$$`).
2. Self-made hard formulas: rendered from self-made PDFs (reportlab, bundled
   DejaVu font is not needed; the formulas use ASCII + Latin) at 200 dpi, then
   cropped to the formula box.  Each item has a known LaTeX ground truth.

Output: tests/latex_trial/formula_set.json + images/*.png
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "golden_suite"
OUT = HERE / "images"
DPI = 200

# Hard formulas (self-made).  kind: inline = inside a Vietnamese sentence,
# display = block formula.
HARD_FORMULAS = [
    # nested fractions
    ("h_nested_frac_1", "display", r"\frac{1}{1+\frac{1}{1+\frac{1}{x}}}"),
    ("h_nested_frac_2", "display", r"\frac{a+\frac{b}{c}}{d+\frac{e}{f}} = \frac{af+be}{df}"),
    ("h_nested_frac_3", "display", r"\frac{\frac{x^2-1}{x+1}}{\frac{x-2}{x^2-4}}"),
    # sums / integrals
    ("h_sum_1", "display", r"\sum_{k=0}^{n} \binom{n}{k} a^{n-k} b^k = (a+b)^n"),
    ("h_sum_2", "display", r"\sum_{i=1}^{\infty} \frac{1}{i^2} = \frac{\pi^2}{6}"),
    ("h_integral_1", "display", r"\int_{0}^{\infty} e^{-x^2} \, dx = \frac{\sqrt{\pi}}{2}"),
    ("h_integral_2", "display", r"\int_{a}^{b} f(x) \, dx = F(b) - F(a)"),
    ("h_sum_integral", "display", r"\sum_{n=1}^{N} \int_{0}^{1} x^{n} \, dx = \sum_{n=1}^{N} \frac{1}{n+1}"),
    # matrices
    ("h_matrix_2x2", "display", r"\begin{pmatrix} a & b \\ c & d \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix} = \begin{pmatrix} ax+by \\ cx+dy \end{pmatrix}"),
    ("h_matrix_3x3", "display", r"\det \begin{vmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 10 \end{vmatrix} = -3"),
    ("h_matrix_sum", "display", r"\sum_{i=1}^{m} \begin{bmatrix} a_i & b_i \\ c_i & d_i \end{bmatrix}"),
    # systems of equations
    ("h_system_1", "display", r"\begin{cases} 2x + 3y = 7 \\ x - y = 1 \end{cases}"),
    ("h_system_2", "display", r"\begin{cases} x_1 + x_2 + x_3 = 6 \\ 2x_1 - x_2 + x_3 = 3 \\ x_1 + 2x_2 - x_3 = 2 \end{cases}"),
    ("h_system_3", "display", r"\begin{aligned} y &= mx + c \\ x^2 + y^2 &= r^2 \end{aligned}"),
    # inline formulas inside Vietnamese sentences
    ("h_inline_frac", "inline", r"\frac{a+b}{2}"),
    ("h_inline_pow", "inline", r"x^2 + y^2 = r^2"),
    ("h_inline_sum", "inline", r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}"),
    ("h_inline_sqrt", "inline", r"\sqrt{a^2 + b^2}"),
    ("h_inline_greek", "inline", r"\alpha + \beta \leq \gamma"),
    ("h_inline_sub", "inline", r"v_{tb} = \frac{s}{t}"),
]
INLINE_SENTENCES = {
    "h_inline_frac": "Trung bình cộng của hai số a và b là {f}.",
    "h_inline_pow": "Đường tròn tâm O bán kính r có phương trình {f}.",
    "h_inline_sum": "Tổng các số tự nhiên từ 1 đến n được tính bằng công thức {f}.",
    "h_inline_sqrt": "Độ dài cạnh huyền của tam giác vuông là {f}.",
    "h_inline_greek": "Các góc thỏa mãn điều kiện {f}.",
    "h_inline_sub": "Vận tốc trung bình được tính bởi {f}, với s là quãng đường và t là thời gian.",
}


def _render_pdf_page(pdf_path: Path, out_dir: Path, prefix: str) -> list[dict]:
    """Render every page of a PDF to PNG with PyMuPDF and return page info."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB)
        img_path = out_dir / f"{prefix}_p{i + 1}.png"
        pix.save(str(img_path))
        pages.append({"page": i + 1, "image": img_path.name,
                      "width": pix.width, "height": pix.height})
    doc.close()
    return pages


def _text_rects(pdf_path: Path, page_no: int = 1):
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    page = doc[page_no - 1]
    rects = []
    d = page.get_text("dict")
    for block in d["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                rects.append((span["text"], pymupdf.Rect(span["bbox"])))
    doc.close()
    return rects


def _crop(img: Image.Image, rect, scale, pad=4) -> Image.Image:
    x0 = max(0, int(rect[0] * scale) - pad)
    y0 = max(0, int(rect[1] * scale) - pad)
    x1 = min(img.width, int(rect[2] * scale) + pad)
    y1 = min(img.height, int(rect[3] * scale) + pad)
    return img.crop((x0, y0, x1, y1))


def build_case_h(out_dir: Path) -> list[dict]:
    pdf = SUITE / "synthetic" / "case_h_latex.pdf"
    gt = (SUITE / "ground_truth" / "case_h_latex.md").read_text(encoding="utf-8")
    pages = _render_pdf_page(pdf, out_dir, "case_h")
    assert len(pages) == 1
    img = Image.open(out_dir / pages[0]["image"])
    scale = img.width / pymupdf_width(pdf)
    rects = _text_rects(pdf)
    items = []
    idx = 0
    # Inline formulas: the sentence line contains the full text with $...$.
    for line in gt.splitlines():
        line = line.strip()
        for m in re.finditer(r"\$([^$]+)\$", line):
            expr = m.group(1)
            # find the rendered span(s) that hold the formula body (text
            # between the two $ signs).  PDF text has the $ around it.
            body = expr
            span_rects = _find_formula_rect(rects, body)
            if span_rects is None:
                continue
            idx += 1
            name = f"case_h_{idx:02d}_{'inline' if not line.startswith('$$') else 'display'}.png"
            _crop(img, span_rects, scale).save(out_dir / name)
            items.append({"id": f"case_h_{idx:02d}", "source": "case_h_latex",
                          "kind": "inline" if not line.startswith("$$") else "display",
                          "formula_rect_pdf_pts": [round(v, 1) for v in span_rects],
                          "image": name, "latex_gt": expr})
    return items


def pymupdf_width(pdf: Path) -> float:
    import pymupdf

    doc = pymupdf.open(str(pdf))
    w = doc[0].rect.width
    doc.close()
    return w


def _find_formula_rect(rects, body: str):
    """Return the bounding rect of the text between the $ delimiters."""
    # Build full page text with char mapping is complex; we instead rely on
    # the fact that the PDF line is one span: find the span containing body.
    for text, rect in rects:
        if body in text:
            # estimate sub-rect by character proportion
            n = len(text)
            start = text.index(body)
            x0 = rect.x0 + (rect.x1 - rect.x0) * start / n
            x1 = rect.x0 + (rect.x1 - rect.x0) * (start + len(body)) / n
            import pymupdf

            return pymupdf.Rect(x0 - 1, rect.y0 - 1, x1 + 1, rect.y1 + 1)
    # fallback: line has formula split over spans; join consecutive spans
    for i in range(len(rects)):
        acc = ""
        for j in range(i, min(i + 12, len(rects))):
            acc += rects[j][0]
            if body in acc:
                import pymupdf

                r = rects[i][1]
                for k in range(i + 1, j + 1):
                    r = r | rects[k][1]
                return pymupdf.Rect(r.x0 - 1, r.y0 - 1, r.x1 + 1, r.y1 + 1)
    return None


def build_hard(out_dir: Path) -> list[dict]:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas as rl_canvas

    pdf_path = out_dir / "_hard_formulas.pdf"
    c = rl_canvas.Canvas(str(pdf_path), pagesize=A4)
    W, H = A4
    y = H - 70
    placed = []
    for fid, kind, formula in HARD_FORMULAS:
        if kind == "inline":
            text = INLINE_SENTENCES[fid].format(f=formula)
        else:
            text = formula
        c.setFont("Helvetica", 12 if kind == "inline" else 13)
        c.drawString(60, y, text)
        # measure with Helvetica widths
        width = c.stringWidth(text, "Helvetica", 12 if kind == "inline" else 13)
        placed.append((fid, kind, formula, text, 60, y, width))
        y -= 42
        if y < 80:
            c.showPage()
            y = H - 70
    c.save()
    pages = _render_pdf_page(pdf_path, out_dir, "_hard")
    # The formula images are rendered from the real PDF page; we map each
    # placed line to a page/line slot by order (each slot is one line).
    items = []
    per_page = []
    y = H - 70
    cur = 0
    for p in placed:
        per_page.append((p, cur, y))
        y -= 42
        if y < 80:
            cur += 1
            y = H - 70
    for p, page_i, ybase in per_page:
        fid, kind, formula, text, x0, ybase, width = p
        img = Image.open(out_dir / pages[page_i]["image"])
        scale = img.width / W
        # crop only the formula substring inside an inline sentence
        if kind == "inline":
            pre = INLINE_SENTENCES[fid].split("{f}")[0]
            fw = width * len(formula) / max(1, len(text))
            xoff = width * len(pre) / max(1, len(text))
            rect = (x0 + xoff - 2, H - ybase - 13, x0 + xoff + fw + 2, H - ybase + 4)
        else:
            rect = (x0 - 2, H - ybase - 14, x0 + width + 2, H - ybase + 4)
        name = f"{fid}.png"
        _crop(img, rect, scale).save(out_dir / name)
        items.append({"id": fid, "source": "self_made_hard", "kind": kind,
                      "image": name, "latex_gt": formula})
    pdf_path.unlink(missing_ok=True)
    return items


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items = build_case_h(OUT) + build_hard(OUT)
    # drop the full-page renders: keep only formula crops
    for p in OUT.glob("_hard_p*.png"):
        p.unlink()
    (HERE / "formula_set.json").write_text(
        json.dumps({"dpi": DPI, "items": items}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"{len(items)} formula images in {OUT}")


if __name__ == "__main__":
    main()
