"""Render the formula set as *typeset* math images with matplotlib mathtext.

The synthetic golden `case_h_latex.pdf` stores literal LaTeX source text (it
is not typeset math), so models trained on formula images cannot be judged on
those crops alone.  This script renders every GT formula with mathtext at
200 dpi to `images_typeset/<id>.png`, plus:
  - `images_typeset/sentence_<id>.png`: inline formula inside a Vietnamese
    sentence (used to test formula-region detection + inline recognition).
  - `images_typeset/page_case_h.png`: the whole case_h content typeset
    (used to test formula-region detection on a page).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = json.loads((HERE / "formula_set.json").read_text(encoding="utf-8"))
OUT = HERE / "images_typeset"
DPI = 200

SENTENCES = {
    "case_h_01": "Công thức bậc hai có dạng $ax^2 + bx + c = 0$.",
    "case_h_02": "Diện tích hình tròn được tính bởi $S = \\pi r^2$.",
    "h_inline_frac": "Trung bình cộng của hai số a và b là $\\frac{a+b}{2}$.",
    "h_inline_pow": "Đường tròn tâm O bán kính r có phương trình $x^2 + y^2 = r^2$.",
    "h_inline_sum": "Tổng các số tự nhiên từ 1 đến n được tính bằng công thức $\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}$.",
    "h_inline_sqrt": "Độ dài cạnh huyền của tam giác vuông là $\\sqrt{a^2 + b^2}$.",
    "h_inline_greek": "Các góc thỏa mãn điều kiện $\\alpha + \\beta \\leq \\gamma$.",
    "h_inline_sub": "Vận tốc trung bình được tính bởi $v_{tb} = \\frac{s}{t}$, với s là quãng đường và t là thời gian.",
}


def render(text: str, path: Path, fontsize: int = 16, pad: float = 0.08) -> bool:
    try:
        fig = plt.figure(figsize=(0.01, 0.01), dpi=DPI)
        fig.text(0, 0, text, fontsize=fontsize, color="black")
        fig.savefig(path, dpi=DPI, transparent=False, facecolor="white",
                    bbox_inches="tight", pad_inches=pad)
        plt.close(fig)
        return True
    except Exception as exc:  # unsupported syntax
        plt.close("all")
        path.unlink(missing_ok=True)
        print(f"SKIP {path.name}: {type(exc).__name__}: {str(exc)[:100]}")
        return False


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ok, bad = 0, []
    for item in SRC["items"]:
        path = OUT / f"{item['id']}.png"
        if render("$" + item["latex_gt"] + "$", path):
            ok += 1
        else:
            bad.append(item["id"])
        if item["id"] in SENTENCES:
            render(SENTENCES[item["id"]], OUT / f"sentence_{item['id']}.png", fontsize=15)
    # whole sentence typeset for display/none; page image for case_h typeset
    page_text = (
        "Công thức mẫu\n\n"
        "Công thức bậc hai có dạng $ax^2 + bx + c = 0$.\n\n"
        "Diện tích hình tròn được tính bởi $S = \\pi r^2$.\n\n"
        "$\\frac{a}{b} + \\sum_{i=1}^{n} x_i$\n\n"
        "$A = \\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}$"
    )
    render(page_text, OUT / "page_case_h.png", fontsize=15)
    print(f"typeset ok={ok} failed={bad}")


if __name__ == "__main__":
    main()
