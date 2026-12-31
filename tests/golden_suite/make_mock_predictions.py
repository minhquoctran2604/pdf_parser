#!/usr/bin/env python3
"""Build the mock prediction set used to exercise eval.py without Java.

The real OpenDataLoader engine needs Java 11+, which is not available in
this environment.  These mock files are NOT engine output.  They start from
ground truth and apply documented, deterministic defects that match the
current service behaviour (flattened merged cells, flattened list nesting,
reading-order errors, broken LaTeX, chart-label leakage, extra logo images).
They only demonstrate that eval.py discriminates and that the scorecard works.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _html_to_flat_md(html: str) -> str:
    """Flatten an HTML table to GFM: spans become empty cells (current output)."""
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", html, flags=re.S | re.I)
    out = []
    widths = []
    for row in rows:
        cells = re.findall(r"<t[dh]\b([^>]*)>(.*?)</t[dh]>", row, flags=re.S | re.I)
        vals = []
        width = 0
        for attrs, text in cells:
            cs = re.search(r'colspan\s*=\s*"?(\d+)', attrs, re.I)
            cs_n = int(cs.group(1)) if cs else 1
            text = re.sub(r"<br\s*/?>", " ", text, flags=re.I).strip()
            vals.append(text)
            vals.extend([""] * (cs_n - 1))
            width += cs_n
        widths.append(width)
        out.append(vals)
    ncols = max(widths) if widths else 4
    out = [r + [""] * (ncols - len(r)) for r in out]
    lines = ["| " + " | ".join(out[0]) + " |", "|" + "---|" * ncols]
    for row in out[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def build_mock(gt_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    perturbations = {
        "a": "H3 '1.1. Phạm vi đánh giá' demoted to H2 (heading level error).",
        "b": "Sections 1 and 2 swapped (two-column reading-order error).",
        "c": "All nested list items flattened to level 0 (indent removed).",
        "d": "Last row dropped and one cell changed (simple grid table loss).",
        "e": "Last three columns merged into one cell (booktabs column loss).",
        "f": "HTML merged-cell table flattened to GFM with empty cells (current convention).",
        "g": "Two body rows dropped and header repeated as a body row.",
        "h": "Two formulas broken (unbalanced brace and missing \\\\end).",
        "i": "Vector chart image removed; axis labels written into body text (leakage).",
        "j": "Main raster kept plus two logo refs from header/footer (extra images).",
    }
    manifest = {"warning": "MOCK PREDICTIONS - NOT REAL ENGINE OUTPUT", "perturbations": perturbations, "files": []}
    for case in json.loads((HERE / "synthetic_cases.json").read_text(encoding="utf-8"))["cases"]:
        cid = case["case_id"]
        gt = (gt_dir / case["ground_truth_file"]).read_text(encoding="utf-8")
        pred = gt
        if cid == "a":
            pred = pred.replace("### 1.1. Phạm vi đánh giá", "## 1.1. Phạm vi đánh giá", 1)
        elif cid == "b":
            title, _, rest = pred.partition("## 1. Tổng quan")
            sec1_body, _, sec2_body = ("## 1. Tổng quan" + rest).partition("## 2. Kết luận")
            sec1_body = sec1_body.split("## 1. Tổng quan", 1)[1]
            pred = title + "## 2. Kết luận" + sec2_body + "\n\n## 1. Tổng quan" + sec1_body
        elif cid == "c":
            lines = []
            for line in pred.splitlines():
                if re.match(r"^\s+(?:\d|a\)|đ\)|I\.|- )", line):
                    lines.append(line.lstrip())
                else:
                    lines.append(line)
            pred = "\n".join(lines) + "\n"
        elif cid == "d":
            lines = pred.rstrip("\n").splitlines()
            lines = lines[:-1]
            lines[-1] = lines[-1].replace("120", "121")
            pred = "\n".join(lines) + "\n"
        elif cid == "e":
            lines = []
            for line in pred.rstrip("\n").splitlines():
                if line.startswith("|") and not line.startswith("|---"):
                    cells = [c.strip() for c in line.strip("|").split("|")]
                    if len(cells) == 6:
                        cells = cells[:3] + [" ".join(cells[3:])]
                    line = "| " + " | ".join(cells) + " |"
                lines.append(line)
            pred = "\n".join(lines) + "\n"
        elif cid == "f":
            html = pred[pred.index("<table>"): pred.index("</table>") + len("</table>")]
            pred = pred.replace(html, _html_to_flat_md(html).rstrip("\n"))
        elif cid == "g":
            lines = pred.rstrip("\n").splitlines()
            header = lines[2]
            data = lines[4:]
            data = data[:5] + [header] + data[6:-2]
            pred = "\n".join(lines[:4] + data) + "\n"
        elif cid == "h":
            pred = pred.replace("$$\\frac{a}{b} + \\sum_{i=1}^{n} x_i$$",
                                "$$\\frac{a}{b} + \\sum_{i=1}^{n x_i$$")
            pred = pred.replace("$$A = \\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}$$",
                                "$$A = \\begin{pmatrix} 1 & 2 \\\\ 3 & 4$$")
        elif cid == "i":
            pred = pred.replace("![Biểu đồ cột doanh thu theo quý](vector_chart.png)", "")
            pred += "\n" + "\n".join(case.get("axis_labels", [])) + "\n"
        elif cid == "j":
            pred = pred.replace(
                "![Hình 2. Sơ đồ quy trình xử lý yêu cầu](raster_figure.png)",
                "![Hình 2. Sơ đồ quy trình xử lý yêu cầu](raster_figure.png)\n\n"
                "![](logo_header.png)\n\n![](logo_footer.png)",
            )
        (out_dir / f"{cid}.md").write_text(pred, encoding="utf-8")
        manifest["files"].append({"case_id": cid, "prediction": f"{cid}.md"})
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt-dir", default=str(HERE / "ground_truth"))
    ap.add_argument("--out-dir", default=str(HERE / "mock_predictions"))
    args = ap.parse_args(argv)
    manifest = build_mock(Path(args.gt_dir), Path(args.out_dir))
    print(f"Wrote {len(manifest['files'])} mock predictions to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
