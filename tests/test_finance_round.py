"""Focused tests for the COVERAGE + BANKING/FINANCE round.

General rules only:
* table block grouping must not merge adjacent Markdown tables of different widths;
* split multi-line headings that are one PDF text block are merged;
* a trailing TOC page number glued to a heading is stripped;
* a heading that absorbed its body is split at the PDF heading candidate.
"""
import re

import pymupdf

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils
from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import table_fallback as tf


# ------------------------------------------------------------------ tables
def test_md_table_blocks_keeps_different_width_tables_separate():
    page = (
        "| Số dư | Lãi suất |\n|---|---|\n| Dưới 10 tỷ | 0,01 |\n\n"
        "| Ghi chú |\n|---|\n| Lãi tính theo năm |\n\n"
        "| Mức gửi | 01 tháng | 02 tháng | 03 tháng | 04 tháng | 05 tháng |\n"
        "|---|---|---|---|---|---|\n"
        "| 1 - < 200 | 3,50 | 3,70 | 3,90 | 4,00 | 4,10 |\n"
    )
    blocks = tf._md_table_blocks(page)
    assert [len(b["rows"][0]) for b in blocks] == [2, 1, 6]
    assert "3,50" in blocks[2]["raw"]
    assert "3,50" not in blocks[0]["raw"]


def test_md_table_blocks_joins_same_width_table_split_by_blank_line():
    page = (
        "| A | B |\n|---|---|\n| 1 | 2 |\n\n"
        "| 3 | 4 |\n| 5 | 6 |\n"
    )
    blocks = tf._md_table_blocks(page)
    assert len(blocks) == 1
    assert "| 5 | 6 |" in blocks[0]["raw"]


def _draw_table(page, x0, y0, x1, y1, ncols, nrows, cells):
    xs = [x0 + (x1 - x0) * i / ncols for i in range(ncols + 1)]
    ys = [y0 + (y1 - y0) * i / nrows for i in range(nrows + 1)]
    for x in xs:
        page.draw_line((x, y0), (x, y1))
    for y in ys:
        page.draw_line((x0, y), (x1, y))
    for r in range(nrows):
        for c in range(ncols):
            txt = cells[r][c] if r < len(cells) and c < len(cells[r]) else ""
            if txt:
                page.insert_text((xs[c] + 3, ys[r] + 14), txt, fontsize=8)


def test_table_fallback_does_not_replace_adjacent_wide_table(tmp_path):
    """A 2-column PDF table next to a 15-column table must not delete it.

    The wide table is above PyMuPDF's 10-column fallback limit, so only the
    small table is repaired. The old block grouper merged both Markdown tables
    across the blank line and replaced the whole region with the small table.
    """
    pdf_path = tmp_path / "adjacent.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=600)
    _draw_table(page, 40, 60, 500, 130, 15, 3, [
        ["Mức gửi", "1 th", "2 th", "3 th", "4 th", "5 th", "6 th", "7 th", "8 th",
         "9 th", "10 th", "11 th", "12 th", "13 th", "14 th"],
        ["1 - < 200", "3,50", "3,70", "3,90", "4,00", "4,10", "4,20", "4,30",
         "4,40", "4,50", "4,60", "4,70", "4,80", "4,90", "5,00"],
    ])
    _draw_table(page, 40, 300, 300, 370, 2, 3, [
        ["So du", "Lai suat"],
        ["Duoi 10 ty", "0,01"],
        ["Tu 10 ty", "0,05"],
    ])
    doc.save(str(pdf_path))
    doc.close()

    wide_rows = (
        "|Mức gửi|1 th|2 th|3 th|4 th|5 th|6 th|7 th|8 th|9 th|10 th|11 th|12 th|13 th|14 th|\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "|1 - < 200|3,50|3,70|3,90|4,00|4,10|4,20|4,30|4,40|4,50|4,60|4,70|4,80|4,90|5,00|\n"
    )
    small_rows = (
        "|So du|Lai suat|\n"
        "|---|---|\n"
        "|Duoi 10 ty|0,01|\n"
        "|Tu 10 ty|0,05|\n"
    )
    md = (
        "<!-- PAGE 1 -->\n\n"
        + wide_rows
        + "\n"
        + small_rows
    )
    h = 600.0
    json_data = {"kids": [{
        "type": "table", "page number": 1,
        # small table PDF bbox y=300..370 -> bottom-origin JSON bbox
        "bounding box": [40, h - 370, 300, h - 300],
        "number of columns": 2, "number of rows": 3,
        "rows": [
            {"cells": [{"kids": [{"content": "So du"}]}, {"kids": [{"content": "Lai suat"}]}]},
            {"cells": [{"kids": [{"content": "Duoi 10 ty"}]}, {"kids": [{"content": "0,01"}]}]},
            {"cells": [{"kids": [{"content": "Tu 10 ty"}]}, {"kids": [{"content": "0,05"}]}]},
        ],
    }]}
    fixed, count = tf.repair_merged_tables(md, pdf_path, json_data)
    assert count >= 1
    assert "3,50" in fixed and "5,00" in fixed
    assert "|1 - < 200|3,50|" in fixed
    assert fixed.count("3,50") >= 1
    assert re.search(r"\|So du\|[^|\n]*\|Lai suat\|", fixed)
    assert fixed.index("3,50") < fixed.index("So du")


# ---------------------------------------------------------------- headings
def test_pdf_heading_repair_merges_two_line_pdf_heading(tmp_path):
    pdf_path = tmp_path / "heading2.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 50), "THONG DIEP CUA CHU TICH", fontsize=16, fontname="hebo")
    page.insert_text((40, 70), "HOI DONG QUAN TRI", fontsize=16, fontname="hebo")
    page.insert_text((40, 120), "Noi dung bao cao thuong nien cua ngan hang " * 6, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    md = (
        "<!-- PAGE 1 -->\n\n"
        "## THONG DIEP CUA CHU TICH\n"
        "## HOI DONG QUAN TRI\n\n"
        + "Noi dung bao cao thuong nien cua ngan hang " * 6 + "\n"
    )
    out = utils._repair_headings_with_pdf(md, pdf_path)
    assert "THONG DIEP CUA CHU TICH HOI DONG QUAN TRI" in out
    assert not any(line.strip() in ("# HOI DONG QUAN TRI", "## HOI DONG QUAN TRI")
                   for line in out.splitlines())


def test_pdf_heading_repair_merges_heading_with_short_title_line(tmp_path):
    pdf_path = tmp_path / "title2.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 50), "TECHCOMBANK (TCB)", fontsize=16, fontname="hebo")
    page.insert_text((40, 70), "Huong loi tu chinh sach", fontsize=16, fontname="hebo")
    page.insert_text((40, 120), "Noi dung phan tich co phieu ngan hang " * 6, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    md = (
        "<!-- PAGE 1 -->\n\n"
        "## Techcombank (TCB)\n\n"
        "Huong loi tu chinh sach\n\n"
        + "Noi dung phan tich co phieu ngan hang " * 6 + "\n"
    )
    out = utils._repair_headings_with_pdf(md, pdf_path)
    assert any(line.lstrip("# ").strip() == "Techcombank (TCB) Huong loi tu chinh sach"
               for line in out.splitlines())
    assert not any(line.strip() in ("# Huong loi tu chinh sach",
                                    "## Huong loi tu chinh sach")
                   for line in out.splitlines())


def test_pdf_heading_repair_strips_trailing_toc_page_number(tmp_path):
    pdf_path = tmp_path / "toc.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 50), "Muc luc", fontsize=16, fontname="hebo")
    page.insert_text((40, 120), "Noi dung khac cua tai lieu dai hon " * 6, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    md = (
        "<!-- PAGE 1 -->\n\n"
        "## Muc luc\n\n"
        "| Tam nhin cua Tech | 8 |\n"
        "| Bao cao cua Tong Giam doc | 12 |\n"
        "| Thanh tuu cua Tech | 44 |\n\n"
        "## Tam nhin cua Tech 8\n\n"
        + "Noi dung khac cua tai lieu dai hon " * 6 + "\n"
    )
    out = utils._repair_headings_with_pdf(md, pdf_path)
    assert "## Tam nhin cua Tech\n" in out
    assert "## Tam nhin cua Tech 8" not in out


def test_pdf_heading_repair_splits_absorbed_body_after_numbered_heading(tmp_path):
    pdf_path = tmp_path / "numbered.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    page.insert_text((40, 50), "1.2. Lam phat", fontsize=16, fontname="hebo")
    body = "Lam phat la yeu to then chot trong nen kinh te va anh huong toi lai suat."
    page.insert_text((40, 90), body, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    md = (
        "<!-- PAGE 1 -->\n\n"
        "### 1.2. Lam phat " + body + "\n\n"
    )
    out = utils._repair_headings_with_pdf(md, pdf_path)
    assert "### 1.2. Lam phat\n" in out
    assert "### 1.2. Lam phat " + body not in out
    assert "\n" + body in out
