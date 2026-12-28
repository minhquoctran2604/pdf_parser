"""Focused tests for the TABLE + HEADING repair round."""
import pymupdf
import pytest

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils
from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import table_fallback as tf


# ------------------------------------------------------------------ tables
def test_table_writer_always_has_immediate_separator():
    md = tf._markdown_table([["Nam", "Dân số"], ["2020", "97,6"], ["2021", "98,5"]])
    lines = md.strip().splitlines()
    assert lines[0] == "|Nam|Dân số|"
    assert lines[1] == "|---|---|"
    assert all("---" not in line for line in lines[2:])
    assert all(line.strip() for line in lines)


def test_table_fallback_unescapes_html_entities_and_br():
    md = tf._markdown_table([
        ["Chỉ tiêu &amp; đơn vị", "Giá trị"],
        ["A&lt;br&gt;B", "1 &lt; 2 &amp; 3"],
    ])
    assert "&amp;" not in md and "&lt;" not in md and "&gt;" not in md
    assert "<br>" not in md
    assert "Chỉ tiêu & đơn vị" in md
    assert "A B" in md
    assert "1 < 2 & 3" in md


def test_markdown_table_normalizer_repairs_blank_lines_and_mid_separator():
    md = (
        "| A | B |\n"
        "| 1 | 2 |\n"
        "\n"
        "| 3 | 4 |\n"
        "|---|---|\n"
        "| 5 | 6 |\n"
    )
    out = utils._normalize_markdown_tables(md)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert lines[0] == "| A | B |"
    assert lines[1] == "|---|---|"
    assert lines.count("|---|---|") == 1
    assert lines[2:] == ["| 1 | 2 |", "| 3 | 4 |", "| 5 | 6 |"]


def test_markdown_table_normalizer_makes_each_page_fragment_valid():
    md = (
        "<!-- PAGE 1 -->\n"
        "| A | B |\n"
        "| 1 | 2 |\n"
        "<!-- PAGE 2 -->\n"
        "| C | D |\n"
        "| 3 | 4 |\n"
    )
    out = utils._normalize_markdown_tables(md)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    for header in ("| A | B |", "| C | D |"):
        idx = lines.index(header)
        assert lines[idx + 1] == "|---|---|"
    assert out.count("|---|---|") == 2


def test_markdown_table_normalizer_repairs_malformed_numeric_row():
    md = (
        "|  |  |\n"
        "|---|---|\n"
        "\n"
        "2020|2021|\n"
        "| Cả nước | 6,1 | 6,4 |\n"
    )
    out = utils._normalize_markdown_tables(md)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert not any(ln.startswith("2020|") for ln in lines)
    assert lines[0].startswith("| 2020 | 2021 |")
    assert lines[1].startswith("|---|")
    assert any("Cả nước" in ln for ln in lines)


def test_clean_garbage_text_preserves_table_rows_with_pua():
    md = "| Chỉ tiêu | 2024 |\n|---|---|\n| \ue000 6,1 | 6,4 |\n"
    out = utils.clean_garbage_text(md)
    assert "| \ue000 6,1 | 6,4 |" in out


def test_find_text_run_matches_heading_and_single_numeric_line():
    rows = [["Năm", "2020", "2021"], ["Dân số", "97,6", "98,5"]]
    md = "## 2020 2021\n\nDân số 97,6 98,5\n"
    span = tf._find_text_run(md, rows)
    assert span is not None
    start, end = span
    assert "2020 2021" in md[start:end]
    assert "97,6" in md[start:end]


def test_table_fallback_skips_toc_dot_leader_rows():
    toc = [["1. Giới thiệu", "3"], ["1.1. Mục tiêu ........", "4"]]
    assert tf._is_toc_rows(toc) is True
    assert tf._is_toc_rows([["1", "2"], ["3", "4"]]) is False


def test_table_fallback_preserves_inline_image_ref(tmp_path):
    pdf_path = tmp_path / "table.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=300)
    xs = [30, 150, 270]
    ys = [50, 80, 110]
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    page.insert_text((40, 70), "A", fontsize=10)
    page.insert_text((160, 70), "B", fontsize=10)
    page.insert_text((40, 100), "1", fontsize=10)
    page.insert_text((160, 100), "2", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    md = (
        "<!-- PAGE 1 -->\n\n"
        "| A ![](imageFile1.png) | B |\n"
        "|---|---|\n"
        "| 1 | 2 |\n"
    )
    with pymupdf.open(str(pdf_path)) as d:
        page_obj = d[0]
        pdf_tables = tf._extract_pdf_tables(page_obj)
        assert pdf_tables
        bbox = pdf_tables[0]["bbox"]
        h = page_obj.rect.height
        # ODL JSON uses a bottom-left origin; convert the same table bbox.
        node_bbox = [bbox[0], h - bbox[3], bbox[2], h - bbox[1]]
        json_data = {"kids": [{
            "type": "table", "page number": 1, "bounding box": node_bbox,
            "number of columns": 2, "number of rows": 2,
            "rows": [
                {"cells": [{"kids": [{"content": "A"}]}, {"kids": [{"content": "B"}]}]},
                {"cells": [{"kids": [{"content": "1"}]}, {"kids": [{"content": "2"}]}]},
            ],
        }]}
    fixed, count = tf.repair_merged_tables(md, pdf_path, json_data)
    assert count >= 1
    assert fixed.count("![](imageFile1.png)") == 1
    assert "|A|" in fixed and "|B|" in fixed
    assert "|---" in fixed


# ---------------------------------------------------------------- headings
def test_false_heading_rules_block_junk():
    blocked = [
        "12,3 45,6 78,9",                  # numeric table row
        "3.2 Mục lục .......... 12",       # dotted TOC line with page number
        "def compute_total(items):",        # code line
        "• Nội dung chính",                 # bullet glyph
        "Hình 1. Sơ đồ hệ thống",           # caption
        "(1) Đăng nhập hệ thống",           # list marker
        "1. " + "nội dung rất dài " * 8,   # long numbered body line
    ]
    for line in blocked:
        assert utils._is_false_heading_text(line), line
    assert utils._is_false_heading_text("A" * 90 + "B" * 20) == "merged_cover"
    assert utils._is_false_heading_text("CHƯƠNG 1. TỔNG QUAN") == ""


def test_merged_vn_keyword_heading_splits_phan_and_chuong():
    parts = utils._split_merged_vn_keyword_heading(
        "Phần II. QUY ĐỊNH CỤ THỂ Chương I. NHỮNG QUY ĐỊNH CHUNG"
    )
    assert parts is not None
    labels = [text for level, text in parts]
    assert any(text.startswith("Phần II") for text in labels)
    assert any(text.startswith("Chương I") for text in labels)
    assert len(parts) >= 2


def test_pdf_candidate_split_allows_short_all_caps_but_not_parenthetical():
    cands = [
        {"level": 2, "text": "PHÂN TÍCH TÀI CHÍNH"},
        {"level": 2, "text": "DOANH NGHIỆP"},
    ]
    key = utils._heading_match_key("PHÂN TÍCH TÀI CHÍNH DOANH NGHIỆP")
    parts = utils._split_by_pdf_candidates("PHÂN TÍCH TÀI CHÍNH DOANH NGHIỆP", key, cands)
    assert parts == [(2, "PHÂN TÍCH TÀI CHÍNH"), (2, "DOANH NGHIỆP")]

    cands2 = [
        {"level": 2, "text": "Hiện trạng sử dụng đất"},
        {"level": 2, "text": "(Tính đến 31/12/2023)(*)"},
    ]
    key2 = utils._heading_match_key("Hiện trạng sử dụng đất (Tính đến 31/12/2023)(*)")
    assert utils._split_by_pdf_candidates(
        "Hiện trạng sử dụng đất (Tính đến 31/12/2023)(*)", key2, cands2
    ) is None


def test_prose_one_column_table_unwrapped_not_code_fence():
    md = (
        "| TRƯỜNG ĐẠI HỌC QUY NHƠN<br>KHOA KINH TẾ<br>PHÂN TÍCH TÀI CHÍNH<br>DOANH NGHIỆP |\n"
        "|---|\n"
    )
    out = utils._code_table_to_fence(md)
    assert "```" not in out
    assert "PHÂN TÍCH TÀI CHÍNH" in out
    assert "DOANH NGHIỆP" in out


def test_code_one_column_table_still_fenced():
    md = "| def total(items):<br>    return sum(items) |\n|---|\n"
    out = utils._code_table_to_fence(md)
    assert "```python" in out or "```" in out
    assert "def total(items):" in out


def test_pdf_heading_repair_promotes_styled_plain_line(tmp_path):
    pdf_path = tmp_path / "heading.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=300)
    page.insert_text((40, 80), "Body text on page one.", fontsize=10)
    page2 = doc.new_page(width=300, height=300)
    page2.insert_text((40, 60), "1.1 Overview", fontsize=16)
    page2.insert_text((40, 100), "Body text on page two.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    md = "<!-- PAGE 1 -->\n\nBody text on page one.\n\n<!-- PAGE 2 -->\n\n1.1 Overview\n\nBody text on page two.\n"
    out = utils._repair_headings_with_pdf(md, pdf_path)
    assert "### 1.1 Overview" in out
