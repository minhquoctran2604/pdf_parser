"""Reproducing tests for the corpus_everyday FIX-2 repair-layer rules."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils
from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import table_fallback as tf


def _pp(md, **kwargs):
    return utils.postprocess_opendataloader_markdown(md, **kwargs)


# --------------------------------------------------------- Group 1.1: bold
def test_nested_and_empty_bold_artifacts_are_removed_generally():
    md = (
        "- **Balance****\n"
        "- ****Total****\n"
        "- **Name** ****\n"
        "- Plain ****\n"
        "- ***keep italic bold***\n"
        "- **A****B**\n"
    )
    out = _pp(md)
    assert "****" not in out
    assert "- **Balance**" in out
    assert "- **Total**" in out
    assert "- **Name**" in out
    assert "- Plain" in out
    assert "***keep italic bold***" in out
    assert "**A**" in out


def test_bold_cleanup_after_json_list_repair():
    doc = {"number of pages": 1, "kids": [
        {"type": "list", "page number": 1, "numbering style": "unordered",
         "bounding box": [50, 250, 400, 286],
         "list items": [
             {"type": "list item", "page number": 1,
              "bounding box": [50, 270, 200, 286],
              "content": "**Balance****"},
         ]},
    ]}
    out = _pp("<!-- PAGE 1 -->\n\n- **Balance****\n", json_data=doc)
    assert "****" not in out
    assert "**Balance**" in out


# ------------------------------------------- Group 1.2: parenthesized check
def test_parenthesized_wingding_check_maps_only_in_instruction_context():
    md = (
        "3. Hình thức cấp (đánh (Ö) vào ô thích hợp) £ Cấp C/O £ Cấp lại C/O\n\n"
        "Email (☐) option stays.\n\n"
        "| ☐ real | (☐) |\n"
        "|---|---|\n"
        "| ☐ | (☐) |\n"
    )
    out = _pp(md)
    assert "(✓)" in out
    assert "☐ Cấp C/O ☐ Cấp lại C/O" in out
    assert "Email (☐) option stays." in out
    assert "| ☐ real | (☐) |" in out
    assert "| ☐ | (☐) |" in out


# ------------------------------------------------ Group 1.3: orphan pipes
def test_trailing_orphan_pipe_removed_but_tables_and_inline_pipes_stay():
    md = (
        "……………………….………………………. ☐ ☐ ☐ ☐|\n\n"
        "A | B inline stays\n\n"
        "| A | B |\n"
        "|---|---|\n"
        "| 1 | 2 |\n"
    )
    out = _pp(md)
    assert "☐ ☐ ☐ ☐|" not in out
    assert "☐ ☐ ☐ ☐" in out
    assert "A | B inline stays" in out
    assert "| A | B |" in out
    assert "| 1 | 2 |" in out


# -------------------------------------- Group 1.4: number-order coordinates
def _para(content, top, page=1):
    return {
        "type": "paragraph", "content": content, "page number": page,
        "bounding box": [50, top - 14, 400, top],
    }


def test_numbered_paragraphs_reorder_from_json_coordinates():
    md = (
        "<!-- PAGE 1 -->\n\n"
        "2. Second clause.\n\n"
        "3. Third clause.\n\n"
        "1. First clause.\n"
    )
    doc = {"number of pages": 1, "kids": [
        _para("1. First clause.", 300),
        _para("2. Second clause.", 280),
        _para("3. Third clause.", 260),
    ]}
    out = _pp(md, json_data=doc)
    assert out.index("1. First clause.") < out.index("2. Second clause.") < out.index("3. Third clause.")


def test_numbered_paragraphs_unchanged_when_coordinate_signal_is_insufficient():
    md = "<!-- PAGE 1 -->\n\n2. Second clause.\n\n1. First clause.\n"
    doc = {"number of pages": 1, "kids": [
        _para("1. First clause.", 300),
        _para("2. Second clause.", 280),
    ]}
    out = _pp(md, json_data=doc)
    assert out.index("2. Second clause.") < out.index("1. First clause.")

    # Geometry order is not increasing by number (1, 3, 2): do not guess.
    md3 = "<!-- PAGE 1 -->\n\n2. Second.\n\n3. Third.\n\n1. First.\n"
    doc3 = {"number of pages": 1, "kids": [
        _para("1. First.", 300),
        _para("3. Third.", 280),
        _para("2. Second.", 260),
    ]}
    out3 = _pp(md3, json_data=doc3)
    assert out3.index("2. Second.") < out3.index("3. Third.") < out3.index("1. First.")


# ------------------------------------------- Group 1.5: word-cut tables
def test_word_cut_table_is_demoted_and_fragments_rejoined(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "cut.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    page.insert_text((40, 60), "total amount summary")
    page.insert_text((40, 100), "Total 42")
    doc.save(str(pdf))
    doc.close()

    md = (
        "<!-- PAGE 1 -->\n\n"
        "| to | tal amount | end |\n"
        "|---|---|---|\n\n"
        "| Total | 42 |\n"
        "|---|---|\n"
    )
    out = utils._demote_word_cut_tables(md, str(pdf))
    assert "| to" not in out
    assert "total amount" in out
    assert "| Total | 42 |" in out  # normal table boundary stays a table


def test_word_cut_demote_is_noop_for_normal_table(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "normal.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    page.insert_text((40, 60), "Total 42")
    page.insert_text((40, 90), "Name Value")
    doc.save(str(pdf))
    doc.close()
    md = "<!-- PAGE 1 -->\n\n| Total | 42 |\n|---|---|\n| Name | Value |\n"
    assert utils._demote_word_cut_tables(md, str(pdf)) == md


# --------------------------------- Group 2.6/2.7: coordinate whitespace tables
def _make_grid_pdf(pdf_path, rows, ys):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    for row, y in zip(rows, ys):
        for text, x in row:
            page.insert_text((x, y), text)
    doc.save(str(pdf_path))
    doc.close()


def test_borderless_table_is_rebuilt_from_pdf_coordinate_gaps(tmp_path):
    pdf = tmp_path / "lab.pdf"
    rows = [
        [("Name", 30), ("Result", 180), ("Unit", 330)],
        [("Hemoglobin", 30), ("12.5", 180), ("g/dL", 330)],
        [("Platelet", 30), ("150000", 180), ("cumm", 330)],
    ]
    _make_grid_pdf(pdf, rows, [60, 90, 120])
    md = (
        "<!-- PAGE 1 -->\n\n"
        "Name Result Unit\n\n"
        "Hemoglobin 12.5 g/dL\n\n"
        "Platelet 150000 cumm\n"
    )
    out = utils._rebuild_coordinate_tables(md, str(pdf))
    assert "| Name | Result | Unit |" in out
    assert "| Hemoglobin | 12.5 | g/dL |" in out
    assert "| Platelet | 150000 | cumm |" in out


def test_coordinate_table_noop_when_only_two_columns_or_too_few_rows(tmp_path):
    pdf = tmp_path / "two_col.pdf"
    rows = [
        [("Alpha", 30), ("Beta", 180)],
        [("Gamma", 30), ("42", 180)],
        [("Delta", 30), ("99", 180)],
    ]
    _make_grid_pdf(pdf, rows, [60, 90, 120])
    md = "<!-- PAGE 1 -->\n\nAlpha Beta\n\nGamma 42\n\nDelta 99\n"
    assert utils._rebuild_coordinate_tables(md, str(pdf)) == md

    pdf2 = tmp_path / "one_row.pdf"
    rows2 = [
        [("Name", 30), ("Result", 180), ("Unit", 330)],
        [("Hemoglobin", 30), ("12.5", 180), ("g/dL", 330)],
    ]
    _make_grid_pdf(pdf2, rows2, [60, 90])
    md2 = "<!-- PAGE 1 -->\n\nName Result Unit\n\nHemoglobin 12.5 g/dL\n"
    assert utils._rebuild_coordinate_tables(md2, str(pdf2)) == md2


# -------------------------------- Group 2.8: loosened fallback conditions
class _FakeTable:
    def __init__(self, rows, bbox=(0, 0, 10, 10)):
        self._rows = rows
        self.bbox = bbox

    def extract(self):
        return self._rows


class _FakeFound:
    def __init__(self, tables):
        self.tables = tables


class _FakePage:
    def __init__(self, tables):
        self._tables = tables

    def find_tables(self):
        return _FakeFound(self._tables)


def _rows(ncols, nrows=2):
    return [[f"c{r}_{c}" for c in range(ncols)] for r in range(nrows)]


def test_extract_pdf_tables_allows_wide_datashseet_tables_up_to_16_columns():
    tables12 = _FakeTable(_rows(12))
    tables17 = _FakeTable(_rows(17))
    two = _FakeTable(_rows(2))
    res = tf._extract_pdf_tables(_FakePage([tables12, tables17, two]))
    assert len(res) == 2
    assert {t["ncols"] for t in res} == {12, 2}


def _odl_table_node(rows, ncols, bbox):
    return {
        "type": "table", "page number": 1, "bounding box": list(bbox),
        "number of columns": ncols, "number of rows": len(rows),
        "rows": [
            {"cells": [{"kids": [{"content": cell}]} for cell in row]}
            for row in rows
        ],
    }


def test_fallback_replaces_merged_columns_and_recovers_wide_table(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "page.pdf"
    doc = pymupdf.open()
    doc.new_page(width=400, height=300)
    doc.save(str(pdf))
    doc.close()

    pdf_rows = [
        ["Name", "Type", "Value", "Unit"],
        ["Alpha", "X", "1", "mg"],
        ["Beta", "Y", "2", "ml"],
    ]
    monkeypatch.setattr(tf, "_extract_pdf_tables",
                        lambda page: [{"bbox": (50.0, 50.0, 300.0, 150.0),
                                       "rows": pdf_rows, "ncols": 4}])
    md = (
        "<!-- PAGE 1 -->\n\n"
        "| Name | Value |\n"
        "|---|---|\n"
        "| Alpha | 1 |\n"
        "| Beta | 2 |\n"
    )
    odl_rows = [["Name", "Value"], ["Alpha", "1"], ["Beta", "2"]]
    json_data = {"kids": [
        _odl_table_node(odl_rows, 2, (50, 150, 300, 250)),
    ]}
    fixed, count = tf.repair_merged_tables(md, pdf, json_data)
    assert count == 1
    assert "|Name|Type|Value|Unit|" in fixed
    assert "|Alpha|X|1|mg|" in fixed


def test_fallback_keeps_correct_wide_table_unchanged(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "page.pdf"
    doc = pymupdf.open()
    doc.new_page(width=400, height=300)
    doc.save(str(pdf))
    doc.close()

    rows = [
        ["Mức gửi", "01 tháng", "02 tháng", "03 tháng"],
        ["1 - < 200", "3,50", "3,70", "3,90"],
        ["200 - < 1.000", "3,60", "3,80", "4,00"],
    ]
    monkeypatch.setattr(tf, "_extract_pdf_tables",
                        lambda page: [{"bbox": (50.0, 50.0, 300.0, 150.0),
                                       "rows": rows, "ncols": 4}])
    md = (
        "<!-- PAGE 1 -->\n\n"
        "| Mức gửi | 01 tháng | 02 tháng | 03 tháng |\n"
        "|---|---|---|---|\n"
        "| 1 - < 200 | 3,50 | 3,70 | 3,90 |\n"
        "| 200 - < 1.000 | 3,60 | 3,80 | 4,00 |\n"
    )
    json_data = {"kids": [
        _odl_table_node(rows, 4, (50, 150, 300, 250)),
    ]}
    fixed, count = tf.repair_merged_tables(md, pdf, json_data)
    assert count == 0
    assert fixed == md


def test_fallback_matches_by_row_overlap_when_bbox_mismatches(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "page.pdf"
    doc = pymupdf.open()
    doc.new_page(width=400, height=300)
    doc.save(str(pdf))
    doc.close()

    pdf_rows = [
        ["Name", "Type", "Value", "Unit"],
        ["Alpha", "X", "1", "mg"],
        ["Beta", "Y", "2", "ml"],
    ]
    monkeypatch.setattr(tf, "_extract_pdf_tables",
                        lambda page: [{"bbox": (50.0, 50.0, 300.0, 150.0),
                                       "rows": pdf_rows, "ncols": 4}])
    md = (
        "<!-- PAGE 1 -->\n\n"
        "| Name | Value |\n"
        "|---|---|\n"
        "| Alpha | 1 |\n"
        "| Beta | 2 |\n"
    )
    odl_rows = [["Name", "Value"], ["Alpha", "1"], ["Beta", "2"]]
    json_data = {"kids": [
        _odl_table_node(odl_rows, 2, (5, 5, 20, 20)),
    ]}
    fixed, count = tf.repair_merged_tables(md, pdf, json_data)
    assert count == 1
    assert "|Name|Type|Value|Unit|" in fixed
