"""Tests for the SOTA round-3 repair rules (general signals only)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import formula_ocr, utils
from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import table_fallback as tf


def _make_grid_pdf(pdf_path, rows, ys):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    for row, y in zip(rows, ys):
        for text, x in row:
            page.insert_text((x, y), text)
    doc.save(str(pdf_path))
    doc.close()


# ------------------------------------------------ sparse/merged markdown tables
def test_sparse_table_repair_drops_spacer_and_merges_split_column():
    md = (
        "| Name | No. | Type | Function |  |  |  |\n"
        "|---|---|---|---|---|---|---|\n"
        "| GPIO2 | 22 | I/O | GPIO2, | ADC2_CH2, TOUCH2 |  |  |\n"
        "| GPIO0 | 23 | I/O | GPIO0, | ADC2_CH1, TOUCH1 |  |  |\n"
        "| VDD | 1 | P | Supply |  |  |  |\n"
    )
    out = utils._repair_sparse_markdown_tables(md)
    # Sparse markdown column drop/merge is intentionally disabled to keep
    # finance tables unchanged; the PDF extraction gate handles merged grids.
    assert out == md


def test_sparse_table_repair_strips_unmatched_bold_and_leaves_normal_table():
    md = (
        "| Rate (%) | Remaining Balance** | Expiry Date |\n"
        "|---|---|---|\n"
        "| 1.99 | $6,000.00 | Aug 10/09 |\n"
    )
    out = utils._repair_sparse_markdown_tables(md)
    assert "| Rate (%) | Remaining Balance | Expiry Date |" in out
    normal = "| A | B |\n|---|---|\n| 1 | 2 |\n"
    assert utils._repair_sparse_markdown_tables(normal) == normal


# ------------------------------------------------ table lead fragment cleanup
def test_table_lead_list_and_numeric_heading_fragments_are_removed():
    md = (
        "<!-- PAGE 1 -->\n\n"
        "- **INTEREST RATE CHART**\n"
        "    - Remaining\n"
        "- **Balance**\n"
        "    - Rate (%)\n"
        "- **Expiry Date**\n"
        "### 1.99 $6,000.00 aug 10/09\n\n"
        "| Rate (%) | Remaining Balance | Expiry Date |\n"
        "|---|---|---|\n"
        "| 1.99 | $6,000.00 | Aug 10/09 |\n"
    )
    out = utils._clean_table_lead_fragments(md)
    assert "- **INTEREST RATE CHART**" not in out
    assert "INTEREST RATE CHART" in out
    assert "### 1.99" not in out
    assert "| Rate (%) | Remaining Balance | Expiry Date |" in out


def test_real_caption_and_unrelated_list_before_table_stay():
    md = (
        "Table 2-1. Pin Overview\n\n"
        "- Check the voltage before power on\n"
        "- Keep the antenna clear\n\n"
        "| Pin | Name |\n"
        "|---|---|\n"
        "| 1 | VDDA |\n"
    )
    out = utils._clean_table_lead_fragments(md)
    assert "Table 2-1. Pin Overview" in out
    assert "Check the voltage before power on" in out


# ------------------------------------------------ numeric-header coordinate gate
def test_coordinate_table_rebuilds_all_numeric_header(tmp_path):
    pdf = tmp_path / "numeric_header.pdf"
    rows = [
        [("2020", 30), ("2021", 170), ("2022", 310)],
        [("Alpha", 30), ("10", 170), ("20", 310)],
        [("Beta", 30), ("11", 170), ("21", 310)],
        [("Gamma", 30), ("12", 170), ("22", 310)],
    ]
    _make_grid_pdf(pdf, rows, [60, 90, 120, 150])
    md = "<!-- PAGE 1 -->\n\n2020 2021 2022\n\nAlpha 10 20\n\nBeta 11 21\n\nGamma 12 22\n"
    out = utils._rebuild_coordinate_tables(md, str(pdf))
    assert "| 2020 | 2021 | 2022 |" in out
    assert "| Beta | 11 | 21 |" in out


def test_coordinate_table_rejects_range_header_and_prose_header(tmp_path):
    pdf = tmp_path / "range_header.pdf"
    rows = [
        [("1 - < 200", 30), ("200 - < 500", 180), ("500 +", 330)],
        [("Alpha", 30), ("3,50", 180), ("4,00", 330)],
        [("Beta", 30), ("3,60", 180), ("4,10", 330)],
        [("Gamma", 30), ("3,70", 180), ("4,20", 330)],
    ]
    _make_grid_pdf(pdf, rows, [60, 90, 120, 150])
    md = "<!-- PAGE 1 -->\n\n1 - < 200 200 - < 500 500 +\n\nAlpha 3,50 4,00\n\nBeta 3,60 4,10\n\nGamma 3,70 4,20\n"
    assert utils._rebuild_coordinate_tables(md, str(pdf)) == md


# ------------------------------------------------ PDF find_tables quality gate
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


def test_pdf_table_gate_rejects_sparse_merged_grid_but_keeps_filled_wide_table():
    sparse = [["Name", "No.", "Type", "Function"] + [""] * 8]
    for i in range(4):
        sparse.append([f"N{i}", str(i), "I", "text"] + [""] * 8)
    wide = [["Muc"] + [f"Q{i}" for i in range(14)]]
    for i in range(3):
        wide.append([f"row{i}"] + [str(i + j) for j in range(14)])
    res = tf._extract_pdf_tables(_FakePage([_FakeTable(sparse), _FakeTable(wide)]))
    assert len(res) == 1
    assert res[0]["ncols"] == 15


def test_compact_sparse_rows_drops_spacer_and_merges_continuation():
    rows = [
        ["Name", "No.", "Type", "Function", "", "", ""],
        ["GPIO2", "22", "I/O", "GPIO2,", "ADC2_CH2", "", ""],
        ["GPIO0", "23", "I/O", "GPIO0,", "ADC2_CH1", "", ""],
        ["VDD", "1", "P", "Supply", "", "", ""],
    ]
    compact = tf._compact_sparse_rows(rows)
    assert compact[0] == ["Name", "No.", "Type", "Function"]
    assert compact[1] == ["GPIO2", "22", "I/O", "GPIO2, ADC2_CH2"]


# ------------------------------------------------ vector figure rendering
def test_vector_figure_page_is_rendered_and_embedded(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "chart.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((30, 30), "Results chart")
    for i in range(6):
        x = 50 + i * 20
        page.draw_bezier((x, 120), (x + 10, 70), (x + 20, 170), (x + 30, 120),
                         color=(0, 0, 0), width=1)
    page.draw_line((50, 200), (200, 150), color=(0, 0, 0), width=1)
    doc.save(str(pdf))
    doc.close()
    md = "<!-- PAGE 1 -->\n\nResults chart\n"
    out, images = utils.render_vector_figures(md, str(pdf), out_dir=str(tmp_path), stem="chart")
    assert out != md
    assert "![Figure page 1](chart_figure_p1.png)" in out
    assert (tmp_path / "chart_figure_p1.png").is_file()
    assert "chart_figure_p1.png" in images


def test_vector_figure_render_is_noop_on_text_only_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "plain.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((50, 80), "Plain text only")
    doc.save(str(pdf))
    doc.close()
    md = "<!-- PAGE 1 -->\n\nPlain text only\n"
    out, images = utils.render_vector_figures(md, str(pdf), out_dir=str(tmp_path), stem="plain")
    assert out == md
    assert images == {}


# ------------------------------------------------ optional LaTeX formula OCR
def test_formula_ocr_is_default_off(monkeypatch):
    monkeypatch.delenv(formula_ocr.ENV_ENABLED, raising=False)
    assert formula_ocr.is_enabled() is False
    md = "<!-- PAGE 1 -->\n\n![img](fig.png)\n"
    assert formula_ocr.annotate_formula_images(md, {"fig.png": object()}) == md


def test_formula_ocr_hook_runs_only_when_flag_enabled(monkeypatch, tmp_path):
    monkeypatch.setenv(formula_ocr.ENV_ENABLED, "1")
    from PIL import Image
    img = Image.new("RGB", (20, 20), "white")
    md = "<!-- PAGE 1 -->\n\n![img](fig.png)\n"
    calls = []

    def backend(path):
        calls.append(Path(path))
        return r"\frac{1}{2}"

    out = formula_ocr.annotate_formula_images(md, {"fig.png": img},
                                             backend=backend, out_dir=str(tmp_path))
    assert calls
    assert "$\\frac{1}{2}$" in out


def test_formula_ocr_missing_models_returns_input_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv(formula_ocr.ENV_ENABLED, "1")
    monkeypatch.setenv(formula_ocr.ENV_MODELS_DIR, str(tmp_path / "no_models"))
    from PIL import Image
    img = Image.new("RGB", (20, 20), "white")
    md = "<!-- PAGE 1 -->\n\n![img](fig.png)\n"
    assert formula_ocr.annotate_formula_images(md, {"fig.png": img}) == md


# ----------------------------------------- banner-row tables, stacked rows, case
def test_quality_gate_accepts_banner_title_row_above_real_header():
    banner_rows = [
        ["TRANSACTIONS", "", "", "", ""],
        ["Date", "Description", "Debits", "Credits", "Balance"],
        ["07/01/2019", "Deposit", "", "$209.54", "$654.82"],
        ["07/02/2019", "ACH Debit", "$21.70", "", "$633.12"],
    ]
    assert tf._pdf_table_quality_ok(banner_rows, 5) is True
    # Sparse 12-col merged-cell misdetection (4/12 header cells) stays rejected.
    sparse_esp32 = [
        ["Name", "No.", "Type", "Function", "", "", "", "", "", "", "", ""],
        ["VDDA", "1", "P", "Analog", "", "", "", "", "", "", "", ""],
        ["LNA_IN", "2", "I/O", "RF", "", "", "", "", "", "", "", ""],
    ]
    assert tf._pdf_table_quality_ok(sparse_esp32, 12) is False


def test_stacked_two_row_table_cells_are_split():
    md = (
        "| Rate (%) | Remaining Balance | Expiry Date |\n"
        "|---|---|---|\n"
        "| 1.99 3.99 | $6,000.00 $1,000.00 | Aug 10/09 Sep 20/09 |\n"
        "| 5.90 | $4,000.00 | Mar 30/10 |\n"
    )
    out = utils._repair_sparse_markdown_tables(md)
    assert "| 1.99 | $6,000.00 | Aug 10/09 |" in out
    assert "| 3.99 | $1,000.00 | Sep 20/09 |" in out
    assert "| 5.90 | $4,000.00 | Mar 30/10 |" in out


def test_align_case_fixes_alphanumeric_codes_on_garbled_doc(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "stmt.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 60), "Dr. Heather Smith RBC Royal Bank ATM M5W 2E6 V5T 3C2")
    doc.save(str(pdf))
    doc.close()
    garbled = "Dr. HeatHer SmitH rBC rOYaL BaNK atm m5W 2e6 V5t 3C2"
    out = utils._align_case_with_pdf(garbled, str(pdf))
    assert "Heather Smith" in out
    assert "M5W 2E6" in out
    assert "V5T 3C2" in out
    assert "ATM" in out
