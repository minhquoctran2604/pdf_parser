"""Reproducing tests for the corpus_everyday repair-layer fixes."""
import tempfile
from pathlib import Path

import pytest

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils


def _pp(md, **kwargs):
    return utils.postprocess_opendataloader_markdown(md, **kwargs)


# --------------------------------------------------------- HTML / inline fixes
def test_inline_entities_and_br_leaks_are_cleaned_outside_code():
    md = (
        "Vinyals &amp; Kaiser, O(n) &lt; n and &gt; zero&nbsp;gap:\n\n"
        "| Field | Value |\n"
        "|---|---|\n"
        "| A &lt; br&gt; B | &amp;nbsp; |\n\n"
        "```html\n"
        "&amp; stays\n"
        "</p>\n"
        "```\n\n"
        "`&amp;` inline stays.\n"
    )
    out = _pp(md)
    assert "Vinyals & Kaiser, O(n) < n and > zero gap:" in out
    assert "| A B |" in out
    assert "`&amp;` inline stays." in out
    assert "```html\n&amp; stays\n</p>\n```" in out
    assert "<br>" not in out and "< br>" not in out
    assert "&nbsp;" not in out


def test_inline_bold_spacing_and_quadruple_stars_are_repaired():
    md = (
        "**From: ** Demo Company\n\n"
        "**To: ** Test Business\n\n"
        "Thanks for Reference ****End of Report****\n\n"
        "- **Balance****\n"
        "- **Visit our web site at: ** www.example.com\n"
    )
    out = _pp(md)
    assert "**From:** Demo Company" in out
    assert "**To:** Test Business" in out
    assert "**End of Report**" in out
    assert "- **Balance**" in out
    assert "**Visit our web site at:** www.example.com" in out
    assert "****" not in out


def test_wingdings_checkbox_glyphs_map_only_in_checkbox_positions():
    md = (
        "3. Hình thức cấp (đánh (Ö) vào ô thích hợp) £ Cấp C/O £ Cấp lại C/O\n\n"
        "| ¡ Đóng dấu (đồng ý cấp) |  | £ |\n"
        "|---|---|---|\n"
        "| £ |  |  |\n\n"
        "Price is £5 or £ 12.50. ¡Hola!\n"
    )
    out = _pp(md)
    # FIX-2: a parenthesized Wingdings glyph in an instruction sentence is a
    # check mark; standalone form checkboxes stay empty boxes.
    assert "(✓)" in out
    assert "☐ Cấp C/O ☐ Cấp lại C/O" in out
    assert "| ☐ Đóng dấu (đồng ý cấp) |  | ☐ |" in out
    assert "£5" in out and "£ 12.50" in out
    assert "¡Hola!" in out
    assert "£" not in out.split("Price is")[0]


# ------------------------------------------------------------- fake headings
def test_false_heading_markers_are_demoted():
    md = (
        "## Page 6 of 6 Account Reconciliation Form\n\n"
        "## tSTBL tRST\n\n"
        "## PE(pos,2i) = sin(pos/100002i/d\n\n"
        "## )\n\n"
        "## Bên A Người sử dụng lao động\n\n"
        "## Enter: {\n\n"
        "# For Privacy Act and Paperwork Reduction Act Notice, see page 7. Cat. No. 10220Q Form W-4\n"
    )
    out = _pp(md)
    for text in (
        "Page 6 of 6 Account Reconciliation Form",
        "tSTBL tRST",
        "PE(pos,2i) = sin(pos/100002i/d",
        "Bên A Người sử dụng lao động",
        "Enter: {",
        "For Privacy Act and Paperwork Reduction Act Notice",
    ):
        assert f"# {text}" not in out and f"## {text}" not in out
    assert "\n)\n" in out


def test_duplicate_consecutive_headings_are_dropped_and_repeated_labels_demoted():
    md = (
        "## List of Tables\n\n"
        "## List of Tables\n\n"
        "| Table | Page |\n|---|---|\n| 1 | 2 |\n\n"
        "### 2.2 Pin Overview\n\n"
        "## Input-Input Layer5\n\nA\n\n"
        "## Input-Input Layer5\n\nB\n\n"
        "## Input-Input Layer5\n\nC\n"
    )
    out = _pp(md)
    assert out.count("List of Tables") == 1
    assert "### 2.2 Pin Overview" in out
    assert "# Input-Input Layer5" not in out and "## Input-Input Layer5" not in out
    assert "Input-Input Layer5" in out


# -------------------------------------------------------------- lists / TOC
def test_toc_bullets_and_dot_caption_bullets_are_cleaned():
    md = (
        "- 2.2. Surface-mount footprint........................................ 8\n"
        "- 2.3. Recommended operating conditions............................... 10\n\n"
        "- Figure 3. The dimensions of the board.\n\n"
        "- Normal bullet item\n"
    )
    out = _pp(md)
    assert "- 2.2. Surface-mount" not in out
    assert "2.2. Surface-mount footprint" in out
    assert "- Figure 3." not in out and "Figure 3. The dimensions" in out
    assert "- Normal bullet item" in out


# ------------------------------------------------------------------- tables
def test_prose_layout_table_is_demoted_and_data_table_is_kept():
    md = (
        "| TEACHER CERTIFICATION Initial New York State Certification in Physical Education |  |\n"
        "|---|---|\n"
        "| Work with students in small groups and individually to support instructional objectives | Jan 2023- Present |\n"
        "| Developed lesson plans for elementary math curriculum and adapted materials for students | |\n\n"
        "| Pin | Name | Type |\n"
        "|---|---|---|\n"
        "| 1 | GPIO0 | IO |\n"
        "| 2 | GPIO1 | IO |\n"
    )
    out = _pp(md)
    assert "Work with students in small groups and individually" in out
    assert "| TEACHER CERTIFICATION" not in out
    assert "| Pin | Name | Type |" in out
    assert "| 1 | GPIO0 | IO |" in out


def test_duplicate_text_block_with_table_keeps_table_once():
    md = (
        "Account summary Opening balance on Dec 1 2022 $33,781.82 Withdrawals - 7.50 "
        "Deposits + 4.00 Closing balance on Dec 31 2022 = $33,778.32\n\n"
        "| Account summary |  |  | Contact information |\n"
        "|---|---|---|---|\n"
        "| Opening balance on Dec 1 2022 |  | $33,781.82 | 1 800 465 CIBC |\n"
        "| Withdrawals | - | 7.50 | Contact us by phone for questions |\n"
        "| Deposits | + | 4.00 | information and general inquiries |\n"
        "| Closing balance on Dec 31 2022 | = | $33,778.32 | 24 hours a day |\n"
    )
    out = _pp(md)
    assert "Account summary Opening balance" not in out
    assert out.count("| Account summary |") == 1
    assert "Contact information" in out


# ------------------------------------------------------- font / casing via PDF
def test_case_repair_uses_pdf_text_layer_for_garbled_words():
    pymupdf = pytest.importorskip("pymupdf")
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "sample.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Dr. Heather Smith")
        page.insert_text((72, 96), "RBC Royal Bank")
        doc.save(str(pdf))
        doc.close()
        md = (
            "Dr. HeatHer SmitH xxx4\n\n"
            "rBC rOYaL BaNK statement\n\n"
            "Keep OpenDataLoader and iPhone unchanged.\n"
        )
        out = _pp(md, pdf_path=str(pdf))
    assert "Heather Smith" in out
    assert "RBC Royal Bank" in out
    assert "HeatHer" not in out and "rOYaL" not in out
    assert "OpenDataLoader and iPhone unchanged." in out
