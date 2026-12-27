"""Unit tests for the PyMuPDF table column repair fallback."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from TranVanMinhQuoc.PDFParser.Shared.table_fallback import (
    _bbox_containment,
    _bbox_iou,
    _markdown_table,
    _odl_table_nodes,
    _odl_table_to_rows,
    _page_slices,
    _replace_in_page,
    repair_merged_tables,
)


def test_markdown_table_escapes_pipes():
    assert _markdown_table([["A|B", "C"], ["1", "2"]]) == (
        "|A\\|B|C|\n|---|---|\n|1|2|\n"
    )


def test_bbox_iou():
    assert _bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert _bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(_bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-6


def test_odl_table_nodes_and_rows():
    data = {
        "kids": [
            {"type": "paragraph", "content": "hi"},
            {
                "type": "table",
                "bounding box": [10, 20, 100, 80],
                "number of columns": 2,
                "rows": [
                    {"cells": [
                        {"kids": [{"content": "CWE"}]},
                        {"kids": [{"content": "Language Top-25"}]},
                    ]},
                    {"cells": [
                        {"kids": [{"content": "020: Input"}]},
                        {"kids": [{"content": "Python #6 16 22"}]},
                    ]},
                ],
            },
        ]
    }
    nodes = _odl_table_nodes(data)
    assert len(nodes) == 1
    assert _odl_table_to_rows(nodes[0]) == [
        ["CWE", "Language Top-25"],
        ["020: Input", "Python #6 16 22"],
    ]


def test_page_slices():
    md = "intro<!-- PAGE 1 -->\n|A|B|\n|---|---|\n|1|2|\n<!-- PAGE 2 -->\ntail"
    slices = _page_slices(md)
    assert [p for p, _, _ in slices] == [None, 1, 2]
    assert md[slices[1][1]:slices[1][2]].strip().startswith("|A|B|")


def test_repair_merged_tables_real_pdf(tmp_path):
    """End-to-end on arXiv 2408.02509v1 page 6 Table 1 (17 rows x 5 cols)."""
    pdf = Path(__file__).resolve().parents[1] / "2408.02509v1.pdf"
    if not pdf.is_file():
        return
    odl_md = (
        "<!-- PAGE 6 -->\n\nTABLE 1: Overview of the CWEs.\n\n"
        "|CWE|Language Top-25 CWE Rank Avg LoC Max LoC|\n|---|---|\n"
        "|020: Improper Input Validation|Python #6 16 22|\n"
        "|022: Path Traversal|Python #8 14 28|\n"
    )
    json_data = {
        "kids": [{
            "type": "table",
            "page number": 6,
            "bounding box": [105.707, 512.163, 506.29, 704.233],
            "number of columns": 2,
            "number of rows": 17,
            "rows": [
                {"cells": [
                    {"kids": [{"content": "CWE"}]},
                    {"kids": [{"content": "Language Top-25 CWE Rank Avg LoC Max LoC"}]},
                ]},
                {"cells": [
                    {"kids": [{"content": "020: Improper Input Validation"}]},
                    {"kids": [{"content": "Python #6 16 22"}]},
                ]},
            ],
        }]
    }
    fixed, count = repair_merged_tables(odl_md, pdf, json_data)
    assert count == 1
    assert "|CWE|Language|Top-25 CWE Rank|Avg LoC|Max LoC|" in fixed
    assert "|020: Improper Input Validation|Python|#6|16|22|" in fixed
    assert "TABLE 1: Overview" in fixed


def test_bbox_containment_caption_bbox():
    table = (100, 100, 500, 300)
    with_caption = (100, 80, 500, 300)
    assert _bbox_containment(table, with_caption) == 1.0
    assert _bbox_iou(table, with_caption) < 0.95


def test_replace_without_page_markers():
    md = "|CWE|Language Rank|\n|---|---|\n|020|Python #6|\n"
    out = _replace_in_page(md, 6, [["CWE", "Language Rank"]], "|CWE|Language|Rank|\n|---|---|---|\n|020|Python|#6|\n")
    assert "|CWE|Language|Rank|" in out
