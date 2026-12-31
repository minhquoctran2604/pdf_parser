import json
import shutil
import unicodedata
from pathlib import Path

import pytest

from pdf_parser.tests.golden_suite import eval as ge

HERE = Path(__file__).resolve().parent
SUITE = HERE / "golden_suite"


# --------------------------------------------------------------------------- #
# NID / edit distance
# --------------------------------------------------------------------------- #
def test_levenshtein_known_values():
    assert ge.levenshtein("kitten", "sitting") == 3
    assert ge.levenshtein([], [1, 2]) == 2
    assert ge.levenshtein(["a", "b"], ["a", "b"]) == 0


def test_nid_identical_is_one_and_whitespace_nfc_insensitive():
    a = "Báo cáo   năm 2024.\n"
    b = unicodedata.normalize("NFD", "báo cáo năm 2024")
    assert ge.nid(a, a) == 1.0
    assert ge.nid(a, b) == pytest.approx(1.0)


def test_nid_reordered_words_lower_score():
    gt = "mot hai ba bon"
    assert ge.nid(gt, gt) == 1.0
    reordered = "mot ba hai bon"
    score = ge.nid(reordered, gt)
    assert score == pytest.approx(0.5)
    assert ge.nid("", gt) == 0.0


# --------------------------------------------------------------------------- #
# Headings / MHS
# --------------------------------------------------------------------------- #
def test_extract_headings_levels_and_fenced_code_skipped():
    md = "# Title\n\n```python\n# not a heading\n```\n\n### 1.1 Sub\n"
    assert ge.extract_headings(md) == [(1, "title"), (3, "1.1 sub")]


def test_mhs_exact_level_and_text():
    gt = "# A\n\n## B\n\n### C\n"
    assert ge.score_mhs(gt, gt)["f1"] == 1.0
    wrong_level = "# A\n\n### B\n\n### C\n"
    res = ge.score_mhs(wrong_level, gt)
    assert res["matched"] == 2
    assert res["precision"] == pytest.approx(2 / 3)
    assert res["f1"] < 1.0


def test_mhs_missing_and_extra_headings():
    gt = "# A\n\n## B\n"
    res = ge.score_mhs("# A\n", gt)
    assert res["recall"] == pytest.approx(0.5)
    res2 = ge.score_mhs("# A\n\n## B\n\n## C\n", gt)
    assert res2["precision"] == pytest.approx(2 / 3)
    assert res2["matched"] == 2


# --------------------------------------------------------------------------- #
# Lists / exact-level accuracy
# --------------------------------------------------------------------------- #
def test_extract_list_items_levels_markers_and_continuation():
    md = (
        "1. Item one\n"
        "    1.1. Child one\n"
        "        a) Grandchild\n"
        "        đ) Grandchild two\n"
        "- Bullet\n"
        "    - Nested bullet with a long text\n"
        "      that wraps on the next line.\n"
    )
    items = ge.extract_list_items(md)
    assert [level for level, _ in items] == [0, 1, 2, 2, 0, 1]
    assert items[2][1] == "grandchild"
    assert "that wraps on the next line" in items[-1][1]


def test_list_exact_level_scores_high_when_same_and_low_when_flattened():
    gt = "1. One\n    1.1. Child\n        a) Grand\n"
    pred = "1. One\n    1.1. Child\n        a) Grand\n"
    res = ge.score_lists(pred, gt)
    assert res["f1"] == 1.0
    flat = "1. One\n1.1. Child\na) Grand\n"
    res2 = ge.score_lists(flat, gt)
    assert res2["matched"] == 1  # only the level-0 item still matches
    assert res2["f1"] == pytest.approx(1 / 3)


def test_list_extra_and_missing_items():
    gt = "- A\n- B\n- C\n"
    res = ge.score_lists("- A\n- B\n", gt)
    assert res["recall"] == pytest.approx(2 / 3)
    res2 = ge.score_lists("- A\n- B\n- C\n- D\n", gt)
    assert res2["precision"] == pytest.approx(3 / 4)


# --------------------------------------------------------------------------- #
# Tables / TEDS / TEDS-Struct
# --------------------------------------------------------------------------- #
def test_extract_md_table_rows_and_cells():
    md = "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n"
    tables = ge.extract_tables(md)
    assert len(tables) == 1
    rows = tables[0]["children"]
    assert len(rows) == 3
    assert [c["text"] for c in rows[1]["children"]] == ["1", "2"]


def test_extract_html_table_spans_and_multiline():
    html = (
        "<table>"
        "<tr><td rowspan=\"2\">N</td><td colspan=\"2\">K</td></tr>"
        "<tr><td>1</td><td>2</td></tr>"
        "<tr><td>a<br>b</td><td>x</td><td>y</td></tr>"
        "</table>"
    )
    table = ge.extract_tables(html)[0]
    first = table["children"][0]["children"]
    assert first[0]["rowspan"] == 2
    assert first[1]["colspan"] == 2
    assert table["children"][2]["children"][0]["text"] == "a b"


def test_teds_identical_table_is_one():
    md = "| A | B |\n|---|---|\n| 1 | 2 |\n"
    table = ge.extract_tables(md)[0]
    assert ge.teds(table, table) == 1.0
    assert ge.teds(table, table, structural=True) == 1.0


def test_teds_text_change_affects_teds_but_not_teds_struct():
    gt = ge.extract_tables("| A | B |\n|---|---|\n| 1 | 2 |\n")[0]
    pred = ge.extract_tables("| A | B |\n|---|---|\n| 1 | 9 |\n")[0]
    full = ge.teds(pred, gt)
    struct = ge.teds(pred, gt, structural=True)
    assert 0.5 < full < 1.0
    assert struct == 1.0


def test_teds_merged_table_vs_flat_table_is_lower_than_one():
    merged = (
        "<table>"
        "<tr><td colspan=\"2\">Head</td></tr>"
        "<tr><td>a</td><td>b</td></tr>"
        "</table>"
    )
    flat = "| Head |  |\n|---|---|\n| a | b |\n"
    t_merged = ge.extract_tables(merged)[0]
    t_flat = ge.extract_tables(flat)[0]
    assert ge.teds(t_flat, t_merged) < 1.0
    assert ge.teds(t_flat, t_merged, structural=True) < 1.0


def test_tree_edit_distance_known_tree_change():
    t1 = ge.extract_tables("| A |\n|---|\n| 1 |\n")[0]
    t2 = ge.extract_tables("| A |\n|---|\n| 1 |\n| 2 |\n")[0]
    # one row + one cell inserted = 2 node edits
    assert ge.tree_edit_distance(t1, t2) == 2
    assert ge.tree_edit_distance(t1, t1) == 0


def test_score_tables_missing_prediction_scores_zero():
    gt = "| A | B |\n|---|---|\n| 1 | 2 |\n"
    res = ge.score_tables("no table here", gt)
    assert res["teds"] == 0.0
    assert res["tables"][0]["matched"] is False


# --------------------------------------------------------------------------- #
# LaTeX
# --------------------------------------------------------------------------- #
def test_extract_latex_inline_and_block():
    md = (
        "Inline $a^2 + b^2$ and \\(c = 1\\).\n\n"
        "$$\\frac{a}{b}$$\n\n"
        "\\[\\sum_{i=1}^{n} x_i\\]\n\n"
        "```\n$not math$\n```\n"
    )
    exprs = ge.extract_latex(md)
    assert ("inline", "a^2 + b^2") in exprs
    assert ("inline", "c = 1") in exprs
    assert ("block", "\\frac{a}{b}") in exprs
    assert ("block", "\\sum_{i=1}^{n} x_i") in exprs
    assert len(exprs) == 4


def test_brace_fallback_accepts_balanced_and_rejects_unbalanced():
    assert ge.brace_check("\\frac{a}{b} + \\sum_{i=1}^{n} x_i")
    assert ge.brace_check("\\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}")
    assert not ge.brace_check("\\frac{a}{b")
    assert not ge.brace_check("\\begin{pmatrix} 1 & 2")
    assert not ge.brace_check("a} b{")


def test_validate_latex_brace_method_known_answers():
    res = ge.validate_latex(["x^2 + y^2", "\\frac{a}{b", "\\begin{matrix}1\\end{matrix}"],
                            method="brace")
    assert res["method"] == "brace"
    assert res["total"] == 3
    assert res["valid"] == 2
    assert res["rate"] == pytest.approx(2 / 3)
    assert "balanced-brace" in res["limitation"]


def test_katex_validator_when_available():
    if not ge.katex_method():
        pytest.skip("KaTeX CLI is not available")
    assert ge.katex_valid("x^2 + \\frac{a}{b}")
    assert not ge.katex_valid("\\frac{a}{b")


# --------------------------------------------------------------------------- #
# Images + leakage
# --------------------------------------------------------------------------- #
def test_extract_image_refs_basename_and_alt():
    md = "![Hình 1](<images/my chart.png>)\n![](imageFile1.png)\n"
    refs = ge.extract_image_refs(md)
    assert refs[0]["ref"] == "my chart.png"
    assert refs[0]["alt"] == "Hình 1"
    assert refs[1]["ref"] == "imageFile1.png"


def test_image_recall_precision_and_alias():
    gt = "![a](vector_chart.png)\n"
    pred = "![a](imageFile1.png)\n"
    aliases = {"imagefile1.png": "vector_chart.png"}
    res = ge.score_images(pred, gt, aliases)
    assert res["recall"] == 1.0
    assert res["precision"] == 1.0
    extra = "![a](imageFile1.png)\n![](logo_header.png)\n"
    res2 = ge.score_images(extra, gt, aliases)
    assert res2["recall"] == 1.0
    assert res2["precision"] == pytest.approx(0.5)
    missing = ge.score_images("", gt)
    assert missing["recall"] == 0.0


def test_axis_label_leakage_zero_and_nonzero():
    labels = ["Quý 1", "Quý 2", "Đơn vị: tỷ đồng"]
    clean = "![chart](vector_chart.png)\n\nHình 1. Biểu đồ.\n"
    assert ge.check_axis_leakage(clean, labels)["zero_leakage"] is True
    leaky = clean + "\nQuý 1\nQuý 2\n"
    res = ge.check_axis_leakage(leaky, labels)
    assert res["leaked"] == 2
    assert res["zero_leakage"] is False


# --------------------------------------------------------------------------- #
# Suite-level sanity
# --------------------------------------------------------------------------- #
def test_ground_truth_is_nfc_and_all_cases_present():
    cases = json.loads((SUITE / "synthetic_cases.json").read_text(encoding="utf-8"))["cases"]
    assert [c["case_id"] for c in cases] == list("abcdefghij")
    for case in cases:
        text = (SUITE / "ground_truth" / case["ground_truth_file"]).read_text(encoding="utf-8")
        assert text == unicodedata.normalize("NFC", text)
        assert text.strip()


def test_synthetic_pdfs_exist_with_text_layer_and_expected_pages():
    import fitz

    expected_pages = {"a": 2, "g": 2, "j": 2}
    cases = json.loads((SUITE / "synthetic_cases.json").read_text(encoding="utf-8"))["cases"]
    for case in cases:
        pdf = SUITE / case["pdf"]
        assert pdf.is_file(), case["pdf"]
        with fitz.open(str(pdf)) as doc:
            assert doc.page_count >= 1
            assert sum(len(page.get_text().strip()) for page in doc) > 0
            if case["case_id"] in expected_pages:
                assert doc.page_count == expected_pages[case["case_id"]]


def test_perfect_predictions_score_all_thresholds(tmp_path):
    cases = json.loads((SUITE / "synthetic_cases.json").read_text(encoding="utf-8"))["cases"]
    for case in cases:
        shutil.copyfile(
            SUITE / "ground_truth" / case["ground_truth_file"],
            tmp_path / f"{case['case_id']}.md",
        )
    evaluation = ge.evaluate_suite(
        tmp_path, SUITE / "ground_truth", SUITE / "synthetic_cases.json", method="brace"
    )
    assert all(row["result"] == "PASS" for row in evaluation["scorecard"]), evaluation["scorecard"]
    assert evaluation["metrics"]["Chart axis-label leakage"]["value"] == 0
    assert evaluation["metrics"]["NID"]["value"] == pytest.approx(1.0)
