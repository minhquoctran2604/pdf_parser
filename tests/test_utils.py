from PIL import Image

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils


# --------------------------------------------------------------- logo captions
def test_shorten_logo_caption_keeps_long_non_logo_caption():
    caption = "Biểu đồ cột thể hiện doanh thu theo từng quý của công ty trong năm 2024, " \
              "với trục hoành là các quý và trục tung là giá trị doanh thu tính bằng tỷ đồng."
    assert len(caption) > 100
    assert utils.shorten_logo_caption(caption) == caption


def test_shorten_logo_caption_shortens_real_logo():
    assert utils.shorten_logo_caption("Logo Vinamilk với nền xanh dương") == "Logo Vinamilk"


def test_shorten_logo_caption_logo_with_stopword_gives_plain_logo():
    assert utils.shorten_logo_caption("Đây là logo của công ty ABC") == "Logo"


def test_shorten_logo_caption_long_logo_caption_is_short():
    caption = "Logo CôngTyRấtDài " + "x" * 150
    result = utils.shorten_logo_caption(caption)
    assert len(result) <= 103
    assert result.startswith("Logo")


def test_shorten_logo_caption_empty():
    assert utils.shorten_logo_caption("") == ""


# --------------------------------------------------------------- garbage text
def test_clean_garbage_text_keeps_formulas_code_cjk_and_vietnamese():
    kept = [
        "Phân tích tài liệu tiếng Việt: báo cáo năm 2024 có 12 bảng.",
        r"$$\frac{a}{b} = \sum_{i=1}^{n} x_i$$",
        r"\begin{cases} x = 1 \\ y = 2 \end{cases}",
        "def solve(x):",
        "    return x ** 2  # bình phương",
        "if (a && b) { console.log(\"hi\"); }",
        "| Cột A | Cột B |",
        "报告标题：2024 年度总结",
        "日本語のテキストです。",
        "한국어 문장입니다.",
        "نص عربي عادي",
    ]
    text = "\n".join(kept)
    assert utils.clean_garbage_text(text) == text


def test_clean_garbage_text_removes_only_garbage_lines():
    text = "\n".join(
        [
            "Dòng tốt",
            "\ufffd\ufffd\ufffd\ufffd",
            "\x00\x01\x02\x03",
            "abc\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd",
            "",
            "$$E = mc^2$$",
        ]
    )
    cleaned = utils.clean_garbage_text(text)
    lines = cleaned.split("\n")
    assert "Dòng tốt" in lines
    assert "$$E = mc^2$$" in lines
    assert "" in lines
    assert "\ufffd\ufffd\ufffd\ufffd" not in lines
    assert "\x00\x01\x02\x03" not in lines
    assert "abc\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd" not in lines
    assert len(lines) == 3


def test_clean_garbage_text_keeps_line_with_one_bad_char_in_text():
    line = "Nội dung có một ký tự lạ \ufffd ở giữa."
    assert utils.clean_garbage_text(line) == line


# --------------------------------------------------------------- image hashing
def test_image_content_hash_detects_duplicates_across_formats():
    img = Image.new("RGB", (64, 48), (10, 20, 30))
    copy = img.copy()
    rgba = Image.new("RGBA", (64, 48), (10, 20, 30, 255))
    assert utils.image_content_hash(img) == utils.image_content_hash(copy)
    assert utils.image_content_hash(img) == utils.image_content_hash(rgba)


def test_image_content_hash_differs_for_different_content_or_size():
    a = Image.new("RGB", (64, 48), (10, 20, 30))
    b = Image.new("RGB", (64, 48), (10, 20, 31))
    c = Image.new("RGB", (65, 48), (10, 20, 30))
    assert utils.image_content_hash(a) != utils.image_content_hash(b)
    assert utils.image_content_hash(a) != utils.image_content_hash(c)


# --------------------------------------------------------------- image resize
def test_resize_image_to_pixel_limit_downscales_and_keeps_aspect():
    img = Image.new("RGB", (2000, 1000), (100, 100, 100))
    resized = utils.resize_image_to_pixel_limit(img, max_pixels=100_000)
    assert resized.width * resized.height <= 100_000
    assert abs(resized.width / resized.height - 2.0) < 0.01


def test_resize_image_to_pixel_limit_keeps_small_image_and_handles_disabled():
    img = Image.new("RGB", (100, 100), (100, 100, 100))
    assert utils.resize_image_to_pixel_limit(img, max_pixels=1_000_000) is img
    assert utils.resize_image_to_pixel_limit(img, max_pixels=0) is img
    assert utils.resize_image_to_pixel_limit(img, max_pixels=None) is img


# --------------------------------------------------------------- markdown refs
def test_replace_md_image_refs_keeps_original_image_and_adds_caption_below():
    text = (
        "Mở đầu\n\n"
        "![Hình 1](images/imageFile1.png)\n\n"
        "![Hình 1 lần nữa](images/imageFile1.png)\n"
    )
    out = utils.replace_md_image_refs(
        text, "imageFile1.png", first="\n\nCAPTION_1\n", later="\n\nCAPTION_LATER\n"
    )
    assert out.count("![Hình 1](images/imageFile1.png)") == 1
    assert out.count("![Hình 1 lần nữa](images/imageFile1.png)") == 1
    assert "![Hình 1](images/imageFile1.png)\n\nCAPTION_1\n" in out
    assert "![Hình 1 lần nữa](images/imageFile1.png)\n\nCAPTION_LATER\n" in out
    assert out.index("CAPTION_1") < out.index("CAPTION_LATER")


def test_replace_md_image_refs_angle_brackets_and_simple_name():
    text = "![a](<my images/image file.png>)\n![](img_0.png)\n"
    out = utils.replace_md_image_refs(text, "image file.png", first="\n\nCAP\n", later="")
    assert "![a](<my images/image file.png>)\n\nCAP\n" in out
    out2 = utils.replace_md_image_refs(text, "img_0.png", first="\n\nCAP2\n", later="")
    assert "![](img_0.png)\n\nCAP2\n" in out2
    assert utils.contains_md_image_ref(text, "image file.png")
    assert utils.contains_md_image_ref(text, "img_0.png")
    assert not utils.contains_md_image_ref(text, "missing.png")


def test_replace_md_image_refs_can_replace_instead_of_keep():
    text = "![a](imageFile1.png)"
    out = utils.replace_md_image_refs(text, "imageFile1.png", first="CAP", later="", keep_original=False)
    assert out == "CAP"


# --------------------------------------------------------------- misc helpers
def test_collapse_repeated_words_and_clean_caption():
    assert utils.collapse_repeated_words("abc abc abc abc", max_repeat=2) == "abc abc"
    cleaned = utils.clean_caption("  Một   bức ảnh\n\nđẹp  ")
    assert cleaned == "Một bức ảnh đẹp"


# ----------------------------------------- OpenDataLoader markdown postprocess
def test_postprocess_removes_empty_tables_and_keeps_real_table():
    md = (
        "| CWE | Language |\n"
        "|---|---|\n"
        "| 020 | Python |\n\n"
        "| |\n"
        "|---|\n\n"
        "| |\n"
        "|---|\n"
    )
    out = utils.postprocess_opendataloader_markdown(md)
    assert "| CWE | Language |" in out
    assert "| 020 | Python |" in out
    assert "| |" not in out
    assert out.endswith("\n")


def test_postprocess_keeps_simple_text_unchanged():
    assert utils.postprocess_opendataloader_markdown("Nội dung\n") == "Nội dung\n"
    assert utils.postprocess_opendataloader_markdown("") == ""


def test_postprocess_converts_one_column_code_table_to_fence():
    md = "|@app.route('/x') def f():<br>    # &lt;tag&gt;<br>    return 1|\n|---|\n"
    out = utils.postprocess_opendataloader_markdown(md)
    assert "```python\n@app.route('/x') def f():\n# <tag>\nreturn 1\n```" in out
    assert "&lt;" not in out


def test_postprocess_normalizes_headings_and_captions():
    md = (
        "## Practical Attacks against Black-box Code Completion Engines\n\n"
        "# arXiv:2408.02509v1 [cs.CR] 5 Aug 2024\n\n"
        "### 1. Introduction\n\n"
        "#### 3.1. Attacker’s Goal\n\n"
        "# Algorithm 1: Attack string optimization.\n\n"
        "## References\n\n"
        "- Figure 1: Example figure caption.\n\n"
        "We evaluate our attack at a temperature of 0.4 in all other experiments setup in [15]. 5.4. Case Studies\n\n"
        "Body text.\n"
    )
    out = utils.postprocess_opendataloader_markdown(md)
    assert out.startswith("# Practical Attacks against Black-box Code Completion Engines\n")
    assert "\narXiv:2408.02509v1 [cs.CR] 5 Aug 2024\n" in out
    assert "# arXiv" not in out
    assert "\n## 1. Introduction\n" in out
    assert "\n### 3.1. Attacker’s Goal\n" in out
    assert "\n## References\n" in out
    assert "\nAlgorithm 1: Attack string optimization.\n" in out
    assert "# Algorithm" not in out
    assert "Figure 1: Example figure caption." in out
    assert "- Figure 1:" not in out
    assert "\n### 5.4. Case Studies\n\nBody text." in out


# ------------------------------------------------------- OpenDataLoader lists
def _list_para(content, x0, top, x1=500.0, bottom=None, font="NotoSerif-Regular", page=1):
    return {
        "type": "paragraph", "content": content, "font": font,
        "bounding box": [x0, top - 14.0 if bottom is None else bottom, x1, top],
        "page number": page,
    }


def _list_item(content, x0, top, x1=500.0, bottom=None, kids=None, page=1):
    node = {
        "type": "list item", "content": content, "page number": page,
        "bounding box": [x0, top - 14.0 if bottom is None else bottom, x1, top],
    }
    if kids:
        node["kids"] = kids
    return node


def _list_node(items, x0, top, bottom, x1=500.0, page=1, numbering="unordered"):
    return {
        "type": "list", "page number": page, "numbering style": numbering,
        "bounding box": [x0, bottom, x1, top], "list items": items,
    }


def test_list_repair_rejoins_marker_only_numbered_items_from_json():
    md = "<!-- PAGE 1 -->\n\n- 1.\n- 2.\n- 3.\n\nItem one body.\nItem two body.\nItem three body.\n"
    doc = {"number of pages": 1, "kids": [
        _list_node(
            [_list_item("1.", 76.2, 260.0, x1=84.0),
             _list_item("2.", 76.2, 246.0, x1=84.0),
             _list_item("3.", 76.2, 232.0, x1=84.0)],
            76.2, 260.0, 218.0, numbering="ordered"),
        _list_para("Item one body.\nItem two body.\nItem three body.",
                   85.9, 260.0, bottom=218.4),
    ]}
    out = utils.postprocess_opendataloader_markdown(md, json_data=doc)
    assert "1. Item one body." in out
    assert "2. Item two body." in out
    assert "3. Item three body." in out
    assert "\n- 1." not in out


def test_list_repair_keeps_numbering_and_nested_bullets_from_tree():
    md = (
        "- Parent one.\n"
        "  - 1. Child one.\n"
        "  - 2. Child two.\n"
        "- Parent two.\n"
    )
    nested = _list_node(
        [_list_item("1. Child one.", 74.7, 350.0),
         _list_item("2. Child two.", 74.7, 336.0)],
        74.7, 350.0, 322.0, numbering="ordered")
    doc = {"number of pages": 1, "kids": [
        _list_node(
            [_list_item("• Parent one.", 56.7, 356.0, kids=[nested]),
             _list_item("• Parent two.", 56.7, 300.0)],
            56.7, 356.0, 286.0, numbering="unordered"),
    ]}
    out = utils.postprocess_opendataloader_markdown(md, json_data=doc)
    assert "- Parent one.\n    1. Child one.\n    2. Child two.\n- Parent two." in out
    assert "•" not in out


def test_list_repair_folds_stray_marker_paragraph_by_x_indent():
    md = "- 1. Parent item.\n  - a. Child item.\n\ni. Stray grandchild.\n"
    nested = _list_node([_list_item("a. Child item.", 74.7, 430.0)],
                        74.7, 430.0, 416.0)
    doc = {"number of pages": 1, "kids": [
        _list_node([_list_item("1. Parent item.", 56.7, 444.0, kids=[nested])],
                   56.7, 444.0, 416.0, numbering="ordered"),
        _list_para("i. Stray grandchild.", 92.7, 412.0),
    ]}
    out = utils.postprocess_opendataloader_markdown(md, json_data=doc)
    assert "1. Parent item.\n    - Child item.\n        - Stray grandchild." in out
    assert "\ni. Stray" not in out


def test_list_repair_definition_style_list():
    md = (
        "Cache Key\n\n"
        "A composite value built from the request target.\nSafe Method\n\n"
        "A method that does not change server state.\nIdempotent Method\n\n"
        "A method where repeated identical requests have the same effect.\n"
    )
    doc = {"number of pages": 1, "kids": [
        _list_para("Cache Key", 56.7, 681.8, bottom=669.3, font="Helvetica-Bold"),
        _list_para("A composite value built from the request target.\nSafe Method",
                   56.7, 666.5, bottom=634.3, font="Helvetica"),
        _list_para("A method that does not change server state.\nIdempotent Method",
                   56.7, 631.5, bottom=599.3, font="Helvetica"),
        _list_para("A method where repeated identical requests have the same effect.",
                   92.7, 596.5, bottom=584.3, font="Helvetica"),
    ]}
    out = utils.postprocess_opendataloader_markdown(md, json_data=doc)
    assert (
        "- **Cache Key**\n"
        "    - A composite value built from the request target.\n"
        "- **Safe Method**\n"
        "    - A method that does not change server state.\n"
        "- **Idempotent Method**\n"
        "    - A method where repeated identical requests have the same effect."
    ) in out


def test_list_repair_does_not_turn_single_bold_keyword_into_definition():
    md = "MUST\n\nThis is a paragraph after a bold keyword.\n"
    doc = {"number of pages": 1, "kids": [
        _list_para("MUST", 65.9, 600.0, bottom=590.0, font="NotoSerif-Bold"),
        _list_para("This is a paragraph after a bold keyword.", 65.9, 588.0, bottom=570.0),
    ]}
    out = utils.postprocess_opendataloader_markdown(md, json_data=doc)
    assert "- **MUST**" not in out
    assert out.startswith("MUST\n")


def test_list_repair_keeps_item_code_block_as_fence():
    md = (
        "- 1. First item introduces code:\n"
        "Content-Range: bytes 734-1233/1234\n"
        "- 2. Second item follows.\n"
    )
    kid = _list_para("Content-Range: bytes 734-1233/1234", 74.7, 520.0,
                     bottom=505.0, font="Courier")
    doc = {"number of pages": 1, "kids": [
        _list_node(
            [_list_item("1. First item introduces code:", 56.7, 543.0, kids=[kid]),
             _list_item("2. Second item follows.", 56.7, 500.0)],
            56.7, 543.0, 486.0, numbering="ordered"),
    ]}
    out = utils.postprocess_opendataloader_markdown(md, json_data=doc)
    assert (
        "1. First item introduces code:\n\n"
        "    ```\n"
        "    Content-Range: bytes 734-1233/1234\n"
        "    ```\n"
        "2. Second item follows."
    ) in out


def test_list_repair_skips_list_nodes_without_markers():
    md = "- 1.0 during the optimization step\n- 2.5 during the evaluation\n"
    doc = {"number of pages": 1, "kids": [
        _list_node([_list_item("1.0 during the optimization step", 56.7, 400.0),
                    _list_item("2.5 during the evaluation", 56.7, 386.0)],
                   56.7, 400.0, 372.0),
    ]}
    out = utils.postprocess_opendataloader_markdown(md, json_data=doc)
    assert out.strip() == md.strip()


def test_postprocess_without_json_leaves_engine_list_markdown():
    md = "- 1. First item.\n- 2. Second item.\n"
    assert utils.postprocess_opendataloader_markdown(md) == md


def test_postprocess_rejoins_soft_wrapped_paragraphs_and_keeps_compounds():
    md = (
        "Code completion pro-\ncess works with black-\nbox models.\n\n"
        "Use a black-box test.\n"
    )
    out = utils.postprocess_opendataloader_markdown(md)
    assert "Code completion process works with black-box models." in out
    assert "Use a black-box test." in out
    assert "pro-cess" not in out


def test_normalize_headings_skips_fenced_code_lines():
    md = "# Title\n\n```python\n# a comment\n```\n\n## 1. Intro\n"
    out = utils.postprocess_opendataloader_markdown(md)
    assert "```python\n# a comment\n```" in out
    assert "# a comment" in out


# ------------------------------------------- list taxonomy cases (one test each)
def _table_node(rows, x0, top, bottom=720.0):
    return {
        "type": "table", "bounding box": [x0, bottom, 500.0, top],
        "rows": [
            {"type": "table row", "cells": [
                {"type": "table cell", "kids": [{"type": "paragraph", "content": c}]}
                for c in row
            ]}
            for row in rows
        ],
    }


def _run(md, doc):
    return utils.postprocess_opendataloader_markdown(md, json_data=doc)


def test_taxonomy_bullet_char():
    for glyph in ("•", "◦"):
        # engine emits each item as its own node/bullet line
        item1 = _list_item(f"{glyph} Alpha item.", 56.7, 700.0)
        item2 = _list_item(f"{glyph} Beta item.", 56.7, 684.0)
        doc = {"number of pages": 1, "kids": [
            _list_node([item1, item2], 56.7, 700.0, 670.0)
        ]}
        raw = f"- {glyph} Alpha item.\n- {glyph} Beta item.\n"
        out = _run(raw, doc)
        assert "- Alpha item.\n- Beta item." in out
        assert glyph not in out


def test_taxonomy_bullet_hyphen_endash_asterisk_square_circle():
    cases = {
        "hyphen": ("-", "- Alpha item.\n- Beta item."),
        "endash": ("–", "- Alpha item.\n- Beta item."),
        "asterisk": ("*", "- Alpha item.\n- Beta item."),
        "square": ("▪", "- Alpha item.\n- Beta item."),
        "circle": ("o", "- Alpha item.\n- Beta item."),
    }
    for name, (mark, expected) in cases.items():
        item1 = _list_item(f"{mark} Alpha item.", 56.7, 700.0)
        item2 = _list_item(f"{mark} Beta item.", 56.7, 684.0)
        doc = {"number of pages": 1, "kids": [
            _list_node([item1, item2], 56.7, 700.0, 670.0)
        ]}
        raw = f"- {mark} Alpha item.\n- {mark} Beta item.\n"
        out = _run(raw, doc)
        assert expected in out, name
        assert f"- {mark} " not in out, name


def test_taxonomy_numbered_variants_one_to_one():
    variants = [
        ("1.", ["1. One.", "2. Two."], "1. One.\n2. Two."),
        ("1)", ["1) One.", "2) Two."], "1. One.\n2. Two."),
        ("(1)", ["(1) One.", "(2) Two."], "1. One.\n2. Two."),
    ]
    for name, contents, expected in variants:
        items = [_list_item(contents[0], 56.7, 700.0),
                 _list_item(contents[1], 56.7, 684.0)]
        doc = {"number of pages": 1, "kids": [
            _list_node(items, 56.7, 700.0, 670.0, numbering="ordered")
        ]}
        raw = "\n".join(f"- {c}" for c in contents) + "\n"
        out = _run(raw, doc)
        assert expected in out, name
        assert ")" not in out and "(1)" not in out, name


def test_taxonomy_lettered_and_roman_markers():
    variants = [
        ("a.", ["a. One.", "b. Two."]),
        ("a)", ["a) One.", "b) Two."]),
        ("i.", ["i. One.", "ii. Two."]),
    ]
    for name, contents in variants:
        items = [_list_item(contents[0], 56.7, 700.0),
                 _list_item(contents[1], 56.7, 684.0)]
        doc = {"number of pages": 1, "kids": [
            _list_node(items, 56.7, 700.0, 670.0)
        ]}
        raw = "\n".join(f"- {c}" for c in contents) + "\n"
        out = _run(raw, doc)
        assert "- One.\n- Two." in out, name
        for prefix in ("a.", "a)", "i.", "ii."):
            assert f"- {prefix}" not in out, name


def test_taxonomy_nested_multilevel_with_embedded_and_stray_markers():
    deep = _list_node(
        [_list_item("i. Level three item.", 92.7, 650.0)],
        74.7, 650.0, 636.0,
    )
    mid = _list_node(
        [_list_item("a. Level two item.", 74.7, 670.0, kids=[deep])],
        74.7, 670.0, 636.0,
    )
    top = _list_node(
        [_list_item("1. Level one first.", 56.7, 700.0, kids=[mid]),
         _list_item("2. Level one second.\na. Level two under second.", 56.7, 620.0)],
        56.7, 700.0, 606.0, numbering="ordered",
    )
    stray = _list_para("i. Level three under second.", 92.7, 592.0)
    doc = {"number of pages": 1, "kids": [top, stray]}
    raw = (
        "- 1. Level one first.\n"
        "     - a. Level two item.\n"
        "       - i. Level three item.\n"
        "- 2. Level one second.\n"
        "a. Level two under second.\n\n"
        "i. Level three under second.\n"
    )
    out = _run(raw, doc)
    assert (
        "1. Level one first.\n"
        "    - Level two item.\n"
        "        - Level three item.\n"
        "2. Level one second.\n"
        "    - Level two under second.\n"
        "        - Level three under second."
    ) in out


def test_taxonomy_mixed_bullet_numbered_sublist():
    child = _list_node(
        [_list_item("1. Numbered child one.", 74.7, 350.0),
         _list_item("2. Numbered child two.", 74.7, 336.0)],
        74.7, 350.0, 322.0, numbering="ordered",
    )
    doc = {"number of pages": 1, "kids": [
        _list_node([_list_item("• Bullet parent.", 56.7, 370.0, kids=[child])],
                   56.7, 370.0, 322.0),
    ]}
    raw = "- Bullet parent.\n  - 1. Numbered child one.\n  - 2. Numbered child two.\n"
    out = _run(raw, doc)
    assert "- Bullet parent.\n    1. Numbered child one.\n    2. Numbered child two." in out


def test_taxonomy_multi_paragraph_item():
    doc = {"number of pages": 1, "kids": [
        _list_node(
            [_list_item("1. First item.\nContinuation paragraph of first.", 56.7, 700.0),
             _list_item("2. Second item.", 56.7, 650.0)],
            56.7, 700.0, 640.0, numbering="ordered"),
    ]}
    raw = "- 1. First item.\n\n    Continuation paragraph of first.\n- 2. Second item.\n"
    out = _run(raw, doc)
    assert (
        "1. First item.\n\n    Continuation paragraph of first.\n2. Second item."
    ) in out


def test_taxonomy_item_with_code_title():
    kid = _list_para("def f(x):\n    return x", 74.7, 680.0, bottom=660.0, font="Courier")
    doc = {"number of pages": 1, "kids": [
        _list_node(
            [_list_item("1. First item introduces code:", 56.7, 700.0, kids=[kid]),
             _list_item("2. Second item.", 56.7, 640.0)],
            56.7, 700.0, 630.0, numbering="ordered"),
    ]}
    raw = "- 1. First item introduces code:\n\n    def f(x):\n        return x\n\n- 2. Second item.\n"
    out = _run(raw, doc)
    assert (
        "1. First item introduces code:\n\n    ```\n"
        "    def f(x):\n        return x\n    ```\n2. Second item."
    ) in out


def test_taxonomy_definition_list():
    md = "**Cache Key**\n\nA composite value.\n\n**Safe Method**\n\nA method that does not change state.\n"
    doc = {"number of pages": 1, "kids": [
        {"type": "paragraph", "content": "Cache Key", "font": "NotoSerif-Bold",
         "bounding box": [56.7, 686.0, 150.0, 700.0]},
        _list_para("A composite value.", 74.7, 676.0),
        {"type": "paragraph", "content": "Safe Method", "font": "NotoSerif-Bold",
         "bounding box": [56.7, 646.0, 150.0, 660.0]},
        _list_para("A method that does not change state.", 74.7, 636.0),
    ]}
    out = _run(md, doc)
    assert "- **Cache Key**\n    - A composite value." in out
    assert "- **Safe Method**\n    - A method that does not change state." in out


def test_taxonomy_list_across_page_break():
    md = (
        "<!-- PAGE 1 -->\n\n- 1. Pre one.\n- 2. Pre two.\n\n"
        "<!-- PAGE 2 -->\n\n- 3. Post one.\n- 4. Post two.\n"
    )
    doc = {"number of pages": 2, "kids": [
        _list_node([_list_item("1. Pre one.", 56.7, 100.0, page=1),
                    _list_item("2. Pre two.", 56.7, 86.0, page=1)],
                   56.7, 100.0, 72.0, page=1, numbering="ordered"),
        _list_node([_list_item("3. Post one.", 56.7, 700.0, page=2),
                    _list_item("4. Post two.", 56.7, 686.0, page=2)],
                   56.7, 700.0, 672.0, page=2, numbering="ordered"),
    ]}
    out = _run(md, doc)
    assert "1. Pre one.\n2. Pre two." in out
    assert "3. Post one.\n4. Post two." in out


def test_taxonomy_list_across_columns_stays_one_level():
    items = []
    for i in range(3):
        items.append(_list_item(f"{i + 1}. Left {i + 1}.", 56.7, 700.0 - 14 * i, page=1))
    for i in range(3):
        items.append(_list_item(f"{i + 4}. Right {i + 1}.", 309.0, 742.0 - 14 * i, page=1))
    doc = {"number of pages": 1, "kids": [
        _list_node(items, 56.7, 742.0, 620.0, numbering="ordered"),
    ]}
    raw = "\n".join(f"- {it['content']}" for it in items) + "\n"
    out = _run(raw, doc)
    assert (
        "1. Left 1.\n2. Left 2.\n3. Left 3.\n"
        "4. Right 1.\n5. Right 2.\n6. Right 3."
    ) in out
    assert "    4. Right 1." not in out


def test_taxonomy_list_in_footnote():
    footnote_label = _list_para("Footnotes:", 68.7, 135.5)
    doc = {"number of pages": 1, "kids": [
        footnote_label,
        _list_node(
            [_list_item("1. Footnote one cites section 5.", 56.7, 114.3),
             _list_item("2. Footnote two cites section 6.", 56.7, 100.0)],
            56.7, 114.3, 86.0, numbering="ordered"),
    ]}
    md = "Footnotes:\n\n- 1. Footnote one cites section 5.\n- 2. Footnote two cites section 6.\n"
    out = _run(md, doc)
    assert "Footnotes:\n\n1. Footnote one cites section 5.\n2. Footnote two cites section 6." in out
    assert "Footnotes:." not in out


def test_taxonomy_checklist_paragraphs_and_list_items():
    doc = {"number of pages": 1, "kids": [
        _list_para("☐ Empty task one.", 56.7, 100.0),
        _list_para("☑ Checked task two.", 56.7, 86.0),
    ]}
    md = "☐ Empty task one.\n\n☑ Checked task two.\n"
    out = _run(md, doc)
    assert "- [ ] Empty task one.\n- [x] Checked task two." in out
    assert "☐" not in out and "☑" not in out

    merged = _list_item("☐ Empty task one.\n☑ Checked task two.", 56.7, 100.0,
                        bottom=72.0)
    doc2 = {"number of pages": 1, "kids": [
        _list_node([merged], 56.7, 100.0, 72.0),
    ]}
    out2 = _run("- ☐ Empty task one.\n☑ Checked task two.\n", doc2)
    assert "- [ ] Empty task one.\n- [x] Checked task two." in out2


def test_taxonomy_item_with_table():
    table = _table_node([["Field", "Meaning"],
                         ["Cache-Control", "Directives for caching"]],
                        74.7, 680.0, bottom=650.0)
    doc = {"number of pages": 1, "kids": [
        _list_node(
            [_list_item("1. First item introduces a table:", 56.7, 700.0, kids=[table]),
             _list_item("2. Second item follows.", 56.7, 630.0)],
            56.7, 700.0, 620.0, numbering="ordered"),
    ]}
    md = (
        "- 1. First item introduces a table:\n\n"
        "| Field | Meaning |\n|---|---|\n"
        "| Cache-Control | Directives for caching |\n\n"
        "- 2. Second item follows.\n"
    )
    out = _run(md, doc)
    assert (
        "1. First item introduces a table:\n\n"
        "    | Field | Meaning |\n    |---|---|\n"
        "    | Cache-Control | Directives for caching |\n\n"
        "2. Second item follows."
    ) in out
    # the engine table block must be consumed, not duplicated
    assert out.count("| Cache-Control |") == 1


def test_taxonomy_markerless_indented_stays_paragraph():
    md = (
        "Alpha entry names the owner.\nBeta entry names the team.\n"
        "Gamma entry names the date.\n"
    )
    doc = {"number of pages": 1, "kids": [
        _list_para(md.strip(), 74.7, 100.0, bottom=60.0),
    ]}
    out = _run(md, doc)
    assert "- " not in out
    assert "Alpha entry names the owner." in out
    assert "Gamma entry names the date." in out


def test_sparse_merged_table_with_tab_header_compacts_to_two_columns():
    # Sacombank promotion table: header split across a tab line + dangling
    # cell, body staggered over six columns with empty spacers.
    md = (
        "Người được giới thiệu: Tặng tiền.\n"
        "\tSố lượt giới thiệu trong\t\tMức tặng\t\t\n"
        "tháng||||| | Dưới 10 lượt |  |  | 30.000 VND/lượt |  |  | "
        "|---|---|---|---|---|---| "
        "|  | Từ 10 đến dưới 20 lượt |  |  | 40.000 VND/lượt |  | "
        "| Từ 20 lượt trở lên |  |  | 50.000 VND/lượt |  |  |\n"
    )
    out = _run(md, None)
    assert "| Số lượt giới thiệu trong tháng | Mức tặng |" in out
    assert "| Dưới 10 lượt | 30.000 VND/lượt |" in out
    assert "| Từ 10 đến dưới 20 lượt | 40.000 VND/lượt |" in out
    assert "| Từ 20 lượt trở lên | 50.000 VND/lượt |" in out
