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
