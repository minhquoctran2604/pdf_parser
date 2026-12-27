import unicodedata

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import utils


def test_unicode_nfc_nfd():
    nfd = "o\u031b\u0309"
    assert utils._normalize_ligatures_and_unicode(nfd) == "ở"


def test_vietnamese_letters_tones():
    assert utils._normalize_ligatures_and_unicode("đơưăâêô") == "đơưăâêô"


def test_heading_hierarchy_diacritics():
    assert utils._vn_keyword_heading_level("Điều 1. Nguyên tắc") == 4


def test_heading_numbered():
    out = utils._normalize_headings("## 1.1. Phương pháp trích xuất\n")
    assert "### 1.1. Phương pháp trích xuất" in out


def test_paragraph_page_break():
    md = "Dòng đầu\nDòng tiếp theo.\n"
    assert "Dòng đầu Dòng tiếp theo." in utils._rejoin_soft_wrapped_paragraphs(md)


def test_paragraph_column_break():
    md = "Cột trái.\n\nCột phải."
    assert "Cột trái." in utils._rejoin_soft_wrapped_paragraphs(md)


def test_end_of_line_hyphenation():
    md = "công-\nnghiệp"
    assert "công nghiệp" in utils._rejoin_soft_wrapped_paragraphs(md)


def test_header_repeated():
    md = "Header\n\nBody one.\n\n<!-- PAGE 2 -->\n\nHeader\n\nBody two.\n"
    out = utils._strip_repeated_headers_footers(md)
    assert out.count("Header") == 0


def test_footer_page_numbers():
    md = "Body one.\n\nTrang 1 / 10\n\n<!-- PAGE 2 -->\n\nBody two.\n\nTrang 2 / 10\n"
    out = utils._strip_repeated_headers_footers(md)
    assert "Trang 1 / 10" not in out and "Trang 2 / 10" not in out


def test_whitespace_punctuation():
    assert utils._normalize_vietnamese_punctuation("a , b") == "a, b"


def test_ligatures():
    assert utils._normalize_ligatures_and_unicode("\ufb01le") == "file"


def test_curly_quotes():
    assert utils._normalize_vietnamese_punctuation("“ text ”") == "“text”"


def test_em_dashes():
    assert utils._normalize_vietnamese_punctuation("a—b") == "a — b"


def test_footnotes():
    md = "Thân văn.\n\n1. Ghi chú.\n"
    assert "1. Ghi chú." in utils.postprocess_opendataloader_markdown(md)


def test_inline_bold_italic():
    md = "**chữ in đậm** và *chữ in nghiêng*"
    assert "**chữ in đậm**" in utils._normalize_vietnamese_punctuation(md)


def test_admin_structure():
    assert utils._vn_keyword_heading_level("Điều 2. Cơ cấu tổ chức") == 4


def test_two_column_reading_order():
    md = "Trái.\n\nPhải."
    out = utils._rejoin_soft_wrapped_paragraphs(md)
    assert out.find("Trái.") < out.find("Phải.")
