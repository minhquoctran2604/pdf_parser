"""Tests for the selective OCR branch (rule parse vs OCR, modes, fallback, VN merge)."""
from __future__ import annotations

import hashlib
import io
import json
import socket
from types import SimpleNamespace
from pathlib import Path

import pytest

from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import ocr_branch
from pdf_parser.TranVanMinhQuoc.PDFParser.Shared.OpenDataLoaderConverter import (
    OpenDataLoaderConverter,
)


# ------------------------------------------------------------------ helpers
class FakeClient:
    def __init__(self, output="| A | B |\n|---|---|\n| 1 | 2 |", exc=None, delay=0.0):
        self.output = output
        self.exc = exc
        self.delay = delay
        self.calls = 0
        self.images = []

    def ocr_image(self, png_bytes, prompt=None):
        import time

        self.calls += 1
        self.images.append(png_bytes)
        if self.delay:
            time.sleep(self.delay)
        if self.exc is not None:
            raise self.exc
        return self.output


class FakePage:
    def __init__(self, text="", spans=None, tables=None, dict_tables=None):
        self.text = text
        self.spans = spans or []
        self.tables = tables or []
        self.dict_tables = dict_tables or []

    def get_text(self, kind="text"):
        if kind == "dict":
            return {
                "blocks": [
                    {"lines": [{"spans": self.spans}]}
                ]
            }
        return self.text

    def find_tables(self, strategy=None):
        class _Found:
            def __init__(self, tables):
                self.tables = tables

        items = self.dict_tables if strategy == "text" else self.tables

        class _Table:
            def __init__(self, rows):
                self.rows = rows

            def extract(self):
                return self.rows

        return _Found([_Table(rows) for rows in items])


def _make_pdf(path, pages):
    """pages: list of list of text lines.  Empty list makes a blank/scanned page."""
    pymupdf = pytest.importorskip("pymupdf")
    font_path = Path(__file__).resolve().parents[1] / "tests" / "golden_suite" / "fonts" / "DejaVuSans.ttf"
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=500, height=400)
        needs_unicode = any(any(ord(ch) > 127 for ch in line) for line in lines)
        if needs_unicode and font_path.is_file():
            page.insert_font(fontname="dv", fontfile=str(font_path))
        y = 60
        for line in lines:
            page.insert_text((30, y), line, fontname="dv" if needs_unicode else "helv")
            y += 18
        if not lines:
            page.draw_rect(pymupdf.Rect(40, 40, 300, 300), color=(0, 0, 0), width=2)
    doc.save(str(path))
    doc.close()


def _make_odl_convert(markdown, page_count=1):
    def fake_convert(**kwargs):
        out = Path(kwargs["output_dir"])
        for path in kwargs["input_path"]:
            stem = Path(path).stem
            (out / f"{stem}.md").write_text(markdown, encoding="utf-8")
            (out / f"{stem}.json").write_text(
                json.dumps({"number of pages": page_count, "kids": []}), encoding="utf-8"
            )

    return fake_convert


# ------------------------------------------------------------------ modes
def test_ocr_mode_defaults_off_and_rejects_unknown(monkeypatch, caplog):
    monkeypatch.delenv(ocr_branch.ENV_MODE, raising=False)
    assert ocr_branch.get_ocr_mode() == "off"
    assert ocr_branch.is_active() is False
    monkeypatch.setenv(ocr_branch.ENV_MODE, "magic")
    with caplog.at_level("WARNING"):
        assert ocr_branch.get_ocr_mode() == "off"
    monkeypatch.setenv(ocr_branch.ENV_MODE, "AUTO")
    assert ocr_branch.get_ocr_mode() == "auto"


def test_off_mode_is_byte_identical_and_returns_no_metadata(tmp_path, monkeypatch):
    monkeypatch.delenv(ocr_branch.ENV_MODE, raising=False)
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, [["Some clean rule-parse text on the page that is long enough."]])
    markdown = "<!-- PAGE 1 -->\n\nExisting rule markdown.\n"
    client = FakeClient()
    out, images, meta = ocr_branch.apply_ocr_branch(markdown, str(pdf), client=client)
    assert out == markdown
    assert out.encode("utf-8") == markdown.encode("utf-8")
    assert meta is None
    assert client.calls == 0


def test_converter_off_mode_keeps_markdown_and_metadata_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv(ocr_branch.ENV_MODE, raising=False)
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, [["Some clean rule-parse text on the page that is long enough."]])
    md = "<!-- PAGE 1 -->\n\nRule text stays exactly.\n"
    converter = OpenDataLoaderConverter(
        convert_func=_make_odl_convert(md), require_java=False
    )
    result = converter.convert(str(pdf))
    assert result.markdown == md
    assert "ocr_branch" not in result.metadata
    assert hashlib.sha256(result.markdown.encode()).hexdigest() == hashlib.sha256(
        md.encode()
    ).hexdigest()


# ------------------------------------------------------------------ decision signals
def test_clean_page_scores_zero_and_records_why_not():
    page = FakePage(
        text="A normal page with plenty of text layer content for extraction.",
        spans=[{"text": "A normal page with plenty of text layer content.", "font": "Helvetica"}],
    )
    md = "<!-- PAGE 1 -->\n\n# A real title\n\nA normal page with plenty of text layer content.\n"
    ev = ocr_branch.evaluate_page_signals(md, page)
    assert ev["score"] == 0.0
    assert ev["fired"] == []
    assert ev["triggered"] is False
    assert len(ev["signals"]) == 7
    assert {s["name"] for s in ev["signals"]} == set(ocr_branch.SIGNAL_WEIGHTS)


def test_empty_text_layer_scanned_page_fires_and_triggers():
    page = FakePage(text="")
    ev = ocr_branch.evaluate_page_signals("<!-- PAGE 1 -->\n\n", page)
    assert "empty_text_layer" in ev["fired"]
    assert ev["score"] >= ocr_branch.OCR_THRESHOLD
    assert ev["triggered"] is True


def test_sparse_markdown_table_and_borderless_missing_table_trigger():
    page = FakePage(
        text="This page has enough text characters and words for the text signal."
    )
    sparse_md = (
        "<!-- PAGE 1 -->\n\nThis page has enough text characters and words.\n\n"
        "| A |  |  |\n|---|---|---|\n| 1 |  |  |\n| 2 |  |  |\n"
    )
    ev = ocr_branch.evaluate_page_signals(sparse_md, page)
    assert "sparse_or_missing_table" in ev["fired"]
    assert ev["table_regions"]
    # Borderless table found by PyMuPDF text strategy but absent from markdown.
    page_with_table = FakePage(
        text="This page has enough text characters and words for the text signal.",
        dict_tables=[[["Col A", "Col B"], ["1", "2"], ["3", "4"]]],
    )
    clean_md = "<!-- PAGE 1 -->\n\nThis page has enough text characters and words.\n"
    ev2 = ocr_branch.evaluate_page_signals(clean_md, page_with_table)
    assert "sparse_or_missing_table" in ev2["fired"]
    assert ev2["signals"][1]["value"]["pdf_text_tables"] == 1


def test_merged_columns_signal_fires_and_triggers_alone():
    page = FakePage(
        text="This page has enough text characters and words for the text signal."
    )
    md = (
        "<!-- PAGE 1 -->\n\nThis page has enough text characters and words.\n\n"
        "| A | B |  |\n|---|---|---|\n| 1 | 2 |  |\n| 3 | 4 | 5 |\n"
    )
    ev = ocr_branch.evaluate_page_signals(md, page)
    assert "merged_columns" in ev["fired"]
    assert ev["score"] == pytest.approx(0.8)
    assert ev["triggered"] is True


def test_reversed_reading_order_fires_and_triggers_alone():
    page = FakePage(
        text="This page has enough text characters and words for the text signal."
    )
    md = (
        "<!-- PAGE 1 -->\n\n3. Third paragraph here\n\n2. Second paragraph here\n\n"
        "1. First paragraph here\n"
    )
    ev = ocr_branch.evaluate_page_signals(md, page)
    assert "reversed_reading_order" in ev["fired"]
    assert ev["score"] == pytest.approx(0.8)
    assert ev["triggered"] is True


def test_unusual_font_and_garbled_text_signals():
    spans = [
        {"text": "\ue001\ue002\ue003\ue004\ue005\ue006", "font": "Wingdings"},
        {"text": "normal body text", "font": "Helvetica"},
    ]
    page = FakePage(text="normal body text \ue001\ue002\ue003\ue004\ue005\ue006", spans=spans)
    md = (
        "<!-- PAGE 1 -->\n\nnormal body text \ue001\ue002\ue003\ue004\ue005\ue006 "
        "rOYaL BaNK xYzQ aBcDe tEsT atm\n"
    )
    ev = ocr_branch.evaluate_page_signals(md, page)
    assert "unusual_fonts" in ev["fired"]
    assert "garbled_text" in ev["fired"]
    assert ev["triggered"] is True


def test_false_heading_signal_detects_numeric_row_not_real_title():
    page = FakePage(
        text="This page has enough text characters and words for the text signal."
    )
    bad_md = "<!-- PAGE 1 -->\n\n### 1.99 $6,000.00 aug 10/09\n\nbody text here\n"
    ev = ocr_branch.evaluate_page_signals(bad_md, page)
    assert "false_headings" in ev["fired"]
    good_md = "<!-- PAGE 1 -->\n\n## Introduction\n\nbody text here\n"
    ev2 = ocr_branch.evaluate_page_signals(good_md, page)
    assert "false_headings" not in ev2["fired"]


# ------------------------------------------------------------------ OTSL
def test_otsl_tags_convert_to_markdown_table():
    raw = (
        "Invoice header\n\n"
        "<fcel>Item<fcel>Qty<fcel>Price<nl>"
        "<fcel>Pen<fcel>2<fcel>$1.50<nl>"
        "<fcel>Total<lcel><fcel>$3.00<nl>\n\nFooter note"
    )
    out = ocr_branch.normalize_ocr_output(raw)
    assert "| Item | Qty | Price |" in out
    assert "| Pen | 2 | $1.50 |" in out
    assert "| Total |  | $3.00 |" in out
    assert "Invoice header" in out and "Footer note" in out
    assert "<fcel>" not in out


# ------------------------------------------------------------------ fallback / timeout
def test_auto_ocr_fallback_on_timeout_keeps_rule_markdown(tmp_path):
    pdf = tmp_path / "scan.pdf"
    _make_pdf(pdf, [[]])
    rule_md = "<!-- PAGE 1 -->\n\nRule markdown kept on timeout.\n"
    client = FakeClient(exc=ocr_branch.OcrTimeout("timed out after 180s"))
    out, _, meta = ocr_branch.apply_ocr_branch(
        rule_md, str(pdf), client=client, mode="auto"
    )
    assert out == rule_md
    assert client.calls == 1
    page = meta["pages"][0]
    assert page["action"] == "rule_fallback"
    assert page["fallback_reason"].startswith("timeout:")
    assert meta["pages_fallback"] == [1]


def test_auto_ocr_fallback_on_client_error_and_empty_output(tmp_path):
    pdf = tmp_path / "scan.pdf"
    _make_pdf(pdf, [[]])
    rule_md = "<!-- PAGE 1 -->\n\nRule markdown.\n"
    client = FakeClient(exc=RuntimeError("server down"))
    out, _, meta = ocr_branch.apply_ocr_branch(rule_md, str(pdf), client=client, mode="auto")
    assert out == rule_md
    assert meta["pages"][0]["fallback_reason"].startswith("client_error:")
    client2 = FakeClient(output="   ")
    out2, _, meta2 = ocr_branch.apply_ocr_branch(rule_md, str(pdf), client=client2, mode="auto")
    assert out2 == rule_md
    assert meta2["pages"][0]["fallback_reason"] == "empty_output"


def test_too_slow_page_falls_back_to_rule_parse(tmp_path):
    pdf = tmp_path / "scan.pdf"
    _make_pdf(pdf, [[]])
    rule_md = "<!-- PAGE 1 -->\n\nRule markdown kept when too slow.\n"
    client = FakeClient(output="| A | B |\n|---|---|\n| 1 | 2 |")
    out, _, meta = ocr_branch.apply_ocr_branch(
        rule_md, str(pdf), client=client, mode="auto", max_seconds=0.0
    )
    assert out == rule_md
    assert meta["pages"][0]["fallback_reason"].startswith("too_slow:")
    assert meta["pages_fallback"] == [1]


def test_always_mode_ocrs_every_page_and_records_reason(tmp_path):
    pdf = tmp_path / "clean.pdf"
    _make_pdf(pdf, [["A clean text page with enough text to not trigger auto mode."]])
    md = "<!-- PAGE 1 -->\n\nRule text.\n"
    client = FakeClient(output="<fcel>X<fcel>Y<nl><fcel>1<fcel>2<nl>")
    out, _, meta = ocr_branch.apply_ocr_branch(md, str(pdf), client=client, mode="always")
    assert client.calls == 1
    assert "| X | Y |" in out
    assert meta["mode"] == "always"
    assert meta["pages"][0]["action"] == "ocr"
    assert meta["pages"][0]["reasons"] == ["mode_always"]
    assert meta["pages_ocr"] == [1]


# ------------------------------------------------------------------ local client
def test_llama_client_rejects_external_url():
    with pytest.raises(ocr_branch.OcrConfigError):
        ocr_branch.LlamaServerClient(url="https://api.example.com")


def test_llama_client_posts_local_image_and_parses_response(monkeypatch):
    captured = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _Resp(
            json.dumps({"choices": [{"message": {"content": "hello ocr"}}]}).encode()
        )

    monkeypatch.setattr(ocr_branch.urllib.request, "urlopen", fake_urlopen)
    client = ocr_branch.LlamaServerClient(url="http://127.0.0.1:8080", timeout=5.0)
    result = client.ocr_image(b"\x89PNG fake")
    assert result == "hello ocr"
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["timeout"] == 5.0
    assert captured["body"]["temperature"] == 0.0
    content = captured["body"]["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_llama_client_maps_timeout_to_ocr_timeout(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise socket.timeout("timed out")

    monkeypatch.setattr(ocr_branch.urllib.request, "urlopen", fake_urlopen)
    client = ocr_branch.LlamaServerClient(url="http://localhost:8080", timeout=0.1)
    with pytest.raises(ocr_branch.OcrTimeout):
        client.ocr_image(b"img")


# ------------------------------------------------------------------ Vietnamese merge
def test_vietnamese_merge_uses_pdf_chars_when_match_and_flags_unmatched():
    page = FakePage(
        text="PHỤ LỤC 3\nNgười xuất khẩu\nHợp đồng\n12.5",
    )
    ocr_md = (
        "| PHÙ LÙC 3 | Nguòì xuát khâu |\n"
        "|---|---|\n"
        "| Hòp dõng | Khác hẳn |\n"
        "| 12.5 | 125 |\n"
    )
    out, info = ocr_branch.merge_vietnamese_tables(ocr_md, page, page.text)
    assert "| PHỤ LỤC 3 | Người xuất khẩu |" in out
    assert "| Hợp đồng |" in out
    assert f"Khác hẳn {ocr_branch.OCR_UNMATCHED_MARKER}" in out
    assert info["cells_matched"] >= 3
    assert info["cells_unmatched"] >= 1
    assert info["ok"] is False
    assert any(ex["ocr"] == "Khác hẳn" for ex in info["unmatched_examples"])
    # "125" must not silently become "12.5".
    assert "| 12.5 |" in out
    assert f"125 {ocr_branch.OCR_UNMATCHED_MARKER}" in out


def test_vietnamese_page_merge_flag_is_recorded_in_metadata(tmp_path):
    pdf = tmp_path / "vn.pdf"
    _make_pdf(pdf, [["PHỤ LỤC 3", "Người xuất khẩu", "Hợp đồng", "Khác hẳn"]])
    # A scanned-looking page with a Vietnamese text layer: make the PDF text
    # layer hold Vietnamese diacritics and force OCR with always mode.
    client = FakeClient(
        output="| PHÙ LÙC 3 | Nguòì xuát khâu |\n|---|---|\n| Khác hẳn | Khác biệt |\n"
    )
    md = "<!-- PAGE 1 -->\n\nold\n"
    out, _, meta = ocr_branch.apply_ocr_branch(
        md, str(pdf), client=client, mode="always"
    )
    page_meta = meta["pages"][0]
    assert "vietnamese_merge" in page_meta
    assert page_meta["vietnamese_merge"]["applied"] is True
    assert "| PHỤ LỤC 3 | Người xuất khẩu |" in out
    assert "Khác biệt" + " " + ocr_branch.OCR_UNMATCHED_MARKER in out
    assert page_meta["vietnamese_merge"]["cells_unmatched"] >= 1


def test_is_vietnamese_text_rule():
    assert ocr_branch.is_vietnamese_text("PHỤ LỤC 3 Người xuất khẩu") is True
    assert ocr_branch.is_vietnamese_text("English plain text only") is False


# ------------------------------------------------------------------ per-page auto + integration
def test_auto_multi_page_only_scanned_page_is_ocr(tmp_path):
    pdf = tmp_path / "two.pdf"
    _make_pdf(
        pdf,
        [
            [],
            ["This second page has plenty of text characters and words on it."],
        ],
    )
    md = (
        "<!-- PAGE 1 -->\n\n\n"
        "<!-- PAGE 2 -->\n\nThis second page has plenty of text characters and words on it.\n"
    )
    client = FakeClient(output="<fcel>K<fcel>V<nl><fcel>a<fcel>b<nl>")
    out, _, meta = ocr_branch.apply_ocr_branch(md, str(pdf), client=client, mode="auto")
    assert meta["pages_ocr"] == [1]
    assert meta["pages_rule"] == [2]
    assert "empty_text_layer" in meta["pages"][0]["reasons"]
    assert "why_not" in meta["pages"][1]
    page2 = meta["pages"][1]
    assert "score=0.00 < threshold=0.75" in page2["why_not"]
    assert "<!-- PAGE 2 -->" in out
    assert "| K | V |" in out


def test_converter_auto_hook_calls_local_ocr_and_records_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv(ocr_branch.ENV_MODE, "auto")
    pdf = tmp_path / "scan.pdf"
    _make_pdf(pdf, [[]])
    md = "<!-- PAGE 1 -->\n\n\n"
    client = FakeClient(output="<fcel>Name<fcel>Value<nl><fcel>A<fcel>1<nl>")
    monkeypatch.setattr(ocr_branch, "_default_client", lambda: client)
    converter = OpenDataLoaderConverter(
        convert_func=_make_odl_convert(md), require_java=False
    )
    result = converter.convert(str(pdf))
    assert client.calls == 1
    assert "| Name | Value |" in result.markdown
    assert "ocr_branch" in result.metadata
    meta = result.metadata["ocr_branch"]
    assert meta["mode"] == "auto"
    assert meta["pages_ocr"] == [1]
    assert "empty_text_layer" in meta["pages"][0]["reasons"]


def test_ocr_branch_metadata_is_propagated_through_parser(tmp_path, monkeypatch):
    from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import PDFParser
    from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import ExtractionResult

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    extra = {"ocr_branch": {"mode": "auto", "pages_ocr": [1], "pages": []}}

    class FakeODL:
        def convert(self, path):
            return ExtractionResult(
                markdown="<!-- PAGE 1 -->\n\nx\n",
                images={},
                page_count=1,
                metadata=extra,
            )

    parser = PDFParser(
        opendataloader_converter=FakeODL(),
        engine="opendataloader",
        caption_images=False,
    )
    doc = parser.parse(str(pdf))
    assert doc.metadata["ocr_branch"] == extra["ocr_branch"]


def test_environment_timeout_and_dpi_are_read(monkeypatch):
    monkeypatch.setenv(ocr_branch.ENV_TIMEOUT, "12.5")
    monkeypatch.setenv(ocr_branch.ENV_MAX_SECONDS, "9")
    monkeypatch.setenv(ocr_branch.ENV_DPI, "200")
    assert ocr_branch.get_timeout() == 12.5
    assert ocr_branch.get_max_seconds() == 9.0
    assert ocr_branch.get_dpi() == 200
