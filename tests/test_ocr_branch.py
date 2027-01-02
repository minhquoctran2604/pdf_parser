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
    # Ruled table found by PyMuPDF lines strategy but absent from markdown.
    page_with_table = FakePage(
        text="This page has enough text characters and words for the text signal.",
        tables=[[["Col A", "Col B"], ["1", "2"], ["3", "4"]]],
    )
    clean_md = "<!-- PAGE 1 -->\n\nThis page has enough text characters and words.\n"
    ev2 = ocr_branch.evaluate_page_signals(clean_md, page_with_table)
    assert "sparse_or_missing_table" in ev2["fired"]
    assert ev2["signals"][1]["value"]["pdf_text_tables"] == 1
    # Borderless text-strategy-only tables should not false-trigger on prose pages.
    page_prose_only = FakePage(
        text="This page has enough text characters and words for the text signal.",
        dict_tables=[[["Col A", "Col B"], ["1", "2"], ["3", "4"]]],
    )
    ev3 = ocr_branch.evaluate_page_signals(clean_md, page_prose_only)
    assert "sparse_or_missing_table" not in ev3["fired"]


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


# ------------------------------------------------------------------ smart routing & quality gate
def test_empty_markdown_scanned_pdf_triggers_ocr(tmp_path):
    pdf = tmp_path / "empty_scan.pdf"
    _make_pdf(pdf, [[]])
    client = FakeClient(output="Scanned invoice total 100")
    out, _, meta = ocr_branch.apply_ocr_branch("", str(pdf), client=client, mode="auto")
    assert client.calls == 1
    assert "Scanned invoice total 100" in out
    assert meta is not None
    assert meta["pages_ocr"] == [1]
    assert "empty_text_layer" in meta["pages"][0]["reasons"]
    assert meta["pages"][0]["quality_gate"]["passed"] is True


def test_text_layer_corruption_signals_trigger_alone():
    spans_bad = [
        {"text": "\ue001\ue002\ue003\ue004\ue005\ue006", "font": "Wingdings"},
        {"text": "normal body text here", "font": "Helvetica"},
    ]
    page_font = FakePage(
        text="normal body text here \ue001\ue002\ue003\ue004\ue005\ue006",
        spans=spans_bad,
    )
    ev_font = ocr_branch.evaluate_page_signals("normal body text here", page_font)
    assert ev_font["fired"] == ["unusual_fonts"]
    assert ev_font["score"] == pytest.approx(0.85)
    assert ev_font["triggered"] is True

    page_garbled = FakePage(
        text="rOYaL BaNK xYzQ aBcDe tEsT atm",
        spans=[{"text": "rOYaL BaNK xYzQ aBcDe tEsT atm", "font": "Helvetica"}],
    )
    ev_garbled = ocr_branch.evaluate_page_signals("rOYaL BaNK xYzQ aBcDe tEsT atm", page_garbled)
    assert ev_garbled["fired"] == ["garbled_text"]
    assert ev_garbled["score"] == pytest.approx(0.80)
    assert ev_garbled["triggered"] is True


def test_no_false_positives_for_banner_sparse_cols_wide_tables_and_list_resets():
    page = FakePage(
        text="This page has enough text characters and words for the text signal."
    )
    banner_and_sparse = (
        "| TRANSACTIONS |  |  |  |  |\n"
        "|---|---|---|---|---|\n"
        "| Date | Description | Debits | Credits | Balance |\n"
        "| 07/01 | Deposit |  | 100 | 100 |\n"
        "| 07/02 | Fee | 10 |  | 90 |\n"
        "| 07/03 | Deposit |  | 200 | 290 |\n"
        "| 07/04 | Check | 50 |  | 240 |\n"
    )
    ev1 = ocr_branch.evaluate_page_signals(banner_and_sparse, page)
    assert ev1["triggered"] is False

    wide_table = (
        "| C1 |  | C3 |  | C5 |  | C7 |  | C9 |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
        "| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |\n"
    )
    ev2 = ocr_branch.evaluate_page_signals(wide_table, page)
    assert ev2["triggered"] is False

    list_resets = (
        "1. First item in list A\n"
        "2. Second item in list A\n"
        "3. Third item in list A\n"
        "1. First item in list B\n"
        "2. Second item in list B\n"
        "3. Third item in list B\n"
        "1. First item in list C\n"
        "2. Second item in list C\n"
    )
    ev3 = ocr_branch.evaluate_page_signals(list_resets, page)
    assert "reversed_reading_order" not in ev3["fired"]


def test_packed_cells_and_interleaved_form_lines_trigger():
    page = FakePage(
        text="This page has enough text characters and words for the text signal."
    )
    packed_md = (
        "| Model | EN-DE | EN-FR | Cost |\n"
        "|---|---|---|---|\n"
        "| Deep-Att GNMT ConvS2S MoE | 24.6 25.16 26.03 27.10 extra numbers | 39.2 39.92 40.46 40.56 | 1.0 2.3 1.4 9.6 1.5 2.0 1.2 |\n"
        "| Transformer Base Big Large | 27.3 28.4 29.1 30.2 extra numbers | 38.1 41.8 42.1 43.0 | 3.3 2.3 1.9 4.5 5.1 |\n"
    )
    ev1 = ocr_branch.evaluate_page_signals(packed_md, page)
    assert "merged_columns" in ev1["fired"]
    assert ev1["triggered"] is True

    interleaved_md = (
        "13. Số Invoice: ...... 14. Nước nhập khẩu: ...... 15. Số vận đơn: ......\n"
        "17. Ghi chú của Tổ chức cấp C/O: ...... 18. Doanh nghiệp cam đoan: ......\n"
    )
    ev2 = ocr_branch.evaluate_page_signals(interleaved_md, page)
    assert "sparse_or_missing_table" in ev2["fired"]
    assert ev2["triggered"] is True


def test_quality_gate_rejects_word_numeric_vn_and_col_collapse(tmp_path):
    pdf_text = (
        "Patient Yash M. Patel Age 21 PID 555 Dr. Hiren Shah "
        "Values 12.5 5.2 57.5 87.75 27.2 32.8 13.6 9000 60 31"
    )
    rule_ok = (
        "Patient Yash M. Patel Age 21 PID 555 Dr. Hiren Shah "
        "| A | B |\n|---|---|\n| 12.5 5.2 57.5 | 87.75 27.2 32.8 13.6 9000 60 31 |"
    )
    ocr_dropped_header = "21 555 | A | B |\n|---|---|\n| 12.5 5.2 57.5 | 87.75 27.2 32.8 13.6 9000 60 31 |"
    g1 = ocr_branch.evaluate_ocr_quality_gate(
        rule_ok, ocr_dropped_header, pdf_text, empty_text_layer=False
    )
    assert g1["passed"] is False
    assert g1["reason"].startswith("word_recall_drop:")

    ocr_dropped_nums = (
        "Patient Yash M. Patel Age 21 PID 555 Dr. Hiren Shah "
        "Values 12.5 5.2 57.5"
    )
    g2 = ocr_branch.evaluate_ocr_quality_gate(
        rule_ok, ocr_dropped_nums, pdf_text, empty_text_layer=False
    )
    assert g2["passed"] is False
    assert g2["reason"].startswith("numeric_recall_drop:")

    g3 = ocr_branch.evaluate_ocr_quality_gate(
        rule_ok,
        rule_ok,
        pdf_text,
        empty_text_layer=False,
        vn_info={"applied": True, "cells_total": 10, "cells_unmatched": 5},
    )
    assert g3["passed"] is False
    assert g3["reason"] == "vn_unmatched_ratio:5/10"

    wide_rule = "| c1 | c2 | c3 | c4 | c5 | c6 |\n|---|---|---|---|---|---|\n| a | b | c | d | e | f |"
    narrow_ocr = "| c1 | c2 |\n|---|---|\n| a b c | d e f |"
    g4 = ocr_branch.evaluate_ocr_quality_gate(
        wide_rule, narrow_ocr, "a b c d e f", empty_text_layer=False
    )
    assert g4["passed"] is False
    assert g4["reason"] == "table_col_collapse:2<6"

    # In auto mode, failed quality gate falls back cleanly to rule_body.
    pdf = tmp_path / "gate.pdf"
    _make_pdf(pdf, [[
        "Patient Yash M. Patel Age 21 PID 555 Dr. Hiren Shah",
        "Values 12.5 5.2 57.5 87.75 27.2 32.8 13.6 9000 60 31",
    ]])
    rule_md = (
        "<!-- PAGE 1 -->\n\n"
        "Patient Yash M. Patel Age 21 PID 555 Dr. Hiren Shah\n\n"
        "| A | B |  |\n|---|---|---|\n| 12.5 5.2 57.5 | 87.75 27.2 |  |\n| 32.8 13.6 | 9000 60 | 31 |\n"
    )
    client = FakeClient(output="| A | B |\n|---|---|\n| 12.5 | 5.2 |")
    out, _, meta = ocr_branch.apply_ocr_branch(rule_md, str(pdf), client=client, mode="auto")
    assert client.calls == 1
    assert out == rule_md
    assert meta["pages"][0]["action"] == "rule_fallback"
    assert meta["pages"][0]["fallback_reason"].startswith("quality_gate:")
    assert meta["pages_fallback"] == [1]


def test_vn_merge_strips_dot_leaders_and_reconciles_prose():
    page = FakePage(
        text=(
            "13. Số Invoice: ……………….. 14. Nước nhập khẩu: ………………..\n"
            "Doanh nghiệp chúng tôi xin cam đoan lô hàng khai báo chính xác."
        )
    )
    ocr_md = (
        "| 13. Só Invoice: ... | 14. Nuróc nhàp khãu: |\n"
        "|---|---|\n"
        "| 13. Số Invoice | 14. Nước nhập khẩu |\n\n"
        "Doanh nghièp chúng tōi xin cam doan lô hàng khai báo chính xác.\n"
    )
    merged, info = ocr_branch.merge_vietnamese_tables(ocr_md, page, page.text)
    assert "13. Số Invoice" in merged
    assert "14. Nước nhập khẩu" in merged
    assert "Doanh nghiệp chúng tôi xin cam đoan lô hàng khai báo chính xác." in merged
    assert info["prose_matched"] >= 1
    assert info["cells_unmatched"] == 0


def test_parser_runs_postprocess_before_ocr_branch(tmp_path, monkeypatch):
    from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer import pdf_parser as pp
    from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import ExtractionResult

    monkeypatch.setenv(ocr_branch.ENV_MODE, "auto")
    order = []

    pdf = tmp_path / "order.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    class FakeODL:
        def convert(self, path):
            return ExtractionResult(markdown="raw", images={}, page_count=1, metadata={})

    def fake_post(md, json_data=None, pdf_path=None):
        order.append("postprocess")
        return "postprocessed"

    def fake_ocr(md, pdf_path, images=None):
        order.append(("ocr", md))
        return md, images or {}, {"mode": "auto", "pages_ocr": [], "pages": []}

    monkeypatch.setattr(pp.utils, "postprocess_opendataloader_markdown", fake_post)
    monkeypatch.setattr(pp._ocr_branch, "apply_ocr_branch", fake_ocr)

    parser = pp.PDFParser(
        opendataloader_converter=FakeODL(),
        engine="opendataloader",
        caption_images=False,
    )
    parser.parse(str(pdf))
    assert order == ["postprocess", ("ocr", "postprocessed")]


# ------------------------------------------------------------------ v3 refinements
def test_pdf_text_table_count_filters_sparse_borders_and_marker_cols():
    # W-9 style single dominant column with sparse border columns -> rejected.
    sparse_border = FakePage(
        text="Enough text here to keep empty text layer false for testing.",
        tables=[[
            ["Form W-9 Request", "", "", "", ""],
            ["Dept of Treasury", "", "to the", "", "IRS"],
            ["Before you begin", "", "", "", ""],
            ["Name of entity", "", "", "", ""],
        ]],
    )
    assert ocr_branch._pdf_text_table_count(sparse_border) == 0

    # 1-char marker column ("$", "-", "a", "b") should not count as active data.
    marker_cols = FakePage(
        text="Enough text here to keep empty text layer false for testing.",
        tables=[[
            ["", "", "a", "$", "-"],
            ["", "", "b", "$", "-"],
            ["", "", "c", "$", "-"],
        ]],
    )
    assert ocr_branch._pdf_text_table_count(marker_cols) == 0

    # Genuine 3-column data table -> accepted.
    real_table = FakePage(
        text="Enough text here to keep empty text layer false for testing.",
        tables=[[
            ["Date", "Description", "Amount"],
            ["01/01", "Deposit", "100.00"],
            ["01/02", "Fee", "5.00"],
        ]],
    )
    assert ocr_branch._pdf_text_table_count(real_table) == 1


def test_quality_gate_rejects_table_lost_for_medium_tables():
    rule_md = (
        "TOC line\n\n"
        "| Sec | Title | Page | Note |\n"
        "|---|---|---|---|\n"
        "| 1.1 | Intro | 5 | ok |\n"
    )
    ocr_plain = "TOC line 1.1 Intro 5 ok"
    gate = ocr_branch.evaluate_ocr_quality_gate(
        rule_md, ocr_plain, "TOC line 1.1 Intro 5 ok", empty_text_layer=False
    )
    assert gate["passed"] is False
    assert gate["reason"] == "table_lost:4->0"


def test_region_level_table_crop_ocr_preserves_surrounding_prose(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = tmp_path / "crop.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((40, 40), "Clean intro paragraph before the table that stays untouched.")
    # Draw a compact 3x3 ruled grid table (y=120..240 -> 15% of page height).
    for y in (120, 160, 200, 240):
        page.draw_line((40, y), (460, y))
    for x in (40, 180, 320, 460):
        page.draw_line((x, 120), (x, 240))
    page.insert_text((50, 145), "Model")
    page.insert_text((190, 145), "ScoreA")
    page.insert_text((330, 145), "ScoreB")
    page.insert_text((50, 185), "Alpha")
    page.insert_text((190, 185), "10.1 10.2 10.3 10.4")
    page.insert_text((330, 185), "20.1 20.2 20.3 20.4")
    page.insert_text((50, 225), "Beta")
    page.insert_text((190, 225), "30.1 30.2 30.3 30.4")
    page.insert_text((330, 225), "40.1 40.2 40.3 40.4")
    page.insert_text((40, 320), "Clean footer paragraph after the table that stays untouched.")
    doc.save(str(pdf))
    doc.close()

    rule_md = (
        "<!-- PAGE 1 -->\n\n"
        "Clean intro paragraph before the table that stays untouched.\n\n"
        "| Model | ScoreA | ScoreB |\n"
        "|---|---|---|\n"
        "| Alpha | 10.1 10.2 10.3 10.4 extra packed values | 20.1 20.2 20.3 20.4 extra packed values |\n"
        "| Beta | 30.1 30.2 30.3 30.4 | 40.1 40.2 40.3 40.4 |\n\n"
        "Clean footer paragraph after the table that stays untouched.\n"
    )
    ocr_table = (
        "| Model | ScoreA | ScoreB |\n"
        "|---|---|---|\n"
        "| Alpha | 10.1 10.2 10.3 10.4 | 20.1 20.2 20.3 20.4 |\n"
        "| Beta | 30.1 30.2 30.3 30.4 | 40.1 40.2 40.3 40.4 |\n"
    )
    client = FakeClient(output=ocr_table)
    out, _, meta = ocr_branch.apply_ocr_branch(rule_md, str(pdf), client=client, mode="auto")
    assert client.calls == 1
    pmeta = meta["pages"][0]
    assert pmeta["action"] == "ocr"
    assert pmeta["region"] == "table"
    assert "crop_bboxes" in pmeta
    assert "Clean intro paragraph before the table that stays untouched." in out
    assert "Clean footer paragraph after the table that stays untouched." in out


def test_vn_merge_skips_symbols_avoids_truncation_and_restores_phrases():
    page_text = (
        "14. Nước nhập\n"
        "18. Doanh nghiệp chúng tôi xin cam đoan lô hàng nói trên được khai báo\n"
        "chính xác, đúng sự thực và phù hợp với quy định xuất xứ.\n"
    )
    page = FakePage(text=page_text)
    ocr_md = (
        "| ... | ☐ | 14. Nuróc nhàp khãu: |\n"
        "|---|---|---|\n"
        "| 18. Doanh nghièp chúng tōi xin cam doan lô hàng nói trēn dùyc khai báo chính xác, dúng sù thùc và phù hòp vói quy dình xuát xú. | - | Khác hẳn |\n"
    )
    merged, info = ocr_branch.merge_vietnamese_tables(ocr_md, page, page_text)
    assert f"... {ocr_branch.OCR_UNMATCHED_MARKER}" not in merged
    assert f"☐ {ocr_branch.OCR_UNMATCHED_MARKER}" not in merged
    assert f"- {ocr_branch.OCR_UNMATCHED_MARKER}" not in merged
    # Truncated "14. Nước nhập" must NOT replace full 4-word "14. Nuróc nhàp khãu:".
    assert "| 14. Nước nhập |" not in merged
    # Phrase-level restoration restores the merged Vietnamese sentence across lines.
    assert "Doanh nghiệp chúng tôi xin cam đoan lô hàng nói trên được khai báo chính xác" in merged
    assert info["cells_phrase_restored"] >= 1
    # Unrelated cell still flagged unmatched.
    assert f"Khác hẳn {ocr_branch.OCR_UNMATCHED_MARKER}" in merged


def test_llama_client_retries_once_on_http_500(monkeypatch):
    import urllib.error

    calls = {"n": 0}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(request, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                request.full_url, 500, "Internal Error", None, None
            )
        return _Resp(
            json.dumps({"choices": [{"message": {"content": "recovered"}}]}).encode()
        )

    monkeypatch.setattr(ocr_branch.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ocr_branch.time, "sleep", lambda s: None)
    client = ocr_branch.LlamaServerClient(url="http://127.0.0.1:8080", timeout=5.0)
    assert client.ocr_image(b"img") == "recovered"
    assert calls["n"] == 2


def test_quality_gate_normalizes_latex_exponents_for_numeric_recall():
    pdf_text = "Model BLEU Cost 1.0 1020 2.3 1019 1.4 1021 3.3 1018"
    rule_md = (
        "| Model | BLEU | Cost |\n"
        "|---|---|---|\n"
        "| A B | 1.0 2.3 1.4 3.3 | 1020 1019 1021 1018 |\n"
    )
    ocr_latex_ok = (
        "| Model | BLEU | Cost |\n"
        "|---|---|---|\n"
        "| A | 1.0 | \\( {10}^{20} \\) |\n"
        "| B | 2.3 | \\( 10^{19} \\) |\n"
        "| C | 1.4 | \\( 10^21 \\) |\n"
        "| D | 3.3 | \\( {10}^{18} \\) |\n"
    )
    g_ok = ocr_branch.evaluate_ocr_quality_gate(
        rule_md, ocr_latex_ok, pdf_text, empty_text_layer=False
    )
    assert g_ok["passed"] is True
    assert g_ok["ocr_num_recall"] == pytest.approx(1.0)

    ocr_latex_wrong = (
        "| Model | BLEU | Cost |\n"
        "|---|---|---|\n"
        "| A | 1.0 | \\( {10}^{18} \\) |\n"
        "| B | 2.3 | \\( 10^{17} \\) |\n"
        "| C | 1.4 | \\( 10^16 \\) |\n"
        "| D | 3.3 | \\( {10}^{15} \\) |\n"
    )
    g_bad = ocr_branch.evaluate_ocr_quality_gate(
        rule_md, ocr_latex_wrong, pdf_text, empty_text_layer=False
    )
    assert g_bad["passed"] is False
    assert g_bad["reason"].startswith("numeric_recall_drop:")
