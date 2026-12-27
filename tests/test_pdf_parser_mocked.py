import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import (
    PDFParser,
    process_all_pdfs_in_directory,
)
from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import (
    ExtractionResult,
    OpenDataLoaderConverter,
    OpenDataLoaderError,
    OpenDataLoaderUnavailableError,
    QwenCaptioner,
)
from pdf_parser.TranVanMinhQuoc.PDFParser.Shared.OpenDataLoaderConverter import parse_java_major


# ------------------------------------------------------------------ fakes
def make_png(path: Path, size=(64, 48), color=(200, 30, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


class FakeMarker:
    def __init__(self, rendered=None):
        self.calls = []
        self.rendered = rendered or SimpleNamespace(
            markdown="![fig](img_0.png)\n",
            images={"img_0.png": Image.new("RGB", (64, 64), (200, 10, 10))},
            page_count=3,
        )

    def convert(self, pdf_path):
        self.calls.append(str(pdf_path))
        return self.rendered


class RecordingCaptioner:
    model_name = "fake-qwen"

    def __init__(self, text="Mô tả ảnh thử nghiệm."):
        self.calls = []
        self.text = text

    def caption(self, image, prompt, max_new_tokens=256, num_beams=1):
        self.calls.append(
            {"size": image.size, "max_new_tokens": max_new_tokens, "num_beams": num_beams}
        )
        return self.text


class FailingCaptioner(RecordingCaptioner):
    def caption(self, image, prompt, max_new_tokens=256, num_beams=1):
        self.calls.append({"size": image.size, "max_new_tokens": max_new_tokens, "num_beams": num_beams})
        raise RuntimeError("CUDA out of memory")


class FakeODL:
    def __init__(self, results=None):
        self.convert_many_calls = []
        self.convert_calls = []
        self.results = results or {}

    def convert(self, pdf_path):
        self.convert_calls.append(str(pdf_path))
        return self.results[str(pdf_path)]

    def convert_many(self, pdf_paths, output_dir=None):
        paths = [str(p) for p in pdf_paths]
        self.convert_many_calls.append(paths)
        return {p: self.results[p] for p in paths}


# ------------------------------------------------------------------ engine selection
def test_default_engine_is_marker():
    marker = FakeMarker()
    captioner = RecordingCaptioner()
    parser = PDFParser(marker_converter=marker, qwen_captioner=captioner)
    assert parser.engine == "marker"

    doc = parser.parse("a.pdf")
    assert marker.calls == ["a.pdf"]
    assert doc.metadata["engine"] == "marker"
    assert doc.metadata["processed_by"] == "marker+qwen2vl"
    assert doc.metadata["page_count"] == 3
    assert "![fig](img_0.png)" in doc.enriched_markdown
    assert "Mô tả ảnh thử nghiệm." in doc.enriched_markdown


def test_engine_opendataloader_uses_odl_converter_not_marker():
    marker = FakeMarker()
    captioner = RecordingCaptioner()
    fake_odl = FakeODL(
        {
            "a.pdf": ExtractionResult(
                markdown="Nội dung\n",
                images={},
                page_count=7,
            )
        }
    )
    parser = PDFParser(
        marker_converter=marker,
        qwen_captioner=captioner,
        opendataloader_converter=fake_odl,
        engine="opendataloader",
    )
    assert parser.engine == "opendataloader"

    doc = parser.parse("a.pdf")
    assert fake_odl.convert_calls == ["a.pdf"]
    assert marker.calls == []
    assert captioner.calls == []  # no images -> captioning skipped
    assert doc.metadata["engine"] == "opendataloader"
    assert doc.metadata["processed_by"] == "opendataloader+qwen2vl"
    assert doc.metadata["page_count"] == 7
    assert doc.enriched_markdown == "Nội dung\n"


def test_engine_can_be_selected_by_config():
    fake_odl = FakeODL({"a.pdf": ExtractionResult(markdown="x", images={}, page_count=1)})
    parser = PDFParser(
        qwen_captioner=RecordingCaptioner(),
        opendataloader_converter=fake_odl,
        config={"engine": "opendataloader", "num_beams": 2, "max_new_tokens": 99},
    )
    assert parser.engine == "opendataloader"
    assert parser.num_beams == 2
    assert parser.max_new_tokens == 99


def test_engine_can_be_selected_by_env_var(monkeypatch):
    monkeypatch.setenv("PDF_PARSER_ENGINE", "opendataloader")
    fake_odl = FakeODL()
    parser = PDFParser(qwen_captioner=RecordingCaptioner(), opendataloader_converter=fake_odl)
    assert parser.engine == "opendataloader"


def test_explicit_engine_overrides_config_and_env(monkeypatch):
    monkeypatch.setenv("PDF_PARSER_ENGINE", "opendataloader")
    parser = PDFParser(
        marker_converter=FakeMarker(),
        qwen_captioner=RecordingCaptioner(),
        config={"engine": "opendataloader"},
        engine="marker",
    )
    assert parser.engine == "marker"


def test_unknown_engine_raises():
    with pytest.raises(ValueError, match="Unknown engine"):
        PDFParser(engine="docling", qwen_captioner=RecordingCaptioner())


# ------------------------------------------------------------------ batching
def test_parse_many_opendataloader_uses_one_batch_call():
    fake_odl = FakeODL(
        {
            "a.pdf": ExtractionResult(markdown="A", images={}, page_count=2),
            "b.pdf": ExtractionResult(markdown="B", images={}, page_count=4),
        }
    )
    parser = PDFParser(
        qwen_captioner=RecordingCaptioner(),
        opendataloader_converter=fake_odl,
        engine="opendataloader",
    )
    outputs = parser.parse_many(["a.pdf", "b.pdf"])
    assert fake_odl.convert_many_calls == [["a.pdf", "b.pdf"]]
    assert fake_odl.convert_calls == []
    assert outputs["a.pdf"].metadata["page_count"] == 2
    assert outputs["b.pdf"].metadata["page_count"] == 4
    assert outputs["b.pdf"].enriched_markdown == "B"


def test_parse_many_marker_parses_each_file():
    marker = FakeMarker()
    parser = PDFParser(marker_converter=marker, qwen_captioner=RecordingCaptioner())
    outputs = parser.parse_many(["a.pdf", "b.pdf"])
    assert marker.calls == ["a.pdf", "b.pdf"]
    assert set(outputs) == {"a.pdf", "b.pdf"}


def test_process_all_pdfs_batches_pending_files(tmp_path):
    p1 = tmp_path / "one.pdf"
    p2 = tmp_path / "two.pdf"
    p1.write_bytes(b"%PDF-1.4")
    p2.write_bytes(b"%PDF-1.4")
    (tmp_path / "one_parser_output.md").write_text("old", encoding="utf-8")  # should be skipped

    fake_odl = FakeODL(
        {
            str(p2): ExtractionResult(markdown="Nội dung hai", images={}, page_count=5),
        }
    )
    parser = PDFParser(
        qwen_captioner=RecordingCaptioner(),
        opendataloader_converter=fake_odl,
        engine="opendataloader",
    )
    process_all_pdfs_in_directory(str(tmp_path), parser)

    assert fake_odl.convert_many_calls == [[str(p2)]]
    assert (tmp_path / "one_parser_output.md").read_text(encoding="utf-8") == "old"
    assert (tmp_path / "two_parser_output.md").read_text(encoding="utf-8") == "Nội dung hai"


# ------------------------------------------------------------------ caption optimizations
def test_duplicate_image_content_captioned_once_and_both_refs_kept():
    same = Image.new("RGB", (80, 60), (5, 6, 7))
    rendered = SimpleNamespace(
        markdown="![a](dup_a.png)\n![b](dup_b.png)\n",
        images={"dup_a.png": same.copy(), "dup_b.png": same.copy()},
        page_count=1,
    )
    captioner = RecordingCaptioner("Hình giống nhau.")
    parser = PDFParser(marker_converter=FakeMarker(rendered), qwen_captioner=captioner)
    doc = parser.parse("x.pdf")

    assert len(captioner.calls) == 1
    assert "![a](dup_a.png)" in doc.enriched_markdown
    assert "![b](dup_b.png)" in doc.enriched_markdown
    assert "Mô tả ảnh AI" in doc.enriched_markdown
    assert doc.enriched_markdown.count("Hình giống nhau.") == 2


def test_oversized_image_resized_before_captioning():
    big = Image.new("RGB", (2000, 1000), (1, 2, 3))
    rendered = SimpleNamespace(markdown="![big](big.png)\n", images={"big.png": big}, page_count=1)
    captioner = RecordingCaptioner()
    parser = PDFParser(
        marker_converter=FakeMarker(rendered),
        qwen_captioner=captioner,
        max_image_pixels=200_000,
    )
    doc = parser.parse("x.pdf")

    w, h = captioner.calls[0]["size"]
    assert w * h <= 200_000
    assert doc.images["big.png"].width * doc.images["big.png"].height <= 200_000
    assert "![big](big.png)" in doc.enriched_markdown


def test_generation_defaults_and_overrides():
    img = Image.new("RGB", (120, 90), (1, 2, 3))
    rendered = SimpleNamespace(markdown="![i](i.png)\n", images={"i.png": img}, page_count=1)

    captioner = RecordingCaptioner()
    parser = PDFParser(marker_converter=FakeMarker(rendered), qwen_captioner=captioner)
    parser.parse("x.pdf")
    assert captioner.calls[0]["num_beams"] == 1  # greedy, not num_beams=3
    assert captioner.calls[0]["max_new_tokens"] == 256

    captioner2 = RecordingCaptioner()
    parser2 = PDFParser(
        marker_converter=FakeMarker(rendered),
        qwen_captioner=captioner2,
        num_beams=4,
        max_new_tokens=64,
    )
    parser2.parse("x.pdf")
    assert captioner2.calls[0]["num_beams"] == 4
    assert captioner2.calls[0]["max_new_tokens"] == 64


def test_max_new_tokens_by_image_type():
    logo = Image.new("RGB", (40, 40), (1, 2, 3))
    normal = Image.new("RGB", (120, 120), (9, 9, 9))
    rendered = SimpleNamespace(
        markdown="![l](logo.png)\n![n](normal.png)\n",
        images={"logo.png": logo, "normal.png": normal},
        page_count=1,
    )
    captioner = RecordingCaptioner()
    parser = PDFParser(
        marker_converter=FakeMarker(rendered),
        qwen_captioner=captioner,
        max_new_tokens=256,
        max_new_tokens_by_type={"logo": 32, "default": 128},
    )
    parser.parse("x.pdf")

    by_size = {call["size"]: call["max_new_tokens"] for call in captioner.calls}
    assert by_size[(40, 40)] == 32
    assert by_size[(120, 120)] == 128


def test_tiny_and_unreferenced_images_are_skipped():
    tiny = Image.new("RGB", (16, 16), (1, 2, 3))
    normal = Image.new("RGB", (80, 80), (4, 5, 6))
    unreferenced = Image.new("RGB", (80, 80), (7, 8, 9))
    rendered = SimpleNamespace(
        markdown="![t](tiny.png)\n![n](normal.png)\n",
        images={"tiny.png": tiny, "normal.png": normal, "other.png": unreferenced},
        page_count=1,
    )
    captioner = RecordingCaptioner()
    parser = PDFParser(marker_converter=FakeMarker(rendered), qwen_captioner=captioner)
    doc = parser.parse("x.pdf")

    assert [call["size"] for call in captioner.calls] == [(80, 80)]
    assert "![t](tiny.png)" in doc.enriched_markdown


def test_caption_failure_keeps_image_and_does_not_crash(caplog):
    rendered = SimpleNamespace(
        markdown="![fig](img.png)\n",
        images={"img.png": Image.new("RGB", (80, 80), (1, 1, 1))},
        page_count=1,
    )
    parser = PDFParser(marker_converter=FakeMarker(rendered), qwen_captioner=FailingCaptioner())
    with caplog.at_level("WARNING"):
        doc = parser.parse("x.pdf")
    assert "![fig](img.png)" in doc.enriched_markdown
    assert "Failed to caption image img.png" in caplog.text


def test_formula_caption_kept_below_image():
    rendered = SimpleNamespace(
        markdown="![f](formula.png)\n",
        images={"formula.png": Image.new("RGB", (100, 60), (1, 1, 1))},
        page_count=1,
    )
    captioner = RecordingCaptioner("$$\\frac{a}{b}$$")
    parser = PDFParser(marker_converter=FakeMarker(rendered), qwen_captioner=captioner)
    doc = parser.parse("x.pdf")
    assert "![f](formula.png)\n\n$$\\frac{a}{b}$$\n" in doc.enriched_markdown


def test_marker_page_count_none_when_not_obtainable():
    rendered = SimpleNamespace(markdown="text", images={}, metadata={})
    parser = PDFParser(marker_converter=FakeMarker(rendered), qwen_captioner=RecordingCaptioner())
    doc = parser.parse("x.pdf")
    assert doc.metadata["page_count"] is None
    assert doc.metadata["engine"] == "marker"


# ------------------------------------------------------------------ OpenDataLoaderConverter (mocked, no JVM)
def make_odl_fake_convert(written_calls):
    def fake_convert(**kwargs):
        written_calls.append(kwargs)
        out = Path(kwargs["output_dir"])
        for path in kwargs["input_path"]:
            stem = Path(path).stem
            img_dir = out / f"{stem}_images"
            make_png(img_dir / "imageFile1.png", size=(40, 30), color=(10, 200, 10))
            (out / f"{stem}.md").write_text(
                f"# {stem}\n\n![fig]({stem}_images/imageFile1.png)\n", encoding="utf-8"
            )
            (out / f"{stem}.json").write_text('{"number of pages": 5, "kids": []}', encoding="utf-8")
        return ""

    return fake_convert


def test_opendataloader_converter_batches_many_pdfs_in_one_call(tmp_path):
    inputs = []
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        p = tmp_path / name
        p.write_bytes(b"%PDF-1.4")
        inputs.append(str(p))

    calls = []
    converter = OpenDataLoaderConverter(
        output_dir=str(tmp_path / "out"),
        convert_func=make_odl_fake_convert(calls),
        require_java=False,
    )
    results = converter.convert_many(inputs)

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["input_path"] == inputs
    assert kwargs["format"] == "markdown,json"
    assert kwargs["image_output"] == "external"
    assert kwargs["image_format"] == "png"
    assert kwargs["quiet"] is True
    assert "hybrid" not in kwargs

    for path in inputs:
        res = results[path]
        assert res.page_count == 5
        assert res.markdown == f"# {Path(path).stem}\n\n![fig](imageFile1.png)\n"
        assert list(res.images) == ["imageFile1.png"]
        assert res.images["imageFile1.png"].size == (40, 30)
    # markdown/json/images stay on disk because output_dir was given
    assert (tmp_path / "out" / "a.md").is_file()


def test_opendataloader_converter_removes_own_temp_dir(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(convert_func=make_odl_fake_convert(calls), require_java=False)
    result = converter.convert(str(pdf))
    assert result.page_count == 5
    assert not Path(calls[0]["output_dir"]).exists()


def test_opendataloader_converter_hybrid_options_passed(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls),
        require_java=False,
        hybrid="docling-fast",
        hybrid_mode="full",
        hybrid_url="http://localhost:5002",
        hybrid_timeout="60000",
        hybrid_chunk_size="25",
        hybrid_fallback=True,
    )
    converter.convert(str(pdf))
    kwargs = calls[0]
    assert kwargs["hybrid"] == "docling-fast"
    assert kwargs["hybrid_mode"] == "full"
    assert kwargs["hybrid_url"] == "http://localhost:5002"
    assert kwargs["hybrid_timeout"] == "60000"
    assert kwargs["hybrid_chunk_size"] == "25"
    assert kwargs["hybrid_fallback"] is True


def test_opendataloader_converter_image_output_off(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    def fake_convert(**kwargs):
        out = Path(kwargs["output_dir"])
        (out / "doc.md").write_text("Chỉ có chữ\n", encoding="utf-8")
        (out / "doc.json").write_text('{"number of pages": 2}', encoding="utf-8")

    converter = OpenDataLoaderConverter(
        convert_func=fake_convert, require_java=False, image_output="off"
    )
    result = converter.convert(str(pdf))
    assert result.markdown == "Chỉ có chữ\n"
    assert result.images == {}
    assert result.page_count == 2


def test_opendataloader_converter_rejects_unsupported_embedded_images():
    with pytest.raises(ValueError, match="embedded"):
        OpenDataLoaderConverter(image_output="embedded")


def test_opendataloader_converter_missing_output_raises(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    converter = OpenDataLoaderConverter(convert_func=lambda **kwargs: "", require_java=False)
    with pytest.raises(OpenDataLoaderError, match="no markdown"):
        converter.convert(str(pdf))


def test_opendataloader_converter_conversion_error_is_not_swallowed(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    def failing_convert(**kwargs):
        raise RuntimeError("CLI exit code 2: backend unavailable")

    converter = OpenDataLoaderConverter(convert_func=failing_convert, require_java=False)
    with pytest.raises(OpenDataLoaderUnavailableError, match="backend unavailable"):
        converter.convert(str(pdf))


def test_opendataloader_converter_missing_file_and_duplicate_stems(tmp_path):
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert([]), require_java=False
    )
    with pytest.raises(FileNotFoundError):
        converter.convert(str(tmp_path / "missing.pdf"))

    d1, d2 = tmp_path / "x", tmp_path / "y"
    d1.mkdir()
    d2.mkdir()
    (d1 / "same.pdf").write_bytes(b"%PDF-1.4")
    (d2 / "same.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="share a stem"):
        converter.convert_many([str(d1 / "same.pdf"), str(d2 / "same.pdf")])


def test_opendataloader_converter_missing_java_raises_clear_error(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls), require_java=True
    )
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(OpenDataLoaderUnavailableError) as excinfo:
        converter.convert(str(pdf))
    message = str(excinfo.value)
    assert "Java 11+" in message
    assert "adoptium.net" in message
    assert calls == []


def test_opendataloader_converter_old_java_raises(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls), require_java=True
    )
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/java")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            stdout='java version "1.8.0_392"', stderr="", returncode=0
        ),
    )
    with pytest.raises(OpenDataLoaderUnavailableError, match="version 8"):
        converter.convert(str(pdf))
    assert calls == []


def test_opendataloader_converter_java_11_is_accepted(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls), require_java=True
    )
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/java")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            stdout='openjdk version "11.0.24" 2024-07-16', stderr="", returncode=0
        ),
    )
    result = converter.convert(str(pdf))
    assert result.page_count == 5
    assert len(calls) == 1


def test_opendataloader_converter_missing_package_raises_clear_error(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    monkeypatch.setitem(__import__("sys").modules, "opendataloader_pdf", None)
    converter = OpenDataLoaderConverter(require_java=False)
    with pytest.raises(OpenDataLoaderUnavailableError) as excinfo:
        converter.convert_many([str(pdf)])
    message = str(excinfo.value)
    assert "opendataloader-pdf" in message
    assert "pip install" in message


def test_parse_java_major():
    assert parse_java_major('openjdk version "17.0.9" 2023-10-17') == 17
    assert parse_java_major('openjdk version "11.0.2"') == 11
    assert parse_java_major('java version "1.8.0_392"') == 8
    assert parse_java_major("not a version") is None


# ------------------------------------------- OpenDataLoader options and cleanup
def test_opendataloader_converter_default_options(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls), require_java=False
    )
    converter.convert(str(pdf))
    kwargs = calls[0]
    assert kwargs["table_method"] == "cluster"
    assert "PAGE %page-number%" in kwargs["markdown_page_separator"]
    assert "use_struct_tree" not in kwargs
    assert "include_header_footer" not in kwargs
    assert "markdown_with_html" not in kwargs
    assert "pages" not in kwargs


def test_opendataloader_converter_passes_extra_options(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls),
        require_java=False,
        table_method="default",
        reading_order="xycut",
        markdown_page_separator="<!-- P -->",
        markdown_with_html=True,
        include_header_footer=True,
        include_links=True,
        keep_line_breaks=True,
        pages="6",
    )
    converter.convert(str(pdf))
    kwargs = calls[0]
    assert kwargs["table_method"] == "default"
    assert kwargs["reading_order"] == "xycut"
    assert kwargs["markdown_page_separator"] == "<!-- P -->"
    assert kwargs["markdown_with_html"] is True
    assert kwargs["include_header_footer"] is True
    assert kwargs["include_links"] is True
    assert kwargs["keep_line_breaks"] is True
    assert kwargs["pages"] == "6"


def test_opendataloader_converter_rejects_bad_table_method():
    with pytest.raises(ValueError, match="table_method"):
        OpenDataLoaderConverter(table_method="magic")
    with pytest.raises(ValueError, match="reading_order"):
        OpenDataLoaderConverter(reading_order="magic")


def test_opendataloader_converter_none_page_separator_omits_option(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls),
        require_java=False,
        markdown_page_separator=None,
        table_method=None,
    )
    converter.convert(str(pdf))
    assert "markdown_page_separator" not in calls[0]
    assert "table_method" not in calls[0]


def test_parser_postprocesses_opendataloader_markdown():
    raw = (
        "## Title\n\n"
        "| |\n"
        "|---|\n\n"
        "| A | B |\n"
        "|---|---|\n"
        "| 1 | 2 |\n"
    )
    fake_odl = FakeODL({"a.pdf": ExtractionResult(markdown=raw, images={}, page_count=1)})
    parser = PDFParser(
        qwen_captioner=RecordingCaptioner(),
        opendataloader_converter=fake_odl,
        engine="opendataloader",
    )
    doc = parser.parse("a.pdf")
    assert doc.enriched_markdown.startswith("# Title\n")
    assert "| |" not in doc.enriched_markdown
    assert "| A | B |" in doc.enriched_markdown
    assert doc.raw_markdown == raw

    fake_odl2 = FakeODL({"a.pdf": ExtractionResult(markdown=raw, images={}, page_count=1)})
    parser2 = PDFParser(
        qwen_captioner=RecordingCaptioner(),
        opendataloader_converter=fake_odl2,
        engine="opendataloader",
        postprocess_markdown=False,
    )
    doc2 = parser2.parse("a.pdf")
    assert doc2.enriched_markdown == raw


def test_caption_images_false_skips_captioner_and_keeps_image():
    img = Image.new("RGB", (80, 60), (1, 2, 3))
    fake_odl = FakeODL(
        {
            "a.pdf": ExtractionResult(
                markdown="![](imageFile1.png)\n",
                images={"imageFile1.png": img},
                page_count=1,
            )
        }
    )
    captioner = RecordingCaptioner()
    parser = PDFParser(
        qwen_captioner=captioner,
        opendataloader_converter=fake_odl,
        engine="opendataloader",
        caption_images=False,
    )
    doc = parser.parse("a.pdf")
    assert captioner.calls == []
    assert "![](imageFile1.png)" in doc.enriched_markdown
    assert doc.metadata["processed_by"] == "opendataloader"
    assert doc.metadata["caption_model"] is None
    assert doc.metadata["image_count"] == 1


def test_qwen_captioning_skipped_when_unavailable_without_torch(monkeypatch, caplog):
    img = Image.new("RGB", (80, 60), (1, 2, 3))
    fake_odl = FakeODL(
        {
            "a.pdf": ExtractionResult(
                markdown="![](imageFile1.png)\n",
                images={"imageFile1.png": img},
                page_count=1,
            )
        }
    )
    monkeypatch.setattr(QwenCaptioner, "is_available", staticmethod(lambda: False))
    parser = PDFParser(
        opendataloader_converter=fake_odl,
        engine="opendataloader",
    )
    with caplog.at_level("WARNING"):
        doc = parser.parse("a.pdf")
    assert "Captioning skipped" in caplog.text
    assert "![](imageFile1.png)" in doc.enriched_markdown
    assert "Mô tả ảnh AI" not in doc.enriched_markdown
    assert doc.metadata["image_count"] == 1


def test_qwen_is_available_false_when_modules_missing(monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert QwenCaptioner.is_available() is False


# ------------------------------------------------------ OpenDataLoader lists
def test_opendataloader_converter_enables_keep_line_breaks_by_default(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls), require_java=False
    )
    converter.convert(str(pdf))
    assert calls[0].get("keep_line_breaks") is True


def test_opendataloader_converter_returns_full_json_data(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []
    converter = OpenDataLoaderConverter(
        convert_func=make_odl_fake_convert(calls), require_java=False
    )
    result = converter.convert(str(pdf))
    assert result.page_count == 5
    assert result.json_data == {"number of pages": 5, "kids": []}


LIST_REPAIR_MD = "<!-- PAGE 1 -->\n\n- 1.\n- 2.\n\nFirst item body.\nSecond item body.\n"
LIST_REPAIR_JSON = {"number of pages": 1, "kids": [
    {"type": "list", "page number": 1, "numbering style": "ordered",
     "bounding box": [76.2, 220.0, 84.0, 260.0],
     "list items": [
         {"type": "list item", "content": "1.",
          "bounding box": [76.2, 246.0, 84.0, 260.0]},
         {"type": "list item", "content": "2.",
          "bounding box": [76.2, 232.0, 84.0, 246.0]},
     ]},
    {"type": "paragraph", "content": "First item body.\nSecond item body.",
     "font": "NotoSerif-Regular", "bounding box": [85.9, 218.0, 500.0, 260.0],
     "page number": 1},
]}


def test_parser_passes_json_data_to_list_repair():
    fake_odl = FakeODL({"a.pdf": ExtractionResult(
        markdown=LIST_REPAIR_MD, images={}, page_count=1, json_data=LIST_REPAIR_JSON)})
    parser = PDFParser(
        qwen_captioner=RecordingCaptioner(),
        opendataloader_converter=fake_odl,
        engine="opendataloader",
    )
    doc = parser.parse("a.pdf")
    assert "1. First item body." in doc.enriched_markdown
    assert "2. Second item body." in doc.enriched_markdown
    assert doc.raw_markdown == LIST_REPAIR_MD

    # Without JSON the marker-only list cannot be repaired.
    fake_odl2 = FakeODL({"a.pdf": ExtractionResult(
        markdown=LIST_REPAIR_MD, images={}, page_count=1)})
    parser2 = PDFParser(
        qwen_captioner=RecordingCaptioner(),
        opendataloader_converter=fake_odl2,
        engine="opendataloader",
    )
    doc2 = parser2.parse("a.pdf")
    assert "1. First item body." not in doc2.enriched_markdown


def test_parse_many_passes_json_data_to_list_repair():
    fake_odl = FakeODL({"a.pdf": ExtractionResult(
        markdown=LIST_REPAIR_MD, images={}, page_count=1, json_data=LIST_REPAIR_JSON)})
    parser = PDFParser(
        qwen_captioner=RecordingCaptioner(),
        opendataloader_converter=fake_odl,
        engine="opendataloader",
    )
    docs = parser.parse_many(["a.pdf"])
    assert "1. First item body." in docs["a.pdf"].enriched_markdown
    assert "2. Second item body." in docs["a.pdf"].enriched_markdown
