# pdf_parser

Parse PDFs to Markdown, caption extracted images in Vietnamese with Qwen2-VL-2B
(LaTeX for formulas), filter garbage lines, and optionally use OpenDataLoader PDF
as an alternative extraction engine.

## Layout

```
pdf_parser/
  Shared/                                  copy of the shared modules (same files as below)
  TranVanMinhQuoc/PDFParser/
    Shared/                                imported by the parser as `..Shared`
      MarkerConverter.py                   Marker engine wrapper (lazy imports)
      OpenDataLoaderConverter.py           OpenDataLoader engine adapter (new)
      QwenCaptioner.py                     Qwen2-VL captioner (greedy by default)
    HasTextLayer/
      pdf_parser.py                        PDFParser (engine selection, batch, logging)
      utils.py                             caption/garbage/image helpers
      models.py                            ParsedOutput dataclass
      test.py                              manual one-PDF test (both engines)
    NoneTextLayer/                         unchanged placeholder
tests/                                     unit + mocked integration tests (no JVM/GPU)
requirements.txt
```

The original archive had two `Shared/` folders with the same three files. Both are
kept and synced; the parser imports `TranVanMinhQuoc/PDFParser/Shared` (`..Shared`).

## Install

Python 3.11+ is needed for OpenDataLoader PDF. Java 11+ is needed **only** for the
`opendataloader` engine (`java -version` must work). Install a JDK 11+ from
<https://adoptium.net/> if it is missing.

```bash
pip install -r requirements.txt
# OpenDataLoader only (without Marker/Qwen):
pip install "opendataloader-pdf>=2.7.0"
# Hybrid AI backend (only if you use hybrid="docling-fast"):
pip install "opendataloader-pdf[hybrid]"
```

## Run the Marker engine (default, existing behaviour)

```bash
python -m pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer \
    --input-folder "/path/to/pdfs" --engine marker
```

or from Python:

```python
from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import PDFParser, process_all_pdfs_in_directory

parser = PDFParser(engine="marker")  # default
process_all_pdfs_in_directory("/path/to/pdfs", parser)
```

One PDF:

```bash
python pdf_parser/TranVanMinhQuoc/PDFParser/HasTextLayer/test.py file.pdf marker
```

## Run the OpenDataLoader engine (fast, deterministic, local, no GPU)

```bash
python -m pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer \
    --input-folder "/path/to/pdfs" --engine opendataloader
```

or from Python:

```python
parser = PDFParser(engine="opendataloader")
docs = parser.parse_many(["a.pdf", "b.pdf", "c.pdf"])  # ONE convert() call, ONE JVM
```

Engine selection order: `engine=` argument, then `config={"engine": ...}`, then the
`PDF_PARSER_ENGINE` environment variable, then `"marker"`.
OpenDataLoader options can go in `config={"opendataloader": {...}}` (same names as the
`OpenDataLoaderConverter` constructor: `hybrid`, `hybrid_mode`, `hybrid_url`,
`hybrid_timeout`, `hybrid_chunk_size`, `hybrid_fallback`, `use_struct_tree`,
`image_output`, `image_format`, `timeout`, `threads`, `output_dir`).

### Hybrid AI mode (optional)

Hybrid mode sends complex pages (complex tables, scanned pages, formulas, charts)
to a separate backend server. Start the server first in another terminal:

```bash
opendataloader-pdf-hybrid --port 5002
# OCR:        opendataloader-pdf-hybrid --port 5002 --force-ocr
# Formulas:   opendataloader-pdf-hybrid --port 5002 --enrich-formula
python -m pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer \
    --input-folder "/path/to/pdfs" --engine opendataloader --hybrid docling-fast
```

Python with `config={"opendataloader": {"hybrid": "docling-fast", "hybrid_mode": "auto"}}`.
Without the server, hybrid mode fails with a clear error (fallback is off by default).

## OpenDataLoader API verified (opendataloader-pdf 2.7.0, released 2026-12-17)

Checked sources on 2026-12-26:

- <https://github.com/opendataloader-project/opendataloader-pdf> (README)
- <https://raw.githubusercontent.com/opendataloader-project/opendataloader-pdf/main/python/opendataloader-pdf/src/opendataloader_pdf/convert_generated.py>
- <https://opendataloader.org/docs/quick-start-python>
- <https://opendataloader.org/docs/reference/python-convert-options>
- <https://opendataloader.org/docs/hybrid-mode>
- <https://opendataloader.org/docs/reference/json-schema>
- PyPI <https://pypi.org/project/opendataloader-pdf/> (version 2.7.0, Python >= 3.11, Java 11+)

`convert(input_path, output_dir=None, password=None, format=None, quiet=False,
content_safety_off=None, sanitize=False, keep_line_breaks=False,
replace_invalid_chars=None, use_struct_tree=False, table_method=None,
reading_order=None, markdown_page_separator=None, markdown_with_html=False,
text_page_separator=None, html_page_separator=None, image_output=None,
image_format=None, image_dir=None, pages=None, include_header_footer=False,
detect_strikethrough=False, hybrid=None, hybrid_mode=None, hybrid_url=None,
hybrid_timeout=None, hybrid_chunk_size=None, hybrid_fallback=False,
to_stdout=False, threads=None, image_resolution=None, space_ratio=None,
sanitize_rules=None, include_links=False, hybrid_availability_timeout=None,
hybrid_triage_log=False, filter_hidden_text=None, timeout=None) -> str`

Parameters used by `OpenDataLoaderConverter`:

- `input_path`: list of PDF paths -> many PDFs in one call / one JVM.
- `output_dir`: writes `<stem>.md`, `<stem>.json`, `<stem>_images/imageFile<N>.<ext>`.
- `format="markdown,json"`; JSON root has `"number of pages"` (used for `metadata["page_count"]`).
- `image_output="external"` (default) saves images as files and references them in the
  markdown; `"off"` disables them. **Image extraction is supported.**
- `image_format="png"` or `"jpeg"`.
- `hybrid="docling-fast"`, `hybrid_mode="auto"|"full"`, `hybrid_url`,
  `hybrid_timeout`, `hybrid_chunk_size`, `hybrid_fallback`.
- `quiet=True`, `use_struct_tree`, `threads`, `timeout` (seconds, wrapper limit).

## Optimizations added

- `shorten_logo_caption` shortens only captions that really mention a logo; it no
  longer truncates every caption longer than 100 characters.
- `clean_garbage_text` removes only lines mostly made of garbage characters
  (U+FFFD, control, unassigned, private-use). It keeps formulas, code, CJK, Arabic
  and Vietnamese text.
- Captioning uses greedy decoding (`num_beams=1`, configurable with `num_beams=`).
- `max_new_tokens` is a parameter (default 256). Optional `max_new_tokens_by_type`
  maps `logo` (min side < 64 px), `wide`, `tall`, `default` to token limits.
- Images are deduplicated by content hash (SHA-256 of RGB pixels + size); a
  duplicate reuses the caption and calls the model only once.
- Images above `max_image_pixels` (default 1,048,576) are downscaled before
  captioning, keeping the aspect ratio.
- The original `![alt](image)` stays in the Markdown; the caption is added below it.
- Logging with `logging` instead of prints. `metadata` has `engine`,
  `processed_by`, `page_count` (if obtainable, else `None`), `image_count`,
  `caption_model`.

## Tests

```bash
python3 -m pytest tests -q
```

The tests use Pillow and mocks only. They do not start a JVM, load Qwen2-VL or
download model weights.

## Limitations

- OpenDataLoader needs Java 11+ and `opendataloader-pdf` installed. Missing Java or
  missing package raises `OpenDataLoaderUnavailableError` with install steps.
- Hybrid mode needs a running `opendataloader-pdf-hybrid` server (extra install).
- `image_output="embedded"` (Base64) is not handled; use `"external"` or `"off"`.
- OpenDataLoader names outputs after the PDF stem, so two PDFs with the same file
  name cannot be in one batch (a clear `ValueError` is raised).
- OpenDataLoader image refs like `doc_images/imageFile1.png` are shortened to
  `imageFile1.png` in the markdown; images are returned in `ParsedOutput.images`.
- `NoneTextLayer/` (scanned PDFs) is still an empty placeholder. For scanned PDFs,
  use OpenDataLoader hybrid mode with `--force-ocr`.
