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
# OpenDataLoader without Qwen/torch/GPU:
python pdf_parser/TranVanMinhQuoc/PDFParser/HasTextLayer/test.py file.pdf opendataloader --no-captions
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
`table_method` (default `"cluster"`), `table_fallback` (default `True`),
`reading_order`, `markdown_page_separator`
(default `"\n\n<!-- PAGE %page-number% -->\n\n"`, pass `None` to omit), `markdown_with_html`,
`include_header_footer` (default `False`), `include_links`, `keep_line_breaks`, `pages`,
`image_output`, `image_format`, `timeout`, `threads`, `output_dir`).

Qwen captioning is skipped when `caption_images=False` (`--no-captions`) or when
`torch`/`transformers`/CUDA are not available; OpenDataLoader therefore runs
without torch, transformers, Qwen weights or a GPU. The CLI also accepts
`--table-method default|cluster` (default `cluster`) and `--no-table-fallback`.

### Table column repair (PyMuPDF fallback, on by default)

OpenDataLoader's local `cluster` mode detects booktabs LaTeX tables (no vertical
rules) with the right rows and bounding box, but can merge several right-hand
columns into one cell (e.g. Table 1 in arXiv 2408.02509v1: 17 rows x 2 columns
instead of 17 x 5). When PyMuPDF is installed, `table_fallback.py` matches each
ODL table node from the JSON by bounding box (IoU >= 0.8) against
`pymupdf.Page.find_tables()` and replaces only that markdown table when PyMuPDF
finds strictly more columns with a compatible row count. It needs no hybrid
server or model, adds ~0.05 s per PDF, and leaves all other markdown untouched.
Disable with `table_fallback=False` or `--no-table-fallback`; if `pymupdf` is
missing the original output is kept unchanged.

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

For a 14-page two-column paper on a 4 GB RAM CPU machine, `hybrid_mode="full"` with
`hybrid_chunk_size="2"` worked (39 s warm server). A large single chunk was killed by
the memory limit. `--enrich-formula` (CodeFormulaV2) also exceeded 4 GB RAM on a
formula-heavy page; use it on a machine with at least 8 GB RAM.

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
- `table_method="cluster"` (default; `"default"` is border-based and missed the
  booktabs table in the test paper), `reading_order`, `markdown_page_separator`,
  `markdown_with_html`, `include_header_footer` (default `False`),
  `include_links`, `keep_line_breaks`, `pages`.
- `hybrid="docling-fast"`, `hybrid_mode="auto"|"full"`, `hybrid_url`,
  `hybrid_timeout`, `hybrid_chunk_size`, `hybrid_fallback`.
- `quiet=True`, `use_struct_tree`, `threads`, `timeout` (seconds, wrapper limit).

## Optimizations added

- OpenDataLoader defaults: `table_method="cluster"`, page markers in markdown
  (`<!-- PAGE N -->`), page count from JSON, and heading/figure metadata.
- Markdown post-processing for OpenDataLoader (`postprocess_markdown=True`):
  remove empty tables made from chart labels, turn one-column code tables with
  `<br>` into fenced code blocks, fix a missed numbered subsection heading at the
  end of a paragraph, normalize heading levels (title `#`, sections `##`,
  subsections `###`), demote the arXiv stamp and caption-like headings, and remove
  the list bullet from figure/table/algorithm captions.
- Captioning can be disabled with `caption_images=False` (`--no-captions`).
  Qwen captioning is also skipped automatically when torch, transformers or a
  CUDA GPU is missing, so OpenDataLoader needs no torch/Qwen/GPU.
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

## Test results on arXiv 2408.02509v1 (14 pages, two-column, tables, formulas, figures)

Environment: Python 3.12, opendataloader-pdf 2.7.0, Temurin JRE 17.0.21.1,
4 GB RAM, 2 CPU cores, no GPU. Qwen captioning disabled.

| Output | Runtime | Pages | Headings (correct levels) | Table 1 | Figures | Math blocks | Empty tables |
|---|---|---|---|---|---|---|---|
| Engine default (before) | 4.4 s | 14 | 19 (levels wrong, 5.4 missing) | missing (flat text) | 0 | 0 | 12 |
| Local + fixes | 4.1-4.7 s (pipeline 6.7 s) | 14 | 19 (title #, sections ##, 5.4 found) | 17 rows x 2 cols (local limit) | 0 | 0 | 0 |
| Local + fixes + PyMuPDF table fallback | ~6 s | 14 | 19 (correct) | 17 rows x 5 cols (all 85 cells) | 0 | 0 | 0 |
| Hybrid docling-fast + fixes | 38.9 s (warm server) | 14 | 19 (correct) | 17 rows x 5 cols (all 85 cells) | 10 PNG | 4 (plain text, no LaTeX) | 0 |

- Two-column reading order is correct in both local and hybrid output; word recall
  against the PDF text is 0.985 (local) and 0.982 (hybrid) on average.
- The PDF has no raster images; its figures are vector drawings. Local Java mode
  extracts 0 images. Hybrid docling-fast renders figures 2-11 as 10 PNG images
  and writes `![](imageFileN.png)` references. Figure 1 is a code listing.
- Local mode limitation: Table 1 is detected with 17 rows but only 2 columns
  (the last 4 columns are merged into one cell). The PyMuPDF fallback (or hybrid
  mode) repairs it to 17 rows x 5 columns.
- Formula limitation: local mode writes equations as broken plain text. Hybrid
  without `--enrich-formula` writes 4 `$$` blocks but still plain text (no LaTeX).
  `--enrich-formula` was killed by the 4 GB memory limit during page 3.
- Headers, footers and page numbers are not in the output (default
  `include_header_footer=False`). No U+FFFD garbage characters were found.
- Figure labels inside charts remain as extra text next to the extracted images.

## Tests

```bash
python3 -m pytest tests -q
```

63 tests pass. The tests use Pillow, PyMuPDF and mocks only. They do not start a
JVM, load Qwen2-VL or download model weights. Run them from the repo root; `conftest.py`
adds the parent folder too, so the tests work when the repo is extracted as
`pdf_parser/`.

## Limitations

- OpenDataLoader needs Java 11+ and `opendataloader-pdf` installed. Missing Java or
  missing package raises `OpenDataLoaderUnavailableError` with install steps.
- Hybrid mode needs a running `opendataloader-pdf-hybrid` server (extra install)
  and enough RAM. Use `hybrid_chunk_size=2` on a 4 GB machine.
- Local mode can merge table columns (PyMuPDF `table_fallback=True` repairs most
  of these automatically) and does not write LaTeX formulas. Use hybrid
  docling-fast for complex tables that the fallback cannot fix; formula LaTeX needs
  `--enrich-formula` (about 8 GB RAM or more).
- Local mode extracts only raster images; vector figures need hybrid mode.
- `image_output="embedded"` (Base64) is not handled; use `"external"` or `"off"`.
- OpenDataLoader names outputs after the PDF stem, so two PDFs with the same file
  name cannot be in one batch (a clear `ValueError` is raised).
- OpenDataLoader image refs like `doc_images/imageFile1.png` are shortened to
  `imageFile1.png` in the markdown; images are returned in `ParsedOutput.images`.
- `NoneTextLayer/` (scanned PDFs) is still an empty placeholder. For scanned PDFs,
  use OpenDataLoader hybrid mode with `--force-ocr`.
