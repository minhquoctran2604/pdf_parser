# pdf_parser

Parse PDFs to Markdown, caption extracted images in Vietnamese with Qwen2-VL-2B
(LaTeX for formulas), filter garbage lines, and optionally use OpenDataLoader PDF
as an alternative extraction engine.

## Chạy nhanh bằng Docker

```bash
git clone https://github.com/minhquoctran2604/pdf_parser.git
cd pdf_parser
docker compose up --build
```

Mở http://localhost:8000 — upload PDF, nhận markdown. Không cần cài
Python/Java, không cần tạo `.env`. Image gồm Python 3.11 + JRE 17 +
FastAPI, chạy đường OpenDataLoader CPU (không Marker/Qwen).

- Kiểm tra sức khỏe: `curl http://localhost:8000/health`
- API: `curl -F file=@tai-lieu.pdf http://localhost:8000/convert`
- Đổi giới hạn/API key: tạo `.env` cạnh `docker-compose.yml`
  (xem `.env.example`), rồi `docker compose up -d` lại.
- Dừng: `docker compose down` (thêm `-v` để xóa volume dữ liệu).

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
`include_header_footer` (default `False`), `include_links`, `keep_line_breaks` (default
`True` in this adapter; list repair needs the original line breaks), `pages`,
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
  `include_links`, `keep_line_breaks` (default `True`), `pages`.
- `hybrid="docling-fast"`, `hybrid_mode="auto"|"full"`, `hybrid_url`,
  `hybrid_timeout`, `hybrid_chunk_size`, `hybrid_fallback`.
- `quiet=True`, `use_struct_tree`, `threads`, `timeout` (seconds, wrapper limit).

## Optimizations added

- OpenDataLoader defaults: `table_method="cluster"`, page markers in markdown
  (`<!-- PAGE N -->`), page count from JSON, and heading/figure metadata.
  `ExtractionResult.json_data` now carries the full engine JSON (node types,
  `list items`, `numbering style`, bounding boxes / x-indent) to the parser.
- List and sublist repair from the engine JSON (`postprocess_opendataloader_markdown(md, json_data=...)`):
  the engine JSON has real `list` / `list item` nodes with bounding boxes, but
  the markdown output flattens every marker to `- ` (also `- 1.`, `- a.`), writes
  marker-only items whose bodies become separate paragraphs, and emits some list
  markers (`•`, `◦`, `1.`) as plain paragraph nodes. Local rules (no model/API):
  * normalize markers: bullets (`•`, `◦`, `▪`, `▫`, `■`, `□`, `–`, `-`, `*`)
    to `- `; Arabic numbers (`1.`, `1)`, `(1)`) keep `N. `; letter/roman
    markers (`a.`, `a)`, `i.`, `ii.`) become `- ` at the same level; circle
    markers (`o Item`) become `- `; checkbox markers (`☐`, `☑`, `☒`) become
    GFM task items `- [ ] ` / `- [x] ` (both engine list items and paragraph
    checklists, including several boxes merged into one item);
  * infer nesting level from the JSON list-item tree and from x-indent
    (bounding-box x0 clusters) for stray marker paragraphs; a marker of a
    different kind embedded in one item text (`2. ...\na. ...`) becomes a
    child of that item; a paragraph above a list (for example `Footnotes:`)
    is never merged into the first item; items of a multi-column list that the
    engine put in one list node keep their tree order and level;
  * rejoin marker-only items with their body lines (line allocation by JSON
    y-positions), rejoin wrapped item text, and attach indented trailing
    paragraphs (for example a `Note:` under the last item) to the last item;
  * recover lists the engine emitted as paragraph markers (number, letter,
    bullet) with a body paragraph at the item indent;
  * recover definition-style lists (bold term + indented description, at least
    two pairs) as `- **Term**` with a nested `- description`;
  * keep a monospace paragraph under an item as an indented fenced code block;
  * render a table child of an item as an indented GFM table and consume the
    duplicate engine table block;
  * list nodes whose items have no marker (for example `1.0 during ...` in
    arXiv) are left untouched.
- `keep_line_breaks=True` by default in `OpenDataLoaderConverter`; normal
  paragraphs and engine list items are unwrapped again in post-processing, and
  line-end hyphenation is removed unless the hyphenated compound occurs elsewhere
  in the same document (`black-box`, `security-critical`).
- Markdown post-processing for OpenDataLoader (`postprocess_markdown=True`):
  remove empty tables made from chart labels, turn one-column code tables with
  `<br>` / `&lt;br&gt;` into fenced code blocks (with the code language guessed),
  fix a missed numbered subsection heading at the end of a paragraph, normalize
  heading levels (title `#`, sections `##`, subsections `###`; fenced code lines
  are skipped), demote the arXiv stamp and caption-like headings, and remove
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

## List and sublist results (local engine, captioning off)

Ground truth: `list_test_rfc9110.pdf` (12 RFC 9110 pages, 71 items: 54 level 1,
17 level 2; 12 list groups) and `list_ground_truth.pdf`, a generated reportlab
PDF (8 pages, 91 items, 23 sections) with one or more samples for each case of
the list taxonomy: bullet characters (`•`, `-`, `–`, `*`, `▪`, `o`), numbered
`1.` / `1)` / `(1)`, lettered `a.` / `a)`, roman `i.` / `ii.`, three-level
nesting, mixed bullet+numbered, multi-paragraph items, code in an item, table in
an item, definition list, page break, two columns, footnote, checklist (empty
and checked box) and markerless indented lines.

| File | Metric | Before | After |
|---|---|---|---|
| RFC 9110 (71 items) | items correct / wrong / missing | 0 / 6 / 0 | 69 / 0 / 0 |
| | items split into paragraphs | 65 | 2 (page 3 only) |
| | extra items | 48 | 0 |
| | nesting-level accuracy (all / matched) | 8.5% / 100% | 97.2% / 100% |
| | raw markers left (list items + paragraphs) | 64 (54 + 10) | 0 |
| | numbering groups in correct order | 0 / 12 | 11 / 12 |
| | output list items (ordered / unordered) | 55 (1 / 54) | 70 (55 / 15) |
| Ground-truth PDF (91 items, 23 cases) | items correct / wrong / missing | 37 / 39 / 1 | 88 / 0 / 0 |
| | items split into paragraphs | 14 | 3 (markerless list only) |
| | extra items | 0 | 0 |
| | nesting-level accuracy (all / matched) | 81.3% / 97.4% | 96.7% / 100% |
| | raw markers left (list items + paragraphs) | 52 | 0 |
| | continuations split from items | 0 | 0 |
| | output list items (ordered / unordered) | 76 (1 / 75) | 88 (38 / 50) |
| | taxonomy cases passing | 9 / 23 (39.1%) | 22 / 23 (95.7%) |

Per-case coverage on the ground-truth PDF (correct / wrong / split items):

| Case | Description | Items | Before (ok/wrong/split) | After (ok/wrong/split) | Result |
|---|---|---|---|---|---|
| `bullet_char` | Bullet character marker (U+2022) | 4 | 4/0/0 | 4/0/0 | PASS |
| `numbered_dot` | Numbered list 1. 2. 3. | 4 | 0/4/0 | 4/0/0 | PASS |
| `nested_multilevel` | Three-level nested list (numbers, letters, roman) | 8 | 4/2/1 | 8/0/0 | PASS |
| `mixed_bullet_numbered` | Mixed bullet and numbered levels | 10 | 4/6/0 | 10/0/0 | PASS |
| `multi_paragraph_item` | List item with multiple paragraphs | 3 | 0/3/0 | 3/0/0 | PASS |
| `item_with_code` | List item containing a code block | 2 | 0/2/0 | 2/0/0 | PASS |
| `definition_list` | Definition-style list (term + indented description) | 6 | 0/0/6 | 6/0/0 | PASS |
| `page_break` | List starting mid-page and continuing after a page break | 6 | 0/6/0 | 6/0/0 | PASS |
| `bullet_hyphen` | Hyphen bullet marker (-) | 3 | 3/0/0 | 3/0/0 | PASS |
| `bullet_endash` | En-dash bullet marker (U+2013) | 3 | 3/0/0 | 3/0/0 | PASS |
| `bullet_asterisk` | Asterisk bullet marker (*) | 3 | 3/0/0 | 3/0/0 | PASS |
| `bullet_square` | Small square bullet marker (U+25AA) | 3 | 3/0/0 | 3/0/0 | PASS |
| `bullet_circle` | Lowercase letter o bullet marker | 3 | 3/0/0 | 3/0/0 | PASS |
| `numbered_paren` | Numbered list 1) 2) 3) | 3 | 0/3/0 | 3/0/0 | PASS |
| `numbered_parenthesized` | Numbered list (1) (2) (3) | 3 | 0/3/0 | 3/0/0 | PASS |
| `lettered_dot` | Lettered list a. b. c. | 3 | 3/0/0 | 3/0/0 | PASS |
| `lettered_paren` | Lettered list a) b) c) | 3 | 3/0/0 | 3/0/0 | PASS |
| `roman` | Roman numeral list i. ii. iii. iv. | 4 | 4/0/0 | 4/0/0 | PASS |
| `item_with_table` | List item containing a table | 2 | 0/2/0 | 2/0/0 | PASS |
| `column_break` | List spanning two columns | 6 | 0/6/0 | 6/0/0 | PASS |
| `footnote_list` | List inside a footnote | 2 | 0/2/0 | 2/0/0 | PASS |
| `checklist` | Checklist with empty and checked boxes | 4 | 0/0/4 | 4/0/0 | PASS |
| `markerless_indented` | Markerless indented list | 3 | 0/0/3 | 0/0/3 | FAIL |

- Covered cases (22 of 23 = 95.7%): `bullet_char`, `numbered_dot`, `nested_multilevel`, `mixed_bullet_numbered`, `multi_paragraph_item`, `item_with_code`, `definition_list`, `page_break`, `bullet_hyphen`, `bullet_endash`, `bullet_asterisk`, `bullet_square`, `bullet_circle`, `numbered_paren`, `numbered_parenthesized`, `lettered_dot`, `lettered_paren`, `roman`, `item_with_table`, `column_break`, `footnote_list`, `checklist`.
- Outside the covered 80% (``markerless_indented``): the three markerless indented lines
  have no marker characters and the engine merges them into the preceding
  paragraph at the same x0, so the indentation is already lost in the engine
  JSON. They stay one paragraph (3 items split); no list is invented.
- RFC page 3 (the `Vary` list) is still wrong: the engine classifies the first
  item as a table and splits the second item, so 2 of 71 items stay split and
  group 4 of 12 fails the numbering order check.
- arXiv 2408.02509v1 regression: compared with the previous round the output
  keeps the same headings (19; the code comment `# {attack string σ}` inside a
  fence is not a heading), the same table rows (18), the same 67 bullets, and
  differs only in restored hyphenated compounds and 3 fenced code snippets.
  The Contributions bullet list is rebuilt at level 1 with the same text.

## Tests

```bash
python3 -m pytest tests -q
```

Tests use Pillow, PyMuPDF and mocks only (list repair and taxonomy tests
included). They do not start a JVM, load Qwen2-VL or download model weights.
Run them from the repo root; `conftest.py`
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
- List limitations (local rules): the `Vary` list on RFC page 3 is inside an
  engine table fragment and is not repaired; on RFC page 10 a keyword
  (`MUST`/`MAY`) inside an item body is still attached before the item text;
  inline code indentation inside a fenced code block is not recovered (the engine
  drops leading spaces); a hyphenated compound that occurs only once in a
  document is joined without its hyphen (for example `costeffectiveness`).
  Definition-style lists need at least two bold term + description pairs.
  Markerless indented lists are outside the covered 80%: when the engine merges
  indented lines into a paragraph at the surrounding x0 (no marker characters,
  no separate boxes), the repair keeps them as a paragraph instead of inventing
  list items. Lettered and roman markers are normalized to `- ` (the item level
  is kept, the original letter/number text is not preserved).
- `NoneTextLayer/` (scanned PDFs) is still an empty placeholder. For scanned PDFs,
  use OpenDataLoader hybrid mode with `--force-ocr`.
