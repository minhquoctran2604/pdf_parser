# Vietnamese banking/finance + converter-benchmark corpus

This folder adds the coverage round for banking/finance documents. It is
separate from `tests/corpus_vn/` (the original 8 Vietnamese documents), which
stays unchanged and is re-measured in the same run.

## What is in the corpus

`manifest.json` lists 10 sample PDFs (no PDFs are committed; run the download
script to recreate them locally):

| Case | Type | Source sample | Pages |
|---|---|---|---|
| `n1_tcb_annual_report` | Bank annual report | Techcombank 2025 annual report | 15 of 197 |
| `n2_tcb_fs_audited` | Audited financial statements | Techcombank 2025 annual report, audited consolidated FS section (PDF pp. 146-160): audit report, balance sheet, income statement, cash-flow statement, notes | 15 |
| `n3_vci_prospectus` | Prospectus / listing document | Vietcap (VCSC) listing prospectus and appendices (91 pp.) | 15 |
| `n4_acb_rates` | Interest-rate / fee schedule | ACB corporate VND deposit interest-rate schedule | 4 of 4 |
| `n5_tcb_terms` | Product terms and conditions | Techcombank Bao Loc deposit certificate T&C | 6 of 6 |
| `n6_kb_research_report` | Securities research (bank stock) | KB Securities Vietnam TCB update report | 10 of 10 |
| `n7_yuanta_sector_report` | Securities research (banking sector) | Yuanta Securities Vietnam banking 2026 outlook | 14 of 14 |
| `n8_sbv_circular_61_2024` | State Bank of Vietnam (NHNN) document | Thong tu 61/2024/TT-NHNN on bank guarantees | 15 of 24 |
| `j1_olmocr_bench_subset` | Public benchmark subset | olmOCR-bench: 5 table + 4 header/footer + 6 multi-column single-page PDFs | 15 |
| `j2_opendataloader_bench_subset` | Public benchmark subset | OpenDataLoader Benchmark: 10 single-page PDFs from the 200-PDF public set | 10 |

Each finance case has at most 15 original pages. Benchmark subsets have at most
50 pages per dataset: olmOCR-bench 15 pages, OpenDataLoader Benchmark 10 pages.
Single-page benchmark PDFs are combined into one sample PDF per dataset; every
member PDF keeps its own source URL, byte size and SHA-256 in `members`.

Every manifest entry records source URL, download date, original SHA-256 and
bytes, extracted 1-based pages and sample SHA-256 and bytes. Benchmark entries
also record the license (`ODC-BY-1.0` for olmOCR-bench; `Apache-2.0` for
OpenDataLoader Benchmark).

## Known source limitations

* `n2` is the audited consolidated financial statements section inside the
  Techcombank annual report. Separate signed bank FS PDFs tried (Techcombank,
  VietinBank, MSB, SeaBank, Vietcap) were image scans with no text layer.
* `n3` (Vietcap prospectus) has a text layer where some vowels/diacritics are
  missing because of the source font encoding. Legacy-font/encoding repair is
  out of scope and documented in the report.
* `n8` (SBV circular) is a scan with a garbled OCR text layer. Scan/OCR is out
  of scope; it is kept to measure coverage.
* Datasets not obtained (reasons in `manifest.json` and the report):
  DocLayNet, PubLayNet, TableBank, FinTabNet, OmniDocBench,
  datalab-to/marker_benchmark.

## Files

* `manifest.json` - source URLs, licenses, hashes, selected pages.
* `download_corpus.py` - downloads originals into a SHA-256 cache, verifies
  hashes, extracts pages and checks the recorded sample hash.
* `results_finance_before.json` / `results_finance_after.json` - automatic
  scorer results before and after the repair-layer changes.
* `score_before.log` / `score_after.log` - one-line summaries printed by the
  scorer.
* `../corpus_vn/score_corpus.py` - shared scorer, extended with Part 5 finance
  number metrics (parenthesized negatives, comma/dot decimals, money tokens,
  money columns, numeric tokens in tables).

## Re-run

```bash
export JAVA_HOME=/path/to/jdk-17
export PATH="$JAVA_HOME/bin:$PATH"

# 1. rebuild samples from the public sources (hash-verified)
python3 tests/corpus_finance/download_corpus.py

# 2. run OpenDataLoader + the current repair layer
python3 tests/corpus_vn/run_corpus.py \
  --manifest tests/corpus_finance/manifest.json \
  --samples-dir tests/corpus_finance/samples \
  --outputs-dir tests/corpus_finance/outputs \
  --java-home "$JAVA_HOME"

# 3. score (4 existing parts + heading + Part 5 finance numbers)
python3 tests/corpus_vn/score_corpus.py \
  --manifest tests/corpus_finance/manifest.json \
  --samples-dir tests/corpus_finance/samples \
  --outputs-dir tests/corpus_finance/outputs \
  --out tests/corpus_finance/results_finance.json
```

`tests/corpus_vn/README.md` describes the original corpus and scorer. Baseline
is **OpenDataLoader + the current repair layer**, not the pure library; see
`COVERAGE_FINANCE_REPORT.md` for the composition and the before/after numbers.
