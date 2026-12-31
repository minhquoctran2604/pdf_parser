# Golden Test Suite round 1 (digital PDF -> Markdown)

Measurement-only suite. It does not change parse logic.

## Contents

- `generate_synthetic.py` — builds the 10 synthetic PDFs (`synthetic/`) and the
  10 ground-truth Markdown files (`ground_truth/`) from one deterministic
  definition. Fonts: bundled DejaVu (`fonts/`, free license).
- `synthetic_cases.json` — case list, covered features, table group, chart axis
  labels and image aliases.
- `real_manifest.json` — 10 representative real Vietnamese files chosen from
  `tests/corpus_vn` (7) and `tests/corpus_finance` (3), with corpus provenance,
  sample SHA-256 and covered golden cases. PDFs are not included; rebuild with
  each corpus `download_corpus.py`.
- `build_real_manifest.py` — recreates `real_manifest.json`.
- `eval.py` — NID, MHS (heading F1 with level), list exact-level F1, TEDS and
  TEDS-Struct (Markdown/HTML table trees), KaTeX LaTeX validity (brace fallback
  if KaTeX is missing), image recall/precision and chart axis-label leakage.
- `make_mock_predictions.py` — mock prediction set with documented defects.
  These are NOT engine output; they only exercise the evaluator.
- `mock_predictions/` — mock outputs + `MANIFEST.json`.
- `results/mock_eval.json` — fixture evaluation result (not an engine score).
- `../test_golden_eval.py` — unit tests for the metrics.

## Run

From the repository root (folder that contains `pdf_parser/`):

```bash
python3 tests/golden_suite/generate_synthetic.py
python3 tests/golden_suite/build_real_manifest.py
python3 tests/golden_suite/make_mock_predictions.py
python3 tests/golden_suite/eval.py \
    --pred-dir tests/golden_suite/mock_predictions \
    --out tests/golden_suite/results/mock_eval.json \
    --label "MOCK PREDICTIONS (not real engine output)"
python3 -m pytest tests -q
```

To score a real engine run, put `<case_id>.md` for each case `a`..`j` in a
directory and pass it to `eval.py --pred-dir <dir>`. The real OpenDataLoader
engine needs Java 11+; the service path is
`pdf_parser.service.engine.convert_with_opendataloader`.

## Notes

- Scanned PDFs are out of scope this round.
- Merged cells in ground truth use HTML `rowspan`/`colspan` (`case_f`). The
  current baseline flattens merged cells to empty cells; see
  `GOLDEN_SUITE_REPORT.md`.
- Running header/footer/page numbers and repeated logos in the synthetic PDFs
  are layout noise; ground truth excludes them because the parser default is
  `include_header_footer=False`.
