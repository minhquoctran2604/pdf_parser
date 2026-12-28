# Vietnamese real-document corpus (`tests/corpus_vn`)

This folder holds the reproducible measurement corpus from the Vietnamese
real-document measurement round. The final zip does **not** contain the PDFs
(large and, for some cases, copyrighted). It contains:

- `manifest.json` — 8 real public documents covering cases a–h. Each entry has
  source URL, download date, original byte size and SHA-256, the exact original
  page numbers extracted (at most 15), sample file name, sample byte size and
  SHA-256, and provenance notes.
- `download_corpus.py` — downloads originals from `download_url`, verifies the
  original SHA-256 and byte size, then extracts the selected pages with PyMuPDF
  and verifies the sample hash.
- `run_corpus.py` — runs the real `PDFParser` pipeline with the local
  OpenDataLoader engine and captioning OFF, one sample at a time. Writes
  `outputs/case_<case>.md` and `outputs/case_<case>.meta.json`.
- `score_corpus.py` — computes the 4-part scores (structure/spelling,
  list/sublist, tables, images) from the PDF text layer and the markdown output
  and writes `results_vn_corpus.json`.

## Run

From the repository root (folder that contains `pdf_parser/`):

```bash
# 1. Download and rebuild the 8 samples (needs PyMuPDF and network)
python3 pdf_parser/tests/corpus_vn/download_corpus.py

# 2. Run the parser (needs Java 11+; pass --java-home if not on PATH)
JAVA_HOME=/path/to/jdk python3 pdf_parser/tests/corpus_vn/run_corpus.py --java-home /path/to/jdk

# 3. Score the outputs
python3 pdf_parser/tests/corpus_vn/score_corpus.py
```

## Corpus summary

| Case | Document | Original pages -> extracted | Source |
|---|---|---|---|
| a_legal | Thông tư 35/2024/TT-BGTVT | 69 -> 1–8, 10–13, 28–30 (15) | datafiles.chinhphu.vn |
| b_thesis | Đồ án tốt nghiệp, ĐH Kiến trúc Đà Nẵng | 55 -> 1–8, 27, 28, 34, 39, 46, 47, 49 (15) | thuvienso.dau.edu.vn |
| c_paper | Tạp chí KH&CN ĐH Công nghiệp Hà Nội 61(11), 2025 | 8 -> 1–8 (8) | jst-haui.vn |
| d_textbook | Bài giảng Đại số tuyến tính, ĐH Bách khoa Hà Nội | 97 -> 1–15 (15) | fami.hust.edu.vn |
| e_stats | Niên giám thống kê tóm tắt 2024 | 550 -> 6, 38, 40, 44, 48, 58, 60, 61, 64, 68, 72, 76, 80, 122, 148 (15) | nso.gov.vn |
| f_scanned | Chế độ Tư pháp Việt Nam Cộng hòa (1967), scan | 203 -> 20–34 (15) | upload.wikimedia.org (Commons) |
| g_legacy_tcvn3 | Nghị định 109/2004/NĐ-CP, bản TCVN3 | 30 -> 1–15 (15) | mpi.gov.vn (gốc), TrizenX/viparse-corpus (bản sao) |
| h_slides | Bài giảng Phân tích Tài chính Doanh nghiệp, ĐH Quy Nhơn | 110 -> 1–15 (15) | qnu.edu.vn |

## Notes

- No VNI legacy PDF sample was found. The TCVN3 sample is present and verified
  to use `.VnTime`/`.VnTimeH` fonts with legacy byte text (`ChÝnh phñ...`).
- `b_thesis` has no separate references section in the original PDF; the phrase
  "TÀI LIỆU THAM KHẢO" appears only in the declaration page 5.
- `f_scanned` has 0 text characters on all 203 pages.
- `g_legacy_tcvn3` is stored as a verified mirror copy because the original
  `mpi.gov.vn` URL is historical (retrieved 2006-09-07 per viparse-corpus
  PROVENANCE.md). Both URLs are recorded in the manifest.
- Sample SHA-256 can differ if PyMuPDF changes how it recompresses copied
  pages; the original file hash is the exact-file check.
