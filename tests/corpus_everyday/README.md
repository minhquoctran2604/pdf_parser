# Everyday PDF corpus (`tests/corpus_everyday`)

Bộ test **15 tài liệu PDF phổ thông thực tế** (toàn bộ có text layer số, không trùng `corpus_vn` và `corpus_finance`) chạy qua pipeline mặc định **`PDFParser(engine="opendataloader", caption_images=False)` + repair layer** (cùng đường chạy với `service/engine.py`).

## Cấu trúc thư mục

```text
tests/corpus_everyday/
├── README.md
├── manifest.json
├── results_everyday.json
├── download_corpus.py
├── run_cases.py
└── cases/
    └── <case_id>/
        ├── input.pdf
        ├── output.md
        ├── meta.json
        ├── scores.json
        └── README.md
```

## Chạy lại

```bash
# 1. Tải lại / kiểm tra input.pdf (nếu cần)
.venv/bin/python tests/corpus_everyday/download_corpus.py

# 2. Chạy OpenDataLoader + repair layer cho toàn bộ hoặc 1 case
.venv/bin/python tests/corpus_everyday/run_cases.py
.venv/bin/python tests/corpus_everyday/run_cases.py --case vn_co_form --case lab_report_cbc
```

## Tổng hợp kết quả (baseline OpenDataLoader + repair layer)

| Case | Loại tài liệu | Trang | Word recall | Headings | Lists (lvl acc) | Tables | Table nums | Images |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| [`tax_form_w9`](cases/tax_form_w9/) | Tax / Gov Form | 6 | 99.68% | 13/14 | 50/50 (52.0%) | 5/5 (extra: 1, missC: 0) | 85/85 | 0/0 (vecLost: 0) |
| [`tax_form_w4`](cases/tax_form_w4/) | Tax / Payroll Form | 8 | 99.84% | 13/17 | 20/20 (25.0%) | 4/4 (extra: 23, missC: 0) | 87/231 | 1/1 (vecLost: 0) |
| [`invoice_en`](cases/invoice_en/) | Invoice | 1 | 100.0% | 1/1 | 0/0 (N/A) | 1/1 (extra: 2, missC: 0) | 7/7 | 1/1 (vecLost: 0) |
| [`resume_brockport`](cases/resume_brockport/) | Resume / CV | 2 | 100.0% | 1/1 | 0/0 (N/A) | 1/1 (extra: 0, missC: 0) | 18/18 | 0/0 (vecLost: 0) |
| [`resume_yorku`](cases/resume_yorku/) | Resume / CV | 2 | 92.58% | 0/0 | 0/0 (N/A) | 0/0 (extra: 0, missC: 0) | 0/0 | 0/1 (vecLost: 0) |
| [`lease_agreement`](cases/lease_agreement/) | Contract / Lease | 6 | 99.58% | 0/0 | 23/23 (100.0%) | 0/0 (extra: 0, missC: 0) | 0/0 | 0/0 (vecLost: 0) |
| [`arxiv_attention`](cases/arxiv_attention/) | Academic Paper | 15 | 98.71% | 10/11 | 3/3 (100.0%) | 4/4 (extra: 0, missC: 0) | 194/194 | 3/3 (vecLost: 3) |
| [`datasheet_pico`](cases/datasheet_pico/) | Hardware Datasheet | 12 | 98.05% | 13/31 | 21/22 (9.52%) | 1/1 (extra: 0, missC: 0) | 6/6 | 3/3 (vecLost: 7) |
| [`datasheet_esp32`](cases/datasheet_esp32/) | Electronics Datasheet | 13 | 94.69% | 6/6 | 20/25 (85.0%) | 10/11 (extra: 4, missC: 7) | 322/322 | 0/0 (vecLost: 3) |
| [`vn_labor_contract`](cases/vn_labor_contract/) | Contract (VN) | 5 | 99.62% | 7/12 | 41/41 (90.24%) | 0/0 (extra: 0, missC: 0) | 0/0 | 1/1 (vecLost: 0) |
| [`vn_co_form`](cases/vn_co_form/) | Admin Form (VN) | 2 | 99.77% | 0/0 | 1/11 (100.0%) | 0/0 (extra: 4, missC: 0) | 0/0 | 0/0 (vecLost: 0) |
| [`bank_stmt_cibc`](cases/bank_stmt_cibc/) | Bank Statement | 1 | 100.0% | 1/1 | 0/0 (N/A) | 2/2 (extra: 0, missC: 0) | 33/33 | 3/3 (vecLost: 0) |
| [`bank_stmt_carson`](cases/bank_stmt_carson/) | Bank Statement (Multi-page) | 6 | 97.55% | 3/6 | 11/11 (63.64%) | 9/10 (extra: 2, missC: 5) | 496/496 | 1/1 (vecLost: 5) |
| [`cc_stmt_rbc`](cases/cc_stmt_rbc/) | Credit Card Statement | 1 | 83.84% | 0/0 | 6/7 (100.0%) | 1/1 (extra: 1, missC: 0) | 18/18 | 2/2 (vecLost: 1) |
| [`lab_report_cbc`](cases/lab_report_cbc/) | Medical Lab Report | 1 | 100.0% | 1/2 | 0/0 (N/A) | 0/0 (extra: 0, missC: 0) | 0/0 | 4/4 (vecLost: 1) |

## Fix round (repair layer)

- Repair rules added in `TranVanMinhQuoc/PDFParser/HasTextLayer/utils.py` and tested in `tests/test_everyday_fixes.py` (9 tests): HTML entity/`<br>` decode, bold-spacing and `****` cleanup, Wingdings checkbox mapping, fake-heading demotion, duplicate/repeated heading cleanup, TOC/caption bullet cleanup, prose-table demotion, duplicate prose+table block removal, and PDF-text-layer case repair.
- Java is not available in the fix environment, so `run_cases.py` was not re-run and the baseline `output.md`/`scores.json` files stay unchanged. `measure_fix.py` applies only the new repair functions to the recorded baseline outputs and writes `results_everyday_fix.json`. See `EVERYDAY_FIX_REPORT.md`.

## Nhóm lỗi chính phát hiện được

- **Bảng (Table)**: mất bảng không viền (`lab_report_cbc`, `cc_stmt_rbc`), nuốt cả trang CV/form thành bảng 2 cột (`resume_brockport`, `tax_form_w9`), vỡ bảng & cắt chữ giữa từ (`vn_co_form`), gộp cột / thiếu cột (`bank_stmt_carson`, `datasheet_esp32`), dư bảng giả & mất số (`tax_form_w4`).
- **Heading**: nhận nhầm nhãn sơ đồ/dòng dữ liệu/chữ ký thành heading (`datasheet_esp32`, `cc_stmt_rbc`, `vn_labor_contract`, `bank_stmt_carson`), lặp `## List of Tables` (`datasheet_esp32`).
- **List / sublist**: mất list trong biểu mẫu (`vn_co_form` 1/11), sai cấp thụt lề (`datasheet_pico` 9.52%, `tax_form_w4` 25.0%, `tax_form_w9` 52.0%).
- **Hình ảnh / sơ đồ vector**: ảnh raster giữ tốt (chỉ mất 1/1 ở `resume_yorku`), nhưng sơ đồ vector chưa render thành ảnh nên chữ trong hình rò ra ngoài (`datasheet_esp32`, `datasheet_pico`, `arxiv_attention`).
- **Công thức / LaTeX**: vỡ phân số và chỉ số dưới/trên (`arxiv_attention`, `datasheet_esp32`).
- **Thứ tự đọc / trùng lặp**: nhân đôi khối text + bảng (`tax_form_w9`, `bank_stmt_cibc`, `cc_stmt_rbc`), đảo mục 1 xuống sau mục 7 (`vn_co_form`).
- **Font / ký tự đặc biệt**: loạn hoa/thường dù PyMuPDF đọc bình thường (`cc_stmt_rbc`: `HeatHer SmitH`), checkbox Wingdings thành `£`/`Ö`/`¡` (`vn_co_form`).
- **Markdown / HTML**: rò rỉ `£&lt; br&gt;` (`vn_co_form`), HTML entity `&amp;`/`&lt;`/`&gt;`, dư khoảng trắng trước `**` đóng ở 9/15 file (`**From: **`, `**To: **`, `**Note: **`), lỗi `****...****` (`lab_report_cbc`, `cc_stmt_rbc`).
