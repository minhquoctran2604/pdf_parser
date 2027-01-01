# Xiaomi-OCR-0 CPU Trial (`tests/xiaomi_ocr_trial`)

Kết quả đo thực tế **`xiaomi-research/Xiaomi-OCR-0`** (bản GGUF `Q8_0` + `mmproj-q8_0`) chạy trên CPU qua **`llama.cpp b13880`** (`llama-server`), không dùng GPU.

Không lưu file model (~906 MB) hay binary `llama.cpp` (~24 MB) trong repo.

## Môi trường & cấu hình

- **CPU**: `Intel(R) Core(TM) i5-14400` (10 cores / 16 threads, có `AVX2` + `AVX_VNNI`)
- **RAM**: 15 GiB (~5.4 GiB trống trước khi chạy)
- **GPU**: Không có NVIDIA GPU
- **Runtime**: `llama.cpp b13880` (`llama-b13880-bin-ubuntu-x64.tar.gz`)
- **Weights**: `prithivMLmods/Xiaomi-OCR-0-GGUF`
  - `Xiaomi-OCR-0.Q8_0.gguf` (795 MB)
  - `Xiaomi-OCR-0.mmproj-q8_0.gguf` (111 MB)
- **Server flags**: `-c 8192 -t 10 --jinja --reasoning off`, `temperature=0.0`, `max_tokens=3072`
- **Input**: Trang PDF render bằng PyMuPDF ở `150 DPI`
- **Prompt chính thức**:
  > `Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in OTSL format, formulas in the document should be represented using LATEX format, and the parsing should be organized according to the reading order.`

## Số đo hiệu năng thực tế

- **Khởi động server**: `1.53s` (RSS ban đầu: `1232.3 MB`)
- **RAM peak**: `2066.5 MB` (~2.07 GB)

| Trang | Kích thước PNG | Thời gian | Prompt tokens | Gen tokens | RSS (MB) | Output |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `lab_report_cbc` (p1) | 1241×1755 | **64.62s** | 2124 | 774 | 1555.0 | [`outputs/lab_report_cbc_p1.md`](outputs/lab_report_cbc_p1.md) |
| `cc_stmt_rbc` (p1) | 1275×1650 | **90.30s** | 2152 | 1256 | 1740.6 | [`outputs/cc_stmt_rbc_p1.md`](outputs/cc_stmt_rbc_p1.md) |
| `vn_co_form` (p1) | 1754×1241 | **77.79s** | 2124 | 1045 | 1916.7 | [`outputs/vn_co_form_p1.md`](outputs/vn_co_form_p1.md) |
| `vn_co_form` (p2) | 1754×1241 | **56.39s** | 2124 | 661 | 2066.5 | [`outputs/vn_co_form_p2.md`](outputs/vn_co_form_p2.md) |

## Đánh giá chất lượng vs `opendataloader`

- **`lab_report_cbc` (p1) — Thắng áp đảo**: dựng nguyên bảng 4 cột `Investigation | Result | Reference Value | Unit` (OTSL), không dính dòng `PCV` + `MCV`, tất cả số liệu chuẩn (`12.5`, `5.2`, `57.5`, `87.75`, `27.2`, `32.8`, `13.6`, `9000`, `60`, `31`, `1`, `7`, `1`, `150000`). Còn sót `****End of Report****`.
- **`cc_stmt_rbc` (p1) — Thắng áp đảo**: sạch 100% lỗi hoa/thường (`DR. HEATHER SMITH`, `TORONTO, ONTARIO M5W 2E6`, `RBC ROYAL BANK CREDIT CARD PAYMENT CENTRE`); tách chuẩn bảng giao dịch 8 dòng; tách chuẩn `INTEREST RATE CHART` (không gộp hàng); hết `- **Balance****`; tách đẹp tất cả bảng phụ.
- **`vn_co_form` (p1 & p2) — Cấu trúc tốt, dấu tiếng Việt hỏng nặng**:
  - Thứ tự đọc & khung bảng rất chuẩn (mục `1. Mã số thuế` đúng đầu trang, mục `2 → 18` đúng thứ tự, không xé chữ giữa từ).
  - Bảng 1 trang 1 bị thiếu cột `12. Trị giá FOB (USD)*`.
  - Dấu tiếng Việt sai nghiêm trọng: `PHÙ LÙC 3`, `DON ĐÈ NGHÌ CÁP C/O`, `Bô Công thuong quy dình thù tùc cáp Giýy chúng nhân xuát xùr hàng hóa uru dâi`, `Nguòì xuát khâu`, `Tô chúrc cáp`, `Hòp dõng`, `dùyc khai báo chính xác`.
  - Vẫn giữ nguyên ký tự font checkbox gốc (`£`, `Ô`, `i`).

## Kết luận

- Không thay thế `opendataloader` cho toàn trang tiếng Việt hoặc tài liệu dài trên CPU (~56–90s/trang + rớt/sai dấu tiếng Việt).
- Rất đáng cân nhắc làm nhánh bổ trợ cho **tài liệu tiếng Anh ngắn có bảng khó** (hoặc crop vùng 2-stage + `Q4_K_M` để giảm thời gian).
- Với tiếng Việt: có thể thử bản cộng đồng `nhtera/Xiaomi-OCR-0-vi` hoặc ghép cấu trúc bảng từ VLM với text layer tiếng Việt chuẩn từ PyMuPDF.
