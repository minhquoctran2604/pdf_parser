# Case `cc_stmt_rbc` — Credit Card Statement

- **Mô tả**: RBC Visa eStatement: summary boxes + transaction ledger
- **Nguồn**: https://www.rbcroyalbank.com/credit-cards/travel/rbc-visa-platinum-avion/rbc-visa-platinum-avion-estatement.pdf (tải ngày 2026-12-31)
- **Số trang**: 1 / 1 (`[1]`)
- **Original SHA-256**: `2f07d78b828a4231d6f07596706ac40fe8a62c310d587b01c902d71b9d53b9cf`
- **Sample SHA-256**: `2f07d78b828a4231d6f07596706ac40fe8a62c310d587b01c902d71b9d53b9cf`
- **Thời gian chạy OpenDataLoader**: 1.89s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 83.84% (358/427) |
| Headings | 0/0 (level acc: N/A) |
| Lists | 6/7 (level acc: 100.0%) |
| Tables | 1/1 (extra: 1, colsMissing: 0) |
| Table numeric tokens | 18/18 |
| Raster images | 2/2 (lost: 0) |
| Vector figure pages (est lost) | 1 (1) |

## Lỗi quan sát được

- **Font / chữ hoa-thường**: Text layer gốc (PyMuPDF) bình thường (`Dr. Heather Smith`), nhưng output từ OpenDataLoader bị loạn hoa/thường (`Dr. HeatHer SmitH`, `aCtiVitY DeSCriPtiON amOUNt`, `rBC rOYaL BaNK`).
- **Bảng**: Toàn bộ danh sách giao dịch (`10-Jul aBC Purchase $450.00 ...`) bị gộp thành 1 đoạn văn thay vì bảng.
- **Trùng lặp / Heading / List**: `INTEREST RATE CHART` xuất hiện 2 lần (vừa bullet lỗi + `### 1.99 $6,000.00 aug 10/09`, vừa bảng bị gộp 2 hàng vào 1 ô).
- **Markdown / HTML**: 1 chỗ `****` (`- **Balance****`), 1 HTML entity (`&amp;`).
