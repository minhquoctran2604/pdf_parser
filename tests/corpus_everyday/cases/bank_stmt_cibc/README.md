# Case `bank_stmt_cibc` — Bank Statement

- **Mô tả**: CIBC bank statement example: summary box + ledger table
- **Nguồn**: https://www.edmonton.ca/sites/default/files/public-files/Bank-Statement-Example.pdf (tải ngày 2026-12-31)
- **Số trang**: 1 / 1 (`[1]`)
- **Original SHA-256**: `59bf7377a6ade965a270a4486f4c40be27c6c3d58af2bc9849149a1ea05ece4f`
- **Sample SHA-256**: `59bf7377a6ade965a270a4486f4c40be27c6c3d58af2bc9849149a1ea05ece4f`
- **Thời gian chạy OpenDataLoader**: 1.33s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 100.0% (185/185) |
| Headings | 1/1 (level acc: 100.0%) |
| Lists | 0/0 (level acc: N/A) |
| Tables | 2/2 (extra: 0, colsMissing: 0) |
| Table numeric tokens | 33/33 |
| Raster images | 3/3 (lost: 0) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Trùng lặp / bảng**: Khối `Account summary` xuất hiện 2 lần (1 lần text thường, 1 lần trong bảng 4 cột ghép dính với `Contact information`).
- **Markdown / HTML**: 1 chỗ dư khoảng trắng trước `**` đóng.
