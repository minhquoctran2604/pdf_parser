# Case `bank_stmt_carson` — Bank Statement (Multi-page)

- **Mô tả**: Carson Bank multi-page sample statement
- **Nguồn**: https://www.carsonbank.com/wp-content/uploads/2021/01/Sample-Statement.pdf (tải ngày 2026-12-31)
- **Số trang**: 6 / 6 (`[1, 2, 3, 4, 5, 6]`)
- **Original SHA-256**: `f1aa9c97ef0a64fec8fac14f93153d10d1e10c305287d8400db2c2288d14fe67`
- **Sample SHA-256**: `f1aa9c97ef0a64fec8fac14f93153d10d1e10c305287d8400db2c2288d14fe67`
- **Thời gian chạy OpenDataLoader**: 5.48s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 97.55% (2349/2408) |
| Headings | 3/6 (level acc: 50.0%) |
| Lists | 11/11 (level acc: 63.64%) |
| Tables | 9/10 (extra: 2, colsMissing: 5) |
| Table numeric tokens | 496/496 |
| Raster images | 1/1 (lost: 0) |
| Vector figure pages (est lost) | 5 (5) |

## Lỗi quan sát được

- **Bảng**: `colsMissing=5`, 2 bảng dư; bảng `CHECKS (continued)` gộp nhầm cột `Number` và `Date` vào chung 1 ô (`4421 07/12/19`); bảng tóm tắt lệch `Debits $14,365.21` cạnh dòng `Previous balance`.
- **Hình ảnh**: Có 1 ảnh rất nhỏ `<32px` lẫn vào output; 5 trang có thành phần vector.
- **Heading**: `Page 6 of 6 Account Reconciliation Form` bị nhận nhầm thành heading.
- **Markdown / HTML**: 2 chỗ dư khoảng trắng trước `**` đóng.
