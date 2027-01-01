# Case `vn_labor_contract` — Contract (VN)

- **Mô tả**: Vietnamese Labor Contract: legal header, articles, blanks, signatures
- **Nguồn**: https://nhanchinh.vn/storage/files/5/Hop-dong-lao-dong.pdf (tải ngày 2026-12-31)
- **Số trang**: 5 / 5 (`[1, 2, 3, 4, 5]`)
- **Original SHA-256**: `6903878b7324133715281375ba85cc231f1151ddd85990be678c2134cf65512c`
- **Sample SHA-256**: `6903878b7324133715281375ba85cc231f1151ddd85990be678c2134cf65512c`
- **Thời gian chạy OpenDataLoader**: 2.6s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 99.62% (1307/1312) |
| Headings | 7/12 (level acc: 58.33%) |
| Lists | 41/41 (level acc: 90.24%) |
| Tables | 0/0 (extra: 0, colsMissing: 0) |
| Table numeric tokens | 0/0 |
| Raster images | 1/1 (lost: 0) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Danh sách**: Toàn bộ thông tin `BÊN A` và `BÊN B` bị dồn vào 1 dòng bullet dài thay vì tách từng dòng.
- **Heading**: 2 cột chữ ký `Bên A` / `Bên B` bị tách thành 2 heading `##` rời.
- **Khác**: Dòng chấm điền tay (`Điều 6`) giữ nguyên chuỗi dấu chấm rất dài.
