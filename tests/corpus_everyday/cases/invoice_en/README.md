# Case `invoice_en` — Invoice

- **Mô tả**: Sample invoice: billing blocks, line-item table, subtotal/tax/total
- **Nguồn**: https://slicedinvoices.com/pdf/wordpress-pdf-invoice-plugin-sample.pdf (tải ngày 2026-12-31)
- **Số trang**: 1 / 1 (`[1]`)
- **Original SHA-256**: `c2de358a0974f9b047aed8e457def7d4b1b39170f44819ec3152b42db787d72e`
- **Sample SHA-256**: `c2de358a0974f9b047aed8e457def7d4b1b39170f44819ec3152b42db787d72e`
- **Thời gian chạy OpenDataLoader**: 1.47s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 100.0% (123/123) |
| Headings | 1/1 (level acc: 100.0%) |
| Lists | 0/0 (level acc: N/A) |
| Tables | 1/1 (extra: 2, colsMissing: 0) |
| Table numeric tokens | 7/7 |
| Raster images | 1/1 (lost: 0) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Bảng**: Tạo thêm 2 bảng key-value phụ (khối metadata hóa đơn và khối tổng tiền) — dữ liệu vẫn đúng và đủ 7/7 số.
- **Markdown / HTML**: 2 chỗ dư khoảng trắng trước `**` đóng (`**From: **`, `**To: **`).
