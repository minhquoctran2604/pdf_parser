# Case `tax_form_w4` — Tax / Payroll Form

- **Mô tả**: IRS Form W-4: multi-step worksheet tables, checkboxes
- **Nguồn**: https://www.irs.gov/pub/irs-pdf/fw4.pdf (tải ngày 2026-12-31)
- **Số trang**: 8 / 8 (`[1, 2, 3, 4, 5, 6, 7, 8]`)
- **Original SHA-256**: `46313fcddfb5c3f0d842c79f9a511e1aa61f5c561f02f7f29ed8e55aa43c269f`
- **Sample SHA-256**: `46313fcddfb5c3f0d842c79f9a511e1aa61f5c561f02f7f29ed8e55aa43c269f`
- **Thời gian chạy OpenDataLoader**: 10.34s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 99.84% (6384/6394) |
| Headings | 13/17 (level acc: 76.47%) |
| Lists | 20/20 (level acc: 25.0%) |
| Tables | 4/4 (extra: 23, colsMissing: 0) |
| Table numeric tokens | 87/231 |
| Raster images | 1/1 (lost: 0) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Bảng**: Tạo dư 23 bảng giả (`output_extra_tables=23`, có bảng tới 13 cột); recall số trong bảng chỉ đạt 87/231 (37.66%) và `money_columns` 7/14.
- **Danh sách**: `level_accuracy` 25.0% (20/20 matched), dư 105 list item giả (ví dụ `Step 2:`, `Step 3: Credits`).
- **Markdown / HTML**: 2 chỗ dư khoảng trắng trước `**` đóng, 72 HTML entity.
