# Case `tax_form_w9` — Tax / Gov Form

- **Mô tả**: IRS Form W-9: boxed fields, checkboxes, multi-column instructions
- **Nguồn**: https://www.irs.gov/pub/irs-pdf/fw9.pdf (tải ngày 2026-12-31)
- **Số trang**: 6 / 6 (`[1, 2, 3, 4, 5, 6]`)
- **Original SHA-256**: `2d420cbb4123dcf1fb82595b2359cfbb5d81f00b9df9d359fcc7af361d093f53`
- **Sample SHA-256**: `2d420cbb4123dcf1fb82595b2359cfbb5d81f00b9df9d359fcc7af361d093f53`
- **Thời gian chạy OpenDataLoader**: 8.79s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 99.68% (6321/6341) |
| Headings | 13/14 (level acc: 92.86%) |
| Lists | 50/50 (level acc: 52.0%) |
| Tables | 5/5 (extra: 1, colsMissing: 0) |
| Table numeric tokens | 85/85 |
| Raster images | 0/0 (lost: 0) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Bảng / trùng lặp**: Khối form trang 1 bị ép thành bảng lớn và nhân đôi nguyên nội dung `Part I`, `Part II`, `Sign Here`, `General Instructions` ngay bên dưới kèm mảnh chữ cắt cụt (`tions on page 3.`, `ype.`).
- **Danh sách**: `level_accuracy` 52.0% (50/50 matched).
- **Markdown / HTML**: 2 chỗ dư khoảng trắng trước `**` đóng, 26 HTML entity (`&amp;`/`&lt;`/`&gt;`).
- **Khác**: Ô checkbox trên biểu mẫu không được thể hiện.
