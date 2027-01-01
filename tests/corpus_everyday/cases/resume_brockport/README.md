# Case `resume_brockport` — Resume / CV

- **Mô tả**: SUNY Brockport education resume: dates, bullets, sections
- **Nguồn**: https://www.brockport.edu/live/files/7423-education-sample-resume (tải ngày 2026-12-31)
- **Số trang**: 2 / 2 (`[1, 2]`)
- **Original SHA-256**: `977844bd557ac4166045357d468db70812b3f75239b9554a00479eee21026f61`
- **Sample SHA-256**: `977844bd557ac4166045357d468db70812b3f75239b9554a00479eee21026f61`
- **Thời gian chạy OpenDataLoader**: 1.66s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 100.0% (467/467) |
| Headings | 1/1 (level acc: 100.0%) |
| Lists | 0/0 (level acc: N/A) |
| Tables | 1/1 (extra: 0, colsMissing: 0) |
| Table numeric tokens | 18/18 |
| Raster images | 0/0 (lost: 0) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Bảng**: Toàn bộ trang 1 bị nuốt vào một bảng 2 cột khổng lồ (do ngày tháng căn phải), các bullet `• ...` nằm trong ô bảng thay vì list.
- **Markdown / HTML**: 2 HTML entity (`&amp;`).
