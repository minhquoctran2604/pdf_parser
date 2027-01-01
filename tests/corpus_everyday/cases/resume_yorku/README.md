# Case `resume_yorku` — Resume / CV

- **Mô tả**: YorkU sample resume: header/footer, degrees, bullet lists
- **Nguồn**: https://www.yorku.ca/wp-content/uploads/sites/1080/2026/08/Sample-Resume-Education-1.pdf (tải ngày 2026-12-31)
- **Số trang**: 2 / 2 (`[1, 2]`)
- **Original SHA-256**: `8a5f6beffb25252130cf6eaedd23c295bf16c13a67ae0820c845555383aeff16`
- **Sample SHA-256**: `8a5f6beffb25252130cf6eaedd23c295bf16c13a67ae0820c845555383aeff16`
- **Thời gian chạy OpenDataLoader**: 1.43s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 92.58% (574/620) |
| Headings | 0/0 (level acc: N/A) |
| Lists | 0/0 (level acc: N/A) |
| Tables | 0/0 (extra: 0, colsMissing: 0) |
| Table numeric tokens | 0/0 |
| Raster images | 0/1 (lost: 1) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Hình ảnh**: Thiếu 1/1 ảnh raster (`raster_lost_est=1`).
- **Đọc / lọc header**: Word recall 92.58% chủ yếu do header/footer lặp (`Career Centre`, `202 McLaughlin College`...) bị lọc theo mặc định `include_header_footer=False`; từ có gạch nối (`socio-economic`, `extra-curricular`) được ghép lại.
- **Markdown / HTML**: 1 HTML entity (`&amp;`).
