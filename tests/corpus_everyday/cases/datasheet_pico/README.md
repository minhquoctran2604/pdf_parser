# Case `datasheet_pico` — Hardware Datasheet

- **Mô tả**: Raspberry Pi Pico datasheet: specs, pinout, diagrams
- **Nguồn**: https://datasheets.raspberrypi.com/pico/pico-datasheet.pdf (tải ngày 2026-12-31)
- **Số trang**: 12 / 31 (`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 21]`)
- **Original SHA-256**: `bc6c12c43cba947c61e76331fc6c0a9f979545ff50699b8934adcbc39d4410eb`
- **Sample SHA-256**: `e41b34a5d6f3846e0e6eaf300b2d1db59db58ea75d94de686cf6701913d83711`
- **Thời gian chạy OpenDataLoader**: 7.58s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 98.05% (3864/3941) |
| Headings | 13/31 (level acc: 41.94%) |
| Lists | 21/22 (level acc: 9.52%) |
| Tables | 1/1 (extra: 0, colsMissing: 0) |
| Table numeric tokens | 6/6 |
| Raster images | 3/3 (lost: 0) |
| Vector figure pages (est lost) | 7 (7) |

## Lỗi quan sát được

- **Hình ảnh**: Đủ 3/3 ảnh raster, nhưng 7 trang có sơ đồ vector (`Figure 3/4/5`...) chưa được render thành ảnh (`vector_figures_lost_est=7`).
- **Heading**: Khớp 13/31 (proxy bắt cả nhãn nhỏ `GPIO29`, `PIN40`, `Schematic`).
- **Danh sách**: `level_accuracy` 9.52% (21/22 matched); chú thích hình `- Figure 3. ...` bị gắn dấu bullet.
- **Markdown / HTML**: 1 chỗ dư khoảng trắng trước `**` đóng.
