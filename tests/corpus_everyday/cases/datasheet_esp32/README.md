# Case `datasheet_esp32` — Electronics Datasheet

- **Mô tả**: ESP32 datasheet: dense electrical tables, footnotes
- **Nguồn**: https://www.espressif.com/sites/default/files/documentation/esp32_datasheet_en.pdf (tải ngày 2026-12-31)
- **Số trang**: 13 / 78 (`[1, 7, 8, 9, 14, 15, 16, 17, 18, 19, 20, 21, 22]`)
- **Original SHA-256**: `a7917e6b47528c9dcab06837a49d452e582751335797db879f1cf2d17cd29adf`
- **Sample SHA-256**: `c077ca4e6e622d4fbec72daf543aa724fcfb46e26e29e975cd2c7a02c4dd3caa`
- **Thời gian chạy OpenDataLoader**: 7.92s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 94.69% (3084/3257) |
| Headings | 6/6 (level acc: 100.0%) |
| Lists | 20/25 (level acc: 85.0%) |
| Tables | 10/11 (extra: 4, colsMissing: 7) |
| Table numeric tokens | 322/322 |
| Raster images | 0/0 (lost: 0) |
| Vector figure pages (est lost) | 3 (3) |

## Lỗi quan sát được

- **Bảng**: `colsMissing=7` trên các bảng chân/điện; 4 bảng dư (`extra=4`); `Table 2-4` gãy ký hiệu `V_IL_nRST` (`below V to reset the IL_nRST chip`) và `t_STBL` (`t ST BL`).
- **Hình ảnh**: 3 trang sơ đồ vector (`Figure 2-3 ESP32 Power Scheme`, `Figure 2-4 Timing Parameters`) mất hình, chữ bên trong (`R = 6 Ω`, `1.8 V LDO LDO 1.1 V`, `## tSTBL tRST`) rò ra thành text thường.
- **Heading**: `## List of Tables` lặp 2 lần liên tiếp; nhãn sơ đồ bị nhận nhầm là `## tSTBL tRST`.
- **Markdown / HTML**: 3 HTML entity.
