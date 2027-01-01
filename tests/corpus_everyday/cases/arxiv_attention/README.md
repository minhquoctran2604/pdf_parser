# Case `arxiv_attention` — Academic Paper

- **Mô tả**: Attention Is All You Need: equations, booktabs tables, figures, refs
- **Nguồn**: https://arxiv.org/pdf/1706.03762 (tải ngày 2026-12-31)
- **Số trang**: 15 / 15 (`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]`)
- **Original SHA-256**: `bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697`
- **Sample SHA-256**: `bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697`
- **Thời gian chạy OpenDataLoader**: 8.67s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 98.71% (6181/6262) |
| Headings | 10/11 (level acc: 90.91%) |
| Lists | 3/3 (level acc: 100.0%) |
| Tables | 4/4 (extra: 0, colsMissing: 0) |
| Table numeric tokens | 194/194 |
| Raster images | 3/3 (lost: 0) |
| Vector figure pages (est lost) | 3 (3) |

## Lỗi quan sát được

- **Công thức / LaTeX**: Không chuyển sang LaTeX; công thức (1) vỡ thành 4 dòng (`QKT √dk` / `Attention(Q, K, V ) = softmax(` / `)V (1)`), hệ số chia vỡ thành `√1d`, chỉ số dưới/trên bung thành `*h**t*`, `*h**t**−*1`, `*d**k*`, `*d*model`.
- **Hình ảnh**: Đủ 3/3 ảnh raster; 3 trang hình vector có nhãn text rời rạc.
- **Heading**: Khớp 10/11 (sót `Attention Visualizations`).
- **Markdown / HTML**: 2 chỗ dư khoảng trắng trước `**` đóng (`**Encoder: **`, `**Decoder: **`), 62 HTML entity.
