# Case `vn_co_form` — Admin Form (VN)

- **Mô tả**: Vietnamese C/O application form: bordered table, blanks, diacritics
- **Nguồn**: https://www.vietnamtradeportal.gov.vn/kcfinder/upload/files/%C4%90%C6%A0N%20%C4%90%E1%BB%80%20NGH%E1%BB%8A%20C%E1%BA%A4P%20C.O%20%20(06.2011.TT.BCT).pdf (tải ngày 2026-12-31)
- **Số trang**: 2 / 2 (`[1, 2]`)
- **Original SHA-256**: `507798a01021e78a5fc57ee3db3aa67d0829bbe3409f481eb79c815d0f70b046`
- **Sample SHA-256**: `507798a01021e78a5fc57ee3db3aa67d0829bbe3409f481eb79c815d0f70b046`
- **Thời gian chạy OpenDataLoader**: 1.55s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 99.77% (443/444) |
| Headings | 0/0 (level acc: N/A) |
| Lists | 1/11 (level acc: 100.0%) |
| Tables | 0/0 (extra: 4, colsMissing: 0) |
| Table numeric tokens | 0/0 |
| Raster images | 0/0 (lost: 0) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Markdown / HTML**: Rò rỉ chuỗi HTML escape thô `£&lt; br&gt; £&lt; br&gt; £&lt; br&gt; £|` vào Markdown.
- **Font / ký tự đặc biệt**: Ký tự checkbox/dấu tích Wingdings bị giải mã thành `£`, `Ö`, `¡`.
- **Thứ tự đọc**: Mục `1. Mã số thuế của doanh nghiệp` bị đẩy xuống sau mục `7.`.
- **Bảng**: Bảng mục 8–18 bị xé vụn, cắt chữ giữa từ qua dấu `|` (`(tiến | ng Việt và tiếng Anh | h)`, `vớ | ới`, `(Ký | ý tên`).
- **Danh sách**: Chỉ khớp 1/11 (`missing=10`).
