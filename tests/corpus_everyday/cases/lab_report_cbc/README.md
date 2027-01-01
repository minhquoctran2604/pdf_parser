# Case `lab_report_cbc` — Medical Lab Report

- **Mô tả**: Drlogy CBC sample lab report: patient KV, ref ranges, H/L flags
- **Nguồn**: https://images.drlogy.com/assets/uploads/lab/pdf/CBC-test-report-format-example-sample-template-Drlogy-lab-report.pdf (tải ngày 2026-12-31)
- **Số trang**: 1 / 1 (`[1]`)
- **Original SHA-256**: `77ea441d2a63ba756791e6d1ab6b2cd0bf588b55c55446fd92901384ab6a381b`
- **Sample SHA-256**: `77ea441d2a63ba756791e6d1ab6b2cd0bf588b55c55446fd92901384ab6a381b`
- **Thời gian chạy OpenDataLoader**: 1.56s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 100.0% (251/251) |
| Headings | 1/2 (level acc: 50.0%) |
| Lists | 0/0 (level acc: N/A) |
| Tables | 0/0 (extra: 0, colsMissing: 0) |
| Table numeric tokens | 0/0 |
| Raster images | 4/4 (lost: 0) |
| Vector figure pages (est lost) | 1 (1) |

## Lỗi quan sát được

- **Bảng**: Bảng chỉ số xét nghiệm (không kẻ viền) bị mất hoàn toàn, trải phẳng thành text; 2 dòng `PCV` và `MCV` bị dính chung 1 dòng.
- **Markdown / HTML**: Xuất hiện `****End of Report****` (4 dấu sao) và 3 chỗ dư khoảng trắng trước `**` đóng.
