# Case `lease_agreement` — Contract / Lease

- **Mô tả**: Rental lease agreement: numbered clauses, fill-in blanks, signatures
- **Nguồn**: https://pathlore.dhs.mn.gov/courseware/DisabilityServices/HAC/HAS_scorm/scormcontent/has/resources/Example_Lease_Agreements.pdf (tải ngày 2026-12-31)
- **Số trang**: 6 / 6 (`[1, 2, 3, 4, 5, 6]`)
- **Original SHA-256**: `96e61c29cea9e55df2696db465010c5a8eb8a76683abc5a3c609e43f57d9f73e`
- **Sample SHA-256**: `96e61c29cea9e55df2696db465010c5a8eb8a76683abc5a3c609e43f57d9f73e`
- **Thời gian chạy OpenDataLoader**: 2.21s

## Files

- `input.pdf` — PDF đầu vào
- `output.md` — Output từ `PDFParser(engine="opendataloader", caption_images=False)` + repair layer
- `meta.json` — Metadata lần chạy (số trang, số ký tự, ảnh, thời gian)
- `scores.json` — Điểm tự động trích từ `results_everyday.json`

## Điểm đo nhanh

| Metric | Giá trị |
| --- | --- |
| Word recall | 99.58% (2391/2401) |
| Headings | 0/0 (level acc: N/A) |
| Lists | 23/23 (level acc: 100.0%) |
| Tables | 0/0 (extra: 0, colsMissing: 0) |
| Table numeric tokens | 0/0 |
| Raster images | 0/0 (lost: 0) |
| Vector figure pages (est lost) | 0 (0) |

## Lỗi quan sát được

- **Định dạng**: Ổn định (`word_recall` 99.58%, `lists` 23/23, `level_accuracy` 100.0%). Dòng chữ ký có khoảng trống gạch dưới dài, chưa tách thành cặp 2 cột.
