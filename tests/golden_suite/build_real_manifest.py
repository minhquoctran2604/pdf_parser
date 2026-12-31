#!/usr/bin/env python3
"""Select 10 representative real Vietnamese PDFs from the existing corpora.

The repository ZIP contains the corpus manifests/download scripts, not the
PDFs.  This script reads tests/corpus_vn/manifest.json and
tests/corpus_finance/manifest.json, selects 10 digital-text files that cover
the golden cases, and writes tests/golden_suite/real_manifest.json.
Scanned/OCR-only files are excluded this round.

Optional --sample-dir lets you verify the sample SHA-256 of already
downloaded samples against the corpus manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

SELECTION = [
    # (corpus, case, covered golden cases, reason)
    ("corpus_vn", "a_legal", ["a", "c", "d"],
     "Văn bản pháp quy một cột: Phần/Chương/Điều/Khoản/Điểm, danh sách đánh số, bảng biểu mẫu."),
    ("corpus_vn", "b_thesis", ["a", "c", "h", "i", "j"],
     "Đồ án nhiều cấp mục, mục lục, danh mục hình, bảng CSDL, code block, hình ảnh raster/vector."),
    ("corpus_vn", "c_paper", ["b", "d", "e", "h", "i"],
     "Bài báo 2 cột: thứ tự đọc, công thức, bảng không viền (booktabs), biểu đồ vector."),
    ("corpus_vn", "d_textbook", ["a", "c", "h", "i", "j"],
     "Sách/bài giảng: nhiều cấp mục, danh sách bài tập lồng nhau, công thức, hình minh họa."),
    ("corpus_vn", "e_stats", ["d", "e", "f", "g"],
     "Niên giám thống kê: bảng số liệu nhiều cột, nhiều trang, tiêu đề lặp."),
    ("corpus_vn", "g_legacy_tcvn3", ["a", "c", "d"],
     "Văn bản pháp quy dùng font TCVN3 (.VnTime): kiểm tra lớp văn bản để mã hóa legacy (không sửa logic mã hóa vòng này)."),
    ("corpus_vn", "h_slides", ["a", "c", "d", "i", "j"],
     "Bài giảng trình chiếu: tiêu đề ngắn, danh sách, bảng, hình/biểu đồ, trang ít chữ."),
    ("corpus_finance", "n2_tcb_fs_audited", ["d", "e", "f", "g"],
     "Báo cáo tài chính kiểm toán: bảng nhiều cột, số âm trong ngoặc, ghi chú, bảng kéo dài nhiều trang."),
    ("corpus_finance", "n6_kb_research_report", ["a", "d", "i"],
     "Báo cáo phân tích chứng khoán: tiêu đề in hoa, bảng dự phóng, đồ thị/biểu đồ, số liệu."),
    ("corpus_finance", "n5_tcb_terms", ["a", "c", "d"],
     "Điều khoản sản phẩm ngân hàng: điều/khoản, danh sách, bảng biểu phí."),
]
EXCLUDED = [
    ("corpus_vn", "f_scanned", "PDF scan không có lớp văn bản — ngoài phạm vi vòng này."),
    ("corpus_finance", "n8_sbv_circular_61_2024", "Bản scan có lớp OCR đã lỗi dấu — ngoài phạm vi vòng này."),
    ("corpus_finance", "j1_olmocr_bench_subset", "Tập benchmark công khai (nhiều PDF), không phải văn bản tiếng Việt đơn lẻ."),
    ("corpus_finance", "j2_opendataloader_bench_subset", "Tập benchmark công khai (nhiều PDF), không phải văn bản tiếng Việt đơn lẻ."),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE / "real_manifest.json"))
    ap.add_argument("--sample-dir", action="append", default=[],
                    help="Directory that may contain verified sample PDFs.")
    args = ap.parse_args(argv)

    manifests = {
        "corpus_vn": json.loads((REPO / "tests/corpus_vn/manifest.json").read_text(encoding="utf-8")),
        "corpus_finance": json.loads((REPO / "tests/corpus_finance/manifest.json").read_text(encoding="utf-8")),
    }
    sample_dirs = [Path(p) for p in args.sample_dir]

    entries = []
    for corpus, case_id, covers, reason in SELECTION:
        source = next((c for c in manifests[corpus]["cases"] if c["case"] == case_id), None)
        if source is None:
            raise SystemExit(f"case {case_id} not found in {corpus} manifest")
        sample_file = source.get("sample_file", "")
        local = None
        for directory in sample_dirs:
            candidate = directory / sample_file
            if candidate.is_file():
                local = candidate
                break
        verified = None
        if local is not None:
            actual = sha256(local)
            verified = {
                "bytes": local.stat().st_size,
                "sha256": actual,
                "matches_manifest": actual == source.get("sample_sha256"),
            }
        entries.append({
            "corpus": corpus,
            "corpus_case": case_id,
            "title": source.get("title", ""),
            "publisher": source.get("publisher", ""),
            "doc_type": source.get("doc_type") or source.get("case_label", ""),
            "source_url": source.get("source_url") or source.get("download_url", ""),
            "download_date": source.get("download_date", ""),
            "license": source.get("license", "not stated in corpus manifest; public web document"),
            "notes": source.get("notes", ""),
            "source_pages": source.get("source_pages"),
            "extracted_pages": source.get("extracted_pages"),
            "sample_file": sample_file,
            "sample_sha256": source.get("sample_sha256"),
            "sample_bytes": source.get("sample_bytes"),
            "original_sha256": source.get("original_sha256", ""),
            "original_bytes": source.get("original_bytes"),
            "covers_golden_cases": covers,
            "reason_selected": reason,
            "pdf_in_package": False,
            "rebuild_command": f"python3 tests/{corpus}/download_corpus.py",
            "local_sample_verification": verified,
        })

    out = {
        "suite": "golden_suite_round1_real_documents",
        "scope": "digital PDF -> Markdown; scanned PDFs excluded this round",
        "pdfs_in_package": False,
        "selection_note": (
            "10 representative files chosen from the existing corpora (7 from tests/corpus_vn, "
            "3 from tests/corpus_finance). PDFs are not in the repo ZIP; run the corpus "
            "download script to rebuild the verified samples. No files were downloaded in this round."
        ),
        "documents": entries,
        "excluded": [e for e in EXCLUDED],
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    verified = sum(1 for e in entries if e["local_sample_verification"])
    matched = sum(1 for e in entries
                  if e["local_sample_verification"] and e["local_sample_verification"]["matches_manifest"])
    print(f"Wrote {len(entries)} real documents to {out_path}")
    print(f"Local sample hash verified: {verified}/{len(entries)} found, {matched} match manifest")
    for e in entries:
        if e["local_sample_verification"]:
            print(f"  {e['corpus_case']}: match={e['local_sample_verification']['matches_manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
