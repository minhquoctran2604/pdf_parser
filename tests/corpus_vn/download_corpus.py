#!/usr/bin/env python3
"""Download the 8 source PDFs, verify hashes, and extract the sample pages.

The final package contains no PDFs. Run this script to rebuild the corpus:

    python3 tests/corpus_vn/download_corpus.py

Default paths:
    cache:   tests/corpus_vn/.cache/    (original downloads)
    samples: tests/corpus_vn/samples/  (selected pages, <= 15 per file)

Each original file is verified against manifest.original_sha256 and
manifest.original_bytes. The extracted sample is verified against
manifest.sample_sha256 when the local PyMuPDF version produces the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore

HERE = Path(__file__).resolve().parent
USER_AGENT = "Mozilla/5.0 (compatible; pdf_parser-corpus_vn/1.0)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, timeout: int = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def extract_sample(src: Path, pages: list[int], dest: Path, case: str) -> None:
    doc = pymupdf.open(str(src))
    out = pymupdf.open()
    for page_no in pages:
        if not (1 <= page_no <= len(doc)):
            raise ValueError(f"{case}: page {page_no} outside 1..{len(doc)}")
        out.insert_pdf(doc, from_page=page_no - 1, to_page=page_no - 1)
    out.set_metadata({"title": f"corpus_vn {case}", "producer": "pdf_parser corpus_vn extractor"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(dest), garbage=3, deflate=True, no_new_id=True)
    out.close()
    doc.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    ap.add_argument("--cache-dir", default=str(HERE / ".cache"))
    ap.add_argument("--samples-dir", default=str(HERE / "samples"))
    ap.add_argument("--skip-download", action="store_true", help="Use existing files in cache only")
    ap.add_argument("--strict-sample", action="store_true",
                    help="Fail when the rebuilt sample hash differs from the manifest")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cache_dir = Path(args.cache_dir)
    samples_dir = Path(args.samples_dir)
    summary = []
    failed = False

    for entry in manifest["cases"]:
        case = entry["case"]
        original = cache_dir / f"{case}.pdf"
        try:
            if args.skip_download and not original.is_file():
                raise FileNotFoundError(f"missing cached file {original}")
            need_download = True
            if original.is_file():
                if (sha256_file(original) == entry["original_sha256"]
                        and original.stat().st_size == entry["original_bytes"]):
                    need_download = False
            if need_download:
                download(entry["download_url"], original)
            got_sha = sha256_file(original)
            got_bytes = original.stat().st_size
            if got_sha != entry["original_sha256"] or got_bytes != entry["original_bytes"]:
                raise ValueError(
                    f"original mismatch for {case}: expected "
                    f"{entry['original_bytes']} bytes / {entry['original_sha256']}, got "
                    f"{got_bytes} bytes / {got_sha}"
                )

            sample = samples_dir / entry["sample_file"]
            extract_sample(original, entry["extracted_pages"], sample, case)
            sample_sha = sha256_file(sample)
            sample_bytes = sample.stat().st_size
            sample_match = (sample_sha == entry["sample_sha256"]
                            and sample_bytes == entry["sample_bytes"])
            if not sample_match and args.strict_sample:
                raise ValueError(
                    f"sample mismatch for {case}: expected {entry['sample_bytes']} bytes / "
                    f"{entry['sample_sha256']}, got {sample_bytes} bytes / {sample_sha}"
                )
            summary.append({
                "case": case, "original_ok": True, "original_bytes": got_bytes,
                "original_sha256": got_sha, "sample_ok": sample_match,
                "sample_bytes": sample_bytes, "sample_sha256": sample_sha,
                "sample_file": str(sample),
            })
            print(f"OK {case}: original {got_bytes} bytes, sample {sample_bytes} bytes, "
                  f"sample_hash_match={sample_match}", flush=True)
        except Exception as exc:
            failed = True
            summary.append({"case": case, "error": repr(exc)})
            print(f"FAIL {case}: {exc}", file=sys.stderr, flush=True)

    print(json.dumps({"cases": summary, "failed": failed}, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
