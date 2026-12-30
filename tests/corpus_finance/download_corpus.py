#!/usr/bin/env python3
"""Download and rebuild the banking/finance + converter-benchmark corpus samples.

The corpus manifest records, for every document:
  * source URL, license (where applicable), download date;
  * original SHA-256 and bytes (or per-member hashes for benchmark subsets);
  * selected 1-based pages and the expected sample SHA-256/bytes.

This script downloads originals into a cache keyed by SHA-256, verifies every
hash, extracts the selected pages (PyMuPDF insert_pdf) and checks the rebuilt
sample hash. No PDF is stored in the repository; run this script to recreate
samples/ locally.

Usage:
    python3 tests/corpus_finance/download_corpus.py
    python3 tests/corpus_finance/download_corpus.py --only n4_acb_rates
    python3 tests/corpus_finance/download_corpus.py --cache-dir /tmp/fin_cache

Dependencies: requests, pymupdf.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pymupdf
import requests

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (pdf_parser corpus_finance downloader)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha: str, expected_bytes: int | None = None) -> Path:
    """Download url into dest unless a verified cache file already exists."""
    if dest.is_file() and sha256(dest) == expected_sha:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for _ in range(3):
        try:
            with requests.get(url, headers=UA, timeout=180, stream=True) as resp:
                resp.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        if chunk:
                            fh.write(chunk)
                tmp.replace(dest)
            break
        except Exception as exc:  # retry network errors
            last_exc = exc
    else:
        raise RuntimeError(f"download failed for {url}: {last_exc}")
    actual = sha256(dest)
    if actual != expected_sha:
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: expected {expected_sha}, got {actual}"
        )
    if expected_bytes is not None and dest.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"size mismatch for {url}: expected {expected_bytes}, got {dest.stat().st_size}"
        )
    return dest


def extract(src: Path, pages, dest: Path, case: str) -> None:
    doc = pymupdf.open(str(src))
    out = pymupdf.open()
    for page in pages:
        out.insert_pdf(doc, from_page=int(page) - 1, to_page=int(page) - 1)
    out.set_metadata({
        "title": f"corpus_finance {case}",
        "producer": "pdf_parser corpus_finance extractor",
    })
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(dest), garbage=3, deflate=True, no_new_id=True)
    out.close()
    doc.close()


def combine(files, dest: Path, case: str) -> None:
    out = pymupdf.open()
    for path in files:
        doc = pymupdf.open(str(path))
        out.insert_pdf(doc)
        doc.close()
    out.set_metadata({
        "title": f"corpus_finance {case}",
        "producer": "pdf_parser corpus_finance extractor",
    })
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(dest), garbage=3, deflate=True, no_new_id=True)
    out.close()


def build_case(entry: dict, samples_dir: Path, cache_dir: Path) -> str:
    case = entry["case"]
    sample = samples_dir / entry["sample_file"]
    members = entry.get("members") or []

    if members:
        local_files = []
        for member in members:
            sha = member["sha256"]
            src = cache_dir / f"{sha}.pdf"
            download(member["source_url"], src, sha, member.get("bytes"))
            local_files.append(src)
        combine(local_files, sample, case)
    else:
        sha = entry["original_sha256"]
        src = cache_dir / f"{sha}.pdf"
        download(entry["download_url"], src, sha, entry.get("original_bytes"))
        extract(src, entry["extracted_pages"], sample, case)

    actual = sha256(sample)
    if actual != entry.get("sample_sha256"):
        raise RuntimeError(
            f"sample SHA-256 mismatch for {case}: expected "
            f"{entry.get('sample_sha256')}, got {actual}"
        )
    return actual


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    ap.add_argument("--samples-dir", default=str(HERE / "samples"))
    ap.add_argument("--cache-dir", default=str(HERE / ".cache"),
                    help="Directory for downloaded originals keyed by SHA-256")
    ap.add_argument("--only", default=None,
                    help="Comma-separated case ids to build (default: all)")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    only = {c.strip() for c in args.only.split(",") if c.strip()} if args.only else None
    samples_dir = Path(args.samples_dir)
    cache_dir = Path(args.cache_dir)
    failures = []
    for entry in manifest["cases"]:
        if only and entry["case"] not in only:
            continue
        try:
            build_case(entry, samples_dir, cache_dir)
            print(f"OK {entry['case']}: {samples_dir / entry['sample_file']} "
                  f"sha256={entry['sample_sha256'][:16]}...", flush=True)
        except Exception as exc:
            failures.append((entry["case"], str(exc)))
            print(f"FAIL {entry['case']}: {exc}", file=sys.stderr, flush=True)
    if failures:
        print(f"{len(failures)} case(s) failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
