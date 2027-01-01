#!/usr/bin/env python3
"""Download and rebuild everyday PDF test cases into cases/<case_id>/input.pdf.

Verifies original SHA-256 against manifest.json, extracts selected_pages with
PyMuPDF when a subset is configured, and skips files that already match the
recorded sample_sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    ap.add_argument("--case", action="append", help="Only download specific case_id(s).")
    ap.add_argument("--force", action="store_true", help="Re-download even if input.pdf matches.")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    selected = set(args.case or [])
    failed = False

    try:
        import pymupdf  # type: ignore
    except ImportError:
        pymupdf = None

    for entry in manifest["cases"]:
        cid = entry["case"]
        if selected and cid not in selected:
            continue
        cdir = HERE / entry.get("case_dir", f"cases/{cid}")
        cdir.mkdir(parents=True, exist_ok=True)
        dest = cdir / "input.pdf"

        if dest.is_file() and not args.force:
            if sha256_file(dest) == entry.get("sample_sha256"):
                print(f"OK (cached) {cid}: {dest}")
                continue

        url = entry["download_url"]
        print(f"Downloading {cid} from {url} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
        except Exception as exc:
            print(f"FAIL {cid}: {exc}", file=sys.stderr)
            failed = True
            continue

        orig_sha = hashlib.sha256(data).hexdigest()
        if entry.get("original_sha256") and orig_sha != entry["original_sha256"]:
            print(
                f"WARN {cid}: original SHA-256 mismatch (got {orig_sha}, expected {entry['original_sha256']})",
                file=sys.stderr,
            )

        sel_pages = entry.get("selected_pages") or []
        orig_pages = entry.get("original_pages")
        if sel_pages and orig_pages and len(sel_pages) < orig_pages:
            if pymupdf is None:
                print(f"FAIL {cid}: PyMuPDF required to extract subset pages", file=sys.stderr)
                failed = True
                continue
            tmp = cdir / "_orig_tmp.pdf"
            tmp.write_bytes(data)
            try:
                with pymupdf.open(tmp) as src:
                    out = pymupdf.open()
                    for p in sel_pages:
                        out.insert_pdf(src, from_page=p - 1, to_page=p - 1)
                    out.save(dest, deflate=True, garbage=3)
                    out.close()
            finally:
                tmp.unlink(missing_ok=True)
        else:
            dest.write_bytes(data)

        print(f"OK {cid}: {dest} ({dest.stat().st_size} bytes)")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
