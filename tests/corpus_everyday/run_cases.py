#!/usr/bin/env python3
"""Re-run OpenDataLoader (+ repair layer) on tests/corpus_everyday/cases/<case_id>/."""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE_PARENT = HERE.parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    ap.add_argument("--engine", default="opendataloader")
    ap.add_argument("--case", action="append", help="Only run specific case_id(s).")
    ap.add_argument("--java-home", default=None)
    args = ap.parse_args()

    if args.java_home:
        os.environ["JAVA_HOME"] = args.java_home
        os.environ["PATH"] = str(Path(args.java_home) / "bin") + os.pathsep + os.environ.get("PATH", "")

    logging.basicConfig(level=logging.WARNING)
    from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import PDFParser

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    selected = set(args.case or [])
    parser = PDFParser(engine=args.engine, caption_images=False)
    failed = False

    for entry in manifest["cases"]:
        cid = entry["case"]
        if selected and cid not in selected:
            continue
        cdir = HERE / entry.get("case_dir", f"cases/{cid}")
        pdf = cdir / "input.pdf"
        if not pdf.is_file():
            print(f"MISSING {pdf}; run download_corpus.py first", file=sys.stderr)
            failed = True
            continue
        t0 = time.time()
        try:
            doc = parser.parse(str(pdf))
            seconds = round(time.time() - t0, 2)
            md = (doc.enriched_markdown if doc else "") or ""
            (cdir / "output.md").write_text(md, encoding="utf-8")
            images = (doc.images if doc else {}) or {}
            sizes = [(name, im.size[0], im.size[1]) for name, im in images.items()]
            buckets = {
                "lt32": sum(1 for _, w, h in sizes if min(w, h) < 32),
                "32_63": sum(1 for _, w, h in sizes if 32 <= min(w, h) < 64),
                "ge64": sum(1 for _, w, h in sizes if min(w, h) >= 64),
            }
            meta = {
                "case": cid,
                "engine": args.engine,
                "page_count": (doc.metadata or {}).get("page_count") if doc else None,
                "chars": len(md),
                "image_count": len(images),
                "image_refs_in_markdown": len(IMAGE_REF_RE.findall(md)),
                "image_buckets": buckets,
                "seconds": seconds,
            }
            (cdir / "meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"OK {cid}: pages={meta['page_count']} chars={meta['chars']} images={meta['image_count']} sec={seconds}")
        except Exception as exc:
            print(f"FAIL {cid}: {exc}", file=sys.stderr)
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
