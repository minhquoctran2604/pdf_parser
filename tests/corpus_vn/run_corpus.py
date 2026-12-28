#!/usr/bin/env python3
"""Run the real pdf_parser pipeline on the Vietnamese corpus samples.

Engine: local OpenDataLoader. Captioning: OFF.
Outputs per case:
    outputs/<case>.md
    outputs/<case>.meta.json

Usage:
    JAVA_HOME=/path/to/jdk python3 tests/corpus_vn/run_corpus.py
"""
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
# HERE = <repo>/tests/corpus_vn ; package parent is <repo>.parent
PACKAGE_PARENT = HERE.parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    ap.add_argument("--samples-dir", default=str(HERE / "samples"))
    ap.add_argument("--outputs-dir", default=str(HERE / "outputs"))
    ap.add_argument("--engine", default="opendataloader")
    ap.add_argument("--java-home", default=None,
                    help="Optional JDK path; its bin/ is prepended to PATH")
    args = ap.parse_args()

    if args.java_home:
        os.environ["JAVA_HOME"] = args.java_home
        os.environ["PATH"] = str(Path(args.java_home) / "bin") + os.pathsep + os.environ.get("PATH", "")

    logging.basicConfig(level=logging.WARNING)
    from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import PDFParser

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    samples_dir = Path(args.samples_dir)
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    parser = PDFParser(engine=args.engine, caption_images=False)
    summary = []
    failed = False

    for entry in manifest["cases"]:
        case = entry["case"]
        pdf = samples_dir / entry["sample_file"]
        md_path = outputs_dir / f"case_{case}.md"
        meta_path = outputs_dir / f"case_{case}.meta.json"
        if not pdf.is_file():
            print(f"MISSING sample {pdf}; run download_corpus.py first", file=sys.stderr)
            failed = True
            continue
        t0 = time.time()
        try:
            doc = parser.parse(str(pdf))
            seconds = round(time.time() - t0, 2)
            md = (doc.enriched_markdown if doc else "") or ""
            md_path.write_text(md, encoding="utf-8")
            images = (doc.images if doc else {}) or {}
            sizes = [(name, im.size[0], im.size[1]) for name, im in images.items()]
            buckets = {
                "lt32": sum(1 for _, w, h in sizes if min(w, h) < 32),
                "32_63": sum(1 for _, w, h in sizes if 32 <= min(w, h) < 64),
                "ge64": sum(1 for _, w, h in sizes if min(w, h) >= 64),
            }
            meta = {
                "case": case,
                "file": pdf.name,
                "seconds": seconds,
                "page_count": doc.metadata.get("page_count") if doc else None,
                "engine": doc.metadata.get("engine") if doc else None,
                "processed_by": doc.metadata.get("processed_by") if doc else None,
                "caption_images": False,
                "chars": len(md),
                "lines": len(md.splitlines()),
                "image_count": len(images),
                "image_refs": len(IMAGE_REF_RE.findall(md)),
                "image_small_lt32": buckets["lt32"],
                "image_buckets": buckets,
                "image_sizes": sizes[:100],
                "error": None,
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"OK {case}: pages={meta['page_count']} chars={meta['chars']} "
                  f"images={meta['image_count']} sec={seconds}", flush=True)
            summary.append({k: meta[k] for k in (
                "case", "page_count", "chars", "image_count", "image_small_lt32",
                "image_buckets", "seconds")})
        except Exception as exc:
            failed = True
            seconds = round(time.time() - t0, 2)
            meta = {"case": case, "file": pdf.name, "seconds": seconds,
                    "error": repr(exc), "caption_images": False}
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            md_path.write_text("", encoding="utf-8")
            print(f"FAIL {case}: {exc!r}", file=sys.stderr, flush=True)
            summary.append(meta)

    print(json.dumps({"cases": summary, "failed": failed}, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
