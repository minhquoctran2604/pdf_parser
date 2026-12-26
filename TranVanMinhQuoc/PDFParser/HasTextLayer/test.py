"""Quick manual test for one PDF.

Usage:
    python pdf_parser/TranVanMinhQuoc/PDFParser/HasTextLayer/test.py path/to/file.pdf [marker|opendataloader] [--no-captions]

Set PDF_PARSER_ENGINE to choose the engine when the second argument is omitted.
Use --no-captions to skip Qwen captioning (no torch/GPU needed for OpenDataLoader).
"""
import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT_DIR = Path(__file__).resolve().parent
# This folder contains pdf_parser.py, which would shadow the pdf_parser package
# when Python puts the script folder first on sys.path. Remove it before import.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR and p != ""]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import PDFParser  # noqa: E402

OUT_PATH = Path("test_output.md")


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse one PDF with Marker or OpenDataLoader.")
    ap.add_argument("pdf", help="Path to the PDF file.")
    ap.add_argument("engine", nargs="?", default=None, choices=PDFParser.ENGINES,
                    help="Extraction engine (default: marker, or PDF_PARSER_ENGINE).")
    ap.add_argument("--no-captions", action="store_true",
                    help="Skip Qwen image captioning (no torch/GPU needed).")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not Path(args.pdf).is_file():
        raise SystemExit(f"PDF not found: {args.pdf}")

    # PDFParser() creates the converter for the selected engine by itself.
    parser = PDFParser(engine=args.engine, caption_images=not args.no_captions)
    doc = parser.parse(args.pdf)
    if doc is None:
        raise SystemExit("Parse failed")

    OUT_PATH.write_text(doc.enriched_markdown, encoding="utf-8")
    logging.getLogger(__name__).info(
        "Saved: %s (engine=%s, page_count=%s)", OUT_PATH, doc.metadata.get("engine"), doc.metadata.get("page_count"),
    )


if __name__ == "__main__":
    main()
