"""Quick manual test for one PDF.

Usage:
    python pdf_parser/TranVanMinhQuoc/PDFParser/HasTextLayer/test.py path/to/file.pdf [marker|opendataloader]

Set PDF_PARSER_ENGINE to choose the engine when the second argument is omitted.
"""
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import PDFParser  # noqa: E402

PDF_PATH = sys.argv[1] if len(sys.argv) > 1 else "path/to/file.pdf"
ENGINE = sys.argv[2] if len(sys.argv) > 2 else None
OUT_PATH = Path("test_output.md")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not Path(PDF_PATH).is_file():
        raise SystemExit(f"PDF not found: {PDF_PATH}")

    # PDFParser() creates the converter for the selected engine by itself.
    parser = PDFParser(engine=ENGINE)
    doc = parser.parse(PDF_PATH)
    if doc is None:
        raise SystemExit("Parse failed")

    OUT_PATH.write_text(doc.enriched_markdown, encoding="utf-8")
    logging.getLogger(__name__).info(
        "Saved: %s (engine=%s, page_count=%s)",
        OUT_PATH, doc.metadata.get("engine"), doc.metadata.get("page_count"),
    )


if __name__ == "__main__":
    main()
