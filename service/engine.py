"""OpenDataLoader engine runner used by the converter service.

This wraps the existing PDFParser pipeline (engine="opendataloader" plus the
repair layer) and returns plain JSON-serializable data.
"""
from __future__ import annotations

import base64
import io
import logging
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("pdf_parser.service.engine")


class EngineError(RuntimeError):
    """Base error raised by the converter engine."""


class EngineUnavailableError(EngineError):
    """The engine or Java is missing or unavailable."""


class EngineTimeoutError(EngineError):
    """The engine stopped because of its own timeout."""


_PAGE_OBJ_RE = re.compile(rb"/Type\s*/Page\b(?!s)")


def count_pages(pdf_path: Path) -> Optional[int]:
    """Return the PDF page count using PyMuPDF, or a byte-level fallback."""
    try:
        import pymupdf  # type: ignore

        with pymupdf.open(str(pdf_path)) as doc:
            return int(doc.page_count)
    except Exception:
        pass
    try:
        import fitz  # type: ignore

        with fitz.open(str(pdf_path)) as doc:
            return int(doc.page_count)
    except Exception:
        pass
    try:
        data = Path(pdf_path).read_bytes()
        count = len(_PAGE_OBJ_RE.findall(data))
        return count or None
    except Exception:
        return None


def _encode_images(images: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    result: List[Dict[str, str]] = []
    for name, image in (images or {}).items():
        try:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            result.append(
                {
                    "name": str(name),
                    "mime_type": "image/png",
                    "data_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            )
        except Exception as exc:  # keep markdown even if one image fails
            logger.warning("Could not encode image %s: %s", name, exc)
    return result


def convert_with_opendataloader(
    pdf_path: Path,
    timeout: Optional[float] = None,
    temp_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the default opendataloader engine + repair layer on one PDF."""
    out_dir = Path(tempfile.mkdtemp(prefix="odl_", dir=str(temp_dir) if temp_dir else None))
    try:
        try:
            from pdf_parser.TranVanMinhQuoc.PDFParser.Shared import (
                OpenDataLoaderUnavailableError,
            )
            from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import PDFParser
        except Exception as exc:
            raise EngineUnavailableError(f"Cannot import PDFParser engine: {exc}") from exc

        odl_options: Dict[str, Any] = {"output_dir": str(out_dir)}
        if timeout is not None and timeout > 0:
            odl_options["timeout"] = timeout

        try:
            parser = PDFParser(
                engine="opendataloader",
                caption_images=False,
                config={"opendataloader": odl_options},
            )
            doc = parser.parse(str(pdf_path))
        except OpenDataLoaderUnavailableError as exc:
            raise EngineUnavailableError(str(exc)) from exc
        except EngineError:
            raise
        except Exception as exc:
            message = str(exc)
            lowered = message.lower()
            if "timeout" in lowered or "timed out" in lowered:
                raise EngineTimeoutError(message) from exc
            raise EngineError(f"{type(exc).__name__}: {message}") from exc

        if doc is None:
            raise EngineError("Parser returned no output.")

        metadata = dict(doc.metadata or {})
        markdown = doc.enriched_markdown or ""
        images = _encode_images(getattr(doc, "images", None))
        return {"markdown": markdown, "metadata": metadata, "images": images}
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
