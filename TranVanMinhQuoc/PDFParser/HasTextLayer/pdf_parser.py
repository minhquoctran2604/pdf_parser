"""Has-text-layer PDF parser.

Engine selection (parameter, config mapping, or environment variable):
    PDFParser(engine="marker")           # default, existing behaviour
    PDFParser(engine="opendataloader")   # OpenDataLoader PDF (needs Java 11+)
    PDFParser(config={"engine": "opendataloader"})
    PDF_PARSER_ENGINE=opendataloader python ...
Explicit parameter > config["engine"] > PDF_PARSER_ENGINE > "marker".
"""
from __future__ import annotations

import argparse
import gc
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from PIL import Image as PILImage

try:  # imported as a package (pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser)
    from ..Shared import MarkerConverter, OpenDataLoaderConverter, QwenCaptioner
    from ..Shared import ocr_branch as _ocr_branch
    from .models import ParsedOutput
    from . import utils
    from . import formula_ocr as _formula_ocr
except ImportError:  # run as a plain module/script from HasTextLayer/ or with PDFParser/ on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from Shared import MarkerConverter, OpenDataLoaderConverter, QwenCaptioner
    from Shared import ocr_branch as _ocr_branch
    from models import ParsedOutput
    import utils
    try:
        import formula_ocr as _formula_ocr
    except ImportError:
        _formula_ocr = None

logger = logging.getLogger(__name__)

CAPTION_PROMPT = (
    "Mô tả hình ảnh này bằng tiếng Việt, ngắn gọn và trung tính. "
    "Nếu là màn hình ứng dụng: nêu tên màn hình và các nút/chức năng chính. "
    "Nếu là bảng/biểu đồ: mô tả nội dung bảng và các số liệu/điểm nổi bật. "
    "Nếu ảnh là CÔNG THỨC TOÁN HỌC: CHỈ TRẢ VỀ LaTeX (dùng $$...$$), KHÔNG GIẢI THÍCH."
)


class PDFParser:
    ENGINES = ("marker", "opendataloader")
    DEFAULT_ENGINE = "marker"
    DEFAULT_MAX_IMAGE_PIXELS = 1024 * 1024

    def __init__(
        self,
        marker_converter: Optional[Any] = None,
        qwen_captioner: Optional[Any] = None,
        engine: Optional[str] = None,
        config: Optional[Mapping[str, Any]] = None,
        opendataloader_converter: Optional[Any] = None,
        num_beams: int = 1,
        max_new_tokens: int = 256,
        max_new_tokens_by_type: Optional[Mapping[str, int]] = None,
        max_image_pixels: Optional[int] = None,
        caption_images: bool = True,
        postprocess_markdown: bool = True,
    ):
        cfg: Dict[str, Any] = dict(config or {})

        resolved = engine or cfg.get("engine") or os.environ.get("PDF_PARSER_ENGINE") or self.DEFAULT_ENGINE
        resolved = str(resolved).strip().lower()
        if resolved not in self.ENGINES:
            raise ValueError(
                f"Unknown engine {resolved!r}. Use one of: {', '.join(self.ENGINES)}."
            )
        self._engine = resolved
        self._config = cfg

        postprocess_markdown = cfg.get("postprocess_markdown", postprocess_markdown)

        self._marker = marker_converter
        self._odl = opendataloader_converter
        if self._engine == "marker" and self._marker is None:
            self._marker = MarkerConverter()
        if self._engine == "opendataloader" and self._odl is None:
            odl_opts = dict(cfg.get("opendataloader") or {})
            if postprocess_markdown:
                odl_opts.setdefault("ocr_branch_enabled", False)
            self._odl = OpenDataLoaderConverter(**odl_opts)

        # The caption model loads lazily, only when an image needs a caption.
        self._captioner = qwen_captioner if qwen_captioner is not None else QwenCaptioner()

        num_beams = cfg.get("num_beams", num_beams)
        max_new_tokens = cfg.get("max_new_tokens", max_new_tokens)
        max_new_tokens_by_type = cfg.get("max_new_tokens_by_type", max_new_tokens_by_type)
        if max_image_pixels is None:
            max_image_pixels = cfg.get("max_image_pixels", self.DEFAULT_MAX_IMAGE_PIXELS)
        caption_images = cfg.get("caption_images", caption_images)

        self._caption_images = bool(caption_images)
        self._postprocess_markdown = bool(postprocess_markdown)
        self._num_beams = max(1, int(num_beams))
        self._max_new_tokens = max(1, int(max_new_tokens))
        self._max_new_tokens_by_type = {
            str(k): int(v) for k, v in dict(max_new_tokens_by_type or {}).items()
        }
        self._max_image_pixels = int(max_image_pixels) if max_image_pixels is not None else 0

    @property
    def engine(self) -> str:
        return self._engine

    @property
    def num_beams(self) -> int:
        return self._num_beams

    @property
    def max_new_tokens(self) -> int:
        return self._max_new_tokens

    @property
    def max_image_pixels(self) -> int:
        return self._max_image_pixels

    @property
    def caption_images(self) -> bool:
        return self._caption_images

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _empty_cuda_cache() -> None:
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _marker_page_count(rendered: Any) -> Optional[int]:
        """Best-effort page count from the Marker result object."""
        for attr in ("page_count", "pages"):
            value = getattr(rendered, attr, None)
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                return value
            if isinstance(value, (list, tuple)):
                return len(value)
        meta = getattr(rendered, "metadata", None)
        if isinstance(meta, Mapping):
            for key in ("page_count", "pages", "number_of_pages", "number of pages"):
                value = meta.get(key)
                if isinstance(value, bool):
                    continue
                if isinstance(value, int):
                    return value
                if isinstance(value, (list, tuple)):
                    return len(value)
        return None

    def _extract_marker(self, pdf_path: str) -> Tuple[str, Dict[str, PILImage.Image], Optional[int]]:
        logger.info("[Step 1] Extracting structure with Marker: %s", Path(pdf_path).name)
        rendered = self._marker.convert(pdf_path)
        markdown = getattr(rendered, "markdown", None)
        if markdown is None:
            raise RuntimeError(f"Marker returned no markdown for {pdf_path}")
        images = dict(getattr(rendered, "images", None) or {})
        page_count = self._marker_page_count(rendered)
        logger.info("Extracted %d image(s), page_count=%s.", len(images), page_count)
        return markdown, images, page_count

    def _extract_opendataloader(
        self, pdf_path: str
    ) -> Tuple[str, Dict[str, PILImage.Image], Optional[int], Dict[str, Any], Dict[str, Any]]:
        logger.info("[Step 1] Extracting structure with OpenDataLoader: %s", Path(pdf_path).name)
        result = self._odl.convert(pdf_path)
        images = dict(getattr(result, "images", None) or {})
        page_count = getattr(result, "page_count", None)
        json_data = getattr(result, "json_data", None) or {}
        extra_meta = dict(getattr(result, "metadata", None) or {})
        logger.info("Extracted %d image(s), page_count=%s.", len(images), page_count)
        return result.markdown, images, page_count, json_data, extra_meta

    def _captioning_active(self) -> bool:
        """True when captioning is enabled and the captioner can run."""
        if not self._caption_images:
            return False
        is_available = getattr(self._captioner, "is_available", None)
        if callable(is_available):
            try:
                return bool(is_available())
            except Exception:
                return False
        return True

    def _metadata(self, page_count: Optional[int], images: Mapping[str, Any]) -> Dict[str, Any]:
        active = self._captioning_active()
        processed_by = self._engine + ("+qwen2vl" if active else "")
        return {
            "engine": self._engine,
            "processed_by": processed_by,
            "page_count": page_count,
            "image_count": len(images or {}),
            "caption_model": getattr(self._captioner, "model_name", None) if active else None,
        }

    def _max_new_tokens_for(self, image: PILImage.Image) -> int:
        """Token limit per image kind (size-based heuristic) or one global limit.

        Keys for max_new_tokens_by_type: "logo" (min side < 64 px), "wide"
        (width >= 3 * height), "tall" (height >= 3 * width), "default".
        """
        if not self._max_new_tokens_by_type:
            return self._max_new_tokens
        width, height = image.size
        if min(width, height) < 64:
            kind = "logo"
        elif width >= 3 * height:
            kind = "wide"
        elif height >= 3 * width:
            kind = "tall"
        else:
            kind = "default"
        return max(
            1,
            int(
                self._max_new_tokens_by_type.get(
                    kind,
                    self._max_new_tokens_by_type.get("default", self._max_new_tokens),
                )
            ),
        )

    @staticmethod
    def _is_latex(text: str) -> bool:
        return text.strip().startswith("$") or bool(
            re.search(r"\\(frac|sum|int|sqrt|begin\{|[a-zA-Z]+\s*_\{)", text)
        )

    @staticmethod
    def _caption_blocks(img_name: str, caption: str) -> Tuple[str, str]:
        if caption.lstrip().startswith("$"):
            block = f"\n\n{caption}\n"
            return block, block
        first = f"\n\n> **[Mô tả ảnh AI]** ({img_name}): {caption}\n"
        later = f"\n\n> **[Ảnh]** ({img_name}): (đã mô tả ở trên)\n"
        return first, later

    # ------------------------------------------------------------ captioning
    def _enrich_content(self, full_text: str, images: Dict[str, PILImage.Image]) -> str:
        if not images:
            logger.info("[Step 2] No images found; skipping captioning.")
            return full_text
        if not self._caption_images:
            logger.info("[Step 2] Captioning is disabled; keeping %d image(s).", len(images))
            return full_text

        is_available = getattr(self._captioner, "is_available", None)
        if callable(is_available) and not is_available():
            logger.warning(
                "[Step 2] Captioning skipped: %s needs torch, transformers and a "
                "CUDA GPU. Images stay in the markdown without captions. "
                "Pass caption_images=False (--no-captions) to hide this warning.",
                type(self._captioner).__name__,
            )
            return full_text

        logger.info(
            "[Step 2] Generating descriptions for up to %d image(s) with %s...",
            len(images), type(self._captioner).__name__,
        )
        caption_by_hash: Dict[str, str] = {}

        for img_name, pil_image in images.items():
            if not utils.contains_md_image_ref(full_text, img_name):
                logger.debug("Skip %s: not referenced in markdown.", img_name)
                continue

            if pil_image.width < 32 or pil_image.height < 32:
                logger.debug("Skip %s: too small (%dx%d).", img_name, pil_image.width, pil_image.height)
                continue

            digest = utils.image_content_hash(pil_image)
            if digest in caption_by_hash:
                caption = caption_by_hash[digest]
                logger.info("  = %s: duplicate image content, reusing caption.", img_name)
                if caption:
                    first, later = self._caption_blocks(img_name, caption)
                    full_text = utils.replace_md_image_refs(full_text, img_name, first, later)
                continue

            try:
                resized = utils.resize_image_to_pixel_limit(pil_image, self._max_image_pixels)
                if resized is not pil_image:
                    logger.info(
                        "  - %s: resized %dx%d -> %dx%d",
                        img_name, pil_image.width, pil_image.height, resized.width, resized.height,
                    )
                    images[img_name] = resized
                pil_image = resized

                max_new_tokens = self._max_new_tokens_for(pil_image)
                out_text = self._captioner.caption(
                    pil_image,
                    CAPTION_PROMPT,
                    max_new_tokens=max_new_tokens,
                    num_beams=self._num_beams,
                )
            except Exception as exc:
                # Keep the image and the rest of the document; warn visibly.
                logger.warning("Failed to caption image %s: %s", img_name, exc)
                continue

            if not out_text or not out_text.strip():
                continue

            if self._is_latex(out_text):
                caption = out_text.strip()
                logger.info("  + %s: [FORMULA] %s", img_name, caption[:60])
            else:
                caption = utils.clean_caption(out_text)
                caption = utils.shorten_logo_caption(caption)
                logger.info("  + %s: %s", img_name, caption[:80])

            caption_by_hash[digest] = caption
            first, later = self._caption_blocks(img_name, caption)
            full_text = utils.replace_md_image_refs(full_text, img_name, first, later)

        return full_text

    # ------------------------------------------------------------ public API
    def parse(self, pdf_path: str) -> Optional[ParsedOutput]:
        logger.info("Starting processing for: %s (engine=%s)", Path(pdf_path).name, self._engine)
        self._empty_cuda_cache()
        gc.collect()

        json_data: Dict[str, Any] = {}
        extra_meta: Dict[str, Any] = {}
        if self._engine == "marker":
            raw_md, images, page_count = self._extract_marker(pdf_path)
        else:
            raw_md, images, page_count, json_data, extra_meta = self._extract_opendataloader(pdf_path)

        self._empty_cuda_cache()
        gc.collect()

        working_md = raw_md
        if self._engine == "opendataloader" and self._postprocess_markdown:
            working_md = utils.postprocess_opendataloader_markdown(
                working_md, json_data=json_data, pdf_path=pdf_path
            )
        if _ocr_branch.is_active() and not extra_meta.get("ocr_branch"):
            try:
                working_md, images, ocr_meta = _ocr_branch.apply_ocr_branch(
                    working_md, pdf_path, images=images
                )
                if ocr_meta is not None:
                    extra_meta["ocr_branch"] = ocr_meta
            except Exception as exc:
                logger.warning("OCR branch failed; keeping rule parse: %s", exc)
        if _formula_ocr is not None and _formula_ocr.is_enabled():
            working_md = _formula_ocr.annotate_formula_images(working_md, images)
        final_md = self._enrich_content(working_md, images)
        final_md = utils.clean_garbage_text(final_md)

        logger.info(
            "Finished: %s (engine=%s, page_count=%s, image_count=%d)",
            Path(pdf_path).name, self._engine, page_count, len(images),
        )
        metadata = self._metadata(page_count, images)
        if extra_meta.get("ocr_branch"):
            metadata["ocr_branch"] = extra_meta["ocr_branch"]
        return ParsedOutput(
            source_path=pdf_path,
            raw_markdown=raw_md,
            enriched_markdown=final_md,
            images=images,
            metadata=metadata,
        )

    def parse_many(self, pdf_paths: Iterable[str]) -> Dict[str, Optional[ParsedOutput]]:
        """Parse many PDFs. OpenDataLoader batches all of them in ONE convert() call."""
        paths = [str(p) for p in pdf_paths]
        if not paths:
            return {}

        if self._engine == "opendataloader" and hasattr(self._odl, "convert_many"):
            logger.info(
                "Batch extracting %d PDF(s) with OpenDataLoader in one convert() call.", len(paths)
            )
            self._empty_cuda_cache()
            gc.collect()
            results = self._odl.convert_many(paths)
            outputs: Dict[str, Optional[ParsedOutput]] = {}
            for path in paths:
                result = results.get(path)
                if result is None:
                    raise RuntimeError(f"OpenDataLoader returned no result for {path}")
                images = dict(getattr(result, "images", None) or {})
                page_count = getattr(result, "page_count", None)
                raw_md = result.markdown
                result_meta = dict(getattr(result, "metadata", None) or {})
                if self._postprocess_markdown:
                    raw_md = utils.postprocess_opendataloader_markdown(
                        raw_md, json_data=getattr(result, "json_data", None), pdf_path=path
                    )
                if _ocr_branch.is_active() and not result_meta.get("ocr_branch"):
                    try:
                        raw_md, images, ocr_meta = _ocr_branch.apply_ocr_branch(
                            raw_md, path, images=images
                        )
                        if ocr_meta is not None:
                            result_meta["ocr_branch"] = ocr_meta
                    except Exception as exc:
                        logger.warning("OCR branch failed; keeping rule parse: %s", exc)
                final_md = self._enrich_content(raw_md, images)
                final_md = utils.clean_garbage_text(final_md)
                metadata = self._metadata(page_count, images)
                if result_meta.get("ocr_branch"):
                    metadata["ocr_branch"] = result_meta["ocr_branch"]
                outputs[path] = ParsedOutput(
                    source_path=path,
                    raw_markdown=result.markdown,
                    enriched_markdown=final_md,
                    images=images,
                    metadata=metadata,
                )
            return outputs

        return {path: self.parse(path) for path in paths}


def process_all_pdfs_in_directory(root_folder: str, parser: PDFParser) -> None:
    pdf_files = sorted(Path(root_folder).rglob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in: %s", root_folder)
        return

    logger.info("Found %d PDF files (engine=%s).", len(pdf_files), parser.engine)

    pending: List[Path] = []
    for pdf_path in pdf_files:
        output_path = pdf_path.with_name(f"{pdf_path.stem}_parser_output.md")
        if output_path.exists():
            logger.info("SKIPPING (output exists): %s", pdf_path.name)
            continue
        pending.append(pdf_path)

    if not pending:
        return

    try:
        results = parser.parse_many([str(p) for p in pending])
    except Exception:
        logger.exception("ERROR parsing %d PDF(s) in %s", len(pending), root_folder)
        return

    for pdf_path in pending:
        result = results.get(str(pdf_path))
        output_path = pdf_path.with_name(f"{pdf_path.stem}_parser_output.md")
        if result and result.enriched_markdown:
            output_path.write_text(result.enriched_markdown, encoding="utf-8")
            logger.info("Saved: %s", output_path.name)
        else:
            logger.error("No markdown produced for %s", pdf_path.name)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Parse PDFs with Marker or OpenDataLoader.")
    ap.add_argument("--input-folder", required=True, help="Folder with PDF files (searched recursively).")
    ap.add_argument("--engine", choices=PDFParser.ENGINES, default=None,
                    help="Extraction engine (default: marker, or PDF_PARSER_ENGINE).")
    ap.add_argument("--hybrid", default=None,
                    help="OpenDataLoader hybrid backend, e.g. docling-fast (needs a running hybrid server).")
    ap.add_argument("--num-beams", type=int, default=1, help="Beam width for captioning (default 1 = greedy).")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens per caption.")
    ap.add_argument("--max-image-pixels", type=int, default=PDFParser.DEFAULT_MAX_IMAGE_PIXELS,
                    help="Downscale images above this total pixel count before captioning.")
    ap.add_argument("--no-captions", action="store_true",
                    help="Skip Qwen image captioning (no torch/GPU needed).")
    ap.add_argument("--table-method", choices=("default", "cluster"), default="cluster",
                    help="OpenDataLoader table detection method (default: cluster).")
    ap.add_argument("--no-table-fallback", action="store_true",
                    help="Disable PyMuPDF column repair for merged OpenDataLoader tables.")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if not Path(args.input_folder).is_dir():
        logger.error("Folder not found: %s", args.input_folder)
        return 2

    config: Dict[str, Any] = {}
    odl_opts: Dict[str, Any] = {
        "table_method": args.table_method,
        "table_fallback": not args.no_table_fallback,
    }
    if args.hybrid:
        odl_opts["hybrid"] = args.hybrid
    config["opendataloader"] = odl_opts

    parser = PDFParser(
        engine=args.engine,
        config=config,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        max_image_pixels=args.max_image_pixels,
        caption_images=not args.no_captions,
    )
    process_all_pdfs_in_directory(args.input_folder, parser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
