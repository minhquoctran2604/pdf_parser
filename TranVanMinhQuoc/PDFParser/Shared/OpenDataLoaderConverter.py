"""OpenDataLoader PDF engine adapter for the PDF parser pipeline.

Verified API (opendataloader-pdf 2.7.0, PyPI, released 2026-12-17)
------------------------------------------------------------------
Sources checked on 2026-12-26:
* https://github.com/opendataloader-project/opendataloader-pdf (README)
* https://raw.githubusercontent.com/opendataloader-project/opendataloader-pdf/main/python/opendataloader-pdf/src/opendataloader_pdf/convert_generated.py
* https://opendataloader.org/docs/quick-start-python
* https://opendataloader.org/docs/reference/python-convert-options
* https://opendataloader.org/docs/hybrid-mode
* https://opendataloader.org/docs/reference/json-schema

Requirements: Python 3.11+ and Java 11+ on PATH.

convert() signature in 2.7.0 (from convert_generated.py, also checked with
inspect.signature on the installed package):

    convert(input_path, output_dir=None, password=None, format=None, quiet=False,
            content_safety_off=None, sanitize=False, keep_line_breaks=False,
            replace_invalid_chars=None, use_struct_tree=False, table_method=None,
            reading_order=None, markdown_page_separator=None,
            markdown_with_html=False, text_page_separator=None,
            html_page_separator=None, image_output=None, image_format=None,
            image_dir=None, pages=None, include_header_footer=False,
            detect_strikethrough=False, hybrid=None, hybrid_mode=None,
            hybrid_url=None, hybrid_timeout=None, hybrid_chunk_size=None,
            hybrid_fallback=False, to_stdout=False, threads=None,
            image_resolution=None, space_ratio=None, sanitize_rules=None,
            include_links=False, hybrid_availability_timeout=None,
            hybrid_triage_log=False, filter_hidden_text=None,
            timeout=None) -> str

Options used by this adapter:
    input_path    str | list[str]  Pass a list to convert many PDFs in ONE call.
                                   Each call starts one JVM, so batching is faster.
    output_dir    str              Output folder. Files: <stem>.md, <stem>.json.
    format        str              "markdown,json". The JSON root has
                                   "number of pages" (verified in JSON schema).
    image_output  str              "external" (default) saves images as files and
                                   puts ![](<images dir>/<file>) in the markdown;
                                   "off" gives no images. "embedded" (Base64 data
                                   URI) is not handled by this adapter and is
                                   rejected with ValueError.
    image_format  str              "png" (default) or "jpeg".
    quiet         bool             Suppress the CLI console output.
    hybrid        str              "off" (default) or "docling-fast". Needs a
                                   separate backend server, for example
                                   `opendataloader-pdf-hybrid --port 5002`
                                   (from `pip install "opendataloader-pdf[hybrid]"`).
    hybrid_mode   str              "auto" (default) or "full".
    hybrid_url / hybrid_timeout / hybrid_chunk_size / hybrid_fallback
    use_struct_tree, threads, timeout (seconds, wrapper limit)
    image_dir     str              Optional custom image folder (external only).
    table_method  str              "cluster" by default. On the test paper
                                   (arXiv 2408.02509v1) the engine default
                                   "default" (border-based) did not detect the
                                   booktabs table 1, while "cluster" did.
    reading_order str              "xycut" (engine default). Set "off" to disable.
    markdown_page_separator str    Page markers in the markdown. This adapter
                                   defaults to "\n\n<!-- PAGE %page-number% -->\n\n"
                                   so every block can be traced to its page.
                                   Pass None to omit the option, "" to disable.
    markdown_with_html bool        HTML <table> in markdown (default False).
    include_header_footer bool     Include running headers/footers (default False).
    include_links bool             Keep URI links (default False).
    keep_line_breaks bool          Preserve original line breaks. Default True
                                   in this adapter: list repair needs the
                                   original line breaks to split merged item
                                   bodies and to keep code blocks.
    pages         str              Page range for partial runs, e.g. "6" or "1-3".

Image extraction IS supported by the API (`image_output="external"`). This
adapter reads the saved image files into PIL images and the parser captions
only images that really exist.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import unquote

from PIL import Image as PILImage

logger = logging.getLogger(__name__)

DEFAULT_ENGINE_NAME = "opendataloader"
PACKAGE_NAME = "opendataloader-pdf"
MIN_JAVA_MAJOR = 11
MIN_PACKAGE_VERSION = "2.7.0"
DEFAULT_TABLE_METHOD = "cluster"
DEFAULT_PAGE_SEPARATOR = "\n\n<!-- PAGE %page-number% -->\n\n"
JAVA_INSTALL_HINT = (
    "Install a JDK 11+ (for example from https://adoptium.net/) and make sure "
    "`java -version` works in a new terminal."
)
PACKAGE_INSTALL_HINT = (
    f'Install it with: pip install "{PACKAGE_NAME}>={MIN_PACKAGE_VERSION}" '
    "(needs Python 3.11+ and Java 11+)."
)

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(\s*(?:<([^>]+)>|([^)\s]+))\s*\)")
_JAVA_VERSION_RE = re.compile(r'version\s+"(\d+)(?:\.(\d+))?')


class OpenDataLoaderError(RuntimeError):
    """Base error for the OpenDataLoader engine."""


class OpenDataLoaderUnavailableError(OpenDataLoaderError):
    """The package or Java 11+ is missing, or the conversion failed."""


@dataclass
class ExtractionResult:
    """Output of one PDF conversion."""

    markdown: str
    images: Dict[str, PILImage.Image] = field(default_factory=dict)
    page_count: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Full parsed JSON document (types, list items, x-indent via bounding
    # boxes). Used by the markdown postprocessor to repair lists.
    json_data: Dict[str, Any] = field(default_factory=dict)


def parse_java_major(version_output: str) -> Optional[int]:
    """Return the Java major version from `java -version` output, or None."""
    match = _JAVA_VERSION_RE.search(version_output or "")
    if not match:
        return None
    major = int(match.group(1))
    if major == 1 and match.group(2):
        # Old style: 1.8.0_392 -> major 8
        major = int(match.group(2))
    return major


class OpenDataLoaderConverter:
    """Thin adapter around opendataloader_pdf.convert().

    Returns markdown plus extracted PIL images (keyed by the image file name
    used in the markdown) and the page count from the JSON output.
    """

    ENGINE_NAME = DEFAULT_ENGINE_NAME

    def __init__(
        self,
        output_dir: Optional[str] = None,
        hybrid: Optional[str] = None,
        hybrid_mode: Optional[str] = None,
        hybrid_url: Optional[str] = None,
        hybrid_timeout: Optional[str] = None,
        hybrid_chunk_size: Optional[str] = None,
        hybrid_fallback: bool = False,
        use_struct_tree: bool = False,
        table_method: Optional[str] = DEFAULT_TABLE_METHOD,
        reading_order: Optional[str] = None,
        markdown_page_separator: Optional[str] = DEFAULT_PAGE_SEPARATOR,
        markdown_with_html: bool = False,
        include_header_footer: bool = False,
        include_links: bool = False,
        keep_line_breaks: bool = True,
        pages: Optional[str] = None,
        image_output: str = "external",
        image_format: str = "png",
        image_dir: Optional[str] = None,
        timeout: Optional[float] = None,
        threads: Optional[str] = None,
        quiet: bool = True,
        table_fallback: bool = True,
        ocr_branch_enabled: bool = True,
        convert_func: Optional[Callable[..., Any]] = None,
        require_java: bool = True,
    ) -> None:
        if table_method is not None:
            table_method = str(table_method).strip().lower()
            if table_method not in ("default", "cluster"):
                raise ValueError(
                    f"table_method must be 'default', 'cluster' or None (got {table_method!r})."
                )
        if reading_order is not None:
            reading_order = str(reading_order).strip().lower()
            if reading_order not in ("off", "xycut"):
                raise ValueError(
                    f"reading_order must be 'off', 'xycut' or None (got {reading_order!r})."
                )
        image_output = (image_output or "external").lower()
        if image_output not in ("external", "off"):
            raise ValueError(
                "image_output must be 'external' or 'off' for this adapter "
                f"(got {image_output!r}). 'embedded' is not supported here."
            )
        image_format = (image_format or "png").lower()
        if image_format not in ("png", "jpeg"):
            raise ValueError(f"image_format must be 'png' or 'jpeg' (got {image_format!r}).")

        self.output_dir = str(output_dir) if output_dir else None
        self.hybrid = hybrid
        self.hybrid_mode = hybrid_mode
        self.hybrid_url = hybrid_url
        self.hybrid_timeout = hybrid_timeout
        self.hybrid_chunk_size = hybrid_chunk_size
        self.hybrid_fallback = bool(hybrid_fallback)
        self.use_struct_tree = bool(use_struct_tree)
        self.table_method = table_method
        self.reading_order = reading_order
        self.markdown_page_separator = markdown_page_separator
        self.markdown_with_html = bool(markdown_with_html)
        self.include_header_footer = bool(include_header_footer)
        self.include_links = bool(include_links)
        self.keep_line_breaks = bool(keep_line_breaks)
        self.pages = str(pages) if pages else None
        self.image_output = image_output
        self.image_format = image_format
        self.image_dir = str(image_dir) if image_dir else None
        self.timeout = timeout
        self.threads = threads
        self.quiet = bool(quiet)
        self.table_fallback = bool(table_fallback)
        self.ocr_branch_enabled = bool(ocr_branch_enabled)
        self._convert_func = convert_func
        self._require_java = bool(require_java)

    # ------------------------------------------------------------------ checks
    def _load_convert_func(self) -> Callable[..., Any]:
        if self._convert_func is not None:
            return self._convert_func
        try:
            import opendataloader_pdf
        except ImportError as exc:
            raise OpenDataLoaderUnavailableError(
                f"The '{PACKAGE_NAME}' package is not installed. {PACKAGE_INSTALL_HINT}"
            ) from exc
        return opendataloader_pdf.convert

    def _check_java(self) -> None:
        java_bin = shutil.which("java")
        if not java_bin:
            raise OpenDataLoaderUnavailableError(
                "OpenDataLoader PDF needs Java 11+, but 'java' was not found on PATH. "
                + JAVA_INSTALL_HINT
            )
        try:
            proc = subprocess.run(
                [java_bin, "-version"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise OpenDataLoaderUnavailableError(
                f"Could not run '{java_bin} -version' to check the Java version: {exc}. "
                + JAVA_INSTALL_HINT
            ) from exc
        output = f"{proc.stdout}\n{proc.stderr}".strip()
        major = parse_java_major(output)
        if major is None:
            raise OpenDataLoaderUnavailableError(
                "Could not read the Java version from `java -version` output. "
                + JAVA_INSTALL_HINT
                + f"\nOutput was: {output!r}"
            )
        if major < MIN_JAVA_MAJOR:
            raise OpenDataLoaderUnavailableError(
                f"OpenDataLoader PDF needs Java {MIN_JAVA_MAJOR}+, but the Java on PATH is "
                f"version {major}. {JAVA_INSTALL_HINT}"
            )
        logger.debug("Java %d found at %s.", major, java_bin)

    # ------------------------------------------------------------------ public
    def convert(self, pdf_path: str, output_dir: Optional[str] = None) -> ExtractionResult:
        """Convert one PDF. For many PDFs use convert_many() (one JVM call)."""
        key = str(pdf_path)
        results = self.convert_many([key], output_dir=output_dir)
        return results[key]

    def convert_many(
        self,
        pdf_paths: Sequence[str],
        output_dir: Optional[str] = None,
    ) -> Dict[str, ExtractionResult]:
        """Convert many PDFs with ONE convert() call (one JVM process).

        Returns a dict keyed by str(pdf_path) in the same order as pdf_paths.
        """
        paths = [str(p) for p in pdf_paths]
        if not paths:
            return {}

        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError(f"PDF file not found: {path}")

        stems = [Path(p).stem for p in paths]
        duplicates = sorted({s for s in stems if stems.count(s) > 1})
        if duplicates:
            raise ValueError(
                "OpenDataLoader names outputs after the PDF file stem; these inputs "
                f"share a stem and would overwrite each other: {', '.join(duplicates)}. "
                "Rename the files or convert them in separate calls."
            )

        convert_func = self._load_convert_func()
        if self._require_java:
            self._check_java()

        own_temp = output_dir is None and self.output_dir is None
        out_dir = Path(output_dir or self.output_dir or tempfile.mkdtemp(prefix="opendataloader_"))
        out_dir.mkdir(parents=True, exist_ok=True)

        kwargs: Dict[str, Any] = {
            "input_path": paths,
            "output_dir": str(out_dir),
            "format": "markdown,json",
            "image_output": self.image_output,
            "image_format": self.image_format,
            "quiet": self.quiet,
        }
        if self.image_dir:
            kwargs["image_dir"] = self.image_dir
        if self.use_struct_tree:
            kwargs["use_struct_tree"] = True
        if self.table_method:
            kwargs["table_method"] = self.table_method
        if self.reading_order:
            kwargs["reading_order"] = self.reading_order
        if self.markdown_page_separator is not None:
            kwargs["markdown_page_separator"] = self.markdown_page_separator
        if self.markdown_with_html:
            kwargs["markdown_with_html"] = True
        if self.include_header_footer:
            kwargs["include_header_footer"] = True
        if self.include_links:
            kwargs["include_links"] = True
        if self.keep_line_breaks:
            kwargs["keep_line_breaks"] = True
        if self.pages:
            kwargs["pages"] = self.pages
        if self.timeout is not None:
            kwargs["timeout"] = self.timeout
        if self.threads:
            kwargs["threads"] = str(self.threads)

        hybrid = (self.hybrid or "off").strip().lower()
        if hybrid and hybrid != "off":
            kwargs["hybrid"] = hybrid
            if self.hybrid_mode:
                kwargs["hybrid_mode"] = self.hybrid_mode
            if self.hybrid_url:
                kwargs["hybrid_url"] = self.hybrid_url
            if self.hybrid_timeout is not None:
                kwargs["hybrid_timeout"] = str(self.hybrid_timeout)
            if self.hybrid_chunk_size is not None:
                kwargs["hybrid_chunk_size"] = str(self.hybrid_chunk_size)
            if self.hybrid_fallback:
                kwargs["hybrid_fallback"] = True

        logger.info(
            "OpenDataLoader: one convert() call for %d PDF(s) -> %s "
            "(hybrid=%s, table_method=%s, image_output=%s)",
            len(paths), out_dir, kwargs.get("hybrid", "off"),
            self.table_method, self.image_output,
        )
        try:
            try:
                convert_func(**kwargs)
            except OpenDataLoaderUnavailableError:
                raise
            except Exception as exc:
                raise OpenDataLoaderUnavailableError(
                    f"OpenDataLoader conversion failed for {len(paths)} PDF(s): {exc}"
                ) from exc

            results: Dict[str, ExtractionResult] = {}
            for path in paths:
                results[path] = self._collect_one(Path(path), out_dir)
            return results
        finally:
            if own_temp:
                shutil.rmtree(out_dir, ignore_errors=True)

    # ---------------------------------------------------------------- internal
    def _collect_one(self, pdf_path: Path, out_dir: Path) -> ExtractionResult:
        stem = pdf_path.stem
        md_path = out_dir / f"{stem}.md"
        if not md_path.is_file():
            raise OpenDataLoaderUnavailableError(
                f"OpenDataLoader produced no markdown for {pdf_path.name} "
                f"(expected {md_path}). Check the file and the CLI output."
            )
        markdown = md_path.read_text(encoding="utf-8")

        json_path = out_dir / f"{stem}.json"
        page_count: Optional[int] = None
        doc_meta: Dict[str, Any] = {}
        json_data: Optional[Dict[str, Any]] = None
        if json_path.is_file():
            try:
                import json

                data = json.loads(json_path.read_text(encoding="utf-8"))
                json_data = data if isinstance(data, dict) else None
                count = data.get("number of pages") if isinstance(data, dict) else None
                page_count = int(count) if isinstance(count, (int, float)) else None
                for key in ("title", "author"):
                    if json_data and json_data.get(key):
                        doc_meta[key] = json_data[key]
            except Exception as exc:  # visible warning, page count is optional
                logger.warning("Could not read %s for page count: %s", json_path.name, exc)
        else:
            logger.warning("OpenDataLoader wrote no JSON for %s; page count is unknown.", pdf_path.name)

        if self.table_fallback and json_data:
            try:
                from .table_fallback import repair_merged_tables

                markdown, repaired = repair_merged_tables(markdown, pdf_path, json_data)
                doc_meta["tables_repaired"] = repaired
            except Exception as exc:
                logger.warning("Table column repair failed: %s", exc)

        try:
            from .inline_emphasis import restore_inline_emphasis

            markdown = restore_inline_emphasis(markdown, str(pdf_path))
        except Exception as exc:
            logger.warning("Inline emphasis restore failed: %s", exc)

        markdown, images = self._extract_images(markdown, out_dir, stem)
        try:
            try:
                from ..HasTextLayer import utils as has_utils
            except Exception:
                from HasTextLayer import utils as has_utils
            markdown, vector_images = has_utils.render_vector_figures(
                markdown, str(pdf_path), out_dir=out_dir, stem=stem
            )
            images.update(vector_images)
        except Exception as exc:
            logger.warning("Vector figure rendering failed: %s", exc)
        try:
            from . import ocr_branch

            if self.ocr_branch_enabled and ocr_branch.is_active():
                markdown, images, ocr_meta = ocr_branch.apply_ocr_branch(
                    markdown, str(pdf_path), images=images, out_dir=out_dir, stem=stem
                )
                if ocr_meta is not None:
                    doc_meta["ocr_branch"] = ocr_meta
        except Exception as exc:
            logger.warning("OCR branch failed; keeping rule parse: %s", exc)
        doc_meta["output_dir"] = str(out_dir)
        logger.info(
            "OpenDataLoader: %s -> %d image(s), page_count=%s, tables_repaired=%s",
            pdf_path.name, len(images), page_count, doc_meta.get("tables_repaired", 0),
        )
        return ExtractionResult(
            markdown=markdown,
            images=images,
            page_count=page_count,
            metadata=doc_meta,
            json_data=json_data or {},
        )

    def _candidate_paths(self, ref: str, out_dir: Path, stem: str) -> List[Path]:
        rel = unquote(ref).replace("\\", "/")
        name = rel.rstrip("/").split("/")[-1]
        candidates = [out_dir / rel, out_dir / name, out_dir / f"{stem}_images" / name]
        if self.image_dir:
            candidates.append(Path(self.image_dir) / name)
        return candidates

    def _extract_images(self, markdown: str, out_dir: Path, stem: str):
        """Load images referenced by the markdown and shorten the refs to file names.

        OpenDataLoader writes refs like `![alt](<stem>_images/imageFile1.png)`.
        This method keeps the original markdown image (alt + new ref) and returns
        the PIL images keyed by the new ref, which is the plain file name when
        it is unique inside the document.
        """
        if self.image_output == "off":
            return markdown, {}

        images: Dict[str, PILImage.Image] = {}
        source_by_key: Dict[str, Path] = {}

        def _repl(match: re.Match) -> str:
            alt = match.group(1)
            ref = match.group(2) or match.group(3) or ""
            if not ref or ref.startswith("data:"):
                return match.group(0)
            src = next((p for p in self._candidate_paths(ref, out_dir, stem) if p.is_file()), None)
            if src is None:
                logger.warning("Image %r referenced in markdown was not found on disk.", ref)
                return match.group(0)
            name = unquote(ref).replace("\\", "/").rstrip("/").split("/")[-1]
            key = name
            if key in source_by_key and source_by_key[key] != src:
                key = ref
            if key not in images:
                try:
                    with PILImage.open(src) as opened:
                        opened.load()
                        images[key] = opened.copy()
                    source_by_key[key] = src
                except Exception as exc:
                    logger.warning("Could not load image %s: %s", src, exc)
                    return match.group(0)
            if key == ref:
                return match.group(0)
            return f"![{alt}]({key})"

        new_markdown = _MD_IMAGE_RE.sub(_repl, markdown)
        return new_markdown, images
