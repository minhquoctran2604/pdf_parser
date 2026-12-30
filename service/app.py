"""FastAPI application for the pdf_parser converter service."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import FastAPI, File, Header, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .engine import (
    EngineError,
    EngineTimeoutError,
    EngineUnavailableError,
    convert_with_opendataloader,
    count_pages,
)

logger = logging.getLogger("pdf_parser.service")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def _run_engine_in_daemon_thread(
    engine_func: Callable[[Path], Dict[str, Any]], pdf_path: Path, work_dir: Path
) -> "asyncio.Future[Dict[str, Any]]":
    """Run the blocking engine in a daemon thread; clean work_dir when it ends."""
    loop = asyncio.get_running_loop()
    future: "asyncio.Future[Dict[str, Any]]" = loop.create_future()

    def worker() -> None:
        try:
            result = engine_func(pdf_path)
        except BaseException as exc:  # forward all errors to the awaiting request
            try:
                loop.call_soon_threadsafe(future.set_exception, exc)
            except RuntimeError:
                pass
        else:
            try:
                loop.call_soon_threadsafe(future.set_result, result)
            except RuntimeError:
                pass
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    threading.Thread(target=worker, name="pdf-convert", daemon=True).start()
    return future


def _sanitize_filename(name: Optional[str]) -> str:
    base = Path(str(name or "upload.pdf")).name.strip() or "upload.pdf"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[:200]


def create_app(
    settings: Optional[Settings] = None,
    engine_func: Optional[Callable[[Path], Dict[str, Any]]] = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    if engine_func is None:
        timeout = settings.parse_timeout

        def engine_func(pdf_path: Path) -> Dict[str, Any]:  # type: ignore[misc]
            return convert_with_opendataloader(pdf_path, timeout=timeout, temp_dir=settings.temp_dir)

    app = FastAPI(title="pdf_parser converter", version="1.0.0")

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-API-Key"],
        )

    def check_api_key(x_api_key: Optional[str]) -> Optional[JSONResponse]:
        if not settings.api_key:
            return None
        if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
            return error_response(401, "unauthorized", "Missing or invalid X-API-Key header.")
        return None

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "engine": "opendataloader",
            "limits": {
                "max_upload_bytes": settings.max_upload_bytes,
                "max_pages": settings.max_pages,
                "parse_timeout_seconds": settings.parse_timeout,
            },
            "api_key_required": bool(settings.api_key),
        }

    @app.post("/convert")
    async def convert(
        file: UploadFile = File(...),
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> JSONResponse:
        auth_error = check_api_key(x_api_key)
        if auth_error is not None:
            return auth_error

        filename = _sanitize_filename(file.filename)
        data = bytearray()
        try:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > settings.max_upload_bytes:
                    return error_response(
                        413,
                        "file_too_large",
                        f"File is larger than the limit of {settings.max_upload_bytes} bytes.",
                    )
        finally:
            await file.close()

        if not data:
            return error_response(400, "invalid_pdf", "The uploaded file is empty.")
        if not bytes(data[:5]).startswith(b"%PDF-"):
            return error_response(
                400, "invalid_pdf", "The uploaded file is not a PDF (missing %PDF- header)."
            )

        settings.temp_dir.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="upload_", dir=str(settings.temp_dir)))
        pdf_path = work_dir / "input.pdf"
        keep_work_dir = False
        try:
            pdf_path.write_bytes(bytes(data))

            pages: Optional[int] = count_pages(pdf_path)
            if pages is not None and pages > settings.max_pages:
                return error_response(
                    422,
                    "too_many_pages",
                    f"PDF has {pages} pages; the limit is {settings.max_pages} pages.",
                )

            started = time.monotonic()
            try:
                result = await asyncio.wait_for(
                    _run_engine_in_daemon_thread(engine_func, pdf_path, work_dir),
                    timeout=settings.parse_timeout,
                )
            except asyncio.TimeoutError:
                keep_work_dir = True  # the worker removes it when the engine returns
                logger.warning("Parse timed out after %.2fs for %s", settings.parse_timeout, filename)
                return error_response(
                    504,
                    "parse_timeout",
                    f"PDF conversion timed out after {settings.parse_timeout} seconds.",
                )
            except EngineUnavailableError as exc:
                logger.warning("Engine unavailable: %s", exc)
                return error_response(503, "engine_unavailable", str(exc))
            except EngineTimeoutError as exc:
                return error_response(
                    504,
                    "parse_timeout",
                    f"PDF conversion timed out: {exc}" if str(exc) else "PDF conversion timed out.",
                )
            except EngineError as exc:
                logger.warning("Engine error: %s", exc)
                return error_response(502, "engine_error", str(exc))
            except Exception as exc:
                logger.exception("Unexpected engine error for %s", filename)
                return error_response(502, "engine_error", f"Engine failed: {type(exc).__name__}: {exc}")
            elapsed = round(time.monotonic() - started, 3)

            if not isinstance(result, dict):
                return error_response(502, "engine_error", "Engine returned an invalid result.")
            markdown = result.get("markdown")
            if not isinstance(markdown, str):
                return error_response(502, "engine_error", "Engine returned no markdown.")
            images = result.get("images")
            if not isinstance(images, list):
                images = []
            metadata: Dict[str, Any] = dict(result.get("metadata") or {})
            if not metadata.get("page_count") and pages:
                metadata["page_count"] = pages
            metadata["filename"] = filename
            metadata["engine"] = "opendataloader"
            metadata["processing_time_seconds"] = elapsed

            result_id = uuid.uuid4().hex
            try:
                settings.results_dir.mkdir(parents=True, exist_ok=True)
                (settings.results_dir / f"{result_id}.md").write_text(markdown, encoding="utf-8")
                (settings.results_dir / f"{result_id}.json").write_text(
                    json.dumps({"metadata": metadata, "images": [
                        {"name": img.get("name"), "mime_type": img.get("mime_type")}
                        for img in images if isinstance(img, dict)
                    ]}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                metadata["result_id"] = result_id
            except Exception as exc:
                logger.warning("Could not save result file: %s", exc)

            return JSONResponse(
                status_code=200,
                content={"markdown": markdown, "metadata": metadata, "images": images},
            )
        finally:
            if not keep_work_dir:
                shutil.rmtree(work_dir, ignore_errors=True)

    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return app


app = create_app()
