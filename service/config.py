"""Environment-based configuration for the converter service."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _float_env(name: str, default: float, minimum: float = 0.1) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _cors_env(name: str, default: str = "*") -> List[str]:
    raw = os.environ.get(name, default).strip()
    if not raw:
        return []
    if raw == "*":
        return ["*"]
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class Settings:
    api_key: str = ""
    max_upload_bytes: int = 20 * 1024 * 1024
    max_pages: int = 50
    parse_timeout: float = 120.0
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    temp_dir: Path = field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "pdf_parser_service" / "tmp"
    )
    results_dir: Path = field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "pdf_parser_service" / "results"
    )

    @classmethod
    def from_env(cls) -> "Settings":
        base = Path(tempfile.gettempdir()) / "pdf_parser_service"
        return cls(
            api_key=os.environ.get("API_KEY", "").strip(),
            max_upload_bytes=_int_env("MAX_UPLOAD_BYTES", 20 * 1024 * 1024),
            max_pages=_int_env("MAX_PAGES", 50),
            parse_timeout=_float_env("PARSE_TIMEOUT_SECONDS", 120.0),
            cors_origins=_cors_env("CORS_ORIGINS", "*"),
            temp_dir=Path(os.environ.get("TEMP_DIR", str(base / "tmp"))),
            results_dir=Path(os.environ.get("RESULTS_DIR", str(base / "results"))),
        )
