"""API tests for the converter service using a mocked engine (no Java)."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import pdf_parser.service.app as service_app
from pdf_parser.service.app import create_app
from pdf_parser.service.config import Settings
from pdf_parser.service.engine import EngineError, EngineUnavailableError


PDF_BYTES = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        api_key="",
        max_upload_bytes=1024 * 1024,
        max_pages=10,
        parse_timeout=5.0,
        cors_origins=["*"],
        temp_dir=tmp_path / "tmp",
        results_dir=tmp_path / "results",
    )
    values.update(overrides)
    return Settings(**values)


def make_client(tmp_path: Path, engine_func=None, **overrides):
    settings = make_settings(tmp_path, **overrides)
    app = create_app(settings=settings, engine_func=engine_func)
    return TestClient(app), settings


def ok_engine(markdown="# Xin chào\n\nNội dung"):
    calls = []

    def _engine(pdf_path: Path):
        calls.append(pdf_path)
        return {
            "markdown": markdown,
            "metadata": {"page_count": 2, "processed_by": "opendataloader"},
            "images": [{"name": "image_1.png", "mime_type": "image/png", "data_base64": "AAAA"}],
        }

    return _engine, calls


def test_health(tmp_path):
    client, _ = make_client(tmp_path)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["engine"] == "opendataloader"
    assert body["api_key_required"] is False
    assert body["limits"]["max_upload_bytes"] == 1024 * 1024


def test_convert_success_with_mock_engine(tmp_path):
    engine, calls = ok_engine()
    client, settings = make_client(tmp_path, engine)
    res = client.post("/convert", files={"file": ("Bao cao.pdf", PDF_BYTES, "application/pdf")})
    assert res.status_code == 200
    body = res.json()
    assert body["markdown"].startswith("# Xin chào")
    assert body["metadata"]["filename"] == "Bao cao.pdf"
    assert body["metadata"]["engine"] == "opendataloader"
    assert body["metadata"]["page_count"] == 2
    assert body["images"] == [{"name": "image_1.png", "mime_type": "image/png", "data_base64": "AAAA"}]
    assert len(calls) == 1 and calls[0].name == "input.pdf"
    result_id = body["metadata"]["result_id"]
    assert (settings.results_dir / f"{result_id}.md").read_text(encoding="utf-8").startswith("# Xin chào")


def test_bad_magic_bytes_returns_400(tmp_path):
    engine, calls = ok_engine()
    client, _ = make_client(tmp_path, engine)
    res = client.post("/convert", files={"file": ("fake.pdf", b"not a pdf at all", "application/pdf")})
    assert res.status_code == 400
    body = res.json()
    assert body["error"]["code"] == "invalid_pdf"
    assert "PDF" in body["error"]["message"]
    assert calls == []


def test_empty_file_returns_400(tmp_path):
    engine, calls = ok_engine()
    client, _ = make_client(tmp_path, engine)
    res = client.post("/convert", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_pdf"
    assert calls == []


def test_oversize_upload_returns_413(tmp_path):
    engine, calls = ok_engine()
    client, _ = make_client(tmp_path, engine, max_upload_bytes=32)
    res = client.post("/convert", files={"file": ("big.pdf", PDF_BYTES + b"x" * 64, "application/pdf")})
    assert res.status_code == 413
    body = res.json()
    assert body["error"]["code"] == "file_too_large"
    assert "32" in body["error"]["message"]
    assert calls == []


def test_too_many_pages_returns_422(tmp_path, monkeypatch):
    engine, calls = ok_engine()
    monkeypatch.setattr(service_app, "count_pages", lambda path: 99)
    client, _ = make_client(tmp_path, engine, max_pages=10)
    res = client.post("/convert", files={"file": ("long.pdf", PDF_BYTES, "application/pdf")})
    assert res.status_code == 422
    body = res.json()
    assert body["error"]["code"] == "too_many_pages"
    assert "99" in body["error"]["message"] and "10" in body["error"]["message"]
    assert calls == []


def test_api_key_disabled_allows_missing_header(tmp_path):
    engine, _ = ok_engine()
    client, _ = make_client(tmp_path, engine, api_key="")
    res = client.post("/convert", files={"file": ("a.pdf", PDF_BYTES, "application/pdf")})
    assert res.status_code == 200


def test_api_key_enabled_rejects_and_accepts(tmp_path):
    engine, calls = ok_engine()
    client, _ = make_client(tmp_path, engine, api_key="secret-test-key")
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["api_key_required"] is True

    missing = client.post("/convert", files={"file": ("a.pdf", PDF_BYTES, "application/pdf")})
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "unauthorized"

    wrong = client.post(
        "/convert",
        headers={"X-API-Key": "wrong"},
        files={"file": ("a.pdf", PDF_BYTES, "application/pdf")},
    )
    assert wrong.status_code == 401
    assert calls == []

    good = client.post(
        "/convert",
        headers={"X-API-Key": "secret-test-key"},
        files={"file": ("a.pdf", PDF_BYTES, "application/pdf")},
    )
    assert good.status_code == 200
    assert len(calls) == 1


def test_engine_error_returns_502(tmp_path):
    def broken_engine(pdf_path: Path):
        raise EngineError("converter crashed")

    client, _ = make_client(tmp_path, broken_engine)
    res = client.post("/convert", files={"file": ("a.pdf", PDF_BYTES, "application/pdf")})
    assert res.status_code == 502
    body = res.json()
    assert body["error"]["code"] == "engine_error"
    assert "converter crashed" in body["error"]["message"]


def test_engine_unavailable_returns_503(tmp_path):
    def unavailable_engine(pdf_path: Path):
        raise EngineUnavailableError("Java 11+ was not found")

    client, _ = make_client(tmp_path, unavailable_engine)
    res = client.post("/convert", files={"file": ("a.pdf", PDF_BYTES, "application/pdf")})
    assert res.status_code == 503
    body = res.json()
    assert body["error"]["code"] == "engine_unavailable"
    assert "Java" in body["error"]["message"]


def test_engine_exception_returns_502(tmp_path):
    def crashing_engine(pdf_path: Path):
        raise RuntimeError("boom")

    client, _ = make_client(tmp_path, crashing_engine)
    res = client.post("/convert", files={"file": ("a.pdf", PDF_BYTES, "application/pdf")})
    assert res.status_code == 502
    assert res.json()["error"]["code"] == "engine_error"
    assert "boom" in res.json()["error"]["message"]


def test_engine_timeout_returns_504(tmp_path):
    def slow_engine(pdf_path: Path):
        time.sleep(0.5)
        return {"markdown": "late", "metadata": {}, "images": []}

    client, _ = make_client(tmp_path, slow_engine, parse_timeout=0.05)
    started = time.monotonic()
    res = client.post("/convert", files={"file": ("a.pdf", PDF_BYTES, "application/pdf")})
    elapsed = time.monotonic() - started
    assert res.status_code == 504
    body = res.json()
    assert body["error"]["code"] == "parse_timeout"
    assert "timed out" in body["error"]["message"].lower()
    assert elapsed < 0.45


def test_cors_allows_configured_frontend_origin(tmp_path):
    engine, _ = ok_engine()
    client, _ = make_client(tmp_path, engine, cors_origins=["https://converter.example"])
    res = client.options(
        "/convert",
        headers={
            "Origin": "https://converter.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "https://converter.example"


def test_health_reports_env_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "env-key")
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "12345")
    monkeypatch.setenv("MAX_PAGES", "7")
    monkeypatch.setenv("PARSE_TIMEOUT_SECONDS", "9.5")
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example, https://b.example")
    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "t"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "r"))
    settings = Settings.from_env()
    assert settings.api_key == "env-key"
    assert settings.max_upload_bytes == 12345
    assert settings.max_pages == 7
    assert settings.parse_timeout == 9.5
    assert settings.cors_origins == ["https://a.example", "https://b.example"]
    engine, _ = ok_engine()
    client = TestClient(create_app(settings=settings, engine_func=engine))
    body = client.get("/health").json()
    assert body["api_key_required"] is True
    assert body["limits"] == {
        "max_upload_bytes": 12345,
        "max_pages": 7,
        "parse_timeout_seconds": 9.5,
    }


def test_static_frontend_is_served(tmp_path):
    client, _ = make_client(tmp_path)
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "Chuyển PDF sang Markdown" in res.text
    assert client.get("/config.js").status_code == 200
