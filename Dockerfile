# pdf_parser converter service — clone về chạy:
#   docker compose up --build
# rồi mở http://localhost:8000
#
# Image chứa: Python 3.11 + JRE 17 (OpenDataLoader là Java) + FastAPI.
# Không torch, không Marker, không Qwen — đường OpenDataLoader CPU thuần.

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    TEMP_DIR=/data/tmp \
    RESULTS_DIR=/data/results \
    PDF_PARSER_ENGINE=opendataloader

# JRE cho OpenDataLoader (bookworm default-jre-headless = Java 17).
# fonts-dejavu-core: render ảnh/caption không vỡ chữ tiếng Việt.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        default-jre-headless \
        fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài dependency trước, copy code sau: sửa code không phải cài lại pip.
COPY requirements-service.txt /app/requirements-service.txt
RUN pip install --no-cache-dir -r /app/requirements-service.txt

# Repo nằm ở /app/pdf_parser để `import pdf_parser.*` chạy với PYTHONPATH=/app.
# .dockerignore đã loại .git, tests, PDF mẫu, .env.
COPY . /app/pdf_parser

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data/tmp /data/results \
    && chown -R appuser:appuser /data /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "pdf_parser.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
