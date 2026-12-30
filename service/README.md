# Converter service (pdf_parser service MVP)

A small FastAPI service that converts one uploaded PDF to Markdown with the
default `opendataloader` engine plus the existing repair layer. It returns JSON
`{markdown, metadata, images[]}` and serves a minimal Vietnamese static frontend.

No GitHub push, no real secrets, and no DNS changes were made in this round.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status":"ok", ...}` plus limits and `api_key_required`. Public, no API key. |
| `POST` | `/convert` | Multipart upload field `file` (PDF). Returns `{markdown, metadata, images[]}`. |
| `GET` | `/` | Serves the static frontend (same-origin default). |

### API key

- If `API_KEY` is unset or empty, `/convert` is open (local development).
- If `API_KEY` is set, every `/convert` request must send the `X-API-Key` header.
  A missing or wrong key returns `401`.

### /convert response

```json
{
  "markdown": "# Title\n...",
  "metadata": {
    "filename": "input.pdf",
    "engine": "opendataloader",
    "processed_by": "opendataloader",
    "page_count": 3,
    "image_count": 1,
    "caption_model": null,
    "processing_time_seconds": 1.23,
    "result_id": "hex-id"
  },
  "images": [
    {"name": "image_1.png", "mime_type": "image/png", "data_base64": "..."}
  ]
}
```

The Markdown and a small JSON file are also saved in `RESULTS_DIR` as
`<result_id>.md` and `<result_id>.json`.

### Error format

All API errors return JSON:

```json
{"error": {"code": "invalid_pdf", "message": "The uploaded file is not a PDF (missing %PDF- header)."}}
```

| HTTP | `error.code` | When |
|---|---|---|
| 400 | `invalid_pdf` | Empty file or missing `%PDF-` magic bytes |
| 401 | `unauthorized` | `API_KEY` is set and `X-API-Key` is missing or wrong |
| 413 | `file_too_large` | Upload is larger than `MAX_UPLOAD_BYTES` |
| 422 | `too_many_pages` | PDF has more pages than `MAX_PAGES` |
| 502 | `engine_error` | Engine failed or returned invalid output |
| 503 | `engine_unavailable` | OpenDataLoader package or Java 11+ is missing |
| 504 | `parse_timeout` | Conversion exceeded `PARSE_TIMEOUT_SECONDS` |

## Environment variables

| Name | Default | Meaning |
|---|---|---|
| `API_KEY` | empty (open) | Required `X-API-Key` value when set. Do not commit a real key. |
| `MAX_UPLOAD_BYTES` | `20971520` (20 MiB) | Maximum upload size in bytes. |
| `MAX_PAGES` | `50` | Maximum number of PDF pages. |
| `PARSE_TIMEOUT_SECONDS` | `120` | Conversion timeout in seconds. On timeout the API returns 504. The JVM worker may keep running briefly; the outer request is closed. |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins, or `*`. No credentials are used. |
| `TEMP_DIR` | system temp `/pdf_parser_service/tmp` | Upload and engine temp folder. In Docker: `/data/tmp`. |
| `RESULTS_DIR` | system temp `/pdf_parser_service/results` | Saved `.md` / `.json` results. In Docker: `/data/results`. |

## Run locally without Docker

Needs Python 3.11+, Java 11+ on `PATH`, and:

```bash
pip install -r requirements-service.txt
```

From the **parent** folder of the `pdf_parser` repo (so `pdf_parser` is importable):

```bash
cd /path/to/parent
PYTHONPATH=. uvicorn pdf_parser.service.app:app --host 0.0.0.0 --port 8000
```

Example calls:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/convert \
  -H "X-API-Key: your-key-if-set" \
  -F "file=@sample.pdf"
```

Open <http://127.0.0.1:8000/> for the local static frontend.

## Run with Docker Compose (CPU)

The image uses Python 3.11 + JRE 17 (headless), installs only
`requirements-service.txt` (FastAPI, Uvicorn, python-multipart, Pillow,
`opendataloader-pdf`, PyMuPDF) and has no torch, marker, or Qwen.

```bash
cp .env.example .env      # edit placeholders; no real secrets in git
docker compose build
docker compose up -d
docker compose ps
curl http://127.0.0.1:8000/health
```

Stop with `docker compose down`. Named volumes `converter_tmp` and
`converter_results` keep temp files and results outside the container.
The container exposes port 8000 and has a `HEALTHCHECK` on `/health`.
Attach a reverse proxy or the container host's HTTPS route in front of port 8000.

## Static frontend

Source lives in `service/static/` (served by the backend at `/`) and the same
files are packaged separately in `converter-pages/` for Cloudflare Pages.
Only four files are needed: `index.html`, `config.js`, `app.js`, `styles.css`.

- `config.js` holds `window.CONVERTER_CONFIG = { apiBaseUrl: "" }`.
- Empty `apiBaseUrl` means same-origin (works when the backend serves the page).
- The page checks `/health` on load and clearly reports "chưa kết nối" when the
  backend is unreachable. Upload errors also show a clear Vietnamese message.
- The UI has an optional API key field; it sends `X-API-Key` only when filled.
  Do not put a real API key in `config.js`.

## Deploy path (later, not done in this round)

1. **Backend (container host):** deploy the Docker image / Compose stack to a
   container host (VPS, Fly.io, Render, Railway, etc.). Set `API_KEY` and
   `CORS_ORIGINS` in the host's environment or secret store. On the host, route
   a domain (for example an `api.` subdomain) to container port 8000 and enable
   HTTPS. No DNS changes were made now.
2. **Frontend (Cloudflare Pages):** create a Pages project and upload the
   `converter-pages/` folder (for example with `wrangler pages deploy
   converter-pages --project-name converter`, or by connecting a repo/folder).
   Target hostname planned for this project: `converter.mqt2604.pp.ua`.
3. **Connect them:** edit `converter-pages/config.js` and set
   `apiBaseUrl` to the public backend URL (for example
   `https://api.example.com`), then redeploy Pages. On the backend, set
   `CORS_ORIGINS=https://converter.mqt2604.pp.ua` (comma-separate extra origins).
   DNS and custom-domain attachment are left for the later deployment round.

## Tests

```bash
# From the repo, run all tests (service tests use TestClient + mock engine, no Java):
python3 -m pytest tests -q
```

`tests/test_service_api.py` covers `/health`, successful `/convert`, bad magic
bytes, empty file, oversize upload, page limit, API key on/off, engine error,
engine unavailable, engine timeout, configurable CORS, env settings, and the
served static page.

## Limits and notes

- One PDF per `/convert` request. Scanned PDFs use the same local engine and are
  not OCR'd. Hybrid AI mode is not enabled in this MVP.
- Vector figures and complex tables keep the same limits as local OpenDataLoader
  (PyMuPDF table fallback is enabled by default in the pipeline).
- Timeout uses an outer request timeout plus the OpenDataLoader `timeout` option.
  A Python thread running the JVM cannot be killed safely, so it may finish in
  the background after a 504. Set `PARSE_TIMEOUT_SECONDS` with this in mind.
- Images are returned inline as base64 PNG in the JSON. Large PDFs with many
  images can produce large responses; lower `MAX_UPLOAD_BYTES` / `MAX_PAGES` if
  needed.
- `API_KEY` is a single shared key for this MVP. No user accounts or rate limits.
