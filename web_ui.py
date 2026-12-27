"""Tiny zero-dependency web UI for pdf_parser.

Run from the parent directory of `pdf_parser` (so imports work):
    cd ~/Documents
    pdf_parser/.venv/bin/python pdf_parser/web_ui.py
Then open http://localhost:8501

Uses only Python stdlib + the existing PDFParser engine.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from pdf_parser.TranVanMinhQuoc.PDFParser.HasTextLayer.pdf_parser import PDFParser  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("pdf_parser.web_ui")

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
UPLOAD_DIR = ROOT / "web_ui_uploads"


def new_job() -> str:
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "queued", "message": "", "result": None, "error": None}
    return job_id


def update_job(job_id: str, **fields: Any) -> None:
    with JOBS_LOCK:
        JOBS[job_id].update(fields)


def start_parse(job_id: str, pdf_path: str, engine: str) -> None:
    def worker() -> None:
        try:
            update_job(job_id, status="running", message=f"Parsing {Path(pdf_path).name} ({engine})...")
            parser = PDFParser(engine=engine)
            doc = parser.parse(pdf_path)
            if doc is None:
                update_job(job_id, status="error", error="Parser returned no output.")
                return
            out_path = UPLOAD_DIR / f"{job_id}_result.md"
            out_path.write_text(doc.enriched_markdown, encoding="utf-8")
            update_job(
                job_id,
                status="done",
                message=f"Done: {Path(pdf_path).name}",
                result={
                    "markdown": doc.enriched_markdown,
                    "download": f"/api/download/{job_id}",
                    "metadata": doc.metadata,
                },
            )
        except Exception as exc:
            logger.exception("Parse failed for job %s", job_id)
            update_job(job_id, status="error", error=f"{type(exc).__name__}: {exc}")

    threading.Thread(target=worker, daemon=True).start()


def start_folder_parse(job_id: str, folder: str, engine: str) -> None:
    def worker() -> None:
        try:
            folder_path = Path(folder).expanduser()
            if not folder_path.is_dir():
                update_job(job_id, status="error", error=f"Folder not found: {folder}")
                return
            pdfs = sorted(folder_path.rglob("*.pdf"))
            if not pdfs:
                update_job(job_id, status="error", error=f"No PDF files in: {folder}")
                return
            update_job(job_id, status="running", message=f"Parsing {len(pdfs)} PDF(s) ({engine})...")
            parser = PDFParser(engine=engine)
            results = parser.parse_many([str(p) for p in pdfs])
            outputs = []
            for p in pdfs:
                doc = results.get(str(p))
                if doc and doc.enriched_markdown:
                    out = p.with_name(f"{p.stem}_parser_output.md")
                    out.write_text(doc.enriched_markdown, encoding="utf-8")
                    outputs.append({"file": p.name, "output": str(out), "pages": doc.metadata.get("page_count")})
            summary = "\n\n".join(
                f"## {o['file']}\n\nSaved: `{o['output']}` (pages={o['pages']})" for o in outputs
            )
            update_job(
                job_id,
                status="done",
                message=f"Parsed {len(outputs)}/{len(pdfs)} PDF(s)",
                result={"markdown": summary, "download": None, "metadata": {"files": len(outputs), "engine": engine}},
            )
        except Exception as exc:
            logger.exception("Folder parse failed for job %s", job_id)
            update_job(job_id, status="error", error=f"{type(exc).__name__}: {exc}")

    threading.Thread(target=worker, daemon=True).start()


HTML = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>pdf_parser</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c1f24;--muted:#666;--line:#e2e5ea;--accent:#2563eb;--ok:#16a34a;--err:#dc2626}
@media(prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1d2229;--fg:#e8eaed;--muted:#9aa3af;--line:#333a44;--accent:#60a5fa;--ok:#4ade80;--err:#f87171}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:24px 16px 48px}h1{margin:0 0 4px;font-size:22px}sub{color:var(--muted);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin-top:16px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end}label{display:block;font-weight:600;font-size:13px;margin-bottom:6px}
input[type=text],select,input[type=file]{width:100%;padding:9px 10px;border:1px solid var(--line);border-radius:7px;background:var(--bg);color:var(--fg);font:inherit}
.grow{flex:1 1 260px}button{padding:10px 18px;border:0;border-radius:7px;background:var(--accent);color:#fff;font-weight:600;cursor:pointer}
button:disabled{opacity:.55;cursor:not-allowed}.status{margin-top:12px;font-size:13px;color:var(--muted)}
.status.err{color:var(--err)}.status.ok{color:var(--ok)}
pre{white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:14px;max-height:65vh;overflow:auto;font:13px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace}
a.btn{display:inline-block;margin-top:10px;padding:8px 14px;border:1px solid var(--line);border-radius:7px;color:var(--accent);text-decoration:none;font-weight:600}
.hidden{display:none}
</style>
</head>
<body>
<div class="wrap">
<h1>pdf_parser <sub>web UI</sub></h1>
<div class="card">
  <div class="row">
    <div class="grow"><label for="file">File PDF</label><input id="file" type="file" accept=".pdf"></div>
    <div style="width:180px"><label for="engine">Engine</label>
      <select id="engine"><option value="opendataloader">opendataloader</option><option value="marker">marker</option></select>
    </div>
    <button id="run">Parse</button>
  </div>
  <div class="row" style="margin-top:14px">
    <div class="grow"><label for="folder">Hoặc thư mục PDF (chạy hàng loạt)</label>
      <input id="folder" type="text" placeholder="/home/mqt2604/Documents/pdfs"></div>
    <button id="runFolder">Parse folder</button>
  </div>
  <div id="status" class="status"></div>
</div>
<div id="outCard" class="card hidden">
  <div class="row"><strong>Kết quả</strong><span id="meta" class="status"></span></div>
  <pre id="out"></pre>
  <a id="download" class="btn hidden" href="#">Tải .md</a>
</div>
</div>
<script>
const $ = id => document.getElementById(id);
function setStatus(text, cls=''){ const s=$('status'); s.textContent=text; s.className='status '+cls; }
async function poll(id){
  for(let i=0;i<3600;i++){
    const r = await fetch('/api/status/'+id);
    const j = await r.json();
    if(j.status==='running'||j.status==='queued'){ setStatus(j.message||'Đang chạy...'); }
    else if(j.status==='error'){ setStatus(j.error,'err'); $('run').disabled=false; $('runFolder').disabled=false; return; }
    else {
      setStatus(j.message,'ok'); $('run').disabled=false; $('runFolder').disabled=false;
      $('outCard').classList.remove('hidden'); $('out').textContent=j.result.markdown;
      $('meta').textContent=JSON.stringify(j.result.metadata);
      const d=$('download'); if(j.result.download){ d.href=j.result.download; d.classList.remove('hidden'); }
      else d.classList.add('hidden');
      return;
    }
    await new Promise(r=>setTimeout(r,500));
  }
  setStatus('Timeout','err');
}
$('run').onclick = async () => {
  const f=$('file').files[0]; if(!f){ setStatus('Chọn một file PDF trước.','err'); return; }
  $('run').disabled=true; setStatus('Đang tải lên...');
  const r = await fetch('/api/parse?engine='+encodeURIComponent($('engine').value), {method:'POST', body:f});
  const j = await r.json(); if(!r.ok){ setStatus(j.error,'err'); $('run').disabled=false; return; }
  poll(j.id);
};
$('runFolder').onclick = async () => {
  const folder=$('folder').value.trim(); if(!folder){ setStatus('Nhập đường dẫn thư mục.','err'); return; }
  $('runFolder').disabled=true; setStatus('Đang bắt đầu...');
  const r = await fetch('/api/folder', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({folder, engine:$('engine').value})});
  const j = await r.json(); if(!r.ok){ setStatus(j.error,'err'); $('runFolder').disabled=false; return; }
  poll(j.id);
};
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), fmt % args)

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8",
              extra_headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path.startswith("/api/status/"):
            job_id = path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            self._json(200, job or {"status": "error", "error": "Unknown job"})
        elif path.startswith("/api/download/"):
            job_id = path.rsplit("/", 1)[-1]
            out = UPLOAD_DIR / f"{job_id}_result.md"
            if not out.is_file():
                self._json(404, {"error": "No output for this job"})
                return
            self._send(
                200,
                out.read_bytes(),
                "text/markdown; charset=utf-8",
                {"Content-Disposition": f'attachment; filename="{job_id}.md"'},
            )
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if path == "/api/parse":
            engine = (parse_qs(urlparse(self.path).query).get("engine") or ["opendataloader"])[0]
            if engine not in PDFParser.ENGINES:
                self._json(400, {"error": f"Unknown engine: {engine}"})
                return
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            job_id = new_job()
            pdf_path = UPLOAD_DIR / f"{job_id}.pdf"
            pdf_path.write_bytes(body)
            start_parse(job_id, str(pdf_path), engine)
            self._json(200, {"id": job_id})
        elif path == "/api/folder":
            try:
                data = json.loads(body.decode("utf-8"))
                folder, engine = data.get("folder", ""), data.get("engine", "opendataloader")
                if engine not in PDFParser.ENGINES:
                    raise ValueError(f"Unknown engine: {engine}")
                if not folder:
                    raise ValueError("Missing folder")
            except Exception as exc:
                self._json(400, {"error": str(exc)})
                return
            job_id = new_job()
            start_folder_parse(job_id, folder, engine)
            self._json(200, {"id": job_id})
        else:
            self._json(404, {"error": "Not found"})


def main() -> None:
    ap = argparse.ArgumentParser(description="Simple web UI for pdf_parser")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8501)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Web UI: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
