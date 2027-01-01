#!/usr/bin/env python3
"""Run the official opendataloader-bench when Java and the bench are present.

Usage:
    python3 tests/opendataloader_bench/run_bench.py \
        --bench-dir /path/to/opendataloader-bench \
        --pdf-dir /path/to/pdf/corpus \
        --out-dir /tmp/odl_bench_out

This script does not download anything and does not fabricate numbers.  If
Java is missing, or the bench checkout/command is missing, it prints a clear
status line and exits with code 2 so CI can see that the benchmark was NOT run.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=Path, default=None,
                    help="local checkout of the official opendataloader-bench repository")
    ap.add_argument("--pdf-dir", type=Path, default=None,
                    help="directory of PDFs to benchmark (optional for a smoke run)")
    ap.add_argument("--out-dir", type=Path, default=Path("bench_results"))
    ap.add_argument("--command", nargs="+", default=None,
                    help="override bench command; {pdf} and {out} placeholders are expanded")
    ap.add_argument("--status-file", type=Path, default=None)
    args = ap.parse_args()

    java = shutil.which("java")
    status = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "java_found": bool(java),
        "bench_dir": str(args.bench_dir) if args.bench_dir else None,
        "pdf_dir": str(args.pdf_dir) if args.pdf_dir else None,
        "ran": False,
        "reason": None,
        "command": None,
        "exit_code": None,
    }

    def finish(code: int) -> int:
        if args.status_file:
            args.status_file.parent.mkdir(parents=True, exist_ok=True)
            args.status_file.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(status, indent=2))
        return code

    if not java:
        status["reason"] = "JAVA_MISSING: java was not found on PATH; official opendataloader-bench was NOT run."
        return finish(2)

    cmd = None
    if args.command:
        cmd = [part.format(pdf=str(args.pdf_dir or ""), out=str(args.out_dir))
               for part in args.command]
    elif args.bench_dir:
        bench = args.bench_dir.resolve()
        candidates = [
            bench / "gradlew",
            bench / "mvnw",
            bench / "run.sh",
        ]
        if candidates[0].is_file():
            cmd = [str(candidates[0]), "run"]
        elif candidates[1].is_file():
            cmd = [str(candidates[1]), "-q", "exec:java"]
        elif candidates[2].is_file():
            cmd = [str(candidates[2])]
        else:
            status["reason"] = (
                "BENCH_ENTRYPOINT_MISSING: no gradlew/mvnw/run.sh in bench-dir; "
                "official opendataloader-bench was NOT run."
            )
            return finish(2)
    if not cmd:
        status["reason"] = (
            "BENCH_NOT_CONFIGURED: pass --bench-dir or --command; "
            "official opendataloader-bench was NOT run."
        )
        return finish(2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if args.pdf_dir:
        env["ODL_BENCH_PDF_DIR"] = str(args.pdf_dir)
    env["ODL_BENCH_OUT_DIR"] = str(args.out_dir)
    status["command"] = cmd
    try:
        proc = subprocess.run(cmd, cwd=str(args.bench_dir or Path.cwd()), env=env,
                              capture_output=True, text=True, timeout=3600)
    except Exception as exc:
        status["reason"] = f"BENCH_RUN_FAILED: {exc}"
        return finish(2)
    status["ran"] = True
    status["exit_code"] = proc.returncode
    (args.out_dir / "bench_stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
    (args.out_dir / "bench_stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
    status["reason"] = "BENCH_COMPLETED" if proc.returncode == 0 else "BENCH_NONZERO_EXIT"
    return finish(0 if proc.returncode == 0 else 1)


if __name__ == "__main__":
    raise SystemExit(main())
