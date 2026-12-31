"""Run one offline LaTeX recognition model on the trial formula set (CPU only).

Usage: python run_trial.py --model ppformulanet|pix2text_mfr|pix2text_mfd
                           --models-dir <dir>   (default: ../../../latex_models)
                           --out results/<model>.json

The models are loaded from local ONNX files only; no network call is made.
"""
from __future__ import annotations

import argparse
import json
import re
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
SET = json.loads((HERE / "formula_set.json").read_text(encoding="utf-8"))
IMAGES = HERE / "images_typeset"
LITERAL = HERE / "images"          # crops of the case_h PDF (literal LaTeX text)
REPEATS = 3


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# --------------------------------------------------------------------------- #
# PP-FormulaNet_plus-S ONNX
# --------------------------------------------------------------------------- #
def load_ppformulanet(models_dir: Path, threads: int = 2):
    sys.path.insert(0, str(models_dir / "ppformulanet_plus_s_onnx"))
    from inference_example import PPFormulaNetOnnx  # official exporter example

    return PPFormulaNetOnnx(models_dir / "ppformulanet_plus_s_onnx", num_threads=threads)


# --------------------------------------------------------------------------- #
# Pix2Text MFR 1.5 ONNX (TrOCR / DeiT encoder + decoder, run directly)
# --------------------------------------------------------------------------- #
class Pix2TextMFR:
    def __init__(self, models_dir: Path, threads: int = 2):
        d = models_dir / "pix2text-mfr-1.5"
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.enc = ort.InferenceSession(str(d / "encoder_model.onnx"), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(d / "decoder_model.onnx"), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.start_id = int(cfg.get("decoder_start_token_id", 1))
        self.eos_id = int(cfg.get("eos_token_id", 2))

    def preprocess(self, path: Path) -> np.ndarray:
        im = Image.open(path).convert("RGB").resize((384, 384), Image.BICUBIC)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return x.transpose(2, 0, 1)[None].astype(np.float32)

    def predict(self, path: Path, max_new_tokens: int = 256) -> str:
        hidden = self.enc.run(None, {"pixel_values": self.preprocess(path)})[0]
        ids = [self.start_id]
        for _ in range(max_new_tokens):
            logits = self.dec.run(None, {
                "input_ids": np.array([ids], dtype=np.int64),
                "encoder_hidden_states": hidden,
            })[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt == self.eos_id:
                break
            ids.append(nxt)
        text = self.tok.decode(ids[1:], skip_special_tokens=True)
        return text.replace("<s>", "").replace("</s>", "").strip()


# --------------------------------------------------------------------------- #
# Pix2Text MFD 1.5 ONNX (YOLO-style detector, run directly)
# --------------------------------------------------------------------------- #
class Pix2TextMFD:
    def __init__(self, models_dir: Path, threads: int = 2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(models_dir / "pix2text-mfd-1.5" / "pix2text-mfd-1.5.onnx"),
            sess_options=so, providers=["CPUExecutionProvider"])

    def detect(self, path: Path, thr: float = 0.35, iou: float = 0.4):
        im = Image.open(path).convert("RGB")
        w0, h0 = im.size
        w = 768
        scale = w / w0
        h = max(32, int(round(h0 * scale / 32) * 32))
        x = np.asarray(im.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
        out = self.sess.run(None, {"images": x.transpose(2, 0, 1)[None]})[0][0]
        boxes = []
        off = 0
        for st in (8, 16, 32):
            nh, nw = h // st, w // st
            n = nh * nw
            sc = np.maximum(out[4][off:off + n], out[5][off:off + n])
            for k in np.where(sc > thr)[0]:
                gy, gx = divmod(int(k), nw)
                cx, cy = (gx + 0.5) * st, (gy + 0.5) * st
                bw, bh = float(out[2][off + k]), float(out[3][off + k])
                boxes.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, float(sc[k])))
            off += n
        boxes.sort(key=lambda b: -b[4])
        keep = []
        for b in boxes:
            if all(_iou(b, k) <= iou for k in keep):
                keep.append(b)
        return [[round(v / scale, 1) for v in b[:4]] + [round(b[4], 3)] for b in keep], (w0, h0)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ppformulanet", "pix2text_mfr", "pix2text_mfd"])
    ap.add_argument("--models-dir", type=Path, default=HERE.parents[3] / "latex_models")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    models_dir = args.models_dir.resolve()

    results = {"model": args.model, "models_dir": str(models_dir), "threads": args.threads,
               "onnxruntime": ort.__version__, "items": [], "detection": []}
    t0 = time.perf_counter()
    if args.model == "ppformulanet":
        model = load_ppformulanet(models_dir, args.threads)
        predict = model.predict
    elif args.model == "pix2text_mfr":
        model = Pix2TextMFR(models_dir, args.threads)
        predict = model.predict
    else:
        model = Pix2TextMFD(models_dir, args.threads)
        predict = None
    results["load_time_s"] = round(time.perf_counter() - t0, 3)
    if predict is not None:
        # warm-up (excluded from timing)
        dummy = IMAGES / "case_h_01.png"
        try:
            predict(dummy)
        except Exception as exc:
            results["error"] = f"{type(exc).__name__}: {exc}"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(results["error"])
            return
    results["rss_after_load_mb"] = round(peak_rss_mb(), 1)

    for item in SET["items"]:
        path = IMAGES / f"{item['id']}.png"
        if not path.exists():
            continue
        rec = {"id": item["id"], "kind": item["kind"], "source": item["source"],
               "latex_gt": item["latex_gt"], "image": f"images_typeset/{path.name}"}
        if predict is not None:
            times = []
            out = ""
            err = None
            for _ in range(REPEATS):
                t = time.perf_counter()
                try:
                    out = predict(path)
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                times.append(time.perf_counter() - t)
            rec.update({"output": out, "time_s": round(statistics.median(times), 3),
                        "time_all_s": [round(v, 3) for v in times], "error": err})
        results["items"].append(rec)

    # literal-LaTeX-text crops made from the case_h PDF (separate group)
    if predict is not None:
        for item in SET["items"]:
            if item["source"] != "case_h_latex":
                continue
            path = LITERAL / item["image"]
            t = time.perf_counter()
            try:
                out = predict(path)
                err = None
            except Exception as exc:
                out, err = "", f"{type(exc).__name__}: {exc}"
            dt = time.perf_counter() - t
            results.setdefault("literal_crops", []).append({
                "id": item["id"], "latex_gt": item["latex_gt"],
                "image": f"images/{item['image']}", "output": out,
                "time_s": round(dt, 3), "error": err})

    if args.model == "pix2text_mfd":
        targets = [("page_case_h.png", "page", 5)]
        for p in sorted(IMAGES.glob("sentence_*.png")):
            targets.append((p.name, "sentence", 1))
        for name, kind, expected in targets:
            times = []
            boxes = []
            for _ in range(REPEATS):
                t = time.perf_counter()
                boxes, size = model.detect(IMAGES / name)
                times.append(time.perf_counter() - t)
            results["detection"].append({
                "image": f"images_typeset/{name}", "kind": kind, "expected": expected,
                "detected": len(boxes), "boxes": boxes, "image_size": size,
                "time_s": round(statistics.median(times), 3)})

    results["rss_peak_mb"] = round(peak_rss_mb(), 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.model}: {len(results['items'])} items, peak RSS {results['rss_peak_mb']} MB")


if __name__ == "__main__":
    main()
