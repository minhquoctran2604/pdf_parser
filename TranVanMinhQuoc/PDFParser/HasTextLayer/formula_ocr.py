"""Optional LaTeX formula recognition for image regions (DEFAULT OFF).

The round-2/round-3 trial in ``tests/latex_trial`` measured two small ONNX
models (PP-FormulaNet_plus-S and Pix2Text MFR 1.5).  This module wires the
same approach behind environment flags so the default parser behaviour does
not change and no model is downloaded:

* ``PDF_PARSER_LATEX_ENABLED`` - set to ``1``/``true``/``yes``/``on`` to turn
  recognition on.  Any other value or an unset variable keeps it off.
* ``PDF_PARSER_LATEX_MODEL`` - ``ppformulanet`` (default) or ``pix2text_mfr``.
* ``PDF_PARSER_LATEX_MODELS_DIR`` - directory that holds the local ONNX model
  folders.  Model weights are never bundled in this repository.

When the flag is off, or the local model files are missing, every function
returns the input markdown unchanged.
"""
from __future__ import annotations

import io
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

ENV_ENABLED = "PDF_PARSER_LATEX_ENABLED"
ENV_MODEL = "PDF_PARSER_LATEX_MODEL"
ENV_MODELS_DIR = "PDF_PARSER_LATEX_MODELS_DIR"
DEFAULT_MODEL = "ppformulanet"
MODELS = ("ppformulanet", "pix2text_mfr")
_TRUTHY = {"1", "true", "yes", "on"}


def is_enabled() -> bool:
    """True only when the environment flag explicitly turns recognition on."""
    return str(os.environ.get(ENV_ENABLED, "")).strip().lower() in _TRUTHY


def _default_models_dir() -> Path:
    raw = os.environ.get(ENV_MODELS_DIR)
    if raw:
        return Path(raw)
    # Common local layout: <workspace>/latex_models next to the repository.
    return Path(__file__).resolve().parents[5] / "latex_models"


def _load_ppformulanet(models_dir: Path, threads: int = 2) -> Callable[[Path], str]:
    folder = models_dir / "ppformulanet_plus_s_onnx"
    if not (folder / "encoder.onnx").is_file():
        raise FileNotFoundError(f"PP-FormulaNet ONNX files not found in {folder}")
    import sys

    sys.path.insert(0, str(folder))
    from inference_example import PPFormulaNetOnnx  # type: ignore

    model = PPFormulaNetOnnx(folder, num_threads=threads)
    return lambda path: model.predict(path)


def _load_pix2text(models_dir: Path, threads: int = 2) -> Callable[[Path], str]:
    folder = models_dir / "pix2text-mfr-1.5"
    needed = ("encoder_model.onnx", "decoder_model.onnx", "tokenizer.json", "config.json")
    if not all((folder / name).is_file() for name in needed):
        raise FileNotFoundError(f"Pix2Text MFR ONNX files not found in {folder}")
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    from tokenizers import Tokenizer

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    enc = ort.InferenceSession(str(folder / "encoder_model.onnx"), sess_options=so,
                               providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(folder / "decoder_model.onnx"), sess_options=so,
                               providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    start_id = int(cfg.get("decoder_start_token_id", 1))
    eos_id = int(cfg.get("eos_token_id", 2))

    def predict(path: Path, max_new_tokens: int = 256) -> str:
        im = Image.open(path).convert("RGB").resize((384, 384), Image.BICUBIC)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - 0.5) / 0.5
        pixel_values = x.transpose(2, 0, 1)[None].astype(np.float32)
        hidden = enc.run(None, {"pixel_values": pixel_values})[0]
        ids = [start_id]
        for _ in range(max_new_tokens):
            logits = dec.run(None, {
                "input_ids": np.array([ids], dtype=np.int64),
                "encoder_hidden_states": hidden,
            })[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt == eos_id:
                break
            ids.append(nxt)
        text = tok.decode(ids[1:], skip_special_tokens=True)
        return text.replace("<s>", "").replace("</s>", "").strip()

    return predict


def load_backend(model: Optional[str] = None, models_dir: Optional[str] = None,
                 threads: int = 2) -> Optional[Callable[[Path], str]]:
    """Load a local ONNX backend, or return None when files are missing."""
    name = (model or os.environ.get(ENV_MODEL) or DEFAULT_MODEL).strip().lower()
    if name not in MODELS:
        logger.warning("Unknown %s=%r; expected one of %s", ENV_MODEL, name, MODELS)
        return None
    folder = Path(models_dir) if models_dir else _default_models_dir()
    try:
        if name == "ppformulanet":
            return _load_ppformulanet(folder, threads)
        return _load_pix2text(folder, threads)
    except Exception as exc:
        logger.warning("LaTeX model %s not available: %s", name, exc)
        return None


def _wrap_latex(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if text.startswith("$") and text.endswith("$"):
        return text
    if text.startswith("$$") and text.endswith("$$"):
        return text
    return f"${text}$"


def annotate_formula_images(
    markdown: str,
    images: Dict[str, Any],
    backend: Optional[Callable[[Path], str]] = None,
    out_dir: Optional[str] = None,
) -> str:
    """Append recognized LaTeX after markdown image refs when enabled.

    Inactive by default.  ``backend`` is injectable for unit tests; without it
    the local ONNX model is loaded lazily from ``PDF_PARSER_LATEX_MODELS_DIR``.
    """
    if not markdown or not images or not is_enabled():
        return markdown
    if backend is None:
        backend = load_backend()
    if backend is None:
        return markdown
    import re
    from PIL import Image

    if not re.search(r"!\[[^\]]*\]\([^)]*\)", markdown):
        return markdown
    tmp_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="formula_ocr_"))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    latex_by_name: Dict[str, str] = {}
    for name, image in images.items():
        try:
            if isinstance(image, (str, Path)):
                path = Path(image)
            else:
                path = tmp_dir / f"{Path(name).stem}.png"
                if isinstance(image, Image.Image):
                    image.save(path)
                else:
                    continue
            raw = backend(path)
            latex = _wrap_latex(raw)
            if latex:
                latex_by_name[name] = latex
        except Exception as exc:
            logger.warning("Formula recognition failed for %s: %s", name, exc)
    if not latex_by_name:
        return markdown

    def repl(match: re.Match) -> str:
        ref = match.group(0)
        for name, latex in latex_by_name.items():
            if name in ref:
                return ref + "\n\n" + latex
        return ref

    return re.sub(r"!\[[^\]]*\]\([^)]*\)", repl, markdown)
