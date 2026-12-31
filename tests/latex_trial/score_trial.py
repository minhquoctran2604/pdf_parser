"""Score the LaTeX model trial: normalized edit distance + KaTeX validity.

Reads results/<model>.json, validates every raw model output with KaTeX
(node katex_check.js), writes results/trial_summary.json and prints a table.

Normalization for NED (applied to both GT and output, so only real content
differences count): remove all whitespace and "$", map \\dfrac/\\tfrac to
\\frac, drop \\left \\right \\! \\, \\; \\quad \\qquad \\displaystyle
\\textstyle \\limits.  KaTeX validity uses the RAW model output.
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
from difflib import SequenceMatcher  # noqa: F401  (kept for readers)
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
MODELS = ["ppformulanet", "pix2text_mfr"]

DROP = [r"\\left", r"\\right", r"\\!", r"\\,", r"\\;", r"\\quad", r"\\qquad",
        r"\\displaystyle", r"\\textstyle", r"\\limits", r"\$"]


def normalize(tex: str) -> str:
    s = tex or ""
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    for pat in DROP:
        s = s.replace(pat.replace("\\", "\\"), "") if False else re.sub(pat, "", s)
    s = re.sub(r"\s+", "", s)
    return s


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def ned(pred: str, gt: str) -> float:
    a, b = normalize(pred), normalize(gt)
    if not a and not b:
        return 0.0
    return round(levenshtein(a, b) / max(len(a), len(b)), 4)


def katex_check(expressions):
    src = RES / "_katex_in.json"
    dst = RES / "_katex_out.json"
    src.write_text(json.dumps(expressions, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(["node", str(HERE / "katex_check.js"), str(src), str(dst)],
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"katex_check failed: {proc.stderr[-500:]}")
    return json.loads(dst.read_text(encoding="utf-8"))


def main() -> None:
    summary = {"normalization": "no whitespace/$, \\dfrac/\\tfrac->\\frac, drop \\left \\right \\! \\, \\; \\quad \\qquad \\displaystyle \\textstyle \\limits",
               "katex": "KaTeX 0.19.6 via node katex.renderToString(throwOnError:true) on RAW output",
               "models": {}}
    for model in MODELS:
        data = json.loads((RES / f"{model}.json").read_text(encoding="utf-8"))
        items = data["items"]
        outs = [it["output"] for it in items]
        lit = data.get("literal_crops", [])
        outs_ext = outs + [x["output"] for x in lit]
        kres = katex_check(outs_ext)
        kval = [k["valid"] for k in kres]
        kerr = [k["error"] for k in kres]
        for it, valid, err in zip(items, kval, kerr):
            it["normalized_gt"] = normalize(it["latex_gt"])
            it["normalized_output"] = normalize(it["output"])
            it["ned"] = ned(it["output"], it["latex_gt"])
            it["exact_after_norm"] = it["normalized_output"] == it["normalized_gt"]
            it["katex_valid"] = valid
            it["katex_error"] = err
        for x, valid, err in zip(lit, kval[len(items):], kerr[len(items):]):
            x["ned"] = ned(x["output"], x["latex_gt"])
            x["katex_valid"] = valid
            x["katex_error"] = err
        times = [it["time_s"] for it in items]
        n = len(items)
        valid_n = sum(kval[:n])
        exact = sum(1 for it in items if it["exact_after_norm"])
        per_kind = {}
        for kind in ("display", "inline"):
            sub = [it for it in items if it["kind"] == kind]
            per_kind[kind] = {
                "n": len(sub),
                "mean_ned": round(statistics.mean(it["ned"] for it in sub), 4),
                "mean_time_s": round(statistics.mean(it["time_s"] for it in sub), 3),
                "katex_valid": sum(1 for it in sub if it["katex_valid"]),
            }
        worst = sorted(items, key=lambda it: -it["ned"])[:3]
        summary["models"][model] = {
            "load_time_s": data["load_time_s"],
            "rss_after_load_mb": data["rss_after_load_mb"],
            "rss_peak_mb": data["rss_peak_mb"],
            "n": n,
            "mean_time_s": round(statistics.mean(times), 3),
            "median_time_s": round(statistics.median(times), 3),
            "min_time_s": min(times), "max_time_s": max(times),
            "mean_ned": round(statistics.mean(it["ned"] for it in items), 4),
            "median_ned": round(statistics.median(it["ned"] for it in items), 4),
            "exact_after_norm": exact,
            "katex_valid": valid_n, "katex_total": n,
            "katex_valid_pct": round(100.0 * valid_n / n, 1),
            "per_kind": per_kind,
            "worst3": [{"id": it["id"], "ned": it["ned"], "gt": it["latex_gt"],
                        "output": it["output"], "katex_valid": it["katex_valid"],
                        "katex_error": it["katex_error"]} for it in worst],
            "literal_crops": [{"id": x["id"], "ned": x["ned"],
                               "katex_valid": x["katex_valid"], "output": x["output"]}
                              for x in lit],
        }
        (RES / f"{model}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        # write KaTeX results per model
        (RES / f"{model}_katex.json").write_text(json.dumps(kres, ensure_ascii=False, indent=2), encoding="utf-8")
        (RES / "_katex_in.json").unlink(missing_ok=True)
        (RES / "_katex_out.json").unlink(missing_ok=True)

    # MFD detection summary
    mfd = json.loads((RES / "pix2text_mfd.json").read_text(encoding="utf-8"))
    det = mfd["detection"]
    summary["pix2text_mfd"] = {
        "rss_after_load_mb": mfd["rss_after_load_mb"],
        "rss_peak_mb": mfd["rss_peak_mb"],
        "load_time_s": mfd["load_time_s"],
        "targets": [{"image": d["image"].split("/")[-1], "kind": d["kind"],
                     "expected": d["expected"], "detected": d["detected"],
                     "time_s": d["time_s"], "image_size": d["image_size"]} for d in det],
        "mean_time_s": round(statistics.mean(d["time_s"] for d in det), 3),
        "note": "boxes decoded with a standalone YOLO-style decoder (strides 8/16/32, score=max(class rows), NMS IoU 0.4); duplicates remain because pix2text's own postprocess (cnstd/cnocr) could not be imported here",
    }
    (RES / "trial_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for model, s in summary["models"].items():
        print(f"== {model}: n={s['n']} mean_t={s['mean_time_s']}s median_t={s['median_time_s']}s "
              f"mean_ned={s['mean_ned']} exact={s['exact_after_norm']}/{s['n']} "
              f"katex={s['katex_valid']}/{s['katex_total']} ({s['katex_valid_pct']}%) peak_rss={s['rss_peak_mb']}MB")
        print("   per_kind", s["per_kind"])
        for w in s["worst3"]:
            print("   worst", w["id"], w["ned"], "katex", w["katex_valid"], "|", w["output"][:80])
    print("== mfd", summary["pix2text_mfd"]["targets"])
    print("== mfd mean_t", summary["pix2text_mfd"]["mean_time_s"], "peak_rss", summary["pix2text_mfd"]["rss_peak_mb"])


if __name__ == "__main__":
    main()
