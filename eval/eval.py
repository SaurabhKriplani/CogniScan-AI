"""
CogniScan AI Evaluation Harness (Phase 2)

Evaluates the OCR + LLM extraction pipeline on real labeled packaged-commodity
images placed in eval/images/ with matching JSON files in eval/ground_truth/.

Never fabricates data or baseline numbers.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
ML_API_DIR = REPO_ROOT / "ml-api"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

ENTITY_FIELDS = [
    "manufacturer",
    "address",
    "product_name",
    "net_quantity",
    "mrp",
    "manufacturing_date",
    "best_before",
    "customer_care",
    "country_of_origin",
]

UNIT_ALIASES = {
    "gm": "g",
    "gms": "g",
    "gram": "g",
    "grams": "g",
    "g": "g",
    "kg": "kg",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "ml": "ml",
    "millilitre": "ml",
    "milliliter": "ml",
    "l": "l",
    "ltr": "l",
    "litre": "l",
    "liter": "l",
    "litres": "l",
    "liters": "l",
    "n": "n",
    "pcs": "pcs",
    "pc": "pcs",
    "unit": "unit",
    "units": "unit",
}


# ---------------------------------------------------------------------------
# Text normalization & edit distance (CER / WER)
# ---------------------------------------------------------------------------

def normalize_text_for_eval(text: Optional[str]) -> str:
    if not text:
        return ""
    text = text.replace("\u20b9", "INR")
    text = re.sub(r"\brs\.(?=\s|$)|\brs\b", "INR", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def levenshtein_distance(seq_a: List[str] | str, seq_b: List[str] | str) -> int:
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    # Keep DP memory O(min(len_a, len_b))
    if len_a < len_b:
        seq_a, seq_b = seq_b, seq_a
        len_a, len_b = len_b, len_a

    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        curr = [i] + [0] * len_b
        item_a = seq_a[i - 1]
        for j in range(1, len_b + 1):
            cost = 0 if item_a == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost # substitution
            )
        prev = curr
    return prev[len_b]


def compute_cer(reference: str, hypothesis: str) -> Optional[float]:
    ref_norm = normalize_text_for_eval(reference)
    hyp_norm = normalize_text_for_eval(hypothesis)
    if not ref_norm:
        return None
    dist = levenshtein_distance(ref_norm, hyp_norm)
    return dist / len(ref_norm)


def compute_wer(reference: str, hypothesis: str) -> Optional[float]:
    ref_words = normalize_text_for_eval(reference).split()
    hyp_words = normalize_text_for_eval(hypothesis).split()
    if not ref_words:
        return None
    dist = levenshtein_distance(ref_words, hyp_words)
    return dist / len(ref_words)


# ---------------------------------------------------------------------------
# Field normalization & Precision / Recall / F1
# ---------------------------------------------------------------------------

def normalize_field_value(field: str, value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    s = s.replace("\u20b9", "INR")
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" ,;:.")
    if field == "mrp":
        # Strip trailing .00 on exact numeric strings so "14" and "14.00" match
        if re.fullmatch(r"\d+\.\d+", s):
            s = f"{float(s):g}"
    return s.lower()


def normalize_unit(unit: Any) -> Optional[str]:
    if unit is None:
        return None
    u = re.sub(r"[\s.]+", "", str(unit)).lower()
    if not u:
        return None
    return UNIT_ALIASES.get(u, u)


def normalize_currency(currency: Any) -> Optional[str]:
    if currency is None:
        return None
    c = str(currency).strip().lower().replace("\u20b9", "inr").rstrip(".")
    if c in {"rs", "inr"}:
        return "inr"
    return c or None


def entities_match(field: str, gt_item: Dict[str, Any], pred_item: Dict[str, Any]) -> bool:
    gt_val = normalize_field_value(field, gt_item.get("value"))
    pred_val = normalize_field_value(field, pred_item.get("value"))
    if gt_val != pred_val:
        return False

    if field == "net_quantity" and gt_item.get("unit") is not None:
        if normalize_unit(gt_item.get("unit")) != normalize_unit(pred_item.get("unit")):
            return False

    if field == "mrp" and gt_item.get("currency") is not None:
        if normalize_currency(gt_item.get("currency")) != normalize_currency(pred_item.get("currency")):
            return False

    return True


def _prf(tp: int, fp: int, fn: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    elif (tp + fp + fn) > 0:
        f1 = 0.0
    else:
        f1 = None
    return precision, recall, f1


def score_dataset_fields(
    samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    counts: Dict[str, Dict[str, int]] = {
        f: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "status_correct": 0, "total": 0}
        for f in ENTITY_FIELDS
    }

    for sample in samples:
        gt_entities = sample.get("gt_entities") or {}
        pred_entities = sample.get("pred_entities")
        if pred_entities is None:
            continue

        for field in ENTITY_FIELDS:
            gt_item = gt_entities.get(field) or {"status": "MISSING", "value": None}
            pred_item = pred_entities.get(field) or {"status": "MISSING", "value": None}

            gt_status = str(gt_item.get("status", "MISSING")).upper()
            pred_status = str(pred_item.get("status", "MISSING")).upper()

            c = counts[field]
            c["total"] += 1
            if gt_status == pred_status:
                c["status_correct"] += 1

            gt_has_val = gt_status == "PRESENT" and normalize_field_value(field, gt_item.get("value")) is not None
            pred_has_val = pred_status == "PRESENT" and normalize_field_value(field, pred_item.get("value")) is not None

            if gt_has_val:
                if pred_has_val and entities_match(field, gt_item, pred_item):
                    c["tp"] += 1
                elif pred_has_val:
                    c["fp"] += 1
                    c["fn"] += 1
                else:
                    c["fn"] += 1
            else:
                if pred_has_val:
                    c["fp"] += 1
                else:
                    c["tn"] += 1

    per_field: Dict[str, Any] = {}
    total_tp = total_fp = total_fn = total_tn = total_status_ok = total_n = 0

    for field in ENTITY_FIELDS:
        c = counts[field]
        p, r, f1 = _prf(c["tp"], c["fp"], c["fn"])
        per_field[field] = {
            **c,
            "precision": round(p, 4) if p is not None else None,
            "recall": round(r, 4) if r is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "status_accuracy": round(c["status_correct"] / c["total"], 4) if c["total"] > 0 else None,
        }
        total_tp += c["tp"]
        total_fp += c["fp"]
        total_fn += c["fn"]
        total_tn += c["tn"]
        total_status_ok += c["status_correct"]
        total_n += c["total"]

    mp, mr, mf1 = _prf(total_tp, total_fp, total_fn)
    return {
        "micro": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "tn": total_tn,
            "precision": round(mp, 4) if mp is not None else None,
            "recall": round(mr, 4) if mr is not None else None,
            "f1": round(mf1, 4) if mf1 is not None else None,
            "status_accuracy": round(total_status_ok / total_n, 4) if total_n > 0 else None,
        },
        "per_field": per_field,
    }


def summarize_latency(values: List[float]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    sorted_vals = sorted(values)
    p95_idx = min(len(sorted_vals) - 1, int(round(0.95 * (len(sorted_vals) - 1))))
    return {
        "mean_s": round(statistics.mean(sorted_vals), 4),
        "median_s": round(statistics.median(sorted_vals), 4),
        "p95_s": round(sorted_vals[p95_idx], 4),
        "min_s": round(sorted_vals[0], 4),
        "max_s": round(sorted_vals[-1], 4),
    }


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def discover_pairs(images_dir: Path, gt_dir: Path) -> Tuple[List[Tuple[Path, Path]], List[Path]]:
    pairs: List[Tuple[Path, Path]] = []
    missing_gt: List[Path] = []

    if not images_dir.exists():
        return pairs, missing_gt

    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        gt_path = gt_dir / f"{img_path.stem}.json"
        if gt_path.exists():
            pairs.append((img_path, gt_path))
        else:
            missing_gt.append(img_path)

    return pairs, missing_gt


# ---------------------------------------------------------------------------
# Pipeline runner (uses current ml-api/model.py unchanged)
# ---------------------------------------------------------------------------

def run_single_sample(
    image_path: Path,
    model_mod: Any,
    ocr_only: bool = False,
    preprocess_fn: Optional[Callable[[Any], Any]] = None,
    layout_mode: str = "legacy",
) -> Dict[str, Any]:
    import numpy as np
    from PIL import Image

    image_bytes = image_path.read_bytes()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_array = np.array(image)

    t0 = time.perf_counter()
    if preprocess_fn is not None:
        image_array = preprocess_fn(image_array)
    preprocessing_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    result = model_mod.get_ocr().predict(image_array)
    ocr_data = []
    for res in result:
        for text, score, poly in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"]):
            if float(score) < 0.3:
                continue
            xs = poly[:, 0]
            ys = poly[:, 1]
            x1 = int(np.min(xs))
            y1 = int(np.min(ys))
            x2 = int(np.max(xs))
            y2 = int(np.max(ys))
            ocr_data.append({
                "text": text,
                "score": float(score),
                "x": x1,
                "y": y1,
                "x2": x2,
                "y2": y2,
                "height": max(1, y2 - y1),
            })
    lines = model_mod.group_into_lines(ocr_data, mode=layout_mode)
    raw_text = "\n".join(lines)
    cleaned_lines = [model_mod.clean_text(line) for line in lines]
    cleaned_lines = [line for line in cleaned_lines if line]
    cleaned_text = "\n".join(cleaned_lines)
    ocr_s = time.perf_counter() - t1

    llm_s = 0.0
    pred_entities = None
    llm_error = None
    if not ocr_only:
        t2 = time.perf_counter()
        try:
            pred_entities = model_mod.extract_structured_data(cleaned_text)
        except Exception as exc:
            llm_error = str(exc)
        llm_s = time.perf_counter() - t2

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "ocr_segments": len(ocr_data),
        "pred_entities": pred_entities,
        "llm_error": llm_error,
        "latency": {
            "preprocessing_s": round(preprocessing_s, 4),
            "ocr_s": round(ocr_s, 4),
            "llm_s": round(llm_s, 4),
            "total_s": round(preprocessing_s + ocr_s + llm_s, 4),
        },
    }


def _fmt_pct(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val * 100:.1f}%"


def print_report(report: Dict[str, Any], compare: Optional[Dict[str, Any]] = None) -> None:
    print(f"\n=== Evaluation Report: {report['tag']} ===")
    print(f"Samples evaluated : {report['num_samples']}")
    print(f"OCR-only mode     : {report['ocr_only']}")

    ocr = report.get("ocr_metrics", {})
    print("\n--- OCR Text Accuracy (vs. hand-typed transcripts) ---")
    print(f"Transcripts count : {ocr.get('num_transcripts', 0)}")
    print(f"Mean CER (raw)    : {_fmt_pct(ocr.get('mean_cer_raw'))}")
    print(f"Mean WER (raw)    : {_fmt_pct(ocr.get('mean_wer_raw'))}")
    print(f"Mean CER (cleaned): {_fmt_pct(ocr.get('mean_cer_cleaned'))}")
    print(f"Mean WER (cleaned): {_fmt_pct(ocr.get('mean_wer_cleaned'))}")

    if not report["ocr_only"] and report.get("field_metrics"):
        fm = report["field_metrics"]
        micro = fm["micro"]
        print("\n--- Field-Level Extraction Metrics ---")
        print(
            f"MICRO | P={_fmt_pct(micro['precision'])} "
            f"R={_fmt_pct(micro['recall'])} "
            f"F1={_fmt_pct(micro['f1'])} "
            f"StatusAcc={_fmt_pct(micro['status_accuracy'])} "
            f"(TP={micro['tp']} FP={micro['fp']} FN={micro['fn']} TN={micro['tn']})"
        )
        for field in ENTITY_FIELDS:
            fc = fm["per_field"][field]
            print(
                f"  {field:<18} P={_fmt_pct(fc['precision']):>6} "
                f"R={_fmt_pct(fc['recall']):>6} "
                f"F1={_fmt_pct(fc['f1']):>6} "
                f"(TP={fc['tp']} FP={fc['fp']} FN={fc['fn']} TN={fc['tn']})"
            )

    print("\n--- Latency Summary (seconds) ---")
    for stage in ("preprocessing_s", "ocr_s", "llm_s", "total_s"):
        stats = report.get("latency", {}).get(stage)
        if stats:
            print(
                f"  {stage:<16} mean={stats['mean_s']:.3f}s "
                f"median={stats['median_s']:.3f}s p95={stats['p95_s']:.3f}s "
                f"min={stats['min_s']:.3f}s max={stats['max_s']:.3f}s"
            )

    if compare:
        print(f"\n--- Delta vs. {compare.get('tag', 'previous')} ---")
        for metric_key in ("mean_cer_raw", "mean_wer_raw"):
            cur = ocr.get(metric_key)
            prev = (compare.get("ocr_metrics") or {}).get(metric_key)
            if cur is not None and prev is not None:
                delta = (cur - prev) * 100
                print(f"  {metric_key:<18} {prev*100:.2f}% -> {cur*100:.2f}% ({delta:+.2f} pp)")
        cur_f1 = ((report.get("field_metrics") or {}).get("micro") or {}).get("f1")
        prev_f1 = ((compare.get("field_metrics") or {}).get("micro") or {}).get("f1")
        if cur_f1 is not None and prev_f1 is not None:
            print(f"  micro_f1           {prev_f1*100:.2f}% -> {cur_f1*100:.2f}% ({(cur_f1-prev_f1)*100:+.2f} pp)")
        cur_ocr_t = ((report.get("latency") or {}).get("ocr_s") or {}).get("mean_s")
        prev_ocr_t = ((compare.get("latency") or {}).get("ocr_s") or {}).get("mean_s")
        if cur_ocr_t is not None and prev_ocr_t is not None:
            print(f"  mean_ocr_s         {prev_ocr_t:.3f}s -> {cur_ocr_t:.3f}s ({cur_ocr_t-prev_ocr_t:+.3f}s)")


def _run_config(
    tag: str,
    pairs: List[Tuple[Path, Path]],
    model_mod: Any,
    ocr_only: bool,
    preprocess_steps: List[str],
    layout_mode: str,
    results_dir: Path,
    no_save: bool,
    compare_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from preprocessing import apply_preprocessing

    preprocess_fn = (lambda arr: apply_preprocessing(arr, preprocess_steps)) if preprocess_steps else None

    samples_out: List[Dict[str, Any]] = []
    cer_raw_vals: List[float] = []
    wer_raw_vals: List[float] = []
    cer_clean_vals: List[float] = []
    wer_clean_vals: List[float] = []
    lat_pre: List[float] = []
    lat_ocr: List[float] = []
    lat_llm: List[float] = []
    lat_total: List[float] = []

    print(f"\n--- Running '{tag}' (layout={layout_mode}, preprocess={preprocess_steps or ['none']}) ---")
    for idx, (img_path, gt_path) in enumerate(pairs, start=1):
        print(f"[{idx}/{len(pairs)}] Evaluating {img_path.name}...")
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        res = run_single_sample(
            img_path,
            model_mod,
            ocr_only=ocr_only,
            preprocess_fn=preprocess_fn,
            layout_mode=layout_mode,
        )

        transcript = gt.get("transcript")
        cer_raw = compute_cer(transcript, res["raw_text"]) if transcript else None
        wer_raw = compute_wer(transcript, res["raw_text"]) if transcript else None
        cer_clean = compute_cer(transcript, res["cleaned_text"]) if transcript else None
        wer_clean = compute_wer(transcript, res["cleaned_text"]) if transcript else None

        if cer_raw is not None:
            cer_raw_vals.append(cer_raw)
        if wer_raw is not None:
            wer_raw_vals.append(wer_raw)
        if cer_clean is not None:
            cer_clean_vals.append(cer_clean)
        if wer_clean is not None:
            wer_clean_vals.append(wer_clean)

        lat = res["latency"]
        lat_pre.append(lat["preprocessing_s"])
        lat_ocr.append(lat["ocr_s"])
        lat_llm.append(lat["llm_s"])
        lat_total.append(lat["total_s"])

        samples_out.append({
            "image": img_path.name,
            "ground_truth": gt_path.name,
            "ocr_segments": res["ocr_segments"],
            "cer_raw": round(cer_raw, 4) if cer_raw is not None else None,
            "wer_raw": round(wer_raw, 4) if wer_raw is not None else None,
            "cer_cleaned": round(cer_clean, 4) if cer_clean is not None else None,
            "wer_cleaned": round(wer_clean, 4) if wer_clean is not None else None,
            "latency": lat,
            "llm_error": res["llm_error"],
            "raw_text": res["raw_text"],
            "cleaned_text": res["cleaned_text"],
            "gt_entities": gt.get("entities") or {},
            "pred_entities": res["pred_entities"],
        })

    field_metrics = None if ocr_only else score_dataset_fields(samples_out)

    report: Dict[str, Any] = {
        "tag": tag,
        "layout_mode": layout_mode,
        "preprocess_steps": preprocess_steps,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ocr_only": ocr_only,
        "num_samples": len(samples_out),
        "ocr_metrics": {
            "num_transcripts": len(cer_raw_vals),
            "mean_cer_raw": round(statistics.mean(cer_raw_vals), 4) if cer_raw_vals else None,
            "mean_wer_raw": round(statistics.mean(wer_raw_vals), 4) if wer_raw_vals else None,
            "mean_cer_cleaned": round(statistics.mean(cer_clean_vals), 4) if cer_clean_vals else None,
            "mean_wer_cleaned": round(statistics.mean(wer_clean_vals), 4) if wer_clean_vals else None,
        },
        "field_metrics": field_metrics,
        "latency": {
            "preprocessing_s": summarize_latency(lat_pre),
            "ocr_s": summarize_latency(lat_ocr),
            "llm_s": summarize_latency(lat_llm),
            "total_s": summarize_latency(lat_total),
        },
        "samples": samples_out,
    }

    print_report(report, compare=compare_data)

    if not no_save:
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / f"{tag}.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved report to: {out_path}")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate CogniScan AI OCR & extraction pipeline.")
    parser.add_argument("--images-dir", type=Path, default=EVAL_DIR / "images")
    parser.add_argument("--gt-dir", type=Path, default=EVAL_DIR / "ground_truth")
    parser.add_argument("--results-dir", type=Path, default=EVAL_DIR / "results")
    parser.add_argument("--tag", default="baseline", help="Label for this run and output filename.")
    parser.add_argument("--layout", choices=["legacy", "relative", "multicolumn"], default="legacy")
    parser.add_argument(
        "--preprocess",
        default="",
        help="Comma-separated OpenCV steps: deskew,perspective,upscale,glare,threshold",
    )
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="Benchmark layout modes and each OpenCV preprocessing step separately vs. baseline.",
    )
    parser.add_argument("--ocr-only", action="store_true", help="Skip LLM extraction.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N samples.")
    parser.add_argument("--compare", type=Path, default=None, help="Optional saved result JSON to compare against.")
    parser.add_argument("--no-save", action="store_true", help="Do not write JSON report to disk.")
    args = parser.parse_args()

    pairs, missing_gt = discover_pairs(args.images_dir, args.gt_dir)
    if missing_gt:
        print(f"Warning: {len(missing_gt)} image(s) have no matching ground truth JSON and will be skipped:")
        for p in missing_gt:
            print(f"  - {p.name} (expected {args.gt_dir / (p.stem + '.json')})")

    if not pairs:
        print("No paired evaluation samples found.")
        print(f"1. Add real label images (.jpg/.png/.webp) to: {args.images_dir}")
        print(f"2. Copy {args.gt_dir / '_template.json'} to {args.gt_dir / '<image_stem>.json'} for each image.")
        print("3. Re-run: ml-api\\.venv\\Scripts\\python.exe eval\\eval.py --tag baseline")
        return 0

    if args.limit is not None:
        pairs = pairs[: max(0, args.limit)]

    sys.path.insert(0, str(ML_API_DIR))
    import model as model_mod  # noqa: E402
    from preprocessing import AVAILABLE_STEPS, parse_step_names  # noqa: E402

    if not args.ocr_only:
        model_mod.get_chain()

    if args.ablate:
        configs: List[Tuple[str, str, List[str]]] = [
            ("baseline", "legacy", []),
            ("layout_relative", "relative", []),
            ("layout_multicolumn", "multicolumn", []),
        ]
        for step_name in AVAILABLE_STEPS.keys():
            configs.append((f"prep_{step_name}", "multicolumn", [step_name]))

        reports = []
        base_report = None
        for tag, layout_mode, steps in configs:
            rep = _run_config(
                tag=tag,
                pairs=pairs,
                model_mod=model_mod,
                ocr_only=args.ocr_only,
                preprocess_steps=steps,
                layout_mode=layout_mode,
                results_dir=args.results_dir,
                no_save=args.no_save,
                compare_data=base_report,
            )
            if base_report is None:
                base_report = rep
            reports.append(rep)

        print("\n=== Ablation Summary ===")
        print(f"{'Tag':<22} {'CER(raw)':>9} {'WER(raw)':>9} {'Micro F1':>9} {'Mean Pre':>9} {'Mean OCR':>9}")
        for rep in reports:
            ocr_m = rep["ocr_metrics"]
            f1 = ((rep.get("field_metrics") or {}).get("micro") or {}).get("f1")
            pre_t = ((rep.get("latency") or {}).get("preprocessing_s") or {}).get("mean_s")
            ocr_t = ((rep.get("latency") or {}).get("ocr_s") or {}).get("mean_s")
            print(
                f"{rep['tag']:<22} "
                f"{_fmt_pct(ocr_m['mean_cer_raw']):>9} "
                f"{_fmt_pct(ocr_m['mean_wer_raw']):>9} "
                f"{_fmt_pct(f1):>9} "
                f"{(f'{pre_t:.3f}s' if pre_t is not None else 'N/A'):>9} "
                f"{(f'{ocr_t:.3f}s' if ocr_t is not None else 'N/A'):>9}"
            )
        return 0

    preprocess_steps = parse_step_names(args.preprocess)
    compare_data = None
    if args.compare and args.compare.exists():
        compare_data = json.loads(args.compare.read_text(encoding="utf-8"))

    _run_config(
        tag=args.tag,
        pairs=pairs,
        model_mod=model_mod,
        ocr_only=args.ocr_only,
        preprocess_steps=preprocess_steps,
        layout_mode=args.layout,
        results_dir=args.results_dir,
        no_save=args.no_save,
        compare_data=compare_data,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
