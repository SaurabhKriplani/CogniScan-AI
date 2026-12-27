# Evaluation Guide (`eval/`)

This harness measures real OCR and extraction performance **without fabricated data or numbers**.

## 1. Add Real Test Samples
1. Place real packaged-commodity label photos (`.jpg`, `.jpeg`, `.png`, `.webp`) in `eval/images/`.
   - Aim for a realistic mix: flat/clear, skewed, wrinkled, glossy/glare, low-light, and multi-column labels.
2. For each image (for example `eval/images/biscuit_01.jpg`), copy `eval/ground_truth/_template.json` to `eval/ground_truth/biscuit_01.json`.
3. Fill in:
   - `transcript`: exact hand-typed label text (used for CER/WER; optional—set `null` if omitted).
   - `entities`: all 9 fields with `status` (`PRESENT`, `MISSING`, or `VALUE_MISSING`), `value`, plus `unit` (for `net_quantity`) and `currency` (for `mrp`).

## 2. Run the Baseline (Before OCR Changes)
From the repo root:
```powershell
ml-api\.venv\Scripts\python.exe eval\eval.py --tag baseline
```
Useful flags:
- `--ocr-only`: skip LLM calls (fast check for OCR text, CER/WER, and OCR latency).
- `--limit N`: run on only the first `N` paired samples.
- `--compare eval\results\baseline.json`: show delta vs. an earlier saved run.
- `--no-save`: print results without writing to `eval/results/`.

Results are saved to `eval/results/<tag>.json` (for example `eval/results/baseline.json`).

## 3. Metric Definitions
- **CER (Character Error Rate):** `Levenshtein(pred_chars, ref_chars) / len(ref_chars)` (whitespace collapsed, lower is better).
- **WER (Word Error Rate):** `Levenshtein(pred_words, ref_words) / len(ref_words)` (lower is better).
- **Field-level Precision / Recall / F1:**
  - `GT = PRESENT` and prediction matches normalized `value` (plus `unit`/`currency` when specified in GT): **TP**
  - `GT = PRESENT` and prediction is a different non-null value: **FP + FN**
  - `GT = PRESENT` and prediction is missing/null: **FN**
  - `GT = MISSING/VALUE_MISSING` and prediction is `PRESENT` with a value: **FP**
  - `GT = MISSING/VALUE_MISSING` and prediction is missing/null: **TN**
- **Latency:** `preprocessing_s`, `ocr_s`, `llm_s`, and `total_s` per image plus mean/median/min/max.

## Current Baseline Status
No real labeled images have been added to `eval/images/` yet, so `eval/results/baseline.json` has **not** been generated. Run the command above once your labeled photos are in place.
