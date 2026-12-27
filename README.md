# CogniScan AI

Full-stack OCR and compliance inspector for **Indian packaged commodity labels** under the **Legal Metrology (Packaged Commodities) Rules, 2011** (as amended).

**Live Demo:** https://cogni-scan-ai.vercel.app *(Backend: Render Free · ML API: Modal · LLM: Groq)*

Combines **PaddleOCR** text detection/recognition, **median-height multi-column layout reconstruction**, optional **OpenCV preprocessing**, **Groq / Hugging Face LLM** extraction with **Pydantic schema validation & bounded retries**, and a **deterministic Python compliance engine** (zero LLM involvement for pass/fail checks).

---

## Key Features

- **Interactive OCR Inspector (React + Vite)**
  - Confidence-colored SVG bounding-box overlays (`≥85%` teal, `60–84%` amber, `<60%` rose) aligned to the source image.
  - Two-way click highlighting between image boxes, extracted entity cards, and compliance rules.
  - Flat dark/light theme (`#0B0F0E` / `#131A19` / `#24302E` / `#2DD4BF`), mobile-responsive layout, sample label preset, and JSON export.
- **Layout & Optional OpenCV Preprocessing (`ml-api/layout.py`, `ml-api/preprocessing.py`)**
  - Three selectable layout modes: `legacy` (fixed `y_threshold=15`), `relative` (median box height), and `multicolumn` (recursive X-Y cut + relative-height line grouping).
  - Opt-in preprocessing steps (off by default until benchmarked): `deskew`, `perspective`, `upscale`, `glare`, and `threshold`.
- **Validated Structured Extraction (`ml-api/model.py`)**
  - Extracts 9 mandatory fields with `PRESENT` / `MISSING` / `VALUE_MISSING` statuses using **Groq** (`qwen/qwen3.8-27b` default) or **Hugging Face** (`Qwen/Qwen2.5-72B-Instruct`).
  - Strict Pydantic validation (`CommodityEntities`) with `JSONDecoder.raw_decode` and bounded retries (`LLM_MAX_RETRIES`) passing validation errors back to the model.
- **Deterministic Legal Metrology Compliance Engine (`ml-api/compliance.py`)**
  - Pure Python rules returning `pass`, `fail`, or `not_applicable` with rule citations, evidence, uncertainty flags, amendment notes, and completeness score across 10 checks:
    - `Rule 6(1)(a)` Manufacturer/packer/importer name & address
    - `Rule 6(1)(b)` Common/generic product name
    - `Rule 6(1)(c)` Net quantity & standard metric/count units
    - `Rule 6(1)(e)` MRP in Indian currency with tax-inclusive wording
    - `Rule 6(11)` Unit Sale Price (USP) with 1-base-unit exemption
    - `Rule 6(1)(d)` Month & year of manufacture
    - `Rule 6(1)(da)` Best before / use by date (where applicable)
    - `Rule 6(2)` Consumer care phone/toll-free & email
    - `Rule 6(1)(aa)` Country of origin (for imported products)
- **Hardened Upload Pipeline**
  - MIME, extension, and magic-byte image signature checks (`PNG`, `JPG`, `WEBP`), streamed size limits (`MAX_UPLOAD_MB`), request timeouts, `/health` endpoints, and proper HTTP status codes (`400`/`413`/`502`/`504`).
- **Evaluation & Ablation Harness (`eval/eval.py`)**
  - Computes CER/WER against hand-typed transcripts, field-level Precision/Recall/F1, and per-stage latency (`preprocessing`, `ocr`, `llm`, `total`).
  - Supports `--ablate` to benchmark each layout mode and OpenCV preprocessing step individually.

---

## Architecture

```mermaid
flowchart LR
    U["User Browser (React + Vite)"] -->|"POST /api/extract-text\n(PNG/JPG/WEBP)"| B["Node/Express Proxy\n(backend/server.js)\nMIME, signature, size & timeout"]
    B -->|"POST /extract-text"| M["FastAPI ML API\n(ml-api/app.py)"]
    M --> P["Optional OpenCV\nPreprocessing\n(preprocessing.py)"]
    P --> O["PaddleOCR\n(boxes, text, scores)"]
    O --> L["Layout Reconstruction\n(layout.py: X-Y cut &\nmedian-height grouping)"]
    L --> Q["LLM Normalization\n(Groq / HF Qwen +\nPydantic retry loop)"]
    Q --> C["Deterministic Compliance\n(compliance.py:\nLMPC Rules 2011)"]
    C -->|"JSON: entities, compliance,\nocr_boxes, timings"| B
    B --> U
```

---

## Project Structure

```text
CogniScan-AI/
├── frontend/               # React + Vite UI, Dockerfile, nginx.conf, .env.example
├── backend/                # Express 5 proxy, Dockerfile, .env.example
├── ml-api/                 # FastAPI service, PaddleOCR, layout, OpenCV, compliance, tests
│   ├── app.py
│   ├── model.py
│   ├── layout.py
│   ├── preprocessing.py
│   ├── compliance.py
│   ├── modal_app.py        # Modal serverless deployment (4 GiB RAM, 2 vCPU, scale-to-zero)
│   ├── test_phase3.py
│   ├── test_compliance.py
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── eval/                   # Real-dataset evaluation harness (CER/WER, P/R/F1, ablation)
│   ├── images/
│   ├── ground_truth/_template.json
│   ├── results/
│   ├── eval.py
│   ├── test_metrics.py
│   └── README.md
└── docker-compose.yml
```

---

## Quick Start (Local Development)

### Prerequisites
- Python **3.12**
- Node.js **20+** (tested with **v22.18.0**)
- A free **Groq API key** from https://console.groq.com/keys (or a Hugging Face token with Inference Providers credits)

### 1. Configure Environment Files
Copy each `.env.example` to `.env` and fill in your credentials (**never commit `.env` files**):

```powershell
Copy-Item ml-api\.env.example ml-api\.env
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env
```

In `ml-api/.env`, set:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_real_key_here
LLM_MODEL=qwen/qwen3.8-27b
```
*(Or set `LLM_PROVIDER=huggingface` and `HF_TOKEN=hf_...`. If `qwen/qwen3.8-27b` is unavailable on your Groq account, use `llama-3.3-70b-versatile`.)*

### 2. Start All 3 Services

**Terminal 1 — Python ML API (`:8000`):**
```powershell
cd ml-api
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\uvicorn.exe app:app --reload --port 8000
```

**Terminal 2 — Node Backend (`:5000`):**
```powershell
cd backend
npm install
npm start
```

**Terminal 3 — React Frontend (`:5173`):**
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` and click **Load Sample Label →** or upload a commodity label photo.

---

## Quick Start (Docker Compose)

1. Make sure `ml-api/.env` exists with your `GROQ_API_KEY`.
2. From the repo root:
   ```powershell
   docker compose up --build
   ```
3. Access:
   - Frontend: `http://localhost:3000`
   - Backend health: `http://localhost:5000/health`
   - ML API health: `http://localhost:8000/health`

PaddleOCR weights are persisted in the `paddle_cache` Docker volume so subsequent restarts do not re-download them. To bake weights directly into the image at build time, change `PREFETCH_MODELS: "true"` in `docker-compose.yml`.

---

## Production Deployment

Because `paddlepaddle`, `paddleocr`, and `opencv-contrib-python` require substantial RAM/disk and CPU time, the production deployment splits services across free/serverless tiers:

| Service | Host | Configuration |
|---|---|---|
| `frontend/` | **Vercel** | Static Vite build (`https://cogni-scan-ai.vercel.app`). Env: `VITE_API_URL`, `VITE_MAX_UPLOAD_MB=10`, `VITE_REQUEST_TIMEOUT_MS=300000`. |
| `backend/` | **Render (Free)** | Dockerized Express proxy (`https://cogniscan-ai.onrender.com`). Root dir: `backend/`. Env: `ML_API_URL`, `CORS_ORIGIN`, `MAX_UPLOAD_MB=10`, `REQUEST_TIMEOUT_MS=300000`. |
| `ml-api/` | **Modal** | Serverless ASGI app via `ml-api/modal_app.py` (`4 GiB RAM`, `2 vCPU`, `min_containers=0`, `max_containers=1`, `scaledown_window=300`, `timeout=300`). PaddleOCR weights are baked into the image at build time; secrets live in Modal Secret `cogniscan-secrets`. |

The LLM itself runs remotely on Groq's servers, so it uses zero RAM on the container.

### Deploying `ml-api` on Modal
```powershell
ml-api\.venv\Scripts\pip.exe install modal
ml-api\.venv\Scripts\modal.exe setup
ml-api\.venv\Scripts\modal.exe secret create cogniscan-secrets `
  GROQ_API_KEY=gsk_your_real_key_here `
  LLM_PROVIDER=groq `
  LLM_MODEL=qwen/qwen3.8-27b `
  CORS_ORIGINS=https://cogni-scan-ai.vercel.app,https://cogniscan-ai.onrender.com
ml-api\.venv\Scripts\modal.exe deploy ml-api\modal_app.py
```

---

## Running Tests

```powershell
ml-api\.venv\Scripts\python.exe ml-api\test_phase3.py
ml-api\.venv\Scripts\python.exe ml-api\test_compliance.py
ml-api\.venv\Scripts\python.exe eval\test_metrics.py
npm --prefix frontend run lint
npm --prefix frontend run build
```

---

## Evaluation & Measured Results

This project uses `eval/eval.py` to measure real OCR and extraction performance on labeled product label photos. **No fabricated benchmark numbers or synthetic accuracy claims are included.**

### How to Generate Real Before/After Results
See [eval/README.md](eval/README.md) for the ground-truth format, then run:
```powershell
# Baseline (legacy fixed-height single-column grouping, no preprocessing)
ml-api\.venv\Scripts\python.exe eval\eval.py --tag baseline

# Full ablation across layout modes and every OpenCV preprocessing step
ml-api\.venv\Scripts\python.exe eval\eval.py --ablate
```

### Ablation Results Table

| Configuration | CER (raw) | WER (raw) | Micro F1 | Mean Preprocess | Mean OCR |
|---|---:|---:|---:|---:|---:|
| `baseline` (`legacy`, no preprocessing) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `layout_relative` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `layout_multicolumn` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `prep_deskew` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `prep_perspective` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `prep_upscale` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `prep_glare` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `prep_threshold` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

*Status: `eval/images/` has no labeled real commodity label photos yet. Replace `*Pending*` values only with measured output saved in `eval/results/`.*

### Single-Image Timing Observations (Non-Benchmark)
- **Live Modal run (`coke label.webp`, 62 OCR boxes, 2 vCPU / 4 GiB RAM):** `Preprocess: 0s`, `OCR: 21.7343s`, `LLM: 0.9643s`, `Total: 22.6986s` (via Vercel → Render → Modal → Groq).
- **Local CPU smoke test (`proto1.png`, `1426×1080` dense dashboard screenshot, 85 boxes, `enable_mkldnn=False`):** two runs recorded `95.96s` and `152.33s` for the OCR stage alone.

These are **not** packaged-commodity accuracy benchmarks, and highlight the OCR latency characteristics noted below.

---

## Limitations

- **CPU OCR latency:** Default PaddleOCR 3.7 pipelines (which include document orientation classification and unwarping) are slow on CPU for dense/high-resolution images. Request timeouts default to `300s`; adding an async job queue or disabling unused sub-models after benchmarking with `eval.py` is the next optimization step.
- **Heavy ML container footprint:** `ml-api` requires ~1.5–2+ GB RAM at runtime and will OOM on 512 MB free tiers (such as Render Free) or exceed serverless bundle limits on Vercel, which is why it runs on Modal instead.
- **Cold starts & scale-to-zero:** Modal (`min_containers=0`) and Render Free both spin down when idle, so the first request after inactivity incurs container wake-up latency (PaddleOCR weights are baked into the Modal image to avoid re-downloading).
- **Compliance scope:** `compliance.py` checks extracted text and declarations deterministically against Legal Metrology (Packaged Commodities) Rules, 2011 (as amended). It **cannot** verify physical font sizes, Principal Display Panel (PDP) placement, over-stickering (`Rule 6(3)`), or category-specific exemptions (e.g., combo packs, alcoholic beverages, institutional/industrial packages). Output is not legal advice.
- **Uncertain categories:** Without explicit product metadata (`is_imported`, `is_consumable`), `best_before` and `country_of_origin` fall back to `not_applicable` with an `uncertain: true` review flag when not detected.
- **Bounding-box linking heuristic:** The UI maps OCR boxes to extracted fields using token/keyword overlap (`App.jsx`); short or heavily OCR-corrupted spans may appear as `Unmapped`.
- **No ground-truth dataset yet:** OpenCV preprocessing steps remain opt-in (`OCR_PREPROCESSING_STEPS=""`) until validated on real labeled commodity photos.
