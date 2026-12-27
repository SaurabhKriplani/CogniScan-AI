"""
Modal serverless deployment for CogniScan AI ml-api (FastAPI + PaddleOCR).

Deploy:
    modal deploy ml-api/modal_app.py

Requires a Modal Secret named "cogniscan-secrets" containing:
    GROQ_API_KEY   (required when LLM_PROVIDER=groq)
    LLM_PROVIDER   (optional, default: "groq")
    LLM_MODEL      (optional, default: "qwen/qwen3.8-27b")
    CORS_ORIGINS   (optional, comma-separated origins)
    HF_TOKEN       (optional, only if LLM_PROVIDER=huggingface)
"""

from pathlib import Path
import os
import sys

import modal

APP_NAME = "cogniscan-ml-api"
SECRET_NAME = "cogniscan-secrets"
HERE = Path(__file__).resolve().parent

app = modal.App(APP_NAME)

# Build container image with PaddleOCR model weights baked in at build time
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "libgl1",
        "libglib2.0-0",
        "libgomp1",
        "libsm6",
        "libxext6",
        "libxrender1",
    )
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .env(
        {
            "PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT": "0",
            "FLAGS_enable_pir_api": "0",
            "PYTHONUNBUFFERED": "1",
        }
    )
    # Download and cache PaddleOCR weights into the image layer (not on every start)
    .run_commands(
        'python -c "from paddleocr import PaddleOCR; PaddleOCR(lang=\'en\', enable_mkldnn=False)"'
    )
    # Copy only application source files (never .env, .venv, or test files)
    .add_local_file(HERE / "app.py", remote_path="/app/app.py")
    .add_local_file(HERE / "model.py", remote_path="/app/model.py")
    .add_local_file(HERE / "layout.py", remote_path="/app/layout.py")
    .add_local_file(HERE / "preprocessing.py", remote_path="/app/preprocessing.py")
    .add_local_file(HERE / "compliance.py", remote_path="/app/compliance.py")
)


@app.function(
    image=image,
    memory=4096,  # 4 GiB RAM (safe headroom for PaddleOCR; >= 2 GiB requirement)
    cpu=2.0,
    min_containers=0,  # Scale to zero when idle
    max_containers=1,  # Cap at 1 container
    scaledown_window=300,  # Wait 5 minutes idle before scaling down to zero
    timeout=300,  # 5-minute max request duration for slow CPU OCR images
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
@modal.asgi_app()
def web():
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    # Apply non-secret defaults only when not provided by the Modal Secret
    os.environ.setdefault("LLM_PROVIDER", "groq")
    os.environ.setdefault("LLM_MODEL", "qwen/qwen3.8-27b")
    os.environ.setdefault(
        "CORS_ORIGINS",
        "http://localhost:5173,http://localhost:3000,http://localhost:5000",
    )
    os.environ.setdefault("PRELOAD_MODELS", "true")

    from app import app as fastapi_app

    return fastapi_app
