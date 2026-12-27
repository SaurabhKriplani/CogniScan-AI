import io
import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from model import extract_text, get_ocr, get_chain, LLMExtractionError, LLMTimeoutError

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
CHUNK_SIZE = 1024 * 1024  # 1 MB

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}

cors_origins_raw = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://localhost:5000"
)
CORS_ORIGINS = [origin.strip() for origin in cors_origins_raw.split(",") if origin.strip()]

PRELOAD_MODELS = os.getenv("PRELOAD_MODELS", "true").lower() in {"1", "true", "yes"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if PRELOAD_MODELS:
        try:
            get_ocr()
        except Exception:
            logger.exception("Failed to preload PaddleOCR on startup; will retry on request.")
        if (
            (os.getenv("LLM_PROVIDER", "groq").strip().lower() == "groq" and os.getenv("GROQ_API_KEY"))
            or (os.getenv("LLM_PROVIDER", "groq").strip().lower() == "huggingface" and os.getenv("HF_TOKEN"))
        ):
            try:
                get_chain()
            except Exception:
                logger.exception("Failed to preload LLM client on startup; will retry on request.")
    yield


app = FastAPI(
    title="AI OCR API",
    description="PaddleOCR + Qwen AI OCR API",
    version="1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "error": message
        }
    )


async def _read_upload_limited(file: UploadFile, max_bytes: int) -> bytes:
    total = 0
    chunks = []
    while True:
        chunk = await file.read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise OverflowError(
                f"Image exceeds the maximum allowed size of {MAX_UPLOAD_MB:g} MB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_image_bytes(image_bytes: bytes) -> None:
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_format = img.format
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Uploaded file is not a valid image. Please upload a PNG, JPG, or WEBP image."
        ) from exc

    if img_format not in ALLOWED_PIL_FORMATS:
        raise ValueError(
            f"Unsupported image format '{img_format}'. Allowed formats: PNG, JPG, WEBP."
        )


@app.get("/")
def home():
    return {
        "message": "AI OCR API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "max_upload_mb": MAX_UPLOAD_MB
    }


@app.post("/extract-text")
async def extract_text_api(file: UploadFile = File(...)):
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    if content_type not in ALLOWED_MIME_TYPES and ext not in ALLOWED_EXTENSIONS:
        return _error_response(
            400,
            "Unsupported file type. Please upload a PNG, JPG, or WEBP image."
        )

    try:
        image_bytes = await _read_upload_limited(file, MAX_UPLOAD_BYTES)
    except OverflowError as exc:
        return _error_response(413, str(exc))

    if not image_bytes:
        return _error_response(400, "Uploaded file is empty.")

    try:
        _validate_image_bytes(image_bytes)
    except ValueError as exc:
        return _error_response(400, str(exc))

    try:
        logger.info("Processing image: %s (%d bytes)", filename, len(image_bytes))
        result = await run_in_threadpool(extract_text, image_bytes)

        return {
            "success": True,
            "filename": filename,
            "raw_text": result["raw_text"],
            "cleaned_text": result["cleaned_text"],
            "entities": result["entities"],
            "compliance": result.get("compliance"),
            "ocr_boxes": result.get("ocr_boxes", []),
            "image_size": result.get("image_size"),
            "timings": result.get("timings"),
        }
    except LLMTimeoutError as exc:
        logger.error("LLM timeout for %s: %s", filename, exc)
        return _error_response(504, str(exc))
    except LLMExtractionError as exc:
        logger.error("LLM extraction error for %s: %s", filename, exc)
        return _error_response(502, str(exc))
    except RuntimeError as exc:
        logger.error("Configuration error: %s", exc)
        return _error_response(500, str(exc))
    except Exception as exc:
        logger.exception("Unexpected error processing %s", filename)
        return _error_response(500, f"Unexpected OCR pipeline error: {exc}")
