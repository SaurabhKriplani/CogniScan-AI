FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0 \
    FLAGS_enable_pir_api=0 \
    PORT=8000

# System libraries required by OpenCV, PaddlePaddle, and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app.py model.py layout.py preprocessing.py compliance.py ./

# Optional: pass --build-arg PREFETCH_MODELS=true to bake PaddleOCR weights into the image
ARG PREFETCH_MODELS=false
RUN if [ "$PREFETCH_MODELS" = "true" ]; then \
      python -c "from paddleocr import PaddleOCR; PaddleOCR(lang='en', enable_mkldnn=False)"; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
