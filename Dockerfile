# Use a supported Python runtime on Debian Bookworm.
FROM python:3.11-slim-bookworm

# Thiết lập working directory
WORKDIR /app

# Biến môi trường Python
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/cache/sentence_transformers \
    XDG_CACHE_HOME=/app/cache

# Cài đặt các gói hệ thống cần thiết cho C++ build & Postgres driver
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy file requirements và cài đặt dependencies
COPY requirements.lock .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --require-hashes --retries 10 --timeout 300 \
    --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock

# Copy only runtime source and the verified YuNet model.
COPY app/common ./app/common
COPY app/domains ./app/domains
COPY app/main.py ./app/main.py
COPY models/face_detection_yunet_2023mar.onnx ./models/face_detection_yunet_2023mar.onnx
RUN echo '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  /app/models/face_detection_yunet_2023mar.onnx' | sha256sum -c - \
    && useradd --system --uid 10001 --home-dir /app app \
    && mkdir -p /app/cache \
    && chown -R app:app /app
USER app

# Expose port 8000 cho FastAPI
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/health/live || exit 1

# Lệnh khởi chạy server FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--ws", "wsproto", "--ws-max-size", "1048576"]
