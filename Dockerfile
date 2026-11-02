# Sử dụng Python 3.10 slim làm base image
FROM python:3.10-slim

# Thiết lập working directory
WORKDIR /app

# Biến môi trường Python
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/cache/huggingface \
    HOME=/app

# Cài đặt các gói hệ thống cần thiết cho C++ build & Postgres driver
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy file requirements và cài đặt dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ mã nguồn vào container
RUN useradd --uid 10001 --create-home --home-dir /app appuser \
    && mkdir -p /app/cache/huggingface /app/models \
    && chown -R appuser:appuser /app
COPY --chown=appuser:appuser app ./app
USER appuser

# Expose port 8000 cho FastAPI
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD curl -fsS http://localhost:8000/ >/dev/null || exit 1

# Lệnh khởi chạy server FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
