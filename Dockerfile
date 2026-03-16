# ── Deepfake Detection API ─────────────────────────────────────────────────
# CPU build.  For GPU swap the base image with:
#   nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
# and add the torch CUDA install step below.

FROM python:3.12-slim

# System libraries required by InsightFace / OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

# Copy application code
COPY config.yaml pyproject.toml ./
COPY src/ ./src/

# Persistent data directory (DB lives here via volume)
RUN mkdir -p data

EXPOSE 5000

# 2 workers; timeout 120 s for heavy ML inference
CMD ["gunicorn", \
     "--bind", "0.0.0.0:5000", \
     "--workers", "2", \
     "--timeout", "120", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "src.server:app"]
