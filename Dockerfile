
# Multi-stage build for Real-Time Language Filtering Service

# Stage 1: Build/Install Dependencies
FROM python:3.13-slim as builder

WORKDIR /app

# Install system dependencies
# libsndfile1 is required for torchaudio/speechbrain
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Copy project files
COPY pyproject.toml uv.lock ./

# Install dependencies into a virtual environment
# Using --no-dev for production
# Using --index-url for CPU-only PyTorch to keep image size down in production
# Note: In this generated file we assume the lockfile is compatible or we force re-resolution if needed.
# For now, we install based on the lockfile generated locally.
RUN uv sync --frozen --no-dev

# Stage 2: Runtime Image
FROM python:3.13-slim

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv /app/.venv

# Set environment variables
ENV PATH="/app/.venv/bin:$PATH"

# Keep all model/caches inside the image (and optionally mount as a volume).
ENV MODEL_CACHE_DIR="/app/models"
ENV TORCH_HOME="/app/models/torch"
ENV XDG_CACHE_HOME="/app/models/.cache"
ENV HF_HOME="/app/models/hf"

# Copy application code
COPY app ./app

# Seed the model cache with any repo-provided weights.
# This copies `app/models/*` into the runtime cache dir `/app/models`.
COPY app/models /app/models

# Optionally pre-download model weights at build time.
# Set `--build-arg PRELOAD_MODELS=0` to skip.
ARG PRELOAD_MODELS=1
RUN mkdir -p "$MODEL_CACHE_DIR" "$TORCH_HOME" "$XDG_CACHE_HOME" "$HF_HOME" \
    && if [ "$PRELOAD_MODELS" = "1" ]; then \
         python -c "from app.services.inference import LanguageIdentifier; import os; LanguageIdentifier(model_dir=os.environ['MODEL_CACHE_DIR'])"; \
       fi

# Expose port
EXPOSE 8000

# Run the service
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
