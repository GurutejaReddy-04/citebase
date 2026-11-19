# CiteBase — Production RAG-as-a-Service API
# Multi-Tenant Document Intelligence Engine
# 2-stage Python 3.10 slim build for minimal runtime footprint and security

# ------------------------------------------------------------------------------
# Stage 1: Builder (compiles native wheels into /install)
# ------------------------------------------------------------------------------
FROM python:3.10-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ------------------------------------------------------------------------------
# Stage 2: Runtime (lean non-root image without build toolchain)
# ------------------------------------------------------------------------------
FROM python:3.10-slim AS runtime

LABEL org.opencontainers.image.title="CiteBase" \
      org.opencontainers.image.description="Production RAG-as-a-Service — Multi-Tenant Document Intelligence API" \
      org.opencontainers.image.version="2.0.0" \
      org.opencontainers.image.authors="Guruteja Reddy N"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend \
    TRANSFORMERS_CACHE=/app/data/hf_cache \
    HF_HOME=/app/data/hf_cache

WORKDIR /app

# Install runtime-only system libraries (no compiler toolchain)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Copy pre-built Python packages from builder stage
COPY --from=builder /install /usr/local

# Create non-root application group and user with explicit UID/GID 10001
RUN groupadd -g 10001 appuser && \
    useradd --create-home --shell /bin/bash -u 10001 -g 10001 appuser

# Create application data directories with correct ownership
RUN mkdir -p /app/chroma_db \
             /app/data/uploaded_docs \
             /app/data/bm25_indices \
             /app/data/hf_cache \
    && chown -R appuser:appuser /app

# Copy application source code
COPY --chown=appuser:appuser backend/ /app/backend/
COPY --chown=appuser:appuser frontend/ /app/frontend/

# Switch to non-root user for runtime security
USER appuser

# Expose API port
EXPOSE 8000

# Docker healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start production uvicorn ASGI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
