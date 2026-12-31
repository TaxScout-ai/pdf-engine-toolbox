ARG SOURCE_COMMIT

# Fail the build unless every source/build input copied into the runtime image
# is byte-for-byte identical to the public Git revision advertised by it.
FROM python:3.12-slim AS source-verifier
ARG SOURCE_COMMIT
WORKDIR /source-context
COPY app/ ./app/
COPY scripts/download_models.py scripts/download_docling_models.py scripts/verify_source_revision.py ./scripts/
COPY Dockerfile requirements.txt requirements-docling.txt pyproject.toml LICENSE NOTICE.md README.md third-party-sources.json ./
RUN python scripts/verify_source_revision.py \
        "$SOURCE_COMMIT" \
        --root /source-context \
        --marker /source-commit.verified

FROM python:3.12-slim
ARG SOURCE_COMMIT
ARG INCLUDE_DOCLING=false

WORKDIR /app

# Install system dependencies:
# - curl: for health checks
# - tini: PID 1 that reaps orphaned children (timed-out health-check curls,
#   LibreOffice helpers); uvicorn as PID 1 leaves them as zombies
# - libheif: for HEIC image support (iPhone photos)
# - libgl1: required by opencv-python
# - libreoffice-core + writer + calc + impress: for office-to-PDF conversion
# - fonts-liberation: standard fonts for LibreOffice rendering
# - ghostscript: PDF/A output (TAX-5637)
RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y --no-install-recommends \
        curl \
        tini \
        libheif-dev \
        libgl1 \
        libreoffice-core \
        libreoffice-writer \
        libreoffice-calc \
        libreoffice-impress \
        fonts-liberation \
        ghostscript \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker layer caching)
COPY requirements.txt .
# The two OpenCV wheels expose the same cv2 module. Keep their files in
# separate directories and explicitly select the headless build at runtime.
ENV PYTHONPATH=/opt/opencv-headless
RUN pip install --no-cache-dir --no-deps --target "$PYTHONPATH" \
        "$(grep '^opencv-python-headless==' requirements.txt)" && \
    pip install --no-cache-dir setuptools && \
    pip install --no-cache-dir -r requirements.txt && pip check && \
    python -c "import cv2; assert cv2.__file__.startswith('/opt/opencv-headless/')"

# Optional CPU-only image. The regular image does not install Torch or Docling.
COPY requirements-docling.txt /tmp/requirements-docling.txt
COPY scripts/download_docling_models.py /tmp/download_docling_models.py
COPY app/services/docling_model_hashes.json /tmp/docling_model_hashes.json
RUN case "$INCLUDE_DOCLING" in \
      true) pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
              torch==2.14.1+cpu torchvision==0.29.1+cpu && \
            pip install --no-cache-dir -r requirements.txt -r /tmp/requirements-docling.txt && \
            pip check && python /tmp/download_docling_models.py ;; \
      false) ;; \
      *) exit 1 ;; \
    esac && rm /tmp/requirements-docling.txt /tmp/download_docling_models.py /tmp/docling_model_hashes.json

# Download the pinned RapidOCR and RapidTable ONNX weights during build and
# verify their SHA-256; any failure aborts the build (runtime never downloads).
# Script is used instead of inline python -c to avoid Coolify ARG injection bug
# with multi-line backslash-continued RUN commands.
COPY scripts/download_models.py /tmp/download_models.py
COPY app/services/rapid_ocr_models.py /tmp/rapid_ocr_models.py
RUN python /tmp/download_models.py && rm /tmp/download_models.py /tmp/rapid_ocr_models.py
# rapid-table creates <site-packages>/rapid_table/models on import (for its
# runtime downloader, which the engine never uses). Create it here as root so
# the import works as the non-root runtime user.
RUN python -c "import rapid_table"

# Copy application code
COPY app/ ./app/
COPY LICENSE NOTICE.md README.md third-party-sources.json ./
RUN find /app/app -type d -name __pycache__ -prune -exec rm -r -- {} + && \
    find /app/app -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete

# The verifier stage downloads the advertised public archive and compares all
# runtime/build inputs before emitting this marker. Referencing the stage here
# makes that proof a required dependency of the final image under BuildKit.
COPY --from=source-verifier /source-commit.verified /app/build-commit
RUN test "$(cat /app/build-commit)" = "$SOURCE_COMMIT" && chmod 0444 /app/build-commit
LABEL org.opencontainers.image.source="https://github.com/TaxScout-ai/pdf-engine-toolbox"
LABEL org.opencontainers.image.licenses="AGPL-3.0-only"
LABEL org.opencontainers.image.revision=$SOURCE_COMMIT

# Create non-root user and cache/temp directories
RUN useradd -m -r appuser && \
    mkdir -p /app/cache /data /tmp/libreoffice && \
    chown -R appuser:appuser /app/cache /data /tmp/libreoffice /home/appuser

USER appuser
# Fail the build if a model runtime cannot be imported by the runtime user.
RUN python -c "import rapid_table, rapidocr, onnxruntime"

# The image carries a verified revision, so refuse to serve without one rather
# than fall back to advertising the mutable main branch as Corresponding Source.
ENV REQUIRE_BUILD_IDENTITY=true
ENV PYTHONDONTWRITEBYTECODE=1
ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
# onnxruntime 1.30.0 tries to reach Microsoft's telemetry collector unless told
# not to: 3 connection attempts in 25 s after one inference, 0 with this set
# (TAX-16616). The service has a way out, so the switch must be in the image.
ENV ORT_DISABLE_TELEMETRY=1

# Expose port
EXPOSE 8000

# Optional offline model preparation precedes readiness. A successful probe
# ends the startup grace immediately; normal failure detection is unchanged.
HEALTHCHECK --start-period=240s --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]

# Run with uvicorn. The explicit exec preserves signal delivery while allowing
# WORKERS to remain runtime-configurable.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers \"${WORKERS:-1}\""]
