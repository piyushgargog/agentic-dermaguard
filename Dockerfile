# DermaGuard web app (CPU inference). Model weights are mounted at runtime, never baked in:
#   docker run -d --restart unless-stopped -p 127.0.0.1:8000:8000 -v $PWD/runs:/app/runs:ro -v $PWD/reports:/app/reports:ro -v $PWD/outputs:/app/outputs dermaguard
# Full EC2 + HTTPS steps: deploy/README.md
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DERMAGUARD_DEVICE=cpu
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image ~1 GB instead of ~5 GB with CUDA
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY requirements.txt requirements-web.txt ./
RUN pip install -r requirements-web.txt

COPY dermaguard/ dermaguard/
COPY configs/ configs/
COPY web/ web/

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 8000
# Loading two models on a CPU instance takes a while; don't mark it unhealthy too early.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "8000"]
