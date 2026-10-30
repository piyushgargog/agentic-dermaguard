# DermaGuard web app: FastAPI backend + static UI (pattern taken from DocuLens's Dockerfile).
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get -y upgrade \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip "setuptools>=83"

# CPU-only PyTorch from PyTorch's own index: the default Linux wheel bundles several
# hundred MB of CUDA packages this server never uses.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

COPY dermaguard ./dermaguard
COPY web ./web
COPY configs ./configs

# Model weights are not in git. Mount them at run time:
#   docker run -v $PWD/runs:/app/runs:ro ...   (runs/<name>/model.pt + model.sha256)
RUN pip uninstall -y pip setuptools wheel

# Run as an unprivileged user, not root.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER 10001

ENV DERMAGUARD_DEVICE=cpu
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]

CMD ["uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "8000"]
