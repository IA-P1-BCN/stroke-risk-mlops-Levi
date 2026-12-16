FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TF_NUM_INTEROP_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    KERAS_HOME=/tmp/.keras \
    MODELOS_DIR=/app/modelos \
    DATABASE_URL=sqlite:////tmp/predictions.db \
    PORT=8000

WORKDIR /app

ARG APT_CACHE_BUST=default

# hadolint ignore=DL3005
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --create-home appuser

COPY requirements-api.txt ./

# hadolint ignore=DL3013
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements-api.txt \
    && pip uninstall -y setuptools wheel pip \
    && rm -rf /usr/local/lib/python3.12/ensurepip /usr/share/python-wheels \
    && find /usr/local \( -name "setuptools-*.whl" -o -name "*bom*.json" -o -name "*.spdx*" \) -exec rm -rf {} +

COPY src/__init__.py src/preprocesado.py ./src/
COPY api/ ./api/
COPY modelos/config.json modelos/preprocesador.joblib modelos/modelo_final.keras ./modelos/

RUN chown -R 10001:10001 /app

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4)"]

CMD ["sh", "-c", "exec uvicorn api.app:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1"]
