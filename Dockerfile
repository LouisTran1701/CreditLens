FROM python:3.14-slim AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project \
      --prune lightgbm --prune matplotlib --prune seaborn -o requirements.txt \
    && uv venv /opt/venv \
    && uv pip install --no-cache --require-hashes --python /opt/venv/bin/python -r requirements.txt

FROM python:3.14-slim
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MODEL_SECRET_FILE=/etc/secrets/mlp_pipeline.joblib.b64
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY api/*.py api/
COPY src/__init__.py src/config.py src/features.py src/schema.py src/inference.py src/
COPY examples/application.json examples/
COPY results/metrics/*.json results/metrics/
COPY results/insights.json results/refit_comparison.csv results/
USER 10001:10001
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1 --no-access-log"]
