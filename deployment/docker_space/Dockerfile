# Pixel landscape app for a Hugging Face Docker Space (CPU basic).
# One process on port 7860 serves the API (/api), the React app (/ and /admin)
# and the MLflow dashboard (/admin/mlflow, admin login required).

FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
 && pip install -r /app/requirements.txt
COPY --chown=user . /app
COPY --from=web --chown=user /web/dist /app/frontend/dist
USER user
# The Space disk is temporary: everything here can be rebuilt from Hugging Face.
ENV HOME=/home/user \
    DATA_DIR=/home/user/data \
    MLFLOW_LOCAL_DIR=/home/user/data/mlflow \
    HF_HOME=/home/user/data/hf \
    INFERENCE_MODE=local \
    MLFLOW_INTERNAL_URL=http://127.0.0.1:5000 \
    FRONTEND_DIST=/app/frontend/dist \
    CORS_ORIGINS=
EXPOSE 7860
CMD ["uvicorn", "backend.space:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
