# The API, the built frontend and a freshly trained model in one image. Build from the repository root.

FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS python
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# XGBoost needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# The model is trained here, so it always matches the code and library versions in the image.
FROM python AS model
WORKDIR /app
ENV PYTHONPATH=/app:/app/backend
COPY backend/app backend/app
COPY ml ml
RUN python -m ml.training.train_product_model --reuse-params

FROM python AS runtime
WORKDIR /app
ENV PYTHONPATH=/app:/app/backend DATABASE_URL=sqlite:////data/ccrd.db
RUN useradd --create-home --uid 1000 ccrd && mkdir /data logs && chown ccrd /data logs
COPY backend backend
COPY ml ml
COPY scripts scripts
COPY --from=model /app/ml/artifacts ml/artifacts
COPY --from=frontend /build/dist frontend/dist
USER ccrd
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
# SECRET_KEY has no default: the container refuses to start without it.
CMD ["sh", "-c", "python -m app.database.migrate && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
