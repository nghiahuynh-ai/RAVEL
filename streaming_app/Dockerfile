FROM python:3.12-slim-bookworm AS api
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY streaming_app/requirements-api.txt /tmp/requirements-api.txt
RUN pip install --no-cache-dir -r /tmp/requirements-api.txt \
    && useradd --uid 10001 --create-home app \
    && mkdir -p /app/streaming_app/data \
    && chown -R app:app /app/streaming_app/data
COPY streaming_app /app/streaming_app
USER app
CMD ["python", "-m", "streaming_app.service.grpc_server", "--listen", "0.0.0.0:50051"]

FROM api AS worker
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng libgomp1 libnuma1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r /app/streaming_app/requirements-worker.lock.txt
COPY momovoice /app/momovoice
ENV XDG_CACHE_HOME=/tmp/momovoice-cache
USER app
CMD ["python", "-m", "streaming_app.service.worker"]
