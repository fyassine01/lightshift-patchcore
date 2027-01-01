# LightShift inspection API v2 (mock model by default). Build from the repository root:
#   docker build -f docker/api.Dockerfile -t lightshift-api:dev .
# No dataset, no pretrained weights and no result file is copied into the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    LIGHTSHIFT_MODEL=toy \
    LIGHTSHIFT_STORE_DIR=/data/store

WORKDIR /app
# CPU-only PyTorch (docs/AUDIT.md W13): the default wheel also pulls large GPU libraries.
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2
COPY requirements-api.txt ./
RUN python -m pip install --no-cache-dir -r requirements-api.txt

COPY src ./src
COPY app ./app

RUN useradd --create-home --uid 10001 lightshift \
    && mkdir -p /data/store && chown lightshift /data/store
USER lightshift
VOLUME ["/data/store"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
# Several workers are safe: calibrations live in /data/store, never in process memory.
CMD ["python", "-m", "uvicorn", "app.api_v2:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
