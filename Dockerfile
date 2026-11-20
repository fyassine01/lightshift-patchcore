FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-service.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt -r requirements-service.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-build-isolation --no-deps -e .
COPY app ./app
COPY artifacts/models ./artifacts/models
COPY results/pilot/comparison.csv results/pilot/demo_check.json ./results/pilot/
COPY results/pixel/localization_example.npz ./results/pixel/
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.service:app", "--host", "0.0.0.0", "--port", "8000"]
