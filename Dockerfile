FROM python:3.12.16-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true
WORKDIR /app

FROM base AS tracking
COPY requirements-mlflow.txt .
RUN pip install --no-cache-dir -r requirements-mlflow.txt
ENTRYPOINT ["mlflow","server"]

FROM base AS api
COPY requirements-lab4.txt .
RUN pip install --no-cache-dir -r requirements-lab4.txt
COPY src src
COPY data/assignments.json data/corpus.jsonl data/submissions.jsonl data/
COPY artifacts/lab2/experiment.json artifacts/lab2/
ENV PYTHONPATH=/app/src LAB4_STATE=/state LAB4_AUTH=/run/lab4/auth.json
CMD ["python","-m","uvicorn","lab4.api:factory","--factory","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log"]
