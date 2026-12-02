FROM python:3.12-slim

WORKDIR /app

# Same dependency tree as the training image (Airflow): requirements/ml.lock
COPY requirements/ml.lock /tmp/ml.lock
RUN pip install --no-cache-dir -r /tmp/ml.lock

# Shared code (feature contract, registry, config) + the API
COPY src /app/src
COPY api/main.py /app/main.py
ENV PYTHONPATH=/app/src

# Unprivileged user
RUN useradd --create-home --uid 10001 api
USER api

EXPOSE 8000
# 1 worker: each worker would hold its own model copy and /reload would only swap one
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
