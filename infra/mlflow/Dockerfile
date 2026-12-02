FROM python:3.12-slim

# Same dependency tree as the clients: only what's needed, pinned by ml.lock
COPY requirements/ml.lock /tmp/ml.lock
RUN pip install --no-cache-dir mlflow psycopg2-binary -c /tmp/ml.lock

EXPOSE 5000
