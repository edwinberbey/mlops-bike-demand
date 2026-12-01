FROM python:3.12-slim

# Mismo árbol de dependencias que los clientes: solo lo necesario, fijado por ml.lock
COPY requirements/ml.lock /tmp/ml.lock
RUN pip install --no-cache-dir mlflow psycopg2-binary -c /tmp/ml.lock

EXPOSE 5000
