FROM python:3.12-slim

# Misma versión de MLflow que los clientes (Airflow y API)
RUN pip install --no-cache-dir mlflow==3.18.0 psycopg2-binary==2.9.12

EXPOSE 5000
