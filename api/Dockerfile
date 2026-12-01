FROM python:3.12-slim

WORKDIR /app

# Mismo árbol de dependencias que la imagen que entrena (Airflow): requirements/ml.lock
COPY requirements/ml.lock /tmp/ml.lock
RUN pip install --no-cache-dir -r /tmp/ml.lock

# Código compartido (contrato de features, registry, config) + la API
COPY src /app/src
COPY api/main.py /app/main.py
ENV PYTHONPATH=/app/src

# Usuario sin privilegios
RUN useradd --create-home --uid 10001 api
USER api

EXPOSE 8000
# 1 worker: cada worker tendría su propia copia del modelo y /reload solo cambiaría una
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
