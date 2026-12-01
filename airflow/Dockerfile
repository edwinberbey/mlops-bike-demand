FROM apache/airflow:3.3.1-python3.12

COPY requirements/ml.lock /tmp/ml.lock
COPY requirements/constraints-airflow-3.3.1-py3.12.txt /tmp/constraints.txt

# Patrón oficial: reinstalar apache-airflow junto a las dependencias extra
# para que pip no lo actualice/degrade por accidente. ml.lock fija TODO el árbol de ML.
RUN pip install --no-cache-dir "apache-airflow==3.3.1" -r /tmp/ml.lock -c /tmp/constraints.txt
