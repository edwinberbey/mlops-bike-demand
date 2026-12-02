FROM apache/airflow:3.3.1-python3.12

COPY requirements/ml.lock /tmp/ml.lock
COPY requirements/constraints-airflow-3.3.1-py3.12.txt /tmp/constraints.txt

# Official pattern: reinstall apache-airflow alongside the extra dependencies
# so pip doesn't upgrade/downgrade it by accident. ml.lock pins the WHOLE ML tree.
RUN pip install --no-cache-dir "apache-airflow==3.3.1" -r /tmp/ml.lock -c /tmp/constraints.txt
