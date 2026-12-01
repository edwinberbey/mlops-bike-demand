"""Fase 1 — prueba de humo: un contenedor que NO es MLflow sube y baja un artifact.

Uso (con el stack arriba):
    docker compose exec airflow-scheduler python /opt/airflow/scripts/smoke_mlflow.py
"""
import os
import tempfile
from pathlib import Path

import mlflow

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
mlflow.set_experiment("smoke-test")

with mlflow.start_run(run_name="smoke") as run:
    mlflow.log_param("check", "artifact-roundtrip")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "hello.txt"
        p.write_text("hola desde airflow")
        mlflow.log_artifact(str(p))
    artifact_uri = run.info.artifact_uri

print(f"artifact_uri = {artifact_uri}")
assert artifact_uri.startswith("mlflow-artifacts:/"), (
    "Los artifacts NO pasan por el server: revisa --serve-artifacts/--artifacts-destination"
)

local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="hello.txt")
content = Path(local).read_text()
assert content == "hola desde airflow", content
print("OK: artifact subido y descargado a través del MLflow server")
