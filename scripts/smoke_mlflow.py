"""Phase 1 smoke test: a container that is NOT MLflow uploads and downloads an artifact.

Usage (with the stack up):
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
        p.write_text("hello from airflow")
        mlflow.log_artifact(str(p))
    artifact_uri = run.info.artifact_uri

print(f"artifact_uri = {artifact_uri}")
assert artifact_uri.startswith("mlflow-artifacts:/"), (
    "Artifacts are NOT going through the server: check --serve-artifacts/--artifacts-destination"
)

local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="hello.txt")
content = Path(local).read_text()
assert content == "hello from airflow", content
print("OK: artifact uploaded and downloaded through the MLflow server")
