"""API contra un MLflow local (sqlite) con un modelo entrenado sobre datos sintéticos."""

import importlib
import sys
from pathlib import Path

import mlflow
import pytest
from fastapi.testclient import TestClient

from bike import config

API_DIR = Path(__file__).resolve().parents[1] / "api"

SAMPLE = {
    "season": 1, "yr": 0, "mnth": 2, "hr": 8, "holiday": 0, "weekday": 2,
    "workingday": 1, "weathersit": 1, "temp": 0.3, "atemp": 0.28, "hum": 0.6,
    "windspeed": 0.2,
}  # fmt: skip


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    monkeypatch.setattr(config, "EXPERIMENT_NAME", "test-api")
    monkeypatch.setattr(config, "MODEL_NAME", "test-api-model")
    yield
    mlflow.set_tracking_uri(None)


def _api():
    sys.path.insert(0, str(API_DIR))
    try:
        return importlib.reload(importlib.import_module("main"))
    finally:
        sys.path.remove(str(API_DIR))


def test_without_champion_health_is_503(raw_dir, local_mlflow):
    with TestClient(_api().app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json={"instances": [SAMPLE]}).status_code == 503


def test_predict_with_ints_from_json(raw_dir, local_mlflow):
    from bike.train import train

    train()
    with TestClient(_api().app) as c:
        assert c.get("/health").json()["model_version"] == "1"
        r = c.post("/predict", json={"instances": [SAMPLE, {**SAMPLE, "hr": 3}]})
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["predictions"]) == 2 and body["model_version"] == "1"
        assert all(p >= 0 for p in body["predictions"])
        info = c.get("/model-info").json()
        assert "holdout_mae" in info["metrics"] and info["alias"] == "champion"


@pytest.mark.parametrize(
    "bad",
    [{"hr": 24}, {"weathersit": 0}, {"temp": 1.5}, {"extra_col": 1}],
)
def test_invalid_input_is_422(raw_dir, local_mlflow, bad):
    from bike.train import train

    train()
    with TestClient(_api().app) as c:
        assert c.post("/predict", json={"instances": [{**SAMPLE, **bad}]}).status_code == 422
        assert c.post("/predict", json={"instances": []}).status_code == 422


def test_reload_picks_up_new_champion_without_restart(raw_dir, local_mlflow):
    from bike import registry
    from bike.train import train

    train()  # v1 -> champion
    with TestClient(_api().app) as c:
        assert c.get("/health").json()["model_version"] == "1"
        r2 = train(bootstrap_champion=False)  # v2 sin alias
        registry.set_champion(r2["version"], "test")
        assert c.get("/health").json()["model_version"] == "1"  # aún no recarga
        r = c.post("/reload").json()
        assert r == {"previous_version": "1", "current_version": "2", "changed": True}
        assert c.post("/predict", json={"instances": [SAMPLE]}).json()["model_version"] == "2"
