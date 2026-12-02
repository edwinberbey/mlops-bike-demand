"""API against a local MLflow (sqlite) with a model trained on synthetic data."""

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


@pytest.fixture(autouse=True)
def no_reload_token(monkeypatch):
    """Isolates tests from the environment: inside the container RELOAD_TOKEN comes from compose."""
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)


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
        assert all(p["y_pred"] >= 0 for p in body["predictions"])
        assert body["request_id"] and body["served_at"]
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
        r2 = train(bootstrap_champion=False)  # v2 without alias
        registry.set_champion(r2["version"], "test")
        assert c.get("/health").json()["model_version"] == "1"  # not reloaded yet
        r = c.post("/reload").json()
        assert r == {"previous_version": "1", "current_version": "2", "changed": True}
        assert c.post("/predict", json={"instances": [SAMPLE]}).json()["model_version"] == "2"


def test_ts_is_echoed_per_row(raw_dir, local_mlflow):
    from bike.train import train

    train()
    with TestClient(_api().app) as c:
        rows = [
            {**SAMPLE, "ts": "2011-02-01T08:00:00"},
            {**SAMPLE, "hr": 9, "ts": "2011-02-01T09:00:00"},
        ]
        preds = c.post("/predict", json={"instances": rows}).json()["predictions"]
        assert [p["ts"] for p in preds] == ["2011-02-01T08:00:00", "2011-02-01T09:00:00"]


def test_reload_requires_token_when_configured(raw_dir, local_mlflow, monkeypatch):
    from bike.train import train

    train()
    monkeypatch.setenv("RELOAD_TOKEN", "secreto")
    with TestClient(_api().app) as c:
        assert c.post("/reload").status_code == 401
        assert c.post("/reload", headers={"X-Reload-Token": "otro"}).status_code == 401
        assert c.post("/reload", headers={"X-Reload-Token": "secreto"}).status_code == 200


def test_reload_expected_version_mismatch_is_409(raw_dir, local_mlflow):
    from bike.train import train

    train()
    with TestClient(_api().app) as c:
        assert c.post("/reload", params={"expected_version": "7"}).status_code == 409
        assert c.post("/reload", params={"expected_version": "1"}).status_code == 200


def test_failed_reload_keeps_serving_previous_model(raw_dir, local_mlflow):
    from bike.train import train

    train()
    api = _api()
    with TestClient(api.app) as c:
        assert c.get("/health").json()["model_version"] == "1"

        def boom(expected_version=None):
            raise RuntimeError("MLflow down")

        api._load_champion = boom
        assert c.post("/reload").status_code == 503
        assert c.get("/health").json()["model_version"] == "1"
        assert c.post("/predict", json={"instances": [SAMPLE]}).status_code == 200
