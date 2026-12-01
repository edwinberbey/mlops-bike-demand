"""Fase 4: log de predicciones, simulación vía API, monitoreo y corrida offline."""

import importlib
import sys
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import pytest
from fastapi.testclient import TestClient

from bike import config, store

API_DIR = Path(__file__).resolve().parents[1] / "api"


@pytest.fixture
def env(raw_dir, tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    monkeypatch.setattr(config, "EXPERIMENT_NAME", "test-mon")
    monkeypatch.setattr(config, "MONITORING_EXPERIMENT", "test-mon-monitoring")
    monkeypatch.setattr(config, "MODEL_NAME", "test-mon-model")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)
    yield store.get_engine(f"sqlite:///{tmp_path / 'bike.db'}")
    mlflow.set_tracking_uri(None)


def _row(ts, y_pred):
    return {
        "ts": ts,
        "week": 4,
        "y_pred": y_pred,
        "y_true": 10.0,
        "model_version": "1",
        "request_id": "r",
        "served_at": datetime.now(UTC),
    }


def test_upsert_is_idempotent(env):
    ts = datetime(2011, 1, 29, 8)
    store.upsert_predictions(env, [_row(ts, 1.0)])
    store.upsert_predictions(env, [_row(ts, 2.0)])  # misma hora: reemplaza, no duplica
    wk = store.load_week(env, 4)
    assert len(wk) == 1 and wk["y_pred"].iat[0] == 2.0


def test_simulate_then_monitor(env):
    from bike.monitor import monitor_week
    from bike.simulate import simulate_week
    from bike.train import train

    train()  # v1 -> champion
    sys.path.insert(0, str(API_DIR))
    try:
        api = importlib.reload(importlib.import_module("main"))
    finally:
        sys.path.remove(str(API_DIR))
    with TestClient(api.app) as client:
        r = simulate_week(4, client=client, engine=env)
        assert r["skipped"] is False
        again = simulate_week(4, client=client, engine=env)  # ya servida: no re-predice
        forced = simulate_week(4, client=client, engine=env, force=True)  # upsert, no duplica
    assert again["skipped"] is True and forced["skipped"] is False
    assert r["n"] == 7 * 24 and r["model_version"] == "1"
    assert len(store.load_week(env, 4)) == 7 * 24

    m = monitor_week(4, engine=env)
    assert m["mae"] == pytest.approx(r["mae"])
    assert 0 <= m["drift_share"] <= 1 and Path(m["report"]).exists()
    assert m["wape"] == pytest.approx(m["mae"] / m["y_true_mean"])
    assert set(m["drifted_columns"]) <= {"temp", "atemp", "hum", "windspeed", "weathersit"}
    runs = mlflow.search_runs(experiment_names=["test-mon-monitoring"])
    assert len(runs) == 1 and runs["tags.week"].iat[0] == "4"


def test_offline_policy(raw_dir, monkeypatch):
    from bike.data import load_hourly
    from bike.offline import plot, run_grid, simulate_policy, summarize

    df, _ = load_hourly()
    never = simulate_policy(df, wape_threshold=1e9, margin=0.05)
    assert not never["triggered"].any()
    # sin retrain = modelo estático (tolerancia: predict en paralelo suma en distinto orden)
    assert never["mae"].to_numpy() == pytest.approx(never["static_mae"].to_numpy())

    always = simulate_policy(df, wape_threshold=-1.0, margin=0.0)
    assert always["triggered"].all()
    s = summarize(always)
    assert s["promoted"] + s["rejected"] == s["triggered"] == s["weeks"]

    every2 = simulate_policy(df, every_n_weeks=2, margin=0.0)
    assert list(every2["triggered"]) == [(i + 1) % 2 == 0 for i in range(len(every2))]
    with pytest.raises(ValueError):
        simulate_policy(df)  # sin disparador
    # híbrida: calendario O error; el contador se reinicia con cada retrain
    hyb = simulate_policy(df, every_n_weeks=3, wape_threshold=1e9, margin=0.0)
    assert list(hyb["triggered"]) == [(i + 1) % 3 == 0 for i in range(len(hyb))]
    assert set(hyb.loc[hyb["triggered"], "trigger"]) == {"calendario"}
    hyb_err = simulate_policy(df, every_n_weeks=3, wape_threshold=-1.0, margin=0.0)
    assert hyb_err["triggered"].all() and set(hyb_err["trigger"]) == {"error"}

    # selección/reporte: con datos sintéticos (semanas 4-9) se reparten 4-6 / 7-9
    monkeypatch.setattr(config, "SELECTION_WEEKS", range(4, 7))
    monkeypatch.setattr(config, "REPORT_WEEKS", range(7, 10))
    assert summarize(always, config.SELECTION_WEEKS)["weeks"] == 3
    assert plot(always, 0.3, 0.0, raw_dir / "x.png").exists()
    g = run_grid(df, margin=0.05, grid=[("WAPE", -1.0), ("calendario", 3), ("híbrida", (3, 1e9))])
    assert list(g["retrains_2011"]) == [3, 1, 1] and list(g["retrains_2012"]) == [3, 1, 1]
    assert list(g["por_error_2011"]) == [3, 0, 0]
