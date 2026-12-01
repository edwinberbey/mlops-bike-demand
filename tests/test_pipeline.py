"""Fase 5: mapeo semana<->fecha, decisión, challenger idempotente, gate, reload y rollback."""

import importlib
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import mlflow
import pytest
from fastapi.testclient import TestClient

from bike import config, registry, store
from bike.pipeline import (
    decide,
    evaluate_and_promote,
    logical_date_for,
    train_challenger,
    week_for,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def env(raw_dir, tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    monkeypatch.setattr(config, "EXPERIMENT_NAME", "test-pipe")
    monkeypatch.setattr(config, "MONITORING_EXPERIMENT", "test-pipe-mon")
    monkeypatch.setattr(config, "MODEL_NAME", "test-pipe-model")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "RETRAIN_EVERY_N_WEEKS", 5)
    monkeypatch.setattr(config, "WAPE_THRESHOLD", 0.35)
    monkeypatch.setattr(config, "PROMOTION_MARGIN", 0.05)
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)
    yield store.get_engine(f"sqlite:///{tmp_path / 'bike.db'}")
    mlflow.set_tracking_uri(None)


def _api_client():
    sys.path.insert(0, str(ROOT / "api"))
    try:
        api = importlib.reload(importlib.import_module("main"))
    finally:
        sys.path.remove(str(ROOT / "api"))
    return TestClient(api.app)


def test_week_mapping():
    assert logical_date_for(4) == datetime(2011, 2, 5, tzinfo=UTC)
    assert week_for(datetime(2011, 2, 5, tzinfo=UTC)) == 4
    assert week_for(date(2012, 12, 29)) == 103
    for w in (4, 52, 103):
        assert week_for(logical_date_for(w)) == w
    with pytest.raises(ValueError):
        week_for(date(2011, 2, 6))  # domingo: no es fin de semana simulada


def test_decide_calendar_and_error(env):
    assert [decide(w, 0.2, env)["retrain"] for w in range(4, 9)] == [False] * 4 + [True]
    assert decide(8, 0.2, env)["trigger"] == "calendario"
    assert decide(5, 0.9, env)["trigger"] == "error"  # red de seguridad
    store.record_retrain(env, {"week": 6, "trigger": "error", "champion_version": "1",
                               "champion_mae": 1.0, "challenger_version": "2",
                               "challenger_mae": 0.5, "promoted": True,
                               "decided_at": datetime.now(UTC)})  # fmt: skip
    # el calendario cuenta desde el último intento (semana 6): próximo en la 11
    assert [decide(w, 0.2, env)["retrain"] for w in range(7, 12)] == [False] * 4 + [True]


def test_challenger_gate_promote_reload_idempotent(env):
    from bike.monitor import monitor_week
    from bike.simulate import simulate_week
    from bike.train import train

    train()  # v1 -> champion
    with _api_client() as api:
        simulate_week(8, client=api, engine=env)
        mon = monitor_week(8, engine=env)
        mon_again = monitor_week(8, engine=env)  # rerun: no duplica el run de MLflow
        assert mon_again["mlflow_run_id"] == mon["mlflow_run_id"]

        ch = train_challenger(8)
        assert ch["reused"] is False and ch["version"] == "2"
        assert train_challenger(8)["reused"] is True  # retry: no registra otra versión

        better = {**ch, "mae": mon["mae"] * 0.5}  # forzamos un challenger claramente mejor
        d = evaluate_and_promote(8, better, mon["mae"], "1", "calendario", env, api)
        assert d["promoted"] is True
        assert str(registry.get_champion().version) == "2"
        assert api.get("/health").json()["model_version"] == "2"
        # idempotente: la semana ya está decidida
        assert (
            evaluate_and_promote(8, better, mon["mae"], "1", "calendario", env, api)[
                "challenger_version"
            ]
            == "2"
        )

        worse = {**ch, "mae": mon["mae"] * 0.99}  # mejora < 5%: se rechaza
        d9 = evaluate_and_promote(9, worse, mon["mae"], "2", "error", env, api)
        assert d9["promoted"] is False and str(registry.get_champion().version) == "2"


def test_rollback_when_reload_fails(env):
    from bike.train import train

    train()  # v1
    ch = train(bootstrap_champion=False)  # v2

    class BrokenAPI:
        def post(self, *a, **k):
            raise ConnectionError("API caída")

    with pytest.raises(RuntimeError, match="reload"):
        evaluate_and_promote(
            8, {"version": str(ch["version"]), "mae": 0.0}, 10.0, "1", "error", env, BrokenAPI()
        )
    assert str(registry.get_champion().version) == "1"  # alias devuelto
    assert store.get_retrain(env, 8) is None  # no quedó decisión registrada: el retry la rehace


def test_dag_structure():
    pytest.importorskip("airflow.sdk")
    # repo: airflow/dags ; contenedor de Airflow: /opt/airflow/dags
    dags_dir = next(d for d in (ROOT / "airflow" / "dags", ROOT / "dags") if d.is_dir())
    sys.path.insert(0, str(dags_dir))
    try:
        mod = importlib.import_module("weekly_pipeline")
    finally:
        sys.path.remove(str(dags_dir))
    dag = mod.dag
    assert dag.dag_id == "bike_weekly_pipeline" and dag.catchup and dag.max_active_runs == 1
    assert set(dag.task_ids) == {
        "simulate", "monitor", "decide", "skip_retrain",
        "retrain.train_challenger", "retrain.evaluate_and_promote",
    }  # fmt: skip
    assert dag.start_date == logical_date_for(config.FIRST_PRODUCTION_WEEK)
    assert all(t.depends_on_past for t in dag.tasks)
