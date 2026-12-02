"""Trains against a local MLflow (file store) to verify registration, alias and determinism."""

import mlflow
import pytest

from bike import config, registry


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    monkeypatch.setattr(config, "EXPERIMENT_NAME", "test-bike")
    monkeypatch.setattr(config, "MODEL_NAME", "test-bike-demand")
    yield
    mlflow.set_tracking_uri(None)


def test_train_registers_and_bootstraps_champion(raw_dir, local_mlflow):
    from bike.train import train

    r1 = train()
    assert r1["promoted"] is True and str(r1["version"]) == "1"
    assert str(registry.get_champion().version) == "1"

    # Second run: same seed => same metrics; doesn't steal the alias
    r2 = train()
    assert r2["promoted"] is False and str(r2["version"]) == "2"
    assert r2["holdout_mae"] == pytest.approx(r1["holdout_mae"])
    assert str(registry.get_champion().version) == "1"

    run = mlflow.get_run(r1["run_id"])
    for tag in ["train_start", "train_end", "holdout_start", "data_sha256", "git_sha"]:
        assert tag in run.data.tags
    assert run.data.tags["train_start"] == "2011-01-01"
    assert run.data.tags["holdout_start"] == "2011-01-22"
    assert run.data.tags["train_end"] == "2011-01-21"
    assert run.data.tags["holdout_end"] == "2011-01-28"


def test_champion_loads_by_alias_and_predicts(raw_dir, local_mlflow):
    """What the API will do: load models:/<name>@champion and predict."""
    from bike.data import load_hourly, slice_weeks
    from bike.features import split_xy
    from bike.train import train

    train()
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
    df, _ = load_hourly()
    X, _ = split_xy(slice_weeks(df, 4, 1))
    preds = model.predict(X)
    assert len(preds) == len(X) and (preds >= 0).all()


def test_raw_int64_input_is_rejected_but_contract_works(raw_dir, local_mlflow):
    """A client sends hr=8 (int64): without to_model_input MLflow rejects it."""
    from bike.data import load_hourly, slice_weeks
    from bike.features import MODEL_FEATURES, to_model_input
    from bike.train import train

    train()
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
    df, _ = load_hourly()
    raw = slice_weeks(df, 4, 1)  # int64 columns as they come from the CSV / JSON
    assert raw["hr"].dtype.kind == "i"
    with pytest.raises(mlflow.exceptions.MlflowException):
        model.predict(raw[MODEL_FEATURES])
    assert len(model.predict(to_model_input(raw))) == len(raw)


def test_baseline_and_oob_are_logged(raw_dir, local_mlflow):
    from bike.train import train

    r = train()
    m = mlflow.get_run(r["run_id"]).data.metrics
    for k in ["oob_mae", "baseline_holdout_mae", "holdout_cnt_mean"]:
        assert k in m and m[k] >= 0
