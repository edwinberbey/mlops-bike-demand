"""Entrena un RandomForest sobre una ventana de semanas, lo evalúa en la semana siguiente
(que no vio) y lo registra en MLflow.

Uso dentro del contenedor:
    docker compose exec airflow-scheduler python -m bike.train            # v1 (bootstrap)
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import timedelta

import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestRegressor

from bike import config, registry
from bike.data import load_hourly, slice_weeks, week_bounds
from bike.evaluate import regression_metrics, seasonal_baseline
from bike.features import MODEL_FEATURES, TARGET, split_xy

log = logging.getLogger(__name__)

SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def train(
    train_start_week: int = config.V1_TRAIN_START_WEEK,
    train_weeks: int = config.TRAIN_WEEKS,
    holdout_week: int = config.V1_HOLDOUT_WEEK,
    bootstrap_champion: bool = True,
    run_name: str | None = None,
    version_tags: dict[str, str] | None = None,
    run_tags: dict[str, str] | None = None,
) -> dict:
    """Devuelve run_id, versión registrada y métricas del holdout."""
    if holdout_week < train_start_week + train_weeks:
        raise ValueError("El holdout debe ser posterior a la ventana de entrenamiento")

    df, data_sha256 = load_hourly()
    train_df = slice_weeks(df, train_start_week, train_weeks)
    holdout_df = slice_weeks(df, holdout_week, 1)
    if train_df.empty or holdout_df.empty:
        raise ValueError("Ventana sin datos: revisa las semanas pedidas")
    X_train, y_train = split_xy(train_df)
    X_hold, y_hold = split_xy(holdout_df)

    train_start, _ = week_bounds(train_start_week)
    _, train_end = week_bounds(train_start_week + train_weeks - 1)
    hold_start, hold_end = week_bounds(holdout_week)

    mlflow.set_experiment(config.EXPERIMENT_NAME)
    run_name = run_name or f"rf_w{train_start_week}-{train_start_week + train_weeks - 1}"
    with mlflow.start_run(run_name=run_name, tags=run_tags) as run:
        model = RandomForestRegressor(**config.RF_PARAMS).fit(X_train, y_train)
        train_m = regression_metrics(y_train, model.predict(X_train))
        hold_pred = model.predict(X_hold)
        hold_m = regression_metrics(y_hold, hold_pred)
        oob_m = regression_metrics(y_train, model.oob_prediction_)
        base_m = regression_metrics(y_hold, seasonal_baseline(train_df, holdout_df, TARGET))

        mlflow.log_params(
            {
                **config.RF_PARAMS,
                "model": "RandomForestRegressor",
                "train_weeks": train_weeks,
                "n_features": len(MODEL_FEATURES),
            }
        )
        mlflow.log_metrics(
            {
                "train_mae": train_m["mae"],
                "train_rmse": train_m["rmse"],
                "holdout_mae": hold_m["mae"],
                "holdout_rmse": hold_m["rmse"],
                "oob_mae": oob_m["mae"],
                "baseline_holdout_mae": base_m["mae"],
                "holdout_cnt_mean": float(y_hold.mean()),
                "n_train_rows": len(train_df),
                "n_holdout_rows": len(holdout_df),
            }
        )
        mlflow.set_tags(
            {
                "train_start": train_start.date().isoformat(),
                "train_end": (train_end - timedelta(days=1)).date().isoformat(),  # inclusivo
                "holdout_start": hold_start.date().isoformat(),
                "holdout_end": (hold_end - timedelta(days=1)).date().isoformat(),  # inclusivo
                "train_start_week": train_start_week,
                "holdout_week": holdout_week,
                "data_sha256": data_sha256,
                "git_sha": os.environ.get("GIT_SHA", "unknown"),
            }
        )
        mlflow.log_input(
            mlflow.data.from_pandas(
                X_train.assign(**{TARGET: y_train}), name="train", targets=TARGET
            ),
            context="training",
        )
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=infer_signature(X_train, model.predict(X_train.head(50))),
            input_example=X_train.head(5),
            registered_model_name=config.MODEL_NAME,
            # MLflow 3 guarda sklearn con skops (no ejecuta código al cargar, a diferencia de
            # pickle). Los árboles del RandomForest se declaran como tipo confiable.
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        version = info.registered_model_version
        for k, v in (version_tags or {}).items():
            MlflowClient().set_model_version_tag(config.MODEL_NAME, str(version), k, str(v))

    promoted = False
    if bootstrap_champion and registry.get_champion() is None:
        registry.set_champion(version, reason="bootstrap: primer modelo registrado")
        promoted = True

    result = {
        "run_id": run.info.run_id,
        "version": version,
        "promoted": promoted,
        "holdout_mae": hold_m["mae"],
        "holdout_rmse": hold_m["rmse"],
        "train_mae": train_m["mae"],
        "oob_mae": oob_m["mae"],
        "baseline_holdout_mae": base_m["mae"],
        "holdout_cnt_mean": float(y_hold.mean()),
    }
    log.info("Resultado: %s", result)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-start-week", type=int, default=config.V1_TRAIN_START_WEEK)
    p.add_argument("--train-weeks", type=int, default=config.TRAIN_WEEKS)
    p.add_argument("--holdout-week", type=int, default=config.V1_HOLDOUT_WEEK)
    p.add_argument("--no-bootstrap", action="store_true", help="no asignar @champion")
    p.add_argument("--run-name")
    a = p.parse_args()
    r = train(a.train_start_week, a.train_weeks, a.holdout_week, not a.no_bootstrap, a.run_name)
    print(
        f"\nrun_id={r['run_id']}  version={r['version']}  champion_nuevo={r['promoted']}\n"
        f"holdout MAE={r['holdout_mae']:.2f}  RMSE={r['holdout_rmse']:.2f}  "
        f"| baseline MAE={r['baseline_holdout_mae']:.2f}  OOB MAE={r['oob_mae']:.2f}  "
        f"train MAE={r['train_mae']:.2f}  cnt medio holdout={r['holdout_cnt_mean']:.1f}"
    )


if __name__ == "__main__":
    main()
