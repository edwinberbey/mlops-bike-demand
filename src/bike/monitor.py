"""Monitoreo semanal: MAE y WAPE reales de la semana + data drift de clima (Evidently, solo
diagnóstico) contra la ventana
con la que se entrenó el modelo que sirvió esa semana. Todo se registra en MLflow.

Uso dentro del contenedor:
    docker compose exec airflow-scheduler python -m bike.monitor --from-week 4 --to-week 8
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mlflow
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from mlflow import MlflowClient

from bike import config, store
from bike.data import load_hourly, slice_weeks, week_bounds
from bike.evaluate import regression_metrics
from bike.features import DRIFT_CATEGORICAL, DRIFT_NUMERICAL

log = logging.getLogger(__name__)

DRIFT_COLUMNS = DRIFT_NUMERICAL + DRIFT_CATEGORICAL


def drift_summary(reference: pd.DataFrame, current: pd.DataFrame):
    """Corre DataDriftPreset solo sobre las columnas de DRIFT_* y devuelve (resumen, snapshot)."""
    dd = DataDefinition(numerical_columns=DRIFT_NUMERICAL, categorical_columns=DRIFT_CATEGORICAL)
    snapshot = Report([DataDriftPreset(columns=DRIFT_COLUMNS)]).run(
        current_data=Dataset.from_pandas(current[DRIFT_COLUMNS], data_definition=dd),
        reference_data=Dataset.from_pandas(reference[DRIFT_COLUMNS], data_definition=dd),
    )
    summary = {"drifted_columns": []}
    for m in snapshot.dict()["metrics"]:
        kind = m["config"]["type"].rsplit(":", 1)[-1]
        if kind == "DriftedColumnsCount":
            summary["n_drifted"] = int(m["value"]["count"])
            summary["drift_share"] = float(m["value"]["share"])
        elif kind == "ValueDrift":
            method, thr, val = m["config"]["method"], m["config"]["threshold"], m["value"]
            drifted = val < thr if "p_value" in method else val >= thr
            if drifted:
                summary["drifted_columns"].append(m["config"]["column"])
    return summary, snapshot


def reference_window(model_version: str) -> tuple[int, int]:
    """(semana inicial, n semanas) con que se entrenó esa versión, leído de su run en MLflow."""
    client = MlflowClient()
    run = client.get_run(client.get_model_version(config.MODEL_NAME, model_version).run_id)
    return int(run.data.tags["train_start_week"]), int(run.data.params["train_weeks"])


def monitor_week(week: int, df: pd.DataFrame | None = None, engine=None) -> dict:
    engine = engine or store.get_engine()
    preds = store.load_week(engine, week)
    if preds.empty:
        raise ValueError(f"No hay predicciones guardadas para la semana {week}")
    if df is None:
        df, _ = load_hourly()

    version = preds["model_version"].mode().iat[0]  # versión que sirvió la semana
    ref_start, ref_weeks = reference_window(version)
    reference = slice_weeks(df, ref_start, ref_weeks)
    current = slice_weeks(df, week, 1)

    perf = regression_metrics(preds["y_true"], preds["y_pred"])
    drift, snapshot = drift_summary(reference, current)
    wape_alert = config.WAPE_THRESHOLD is not None and perf["wape"] > config.WAPE_THRESHOLD

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    html = Path(config.REPORTS_DIR) / f"drift_week_{week:03d}.html"
    snapshot.save_html(str(html))

    start, _ = week_bounds(week)
    result = {
        "week": week,
        "week_start": start.date().isoformat(),
        "model_version": version,
        "mae": perf["mae"],
        "rmse": perf["rmse"],
        "wape": perf["wape"],
        "y_true_mean": float(preds["y_true"].mean()),
        "drift_share": drift["drift_share"],
        "n_drifted": drift["n_drifted"],
        "drifted_columns": drift["drifted_columns"],
        "wape_alert": wape_alert,
        "retrain_recommended": wape_alert,  # decide el error; el drift es solo diagnóstico
        "report": str(html),
    }

    mlflow.set_experiment(config.MONITORING_EXPERIMENT)
    existing = mlflow.search_runs(
        experiment_names=[config.MONITORING_EXPERIMENT],
        filter_string=f"tags.week = '{week}' and attributes.status = 'FINISHED'",
        max_results=1,
    )
    if len(existing):  # reintento o rerun: no duplicar el run de la semana
        result["mlflow_run_id"] = existing["run_id"].iat[0]
        log.info("Semana %d ya monitoreada en MLflow (run %s)", week, result["mlflow_run_id"])
        return result
    with mlflow.start_run(run_name=f"week_{week:03d}") as run:
        result["mlflow_run_id"] = run.info.run_id
        mlflow.log_metrics(
            {
                k: float(result[k])
                for k in ["mae", "rmse", "wape", "y_true_mean", "drift_share", "n_drifted"]
            }
            | {"wape_alert": int(wape_alert)}
        )
        mlflow.set_tags(
            {
                "week": week,
                "week_start": result["week_start"],
                "model_version": version,
                "reference_weeks": f"{ref_start}-{ref_start + ref_weeks - 1}",
                "drifted_columns": ",".join(drift["drifted_columns"]) or "-",
            }
        )
        mlflow.log_artifact(str(html), artifact_path="evidently")
    log.info("Monitoreo: %s", {k: v for k, v in result.items() if k != "report"})
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-week", type=int, default=config.FIRST_PRODUCTION_WEEK)
    p.add_argument("--to-week", type=int, required=True)
    a = p.parse_args()
    df, _ = load_hourly()
    engine = store.get_engine()
    for w in range(a.from_week, a.to_week + 1):
        r = monitor_week(w, df=df, engine=engine)
        cols = ",".join(r["drifted_columns"]) or "-"
        print(
            f"semana {w:3d} ({r['week_start']})  v{r['model_version']}  MAE={r['mae']:6.2f}  "
            f"WAPE={r['wape']:.0%}  drift={r['drift_share']:.0%} [{cols}]  "
            f"retrain={r['retrain_recommended']}"
        )


if __name__ == "__main__":
    main()
