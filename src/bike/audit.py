"""Auditoría: ¿el DAG tomó las mismas decisiones que la corrida offline que eligió la política?

Compara, semana a semana, el MAE servido, si hubo retrain (y por qué) y si se promovió.

Uso dentro del contenedor:
    docker compose exec airflow-scheduler python -m bike.audit
"""

from __future__ import annotations

import argparse

import pandas as pd
from sqlalchemy import func, select

from bike import config, store
from bike.data import load_hourly
from bike.offline import simulate_policy


def dag_decisions(engine=None) -> pd.DataFrame:
    engine = engine or store.get_engine()
    p = store.predictions
    q = (
        select(p.c.week, func.avg(func.abs(p.c.y_pred - p.c.y_true)).label("mae"))
        .group_by(p.c.week)
        .order_by(p.c.week)
    )
    with engine.connect() as conn:
        maes = pd.read_sql(q, conn)
        log = pd.read_sql(select(store.retrain_log), conn)
    out = maes.merge(log[["week", "trigger", "promoted"]], on="week", how="left")
    out["trigger"] = out["trigger"].fillna("")
    out["promoted"] = out["promoted"].fillna(False).astype(bool)
    return out


def compare(dag: pd.DataFrame, df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df, _ = load_hourly()
    off = simulate_policy(
        df,
        wape_threshold=config.WAPE_THRESHOLD,
        margin=config.PROMOTION_MARGIN,
        every_n_weeks=config.RETRAIN_EVERY_N_WEEKS,
        last_week=int(dag["week"].max()),
    )
    m = dag.merge(
        off[["week", "mae", "trigger", "promoted"]], on="week", suffixes=("_dag", "_offline")
    )
    m["mae_diff"] = (m["mae_dag"] - m["mae_offline"]).abs()
    m["match"] = (
        (m["trigger_dag"] == m["trigger_offline"])
        & (m["promoted_dag"] == m["promoted_offline"])
        & (m["mae_diff"] < 1e-6 * m["mae_offline"].clip(lower=1))
    )
    return m


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    m = compare(dag_decisions())
    cols = ["week", "mae_dag", "mae_offline", "trigger_dag", "trigger_offline",
            "promoted_dag", "promoted_offline", "match"]  # fmt: skip
    print(m[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    bad = m[~m["match"]]
    print(f"\nsemanas={len(m)}  coinciden={int(m['match'].sum())}  difieren={len(bad)}")
    if len(bad):
        raise SystemExit(f"Semanas que difieren: {list(bad['week'])}")


if __name__ == "__main__":
    main()
