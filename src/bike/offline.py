"""Corrida offline de la política de retrain sobre todo el dataset (sin API ni Airflow).

Para cada semana W de producción:
  1. el champion predice W y se mide su MAE;
  2. si MAE > umbral, se entrena un challenger con [W-k, W-1] y se evalúa sobre W
     (ninguno de los dos vio W);
  3. si el challenger mejora el MAE del champion en al menos `margin`, pasa a champion
     y sirve desde W+1. Si no, se rechaza.
Compara contra un modelo estático (v1 nunca reentrenado). Sirve para fijar MAE_THRESHOLD
y PROMOTION_MARGIN antes de cablear Airflow, y produce el gráfico principal del README.

Uso dentro del contenedor:
    docker compose exec airflow-scheduler python -m bike.offline --margin 0.05
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from bike import config
from bike.data import load_hourly, slice_weeks, week_bounds
from bike.features import split_xy

log = logging.getLogger(__name__)


def fit_rf(train_df: pd.DataFrame) -> RandomForestRegressor:
    X, y = split_xy(train_df)
    return RandomForestRegressor(**config.RF_PARAMS).fit(X, y)


def initial_champion(df: pd.DataFrame) -> tuple[RandomForestRegressor, float]:
    """El mismo modelo que v1 y su MAE en la semana de holdout."""
    model = fit_rf(slice_weeks(df, config.V1_TRAIN_START_WEEK, config.TRAIN_WEEKS))
    X, y = split_xy(slice_weeks(df, config.V1_HOLDOUT_WEEK, 1))
    return model, float(mean_absolute_error(y, model.predict(X)))


def simulate_policy(
    df: pd.DataFrame,
    mae_threshold: float,
    margin: float,
    train_weeks: int = config.TRAIN_WEEKS,
    first_week: int = config.FIRST_PRODUCTION_WEEK,
    last_week: int | None = None,
) -> pd.DataFrame:
    champion, _ = initial_champion(df)
    static = champion
    gen, champ_id = 1, "v1"
    rows, w = [], first_week
    while last_week is None or w <= last_week:
        wk = slice_weeks(df, w, 1)
        if len(wk) < 24:  # fin de los datos (o semana con menos de un día)
            break
        X, y = split_xy(wk)
        mae = float(mean_absolute_error(y, champion.predict(X)))
        row = {
            "week": w,
            "week_start": week_bounds(w)[0].date(),
            "y_mean": float(y.mean()),
            "champion": champ_id,
            "mae": mae,
            "static_mae": float(mean_absolute_error(y, static.predict(X))),
            "triggered": mae > mae_threshold,
            "challenger_mae": np.nan,
            "promoted": False,
        }
        if row["triggered"]:
            challenger = fit_rf(slice_weeks(df, w - train_weeks, train_weeks))
            row["challenger_mae"] = float(mean_absolute_error(y, challenger.predict(X)))
            if row["challenger_mae"] < mae * (1 - margin):
                gen += 1
                champion, champ_id, row["promoted"] = challenger, f"c{gen}", True
        rows.append(row)
        w += 1
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> dict:
    trig = int(res["triggered"].sum())
    prom = int(res["promoted"].sum())
    return {
        "weeks": len(res),
        "triggered": trig,
        "promoted": prom,
        "rejected": trig - prom,
        "mean_mae_static": float(res["static_mae"].mean()),
        "mean_mae_policy": float(res["mae"].mean()),
        "improvement": float(1 - res["mae"].mean() / res["static_mae"].mean()),
    }


def plot(res: pd.DataFrame, mae_threshold: float, margin: float, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summarize(res)
    x = pd.to_datetime(res["week_start"])
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    ax.plot(
        x,
        res["static_mae"],
        color="#9a9a9a",
        lw=1.4,
        label="Modelo estático (v1, nunca reentrenado)",
    )
    ax.plot(x, res["mae"], color="#1f6fd1", lw=2, label="Con política de retrain")
    ax.axhline(
        mae_threshold, color="#c0392b", ls="--", lw=1, label=f"Umbral MAE = {mae_threshold:.1f}"
    )
    prom, rej = res[res["promoted"]], res[res["triggered"] & ~res["promoted"]]
    ax.scatter(
        pd.to_datetime(prom["week_start"]),
        prom["mae"],
        marker="^",
        s=36,
        color="#1e8e3e",
        zorder=3,
        label=f"Challenger promovido ({len(prom)})",
    )
    ax.scatter(
        pd.to_datetime(rej["week_start"]),
        rej["mae"],
        marker="x",
        s=30,
        color="#c0392b",
        zorder=3,
        label=f"Challenger rechazado ({len(rej)})",
    )
    verdict = (
        f"el retrain reduce el error medio {s['improvement']:.0%}"
        if s["improvement"] > 0
        else f"el retrain NO mejora el error medio ({s['improvement']:+.0%})"
    )
    ax.set_title(
        f"MAE semanal: {verdict} "
        f"({s['mean_mae_static']:.1f} → {s['mean_mae_policy']:.1f} bicis/hora)",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel("MAE semanal (bicis/hora)")
    ax.grid(axis="y", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.text(
        0.01,
        0.01,
        f"UCI Bike Sharing 2011-2012 · ventana {config.TRAIN_WEEKS} semanas · "
        f"margen de promoción {margin:.0%}",
        fontsize=7,
        color="#666",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--threshold", type=float, help="umbral absoluto de MAE")
    g.add_argument(
        "--threshold-factor",
        type=float,
        default=1.5,
        help="umbral = factor x MAE de v1 en su holdout (default 1.5)",
    )
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--last-week", type=int)
    a = p.parse_args()

    df, _ = load_hourly()
    _, v1_mae = initial_champion(df)
    thr = a.threshold if a.threshold is not None else a.threshold_factor * v1_mae
    res = simulate_policy(df, thr, a.margin, last_week=a.last_week)
    out = Path(config.REPORTS_DIR)
    res.to_csv(out / "offline_policy.csv", index=False)
    png = plot(res, thr, a.margin, out / "offline_mae.png")
    s = summarize(res)
    print(f"\nv1 holdout MAE={v1_mae:.2f} -> umbral={thr:.2f}  margen={a.margin:.0%}")
    print(
        f"semanas={s['weeks']}  disparos={s['triggered']}  promovidos={s['promoted']}  "
        f"rechazados={s['rejected']}"
    )
    print(
        f"MAE medio: estático={s['mean_mae_static']:.2f}  con política={s['mean_mae_policy']:.2f}  "
        f"mejora={s['improvement']:.1%}"
    )
    print(f"CSV: {out / 'offline_policy.csv'}\nGráfico: {png}")


if __name__ == "__main__":
    main()
