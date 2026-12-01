"""Corrida offline de la política de retrain sobre todo el dataset (sin API ni Airflow).

Para cada semana W de producción:
  1. el champion predice W y se mide su error (MAE y WAPE = MAE / demanda media);
  2. si WAPE > umbral, se entrena un challenger con [W-k, W-1] y se evalúa sobre W
     (ninguno de los dos vio W);
  3. si el challenger mejora el MAE del champion en al menos `margin`, pasa a champion
     y sirve desde W+1. Si no, se rechaza.
Compara contra un modelo estático (v1 nunca reentrenado). Sirve para fijar WAPE_THRESHOLD
y PROMOTION_MARGIN antes de cablear Airflow, y produce el gráfico principal del README.

Uso dentro del contenedor:
    docker compose exec airflow-scheduler python -m bike.offline --grid
    docker compose exec airflow-scheduler python -m bike.offline --wape 0.35 --margin 0.05
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from bike import config
from bike.data import load_hourly, slice_weeks, week_bounds
from bike.evaluate import regression_metrics
from bike.features import split_xy

log = logging.getLogger(__name__)

GRID_WAPE = [0.0, 0.25, 0.30, 0.35, 0.40, 0.50]  # 0.0 = reentrenar todas las semanas


def fit_rf(train_df: pd.DataFrame) -> RandomForestRegressor:
    X, y = split_xy(train_df)
    return RandomForestRegressor(**config.RF_PARAMS).fit(X, y)


def initial_champion(df: pd.DataFrame) -> tuple[RandomForestRegressor, dict]:
    """El mismo modelo que v1 y sus métricas en la semana de holdout."""
    model = fit_rf(slice_weeks(df, config.V1_TRAIN_START_WEEK, config.TRAIN_WEEKS))
    X, y = split_xy(slice_weeks(df, config.V1_HOLDOUT_WEEK, 1))
    return model, regression_metrics(y, model.predict(X))


def simulate_policy(
    df: pd.DataFrame,
    wape_threshold: float,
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
        m = regression_metrics(y, champion.predict(X))
        sm = regression_metrics(y, static.predict(X))
        row = {
            "week": w,
            "week_start": week_bounds(w)[0].date(),
            "y_mean": float(y.mean()),
            "champion": champ_id,
            "mae": m["mae"],
            "wape": m["wape"],
            "static_mae": sm["mae"],
            "static_wape": sm["wape"],
            "triggered": m["wape"] > wape_threshold,
            "challenger_mae": np.nan,
            "promoted": False,
        }
        if row["triggered"]:
            challenger = fit_rf(slice_weeks(df, w - train_weeks, train_weeks))
            row["challenger_mae"] = regression_metrics(y, challenger.predict(X))["mae"]
            if row["challenger_mae"] < m["mae"] * (1 - margin):
                gen += 1
                champion, champ_id, row["promoted"] = challenger, f"c{gen}", True
        rows.append(row)
        w += 1
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> dict:
    trig, prom = int(res["triggered"].sum()), int(res["promoted"].sum())
    return {
        "weeks": len(res),
        "triggered": trig,
        "promoted": prom,
        "rejected": trig - prom,
        "mean_mae_static": float(res["static_mae"].mean()),
        "mean_mae_policy": float(res["mae"].mean()),
        "mean_wape_policy": float(res["wape"].mean()),
        "improvement": float(1 - res["mae"].mean() / res["static_mae"].mean()),
    }


def plot(res: pd.DataFrame, wape_threshold: float, margin: float, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summarize(res)
    x = pd.to_datetime(res["week_start"])
    prom, rej = res[res["promoted"]], res[res["triggered"] & ~res["promoted"]]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), dpi=150, sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    verdict = (
        f"El retrain reduce el error medio {s['improvement']:.0%}"
        if s["improvement"] > 0
        else f"El retrain NO mejora el error medio ({s['improvement']:+.0%})"
    )
    ax1.set_title(
        f"{verdict} ({s['mean_mae_static']:.0f} → {s['mean_mae_policy']:.0f} bicis/hora), "
        f"con {s['triggered']} retrain{'s' if s['triggered'] != 1 else ''} en {s['weeks']} semanas",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    ax1.plot(x, res["static_mae"], color="#9a9a9a", lw=1.4, label="Modelo estático (v1)")
    ax1.plot(x, res["mae"], color="#1f6fd1", lw=2, label="Con política de retrain")
    ax1.scatter(
        pd.to_datetime(prom["week_start"]), prom["mae"], marker="^", s=34, color="#1e8e3e",
        zorder=3, label=f"Challenger promovido ({len(prom)})",
    )  # fmt: skip
    ax1.scatter(
        pd.to_datetime(rej["week_start"]), rej["mae"], marker="x", s=28, color="#c0392b",
        zorder=3, label=f"Challenger rechazado ({len(rej)})",
    )  # fmt: skip
    ax1.set_ylabel("MAE semanal (bicis/hora)")
    ax1.legend(loc="upper left", fontsize=8, frameon=False)

    ax2.plot(x, res["wape"], color="#1f6fd1", lw=1.6, label="WAPE con política")
    ax2.axhline(
        wape_threshold, color="#c0392b", ls="--", lw=1,
        label=f"Umbral de retrain = {wape_threshold:.0%}",
    )  # fmt: skip
    ax2.set_ylabel("WAPE (error / demanda)")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.set_ylim(0, min(1.0, max(0.6, float(res["wape"].quantile(0.98)) * 1.1)))
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.grid(axis="y", alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.text(
        0.01, 0.005,
        f"UCI Bike Sharing 2011-2012 · ventana de train {config.TRAIN_WEEKS} semanas · "
        f"promoción si el challenger mejora el MAE ≥ {margin:.0%} sobre la misma semana",
        fontsize=7, color="#666",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def run_grid(df: pd.DataFrame, margin: float, thresholds=GRID_WAPE) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        s = summarize(simulate_policy(df, t, margin))
        rows.append({"wape_threshold": t, **s})
        log.info("umbral %.2f -> %s", t, s)
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wape", type=float, help="umbral de WAPE (default: config o 0.35)")
    p.add_argument("--margin", type=float, help="margen de promoción (default: config o 0.05)")
    p.add_argument("--grid", action="store_true", help=f"comparar umbrales {GRID_WAPE}")
    p.add_argument("--last-week", type=int)
    a = p.parse_args()
    margin = a.margin if a.margin is not None else (config.PROMOTION_MARGIN or 0.05)
    out = Path(config.REPORTS_DIR)
    out.mkdir(parents=True, exist_ok=True)

    df, _ = load_hourly()
    _, v1 = initial_champion(df)
    print(f"\nv1 en su holdout: MAE={v1['mae']:.2f}  WAPE={v1['wape']:.1%}")

    if a.grid:
        g = run_grid(df, margin)
        g.to_csv(out / "offline_grid.csv", index=False)
        print(f"\nmargen de promoción = {margin:.0%}")
        print(
            g[["wape_threshold", "triggered", "promoted", "rejected", "mean_mae_policy",
               "mean_wape_policy", "improvement"]]
            .to_string(index=False, float_format=lambda v: f"{v:.3f}")
        )  # fmt: skip
        print(f"\nCSV: {out / 'offline_grid.csv'}")
        return

    thr = a.wape if a.wape is not None else (config.WAPE_THRESHOLD or 0.35)
    res = simulate_policy(df, thr, margin, last_week=a.last_week)
    res.to_csv(out / "offline_policy.csv", index=False)
    png = plot(res, thr, margin, out / "offline_mae.png")
    s = summarize(res)
    print(f"umbral WAPE={thr:.0%}  margen={margin:.0%}")
    print(
        f"semanas={s['weeks']}  retrains={s['triggered']}  promovidos={s['promoted']}  "
        f"rechazados={s['rejected']}"
    )
    print(
        f"MAE medio: estático={s['mean_mae_static']:.2f}  con política={s['mean_mae_policy']:.2f}"
        f"  mejora={s['improvement']:.1%}  |  WAPE medio={s['mean_wape_policy']:.1%}"
    )
    print(f"CSV: {out / 'offline_policy.csv'}\nGráfico: {png}")


if __name__ == "__main__":
    main()
