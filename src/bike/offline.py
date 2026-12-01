"""Corrida offline de la política de retrain sobre todo el dataset (sin API ni Airflow).

Para cada semana W de producción:
  1. el champion predice W y se mide su error (MAE y WAPE = MAE / demanda media);
  2. si se dispara el retrain, se entrena un challenger con [W-k, W-1] y se evalúa sobre W
     (ninguno de los dos vio W);
  3. si el challenger mejora el MAE del champion en al menos `margin`, pasa a champion
     y sirve desde W+1. Si no, se rechaza.

Disparadores comparados (todos con el mismo gate champion/challenger):
  - WAPE > umbral (reactivo)
  - calendario: cada N semanas desde el último retrain
  - híbrida: calendario O WAPE > umbral alto (red de seguridad)  <- política del proyecto
  - modelo estático (v1, nunca reentrenado)
La política se ELIGE con 2011 (config.SELECTION_WEEKS) y se REPORTA con 2012 (REPORT_WEEKS).

Uso dentro del contenedor:
    docker compose exec airflow-scheduler python -m bike.offline --grid          # todas
    docker compose exec airflow-scheduler python -m bike.offline --grid-hybrid   # híbridas
    docker compose exec airflow-scheduler python -m bike.offline                 # la de config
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

GRID = [("WAPE", t) for t in (0.0, 0.25, 0.30, 0.35, 0.40, 0.50)]
GRID += [("calendario", n) for n in (4, 5)]
GRID_HYBRID = [("calendario", 5)] + [("híbrida", (5, t)) for t in (0.35, 0.40, 0.50)]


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
    wape_threshold: float | None = None,
    margin: float = 0.05,
    every_n_weeks: int | None = None,
    train_weeks: int = config.TRAIN_WEEKS,
    first_week: int = config.FIRST_PRODUCTION_WEEK,
    last_week: int | None = None,
) -> pd.DataFrame:
    """Simula una política: retrain si pasaron `every_n_weeks` desde el último retrain
    y/o si el WAPE de la semana supera `wape_threshold`. Con ambos = política híbrida."""
    if wape_threshold is None and every_n_weeks is None:
        raise ValueError("Indica wape_threshold, every_n_weeks o ambos")
    champion, _ = initial_champion(df)
    static = champion
    gen, champ_id = 1, "v1"
    rows, w, since_retrain = [], first_week, 0
    while last_week is None or w <= last_week:
        wk = slice_weeks(df, w, 1)
        if wk.empty or wk["dteday"].dt.date.nunique() < 7:  # fin de datos o semana incompleta
            break
        X, y = split_xy(wk)
        m = regression_metrics(y, champion.predict(X))
        sm = regression_metrics(y, static.predict(X))
        since_retrain += 1
        by_calendar = every_n_weeks is not None and since_retrain >= every_n_weeks
        by_error = wape_threshold is not None and m["wape"] > wape_threshold
        triggered = by_calendar or by_error
        row = {
            "week": w,
            "week_start": week_bounds(w)[0].date(),
            "y_mean": float(y.mean()),
            "champion": champ_id,
            "mae": m["mae"],
            "wape": m["wape"],
            "static_mae": sm["mae"],
            "static_wape": sm["wape"],
            "triggered": bool(triggered),
            "trigger": "error" if by_error else ("calendario" if by_calendar else ""),
            "challenger_mae": np.nan,
            "promoted": False,
        }
        if triggered:
            since_retrain = 0  # el calendario cuenta desde el último intento de retrain
            challenger = fit_rf(slice_weeks(df, w - train_weeks, train_weeks))
            row["challenger_mae"] = regression_metrics(y, challenger.predict(X))["mae"]
            if row["challenger_mae"] < m["mae"] * (1 - margin):
                gen += 1
                champion, champ_id, row["promoted"] = challenger, f"c{gen}", True
        rows.append(row)
        w += 1
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame, weeks=None) -> dict:
    r = res if weeks is None else res[res["week"].isin(list(weeks))]
    trig, prom = int(r["triggered"].sum()), int(r["promoted"].sum())
    return {
        "weeks": len(r),
        "triggered": trig,
        "by_error": int(r["trigger"].eq("error").sum()),
        "promoted": prom,
        "rejected": trig - prom,
        "mean_mae_static": float(r["static_mae"].mean()),
        "mean_mae_policy": float(r["mae"].mean()),
        "mean_wape_policy": float(r["wape"].mean()),
        "improvement": float(1 - r["mae"].mean() / r["static_mae"].mean()),
    }


def _policy(kind: str, value) -> tuple[dict, str]:
    if kind == "WAPE":
        return {"wape_threshold": value}, f"WAPE > {value:.0%}"
    if kind == "calendario":
        return {"every_n_weeks": value}, f"cada {value} semanas"
    n, t = value
    return {"every_n_weeks": n, "wape_threshold": t}, f"cada {n} sem o WAPE > {t:.0%}"


def run_grid(df: pd.DataFrame, margin: float, grid=GRID) -> pd.DataFrame:
    rows = []
    for kind, value in grid:
        kw, label = _policy(kind, value)
        res = simulate_policy(df, margin=margin, **kw)
        sel, rep = summarize(res, config.SELECTION_WEEKS), summarize(res, config.REPORT_WEEKS)
        rows.append(
            {
                "policy": label,
                "retrains_2011": sel["triggered"],
                "por_error_2011": sel["by_error"],
                "mae_2011": sel["mean_mae_policy"],
                "retrains_2012": rep["triggered"],
                "mae_2012": rep["mean_mae_policy"],
                "promoted_2012": rep["promoted"],
                "static_mae_2012": rep["mean_mae_static"],
            }
        )
        log.info("%s -> %s", label, rows[-1])
    return pd.DataFrame(rows)


def plot(
    res: pd.DataFrame,
    wape_threshold: float | None,
    margin: float,
    path: Path,
    every_n_weeks: int | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rep = summarize(res, config.REPORT_WEEKS)
    x = pd.to_datetime(res["week_start"])
    prom, rej = res[res["promoted"]], res[res["triggered"] & ~res["promoted"]]
    split = pd.Timestamp(week_bounds(config.REPORT_WEEKS.start)[0])
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), dpi=150, sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    verdict = (
        f"el retrain reduce el error medio {rep['improvement']:.0%}"
        if rep["improvement"] > 0
        else f"el retrain NO mejora el error medio ({rep['improvement']:+.0%})"
    )
    n = rep["triggered"]
    ax1.set_title(
        f"2012 (fuera de la selección): {verdict} "
        f"({rep['mean_mae_static']:.0f} → {rep['mean_mae_policy']:.0f} bicis/h, "
        f"{n} retrain{'s' if n != 1 else ''})",
        loc="left",
        fontsize=11.5,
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

    top = 1.0
    ax2.plot(x, res["wape"].clip(upper=top), color="#1f6fd1", lw=1.6, label="WAPE con política")
    if wape_threshold is not None:
        ax2.axhline(
            wape_threshold, color="#c0392b", ls="--", lw=1,
            label=f"Umbral de retrain por error = {wape_threshold:.0%}",
        )  # fmt: skip
    for _, r in res[res["wape"] > top].iterrows():  # valores fuera del panel: se marcan
        ax2.annotate(
            f"{r['wape']:.0%}", (pd.Timestamp(r["week_start"]), top), xytext=(-4, -12),
            textcoords="offset points", ha="right", fontsize=7, color="#c0392b",
        )  # fmt: skip
    ax2.set_ylim(0, top)
    ax2.set_ylabel("WAPE (error / demanda)")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.axvline(split, color="#666", lw=0.8, ls=":")
        ax.grid(axis="y", alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax1.text(split, ax1.get_ylim()[1], " reporte (2012) →", fontsize=8, color="#666", va="top")
    ax1.text(split, ax1.get_ylim()[1], "← selección (2011) ", fontsize=8,
             color="#666", va="top", ha="right")  # fmt: skip
    cadence = f"retrain cada {every_n_weeks} semanas o por error · " if every_n_weeks else ""
    fig.text(
        0.01, 0.005,
        f"UCI Bike Sharing 2011-2012 · ventana de train {config.TRAIN_WEEKS} semanas · {cadence}"
        f"promoción si el challenger mejora el MAE ≥ {margin:.0%} · "
        "clima observado (no pronosticado): métricas optimistas",
        fontsize=7, color="#666",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wape", type=float, help="umbral de WAPE (default: config)")
    p.add_argument("--every", type=int, help="semanas entre retrains (default: config)")
    p.add_argument("--margin", type=float, help="margen de promoción (default: config)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--grid", action="store_true", help="umbrales WAPE y calendario")
    g.add_argument("--grid-hybrid", action="store_true", help="calendario 5 + red de seguridad")
    a = p.parse_args()
    margin = a.margin if a.margin is not None else config.PROMOTION_MARGIN
    out = Path(config.REPORTS_DIR)
    out.mkdir(parents=True, exist_ok=True)

    df, _ = load_hourly()
    _, v1 = initial_champion(df)
    print(f"\nv1 en su holdout: MAE={v1['mae']:.2f}  WAPE={v1['wape']:.1%}")

    if a.grid or a.grid_hybrid:
        name = "offline_grid_hybrid.csv" if a.grid_hybrid else "offline_grid.csv"
        g = run_grid(df, margin, GRID_HYBRID if a.grid_hybrid else GRID)
        g.to_csv(out / name, index=False)
        print(f"\nmargen de promoción = {margin:.0%}  |  elegir con 2011, reportar con 2012")
        print(g.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
        print(f"\nCSV: {out / name}")
        return

    thr = a.wape if a.wape is not None else config.WAPE_THRESHOLD
    every = a.every if a.every is not None else config.RETRAIN_EVERY_N_WEEKS
    res = simulate_policy(df, wape_threshold=thr, margin=margin, every_n_weeks=every)
    res.to_csv(out / "offline_policy.csv", index=False)
    png = plot(res, thr, margin, out / "offline_mae.png", every_n_weeks=every)
    for name, weeks in [
        ("2011 (selección)", config.SELECTION_WEEKS),
        ("2012 (reporte)", config.REPORT_WEEKS),
    ]:
        s = summarize(res, weeks)
        print(
            f"{name}: semanas={s['weeks']} retrains={s['triggered']} (por error {s['by_error']}) "
            f"promovidos={s['promoted']} rechazados={s['rejected']} | "
            f"MAE estático={s['mean_mae_static']:.1f} política={s['mean_mae_policy']:.1f} "
            f"(mejora {s['improvement']:.0%})"
        )
    print(f"CSV: {out / 'offline_policy.csv'}\nGráfico: {png}")


if __name__ == "__main__":
    main()
