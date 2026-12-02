"""Offline run of the retrain policy over the whole dataset (no API, no Airflow).

For each production week W:
  1. the champion predicts W and its error is measured (MAE and WAPE = MAE / mean demand);
  2. if retraining is triggered, a challenger is trained on [W-k, W-1] and evaluated on W
     (neither of them has seen W);
  3. if the challenger beats the champion's MAE by at least `margin`, it becomes champion
     and serves from W+1. Otherwise it is rejected.

Triggers compared (all with the same champion/challenger gate):
  - WAPE > threshold (reactive)
  - schedule: every N weeks since the last retrain
  - hybrid: schedule OR WAPE > high threshold (safety net)  <- the project's policy
  - static model (v1, never retrained)
The policy is SELECTED on 2011 (config.SELECTION_WEEKS) and REPORTED on 2012 (REPORT_WEEKS).

Usage inside the container:
    docker compose exec airflow-scheduler python -m bike.offline --grid          # all
    docker compose exec airflow-scheduler python -m bike.offline --grid-hybrid   # hybrids
    docker compose exec airflow-scheduler python -m bike.offline                 # from config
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
GRID += [("schedule", n) for n in (4, 5)]
GRID_HYBRID = [("schedule", 5)] + [("hybrid", (5, t)) for t in (0.35, 0.40, 0.50)]


def fit_rf(train_df: pd.DataFrame) -> RandomForestRegressor:
    X, y = split_xy(train_df)
    return RandomForestRegressor(**config.RF_PARAMS).fit(X, y)


def initial_champion(df: pd.DataFrame) -> tuple[RandomForestRegressor, dict]:
    """The same model as v1 and its metrics on the holdout week."""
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
    """Simulates a policy: retrain if `every_n_weeks` have passed since the last retrain
    and/or if the week's WAPE exceeds `wape_threshold`. With both = hybrid policy."""
    if wape_threshold is None and every_n_weeks is None:
        raise ValueError("Pass wape_threshold, every_n_weeks or both")
    champion, _ = initial_champion(df)
    static = champion
    gen, champ_id = 1, "v1"
    rows, w, since_retrain = [], first_week, 0
    while last_week is None or w <= last_week:
        wk = slice_weeks(df, w, 1)
        if wk.empty or wk["dteday"].dt.date.nunique() < 7:  # end of data or incomplete week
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
            "trigger": "error" if by_error else ("schedule" if by_calendar else ""),
            "challenger_mae": np.nan,
            "promoted": False,
        }
        if triggered:
            since_retrain = 0  # the schedule counts from the last retrain attempt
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
    if kind == "schedule":
        return {"every_n_weeks": value}, f"every {value} weeks"
    n, t = value
    return {"every_n_weeks": n, "wape_threshold": t}, f"every {n} wks or WAPE > {t:.0%}"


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
                "by_error_2011": sel["by_error"],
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
        f"retraining cuts mean error by {rep['improvement']:.0%}"
        if rep["improvement"] > 0
        else f"retraining does NOT improve mean error ({rep['improvement']:+.0%})"
    )
    n = rep["triggered"]
    ax1.set_title(
        f"2012 (outside selection): {verdict} "
        f"({rep['mean_mae_static']:.0f} → {rep['mean_mae_policy']:.0f} bikes/h, "
        f"{n} retrain{'s' if n != 1 else ''})",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.plot(x, res["static_mae"], color="#9a9a9a", lw=1.4, label="Static model (v1)")
    ax1.plot(x, res["mae"], color="#1f6fd1", lw=2, label="With retrain policy")
    ax1.scatter(
        pd.to_datetime(prom["week_start"]), prom["mae"], marker="^", s=34, color="#1e8e3e",
        zorder=3, label=f"Challenger promoted ({len(prom)})",
    )  # fmt: skip
    ax1.scatter(
        pd.to_datetime(rej["week_start"]), rej["mae"], marker="x", s=28, color="#c0392b",
        zorder=3, label=f"Challenger rejected ({len(rej)})",
    )  # fmt: skip
    ax1.set_ylabel("Weekly MAE (bikes/hour)")
    ax1.legend(loc="upper left", fontsize=8, frameon=False)

    top = 1.0
    ax2.plot(x, res["wape"].clip(upper=top), color="#1f6fd1", lw=1.6, label="WAPE with policy")
    if wape_threshold is not None:
        ax2.axhline(
            wape_threshold, color="#c0392b", ls="--", lw=1,
            label=f"Error retrain threshold = {wape_threshold:.0%}",
        )  # fmt: skip
    for _, r in res[res["wape"] > top].iterrows():  # values above the panel: annotated
        ax2.annotate(
            f"{r['wape']:.0%}", (pd.Timestamp(r["week_start"]), top), xytext=(-4, -12),
            textcoords="offset points", ha="right", fontsize=7, color="#c0392b",
        )  # fmt: skip
    ax2.set_ylim(0, top)
    ax2.set_ylabel("WAPE (error / demand)")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.axvline(split, color="#666", lw=0.8, ls=":")
        ax.grid(axis="y", alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax1.text(split, ax1.get_ylim()[1], " report (2012) →", fontsize=8, color="#666", va="top")
    ax1.text(split, ax1.get_ylim()[1], "← selection (2011) ", fontsize=8,
             color="#666", va="top", ha="right")  # fmt: skip
    cadence = f"retrain every {every_n_weeks} weeks or on error · " if every_n_weeks else ""
    fig.text(
        0.01, 0.005,
        f"UCI Bike Sharing 2011-2012 · {config.TRAIN_WEEKS}-week training window · {cadence}"
        f"promotion if the challenger improves MAE ≥ {margin:.0%} · "
        "observed weather (not forecasts): optimistic metrics",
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
    p.add_argument("--wape", type=float, help="WAPE threshold (default: config)")
    p.add_argument("--every", type=int, help="weeks between retrains (default: config)")
    p.add_argument("--margin", type=float, help="promotion margin (default: config)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--grid", action="store_true", help="WAPE thresholds and schedule")
    g.add_argument("--grid-hybrid", action="store_true", help="5-week schedule + safety net")
    a = p.parse_args()
    margin = a.margin if a.margin is not None else config.PROMOTION_MARGIN
    out = Path(config.REPORTS_DIR)
    out.mkdir(parents=True, exist_ok=True)

    df, _ = load_hourly()
    _, v1 = initial_champion(df)
    print(f"\nv1 on its holdout: MAE={v1['mae']:.2f}  WAPE={v1['wape']:.1%}")

    if a.grid or a.grid_hybrid:
        name = "offline_grid_hybrid.csv" if a.grid_hybrid else "offline_grid.csv"
        g = run_grid(df, margin, GRID_HYBRID if a.grid_hybrid else GRID)
        g.to_csv(out / name, index=False)
        print(f"\npromotion margin = {margin:.0%}  |  select on 2011, report on 2012")
        print(g.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
        print(f"\nCSV: {out / name}")
        return

    thr = a.wape if a.wape is not None else config.WAPE_THRESHOLD
    every = a.every if a.every is not None else config.RETRAIN_EVERY_N_WEEKS
    res = simulate_policy(df, wape_threshold=thr, margin=margin, every_n_weeks=every)
    res.to_csv(out / "offline_policy.csv", index=False)
    png = plot(res, thr, margin, out / "offline_mae.png", every_n_weeks=every)
    for name, weeks in [
        ("2011 (selection)", config.SELECTION_WEEKS),
        ("2012 (report)", config.REPORT_WEEKS),
    ]:
        s = summarize(res, weeks)
        print(
            f"{name}: weeks={s['weeks']} retrains={s['triggered']} (on error {s['by_error']}) "
            f"promoted={s['promoted']} rejected={s['rejected']} | "
            f"MAE static={s['mean_mae_static']:.1f} policy={s['mean_mae_policy']:.1f} "
            f"(improvement {s['improvement']:.0%})"
        )
    print(f"CSV: {out / 'offline_policy.csv'}\nChart: {png}")


if __name__ == "__main__":
    main()
