"""Simulated production: sends each week to the API and stores prediction + actual value.

Usage inside the container:
    docker compose exec airflow-scheduler python -m bike.simulate --from-week 4 --to-week 8
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime

import httpx
import pandas as pd

from bike import config, registry, store
from bike.data import load_hourly, slice_weeks
from bike.evaluate import regression_metrics
from bike.features import MODEL_FEATURES, TARGET

log = logging.getLogger(__name__)


def check_serving_matches_registry(client: httpx.Client) -> str:
    """Invariant: the API serves exactly the registry's @champion. Otherwise, fail before
    predicting (a split-brain must not silently leak into the week's metrics)."""
    served = client.get("/health").json().get("model_version")
    mv = registry.get_champion()
    expected = None if mv is None else str(mv.version)
    if served != expected:
        raise RuntimeError(f"The API serves v{served} but @champion is v{expected}: call /reload")
    return served


def simulate_week(
    week: int,
    df: pd.DataFrame | None = None,
    client: httpx.Client | None = None,
    engine=None,
    force: bool = False,
) -> dict:
    """Predicts week `week` through the API, stores it in the database and returns its MAE.

    If the week already has predictions it does NOT call the API again (unless force=True):
    after a promotion, re-predicting W would use a champion selected by looking at W (leakage).
    """
    engine = engine or store.get_engine()
    existing = store.load_week(engine, week)
    if not existing.empty and not force:
        m = regression_metrics(existing["y_true"], existing["y_pred"])
        version = existing["model_version"].mode().iat[0]
        log.info("Week %d already served by v%s: not re-predicting", week, version)
        return {"week": week, "n": len(existing), "model_version": version, "skipped": True, **m}
    if df is None:
        df, _ = load_hourly()
    wk = slice_weeks(df, week, 1)
    if wk.empty:
        raise ValueError(f"Week {week} has no data")
    client = client or httpx.Client(base_url=config.API_URL, timeout=60)
    check_serving_matches_registry(client)

    # to_json converts numpy -> native JSON types (int stays int)
    instances = json.loads(
        wk[["timestamp", *MODEL_FEATURES]].to_json(orient="records", date_format="iso")
    )
    for row in instances:
        row["ts"] = row.pop("timestamp")
    r = client.post("/predict", json={"instances": instances})
    r.raise_for_status()
    body = r.json()

    served_at = datetime.fromisoformat(body["served_at"])
    y_true = dict(zip(wk["timestamp"], wk[TARGET], strict=True))
    rows = []
    for p in body["predictions"]:
        ts = pd.Timestamp(p["ts"]).to_pydatetime()
        rows.append(
            {
                "ts": ts,
                "week": week,
                "y_pred": p["y_pred"],
                "y_true": float(y_true[pd.Timestamp(ts)]),
                "model_version": body["model_version"],
                "request_id": body["request_id"],
                "served_at": served_at,
            }
        )
    store.upsert_predictions(engine, rows)
    m = regression_metrics([r["y_true"] for r in rows], [r["y_pred"] for r in rows])
    result = {
        "week": week,
        "n": len(rows),
        "model_version": body["model_version"],
        "skipped": False,
        **m,
    }
    log.info("Simulated week: %s", result)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-week", type=int, default=config.FIRST_PRODUCTION_WEEK)
    p.add_argument("--to-week", type=int, required=True)
    p.add_argument("--force", action="store_true", help="re-predict weeks already served")
    a = p.parse_args()
    df, _ = load_hourly()
    engine = store.get_engine()
    with httpx.Client(base_url=config.API_URL, timeout=60) as client:
        for w in range(a.from_week, a.to_week + 1):
            r = simulate_week(w, df=df, client=client, engine=engine, force=a.force)
            note = "  (already served, unchanged)" if r["skipped"] else ""
            print(f"week {w:3d}  v{r['model_version']}  n={r['n']}  MAE={r['mae']:.2f}{note}")


if __name__ == "__main__":
    main()
