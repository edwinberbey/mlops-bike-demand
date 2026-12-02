"""Weekly pipeline logic (orchestrated by the Airflow DAG; tested without Airflow).

Each weekly run processes week W, which just ended:
    simulate(W) -> monitor(W) -> decide(W) -> [train_challenger(W) -> evaluate_and_promote(W)]
It is the same policy as bike.offline (which selected it): decisions must match.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, date, datetime, timedelta

import httpx
from mlflow import MlflowClient

from bike import config, registry, store
from bike.train import train

log = logging.getLogger(__name__)


# --- Week <-> run date -------------------------------------------------------------------
# The run with logical_date L (a Saturday 00:00) processes the week that ENDS at L:
# week W = [DATA_START + 7W, DATA_START + 7(W+1)) -> L = DATA_START + 7(W+1).
def week_for(logical_date: date | datetime) -> int:
    d = logical_date.date() if isinstance(logical_date, datetime) else logical_date
    days = (d - config.DATA_START).days
    if days % 7:
        raise ValueError(f"{d} is not a simulated week end (Saturday since {config.DATA_START})")
    return days // 7 - 1


def logical_date_for(week: int) -> datetime:
    d = config.DATA_START + timedelta(weeks=week + 1)
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


# --- Decision ---------------------------------------------------------------------------
def decide(week: int, wape: float, engine=None) -> dict:
    """Retrain if RETRAIN_EVERY_N_WEEKS passed since the last attempt, or if WAPE > threshold.

    The schedule counts from the last retrain ATTEMPT, promoted or not: a rejected challenger
    also restarts the clock. That way a champion that keeps winning isn't challenged every
    week once the interval runs out. It is the rule bike.offline selected the policy with,
    so changing it here would break the audit (bike.audit compares both week by week).
    """
    engine = engine or store.get_engine()
    last = store.last_retrain_week(engine, week)
    last = config.FIRST_PRODUCTION_WEEK - 1 if last is None else last
    n = config.RETRAIN_EVERY_N_WEEKS
    by_calendar = n is not None and week - last >= n
    by_error = config.WAPE_THRESHOLD is not None and wape > config.WAPE_THRESHOLD
    trigger = "error" if by_error else ("schedule" if by_calendar else "")
    return {"week": week, "retrain": bool(trigger), "trigger": trigger, "last_retrain_week": last}


# --- Challenger ---------------------------------------------------------------------------
def find_challenger(week: int, client: MlflowClient | None = None):
    """Challenger already trained for week W (for idempotent retries).

    Looked up by the RUN tag (set when the run is created) and, as a fallback, by the version
    tag: this way a task that died between registration and the version tag doesn't leave an
    orphan version that the retry would duplicate.
    """
    client = client or MlflowClient()
    exp = client.get_experiment_by_name(config.EXPERIMENT_NAME)
    if exp is not None:
        runs = client.search_runs(
            [exp.experiment_id],
            f"tags.challenger_for_week = '{week}' and attributes.status = 'FINISHED'",
        )
        for run in runs:
            found = client.search_model_versions(
                f"name = '{config.MODEL_NAME}' and run_id = '{run.info.run_id}'"
            )
            if found:
                return max(found, key=lambda v: int(v.version))
    found = client.search_model_versions(
        f"name = '{config.MODEL_NAME}' and tags.challenger_for_week = '{week}'"
    )
    return max(found, key=lambda v: int(v.version)) if found else None


def train_challenger(week: int) -> dict:
    """Trains on [W-k, W-1] and evaluates on W. Idempotent: reuses it if it already exists."""
    mv = find_challenger(week)
    if mv is not None:
        mae = MlflowClient().get_run(mv.run_id).data.metrics["holdout_mae"]
        log.info("Challenger for week %d already exists: v%s", week, mv.version)
        return {"week": week, "version": str(mv.version), "mae": mae, "reused": True}
    r = train(
        train_start_week=week - config.TRAIN_WEEKS,
        train_weeks=config.TRAIN_WEEKS,
        holdout_week=week,
        bootstrap_champion=False,
        run_name=f"challenger_w{week:03d}",
        version_tags={"challenger_for_week": str(week)},
        run_tags={"challenger_for_week": str(week)},
    )
    return {"week": week, "version": str(r["version"]), "mae": r["holdout_mae"], "reused": False}


# --- API ----------------------------------------------------------------------------------
class ReloadUnauthorizedError(PermissionError):
    """The API rejected X-Reload-Token (401). Not retried: a wrong token doesn't fix itself."""


def reload_api(expected_version: str, client: httpx.Client | None = None, attempts: int = 3):
    """POST /reload with expected_version and a check on /health. Retries with backoff.

    The token is optional, like in the API: X-Reload-Token is sent only if RELOAD_TOKEN is
    set. A 401 fails at once with a clear message instead of being retried.
    """
    token = os.environ.get("RELOAD_TOKEN")
    headers = {"X-Reload-Token": token} if token else {}
    owned = client is None  # a client created here is closed here
    c = client or httpx.Client(base_url=config.API_URL, timeout=120)
    try:
        last_err = None
        for i in range(attempts):
            if i:
                time.sleep(2 ** (i - 1))  # 1s, 2s... only BETWEEN attempts
            try:
                r = c.post(
                    "/reload", params={"expected_version": expected_version}, headers=headers
                )
                if r.status_code == 401:
                    raise ReloadUnauthorizedError(
                        "/reload returned 401: RELOAD_TOKEN "
                        + ("does not match the API's" if token else "is not set")
                    )
                r.raise_for_status()
                served = c.get("/health").json()["model_version"]
                if served != str(expected_version):
                    raise RuntimeError(f"/health serves v{served}, expected v{expected_version}")
                return
            except ReloadUnauthorizedError:
                raise
            except Exception as e:  # noqa: BLE001 - any other failure is retried
                last_err = e
                log.warning("reload attempt %d/%d failed: %s", i + 1, attempts, e)
        raise RuntimeError(f"/reload failed after {attempts} attempts: {last_err}")
    finally:
        if owned:
            c.close()


# --- Gate + promotion -------------------------------------------------------------------
def evaluate_and_promote(
    week: int,
    challenger: dict,
    champion_mae: float,
    champion_version: str,
    trigger: str,
    engine=None,
    api_client: httpx.Client | None = None,
) -> dict:
    """Promotes if the challenger beats the champion's MAE on W by >= PROMOTION_MARGIN.

    Idempotent: if the week already has a recorded decision, returns it. If /reload fails
    after moving the alias, reverts the alias to the previous version and fails loudly.
    """
    engine = engine or store.get_engine()
    done = store.get_retrain(engine, week)
    if done is not None:
        log.info("Week %d already decided: %s", week, done)
        return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in done.items()}

    margin = config.PROMOTION_MARGIN or 0.0
    promoted = challenger["mae"] < champion_mae * (1 - margin)
    if promoted:
        reason = (
            f"week {week}: MAE {challenger['mae']:.2f} < {champion_mae:.2f} of champion "
            f"v{champion_version} (margin {margin:.0%}, triggered by {trigger})"
        )
        registry.set_champion(challenger["version"], reason)
        try:
            reload_api(challenger["version"], api_client)
        except Exception:
            # Symmetric rollback: alias AND API revert to the previous version. If POST /reload
            # did change the model but /health failed, they'd be out of sync without this.
            registry.set_champion(champion_version, f"rollback: /reload failed in week {week}")
            try:
                reload_api(champion_version, api_client, attempts=1)
            except Exception as e:  # noqa: BLE001 - best effort; simulate() detects it later
                log.error(
                    "Could not reload v%s in the API after the rollback: %s", champion_version, e
                )
            log.error("Rolled back @champion to v%s", champion_version)
            raise
    row = {
        "week": week,
        "trigger": trigger,
        "champion_version": str(champion_version),
        "champion_mae": float(champion_mae),
        "challenger_version": str(challenger["version"]),
        "challenger_mae": float(challenger["mae"]),
        "promoted": promoted,
        "decided_at": datetime.now(UTC),
    }
    store.record_retrain(engine, row)
    log.info("Week %d decision: %s", week, row)
    return {**row, "decided_at": row["decided_at"].isoformat()}
