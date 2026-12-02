"""Lógica del pipeline semanal (la orquesta el DAG de Airflow; se testea sin Airflow).

Cada corrida semanal procesa la semana W que acaba de terminar:
    simulate(W) -> monitor(W) -> decide(W) -> [train_challenger(W) -> evaluate_and_promote(W)]
Es la misma política que bike.offline (que la eligió): las decisiones deben coincidir.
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


# --- Semana <-> fecha de la corrida ---------------------------------------------------
# La corrida con logical_date L (un sábado 00:00) procesa la semana que TERMINA en L:
# semana W = [DATA_START + 7W, DATA_START + 7(W+1)) -> L = DATA_START + 7(W+1).
def week_for(logical_date: date | datetime) -> int:
    d = logical_date.date() if isinstance(logical_date, datetime) else logical_date
    days = (d - config.DATA_START).days
    if days % 7:
        raise ValueError(f"{d} no es fin de semana simulada (sábado desde {config.DATA_START})")
    return days // 7 - 1


def logical_date_for(week: int) -> datetime:
    d = config.DATA_START + timedelta(weeks=week + 1)
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


# --- Decisión ---------------------------------------------------------------------------
def decide(week: int, wape: float, engine=None) -> dict:
    """Retrain si pasaron RETRAIN_EVERY_N_WEEKS desde el último intento, o si WAPE > umbral."""
    engine = engine or store.get_engine()
    last = store.last_retrain_week(engine, week)
    last = config.FIRST_PRODUCTION_WEEK - 1 if last is None else last
    n = config.RETRAIN_EVERY_N_WEEKS
    by_calendar = n is not None and week - last >= n
    by_error = config.WAPE_THRESHOLD is not None and wape > config.WAPE_THRESHOLD
    trigger = "error" if by_error else ("calendario" if by_calendar else "")
    return {"week": week, "retrain": bool(trigger), "trigger": trigger, "last_retrain_week": last}


# --- Challenger ---------------------------------------------------------------------------
def find_challenger(week: int, client: MlflowClient | None = None):
    """Challenger ya entrenado para la semana W (para reintentos idempotentes).

    Se busca por el tag del RUN (se pone al crearlo) y, como respaldo, por el de la versión:
    así una tarea que murió entre el registro y el tag de versión no deja una versión
    huérfana que el retry duplique.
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
    """Entrena con [W-k, W-1] y lo evalúa en W. Idempotente: si ya existe, lo reutiliza."""
    mv = find_challenger(week)
    if mv is not None:
        mae = MlflowClient().get_run(mv.run_id).data.metrics["holdout_mae"]
        log.info("Challenger de la semana %d ya existe: v%s", week, mv.version)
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
def _api(client: httpx.Client | None) -> httpx.Client:
    return client or httpx.Client(base_url=config.API_URL, timeout=120)


def reload_api(expected_version: str, client: httpx.Client | None = None, attempts: int = 3):
    """POST /reload con expected_version y verificación en /health. Reintenta con backoff."""
    c = _api(client)
    headers = {"X-Reload-Token": os.environ.get("RELOAD_TOKEN", "")}
    last_err = None
    for i in range(attempts):
        try:
            r = c.post("/reload", params={"expected_version": expected_version}, headers=headers)
            r.raise_for_status()
            served = c.get("/health").json()["model_version"]
            if served != str(expected_version):
                raise RuntimeError(f"/health sirve v{served}, se esperaba v{expected_version}")
            return
        except Exception as e:  # noqa: BLE001 - se reintenta cualquier fallo
            last_err = e
            log.warning("reload intento %d/%d falló: %s", i + 1, attempts, e)
            time.sleep(2**i)
    raise RuntimeError(f"/reload falló tras {attempts} intentos: {last_err}")


# --- Gate + promoción -------------------------------------------------------------------
def evaluate_and_promote(
    week: int,
    challenger: dict,
    champion_mae: float,
    champion_version: str,
    trigger: str,
    engine=None,
    api_client: httpx.Client | None = None,
) -> dict:
    """Promueve si el challenger mejora el MAE del champion en W por >= PROMOTION_MARGIN.

    Idempotente: si la semana ya tiene decisión registrada, la devuelve. Si /reload falla
    después de mover el alias, devuelve el alias a la versión anterior y falla en voz alta.
    """
    engine = engine or store.get_engine()
    done = store.get_retrain(engine, week)
    if done is not None:
        log.info("Semana %d ya decidida: %s", week, done)
        return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in done.items()}

    margin = config.PROMOTION_MARGIN or 0.0
    promoted = challenger["mae"] < champion_mae * (1 - margin)
    if promoted:
        reason = (
            f"semana {week}: MAE {challenger['mae']:.2f} < {champion_mae:.2f} del champion "
            f"v{champion_version} (margen {margin:.0%}, disparo por {trigger})"
        )
        registry.set_champion(challenger["version"], reason)
        try:
            reload_api(challenger["version"], api_client)
        except Exception:
            # Rollback simétrico: alias Y API vuelven a la versión anterior. Si el POST /reload
            # sí cambió el modelo pero /health falló, sin esto quedarían desalineados.
            registry.set_champion(champion_version, f"rollback: /reload falló en semana {week}")
            try:
                reload_api(champion_version, api_client, attempts=1)
            except Exception as e:  # noqa: BLE001 - best effort; simulate() lo detecta después
                log.error(
                    "No se pudo recargar v%s en la API tras el rollback: %s", champion_version, e
                )
            log.error("Rollback de @champion a v%s", champion_version)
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
    log.info("Decisión semana %d: %s", week, row)
    return {**row, "decided_at": row["decided_at"].isoformat()}
