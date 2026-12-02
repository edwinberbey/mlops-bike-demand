"""Inference API: serves the model that the @champion alias points to in MLflow.

Endpoints:
    GET  /health      -> 200 if a model is loaded, 503 otherwise
    GET  /model-info  -> served version, run_id, holdout metrics
    POST /predict     -> predictions for one or more hours (with request_id and ts per row)
    POST /reload      -> re-resolves @champion and swaps the model without restarting
                         (requires X-Reload-Token if RELOAD_TOKEN is set)

The API does NOT write to the database: the caller (the simulation script) stores
prediction + actual value. This way a Postgres outage doesn't take serving down.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime

import mlflow
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from bike import config, registry
from bike.features import to_model_input

log = logging.getLogger("bike.api")
logging.basicConfig(level=logging.INFO, format="%(message)s")

METRIC_KEYS = ["holdout_mae", "holdout_rmse", "baseline_holdout_mae", "oob_mae"]


# --- API contract (range validation based on the UCI dataset) ---
class HourFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: datetime | None = Field(
        default=None, description="Hour being predicted; echoed back to join with the actual value"
    )
    season: int = Field(ge=1, le=4, description="1 winter, 2 spring, 3 summer, 4 fall")
    yr: int = Field(ge=0, le=1, description="0 = 2011, 1 = 2012")
    mnth: int = Field(ge=1, le=12)
    hr: int = Field(ge=0, le=23)
    holiday: int = Field(ge=0, le=1)
    weekday: int = Field(ge=0, le=6)
    workingday: int = Field(ge=0, le=1)
    weathersit: int = Field(ge=1, le=4, description="1 clear ... 4 heavy rain/snow")
    temp: float = Field(ge=0, le=1, description="normalized temperature")
    atemp: float = Field(ge=0, le=1, description="normalized feels-like temperature")
    hum: float = Field(ge=0, le=1)
    windspeed: float = Field(ge=0, le=1)


class PredictRequest(BaseModel):
    instances: list[HourFeatures] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    ts: datetime | None
    y_pred: float


class PredictResponse(BaseModel):
    request_id: str
    served_at: datetime
    model_name: str
    model_version: str
    predictions: list[Prediction]


# --- Served model: swapped atomically ---
@dataclass(frozen=True)
class Served:
    model: object
    version: str
    run_id: str
    loaded_at: str
    metrics: dict[str, float] = field(default_factory=dict)


class VersionMismatch(Exception):
    pass


_served: Served | None = None
_swap_lock = threading.Lock()  # guards the assignment of _served
_reload_lock = threading.Lock()  # serializes full reloads (two /reload calls don't interleave)


def _load_champion(expected_version: str | None = None) -> Served:
    mv = registry.get_champion()
    if mv is None:
        raise RuntimeError(f"No @{config.CHAMPION_ALIAS} alias on {config.MODEL_NAME}")
    if expected_version is not None and str(mv.version) != str(expected_version):
        raise VersionMismatch(
            f"@{config.CHAMPION_ALIAS} points to v{mv.version}, expected v{expected_version}"
        )
    # Loaded by version (not by alias) so what is served is exactly what was resolved.
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/{mv.version}")
    run_metrics = MlflowClient().get_run(mv.run_id).data.metrics
    return Served(
        model=model,
        version=str(mv.version),
        run_id=mv.run_id,
        loaded_at=datetime.now(UTC).isoformat(),
        metrics={k: run_metrics[k] for k in METRIC_KEYS if k in run_metrics},
    )


def _swap_in_champion(expected_version: str | None = None) -> tuple[str | None, str]:
    global _served
    with _reload_lock:
        new = _load_champion(expected_version)  # on failure, _served is left untouched
        with _swap_lock:
            old, _served = _served, new
    return (old.version if old else None), new.version


def _current() -> Served:
    served = _served  # a single read per request: never mixes models
    if served is None:
        raise HTTPException(503, "Model not loaded: train and assign @champion, then call /reload")
    return served


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _, version = _swap_in_champion()
        log.info(json.dumps({"event": "startup", "model_version": version}))
    except Exception as e:  # the API starts anyway; /health returns 503 until a model exists
        log.warning(json.dumps({"event": "startup_without_model", "error": str(e)}))
    yield


app = FastAPI(title="Bike demand API", version="1.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    served = _current()
    return {"status": "ok", "model_version": served.version}


@app.get("/model-info")
def model_info():
    served = _current()
    return {
        "model_name": config.MODEL_NAME,
        "model_version": served.version,
        "alias": config.CHAMPION_ALIAS,
        "run_id": served.run_id,
        "loaded_at": served.loaded_at,
        "metrics": served.metrics,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    served = _current()
    rows = [i.model_dump() for i in req.instances]
    preds = served.model.predict(to_model_input(pd.DataFrame(rows)))  # ts doesn't go into the model
    resp = PredictResponse(
        request_id=str(uuid.uuid4()),
        served_at=datetime.now(UTC),
        model_name=config.MODEL_NAME,
        model_version=served.version,
        predictions=[
            Prediction(ts=r["ts"], y_pred=max(0.0, float(p)))  # demand is never negative
            for r, p in zip(rows, preds, strict=True)
        ],
    )
    log.info(
        json.dumps(
            {
                "event": "predict",
                "request_id": resp.request_id,
                "model_version": served.version,
                "n": len(rows),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        )
    )
    return resp


@app.post("/reload")
def reload(
    expected_version: str | None = None,
    x_reload_token: str | None = Header(default=None),
):
    token = os.environ.get("RELOAD_TOKEN")
    if token and x_reload_token != token:
        raise HTTPException(401, "Invalid or missing X-Reload-Token")
    try:
        old, new = _swap_in_champion(expected_version)
    except VersionMismatch as e:
        raise HTTPException(409, str(e)) from e
    except Exception as e:
        raise HTTPException(503, f"Could not load the champion: {e}") from e
    log.info(json.dumps({"event": "reload", "previous_version": old, "current_version": new}))
    return {"previous_version": old, "current_version": new, "changed": old != new}
