"""API de inferencia: sirve el modelo que apunta el alias @champion en MLflow.

Endpoints:
    GET  /health      -> 200 si hay modelo cargado, 503 si no
    GET  /model-info  -> versión servida, run_id, métricas del holdout
    POST /predict     -> predicciones para una o más horas (con request_id y ts por fila)
    POST /reload      -> vuelve a resolver @champion y cambia el modelo sin reiniciar
                         (requiere X-Reload-Token si RELOAD_TOKEN está definido)

La API NO escribe en base de datos: quien llama (el script de simulación) guarda
predicción + valor real. Así una caída de Postgres no tumba el serving.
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


# --- Contrato de la API (validación de rangos según el dataset UCI) ---
class HourFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: datetime | None = Field(
        default=None, description="Hora que se predice; se devuelve tal cual para unir con el real"
    )
    season: int = Field(ge=1, le=4, description="1 invierno, 2 primavera, 3 verano, 4 otoño")
    yr: int = Field(ge=0, le=1, description="0 = 2011, 1 = 2012")
    mnth: int = Field(ge=1, le=12)
    hr: int = Field(ge=0, le=23)
    holiday: int = Field(ge=0, le=1)
    weekday: int = Field(ge=0, le=6)
    workingday: int = Field(ge=0, le=1)
    weathersit: int = Field(ge=1, le=4, description="1 despejado ... 4 lluvia/nieve fuerte")
    temp: float = Field(ge=0, le=1, description="temperatura normalizada")
    atemp: float = Field(ge=0, le=1, description="sensación térmica normalizada")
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


# --- Modelo servido: se cambia de forma atómica ---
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
_swap_lock = threading.Lock()  # protege la asignación de _served
_reload_lock = threading.Lock()  # serializa recargas completas (dos /reload no se cruzan)


def _load_champion(expected_version: str | None = None) -> Served:
    mv = registry.get_champion()
    if mv is None:
        raise RuntimeError(f"No hay alias @{config.CHAMPION_ALIAS} en {config.MODEL_NAME}")
    if expected_version is not None and str(mv.version) != str(expected_version):
        raise VersionMismatch(
            f"@{config.CHAMPION_ALIAS} apunta a v{mv.version}, se esperaba v{expected_version}"
        )
    # Se carga por versión (no por alias) para que lo servido sea exactamente lo resuelto.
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
        new = _load_champion(expected_version)  # si falla, _served no se toca
        with _swap_lock:
            old, _served = _served, new
    return (old.version if old else None), new.version


def _current() -> Served:
    served = _served  # una sola lectura por request: nunca mezcla modelos
    if served is None:
        raise HTTPException(503, "Modelo no cargado: entrena y asigna @champion, luego /reload")
    return served


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _, version = _swap_in_champion()
        log.info(json.dumps({"event": "startup", "model_version": version}))
    except Exception as e:  # la API arranca igual; /health responde 503 hasta que haya modelo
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
    preds = served.model.predict(to_model_input(pd.DataFrame(rows)))  # ts no entra al modelo
    resp = PredictResponse(
        request_id=str(uuid.uuid4()),
        served_at=datetime.now(UTC),
        model_name=config.MODEL_NAME,
        model_version=served.version,
        predictions=[
            Prediction(ts=r["ts"], y_pred=max(0.0, float(p)))  # la demanda no es negativa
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
        raise HTTPException(401, "X-Reload-Token inválido o ausente")
    try:
        old, new = _swap_in_champion(expected_version)
    except VersionMismatch as e:
        raise HTTPException(409, str(e)) from e
    except Exception as e:
        raise HTTPException(503, f"No se pudo cargar el champion: {e}") from e
    log.info(json.dumps({"event": "reload", "previous_version": old, "current_version": new}))
    return {"previous_version": old, "current_version": new, "changed": old != new}
