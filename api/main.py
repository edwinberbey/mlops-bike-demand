"""API de inferencia: sirve el modelo que apunta el alias @champion en MLflow.

Endpoints:
    GET  /health      -> 200 si hay modelo cargado, 503 si no
    GET  /model-info  -> versión servida, run_id, métricas del holdout
    POST /predict     -> predicciones para una o más horas
    POST /reload      -> vuelve a resolver @champion y cambia el modelo sin reiniciar
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from bike import config, registry
from bike.features import to_model_input

log = logging.getLogger("bike.api")


# --- Contrato de la API (validación de rangos según el dataset UCI) ---
class HourFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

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


class PredictResponse(BaseModel):
    predictions: list[float]
    model_name: str
    model_version: str


# --- Modelo servido: se cambia de forma atómica con un lock ---
@dataclass(frozen=True)
class Served:
    model: object
    version: str
    run_id: str
    loaded_at: str


_lock = threading.Lock()
_served: Served | None = None


def _load_champion() -> Served:
    mv = registry.get_champion()
    if mv is None:
        raise RuntimeError(f"No hay alias @{config.CHAMPION_ALIAS} en {config.MODEL_NAME}")
    # Se carga por versión (no por alias) para que lo servido sea exactamente lo resuelto.
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/{mv.version}")
    return Served(model, str(mv.version), mv.run_id, datetime.now(UTC).isoformat())


def _swap_in_champion() -> tuple[str | None, str]:
    global _served
    new = _load_champion()  # se carga FUERA del lock: las predicciones siguen mientras tanto
    with _lock:
        old, _served = _served, new
    return (old.version if old else None), new.version


def _current() -> Served:
    served = _served
    if served is None:
        raise HTTPException(503, "Modelo no cargado: entrena y asigna @champion, luego /reload")
    return served


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _, version = _swap_in_champion()
        log.info("Champion cargado: %s v%s", config.MODEL_NAME, version)
    except Exception as e:  # la API arranca igual; /health responde 503 hasta que haya modelo
        log.warning("Arranque sin modelo: %s", e)
    yield


app = FastAPI(title="Bike demand API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    served = _current()
    return {"status": "ok", "model_version": served.version}


@app.get("/model-info")
def model_info():
    served = _current()
    metrics = MlflowClient().get_run(served.run_id).data.metrics
    keys = ["holdout_mae", "holdout_rmse", "baseline_holdout_mae", "oob_mae"]
    return {
        "model_name": config.MODEL_NAME,
        "model_version": served.version,
        "alias": config.CHAMPION_ALIAS,
        "run_id": served.run_id,
        "loaded_at": served.loaded_at,
        "metrics": {k: metrics[k] for k in keys if k in metrics},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    served = _current()
    X = to_model_input(pd.DataFrame([i.model_dump() for i in req.instances]))
    preds = served.model.predict(X)
    return PredictResponse(
        predictions=[max(0.0, float(p)) for p in preds],  # la demanda no es negativa
        model_name=config.MODEL_NAME,
        model_version=served.version,
    )


@app.post("/reload")
def reload():
    try:
        old, new = _swap_in_champion()
    except Exception as e:
        raise HTTPException(503, f"No se pudo cargar el champion: {e}") from e
    return {"previous_version": old, "current_version": new, "changed": old != new}
