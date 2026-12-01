"""Configuración central del proyecto: rutas, protocolo temporal, modelo y umbrales."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

# --- Rutas (dentro del contenedor de Airflow el repo vive en /opt/airflow) ---
PROJECT_ROOT = Path(os.environ.get("BIKE_PROJECT_ROOT", "/opt/airflow"))
DATA_DIR = Path(os.environ.get("BIKE_DATA_DIR", str(PROJECT_ROOT / "data")))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = Path(os.environ.get("BIKE_REPORTS_DIR", str(PROJECT_ROOT / "reports")))

# --- Dataset: UCI Bike Sharing (CC BY 4.0) ---
DATASET_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
ZIP_NAME = "bike_sharing_dataset.zip"
HOURLY_CSV = "hour.csv"

# --- MLflow ---
EXPERIMENT_NAME = os.environ.get("EXPERIMENT_NAME", "bike-demand")
MODEL_NAME = os.environ.get("MODEL_NAME", "bike-demand")
CHAMPION_ALIAS = "champion"

# --- Protocolo temporal ---
# La "semana w" es el bloque de 7 días [DATA_START + 7w, DATA_START + 7(w+1)).
# v1: entrena con las semanas 0-2 (1-21 ene 2011) y se evalúa en la semana 3 (22-28 ene),
# que no vio. Producción simulada empieza en la semana 4 (29 ene 2011).
DATA_START = date(2011, 1, 1)
TRAIN_WEEKS = 3
V1_TRAIN_START_WEEK = 0
V1_HOLDOUT_WEEK = 3
FIRST_PRODUCTION_WEEK = 4

# --- Modelo ---
RANDOM_STATE = 42
RF_PARAMS = {
    "n_estimators": 200,
    "min_samples_leaf": 2,
    "oob_score": True,  # MAE out-of-bag: estimación honesta del error en train
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

# --- Producción simulada y monitoreo (Fase 4) ---
BIKE_DB_URI = os.environ.get("BIKE_DB_URI", f"sqlite:///{DATA_DIR / 'bike.db'}")
API_URL = os.environ.get("API_URL", "http://api:8000")
MONITORING_EXPERIMENT = os.environ.get("MONITORING_EXPERIMENT", "bike-demand-monitoring")
DRIFT_SHARE_ALERT = 0.5  # señal secundaria: >= 50% de columnas con drift

# --- Política de retrain (se fijan con la corrida offline: python -m bike.offline --grid) ---
# El disparador es el WAPE semanal (MAE / demanda media), no el MAE absoluto: la demanda
# crece ~5x de enero a verano y un umbral en bicis/hora se dispararía casi todas las semanas.
WAPE_THRESHOLD: float | None = None  # WAPE semanal que dispara el retrain (0.35 = 35%)
PROMOTION_MARGIN: float | None = None  # mejora relativa mínima del challenger (0.05 = 5%)
