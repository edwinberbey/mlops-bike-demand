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
# Evaluación honesta de la política: el umbral se ELIGE con 2011 y se REPORTA con 2012.
SELECTION_WEEKS = range(4, 52)  # 29 ene 2011 - 30 dic 2011
REPORT_WEEKS = range(52, 104)  # 31 dic 2011 - 28 dic 2012 (la semana 104 tiene 3 días)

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

# --- Política de retrain (se fijan con la corrida offline: python -m bike.offline --grid) ---
# El disparador es el WAPE semanal (MAE / demanda media), no el MAE absoluto: la demanda
# crece ~5x de enero a verano y un umbral en bicis/hora se dispararía casi todas las semanas.
# Elegidos con `python -m bike.offline --grid` sobre 101 semanas (feb 2011 - dic 2012):
#   umbral  retrains  MAE medio      Con 30% se reentrena ~1 vez al mes (22 de 101 semanas)
#     0%      101      43.6          y se conserva el 63% de mejora frente al modelo estático
#    25%       37      47.5          (67% si se reentrenara siempre). De 30% a 35% el MAE
#    30%       22      49.3          salta +7 bicis/h para ahorrar solo 6 retrains.
#    35%       16      56.5          Ojo: elegido sobre los mismos datos que se reportan
#    40%       13      64.9          (optimista). El margen no se ajustó a propósito.
WAPE_THRESHOLD: float | None = 0.30  # WAPE semanal que dispara el retrain
PROMOTION_MARGIN: float | None = 0.05  # el challenger debe mejorar el MAE >= 5%
# Grid con selección 2011 / reporte 2012: un disparador solo por WAPE NO le gana a un
# calendario (2011: cada 5 sem = 9 retrains, MAE 37.7 vs WAPE 30% = 12 retrains, MAE 39.5;
# 2012: 56.2 vs 56.9). Política elegida: HÍBRIDA = cada 5 semanas desde el último retrain
# O antes si el WAPE supera el umbral de seguridad (se fija con `--grid-hybrid` en 2011).
RETRAIN_EVERY_N_WEEKS: int | None = 5
