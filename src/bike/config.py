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

# --- Política de retrain (elegida con `python -m bike.offline --grid` y `--grid-hybrid`) ---
# El error se mide con WAPE (MAE / demanda media), no MAE absoluto: la demanda crece ~5x de
# enero a verano y un umbral en bicis/hora se disparaba 96 de 101 semanas.
# Elegida con 2011 (semanas 4-51), reportada con 2012 (52-103). Regla fijada ANTES de ver los
# números: menor MAE 2011; si dos difieren < 2%, la de menos retrains; si ninguna híbrida le
# gana al calendario puro, calendario puro.
#   política (margen 5%)       retrains 2011  MAE 2011   retrains 2012  MAE 2012
#   cada 5 semanas                    9         37.7           11         56.2
#   cada 5 sem o WAPE > 35%   <-     13         35.3           13         56.2
#   cada 5 sem o WAPE > 50%          10         37.0           11         56.1
#   WAPE > 30% (solo error)          12         39.5            9         56.9
#   modelo estático (v1)              0           -             0        174.6
# Fuera de muestra (2012) la híbrida EMPATA con el calendario: lo que reduce el error (-68%)
# es reentrenar periódicamente con el gate champion/challenger; el disparador por error es
# una red de seguridad sin mejora medible en este dataset.
RETRAIN_EVERY_N_WEEKS: int | None = 5  # retrain si pasaron 5 semanas desde el último
WAPE_THRESHOLD: float | None = 0.35  # ...o antes si el WAPE semanal supera 35%
PROMOTION_MARGIN: float | None = 0.05  # el challenger debe mejorar el MAE >= 5% (no ajustado)
