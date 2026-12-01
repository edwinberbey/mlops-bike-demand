"""Definición de columnas: qué usa el modelo, qué se monitorea y qué se descarta."""

from __future__ import annotations

import pandas as pd

TARGET = "cnt"

# casual + registered == cnt: si entran como features, el modelo "acierta" sin aprender nada.
LEAKAGE = ["casual", "registered"]
# instant es un ID secuencial: siempre haría drift y no aporta señal.
ID_COLS = ["instant"]
DATE_COLS = ["dteday", "timestamp"]

CATEGORICAL = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
NUMERICAL = ["temp", "atemp", "hum", "windspeed"]
MODEL_FEATURES = CATEGORICAL + NUMERICAL

# Drift (Fase 4): sin columnas de calendario que cambian siempre por construcción
# (yr, mnth, season contra una reference de enero driftean el 100% de las semanas).
DRIFT_CATEGORICAL = ["hr", "weekday", "workingday", "holiday", "weathersit"]
DRIFT_NUMERICAL = NUMERICAL


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Devuelve (X, y). X en float64 para que la firma de MLflow no dependa de int vs float."""
    missing = [c for c in [*MODEL_FEATURES, TARGET] if c not in df.columns]
    if missing:
        raise KeyError(f"Faltan columnas en el dataset: {missing}")
    X = df[MODEL_FEATURES].astype("float64")
    y = df[TARGET].astype("float64")
    return X, y
