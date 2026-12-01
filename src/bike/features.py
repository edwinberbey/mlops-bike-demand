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

# Drift (Fase 4) = DIAGNÓSTICO, no alerta: solo clima. Las columnas de calendario (yr, mnth,
# season, hr, weekday, workingday, holiday) cambian por construcción entre ventanas de 3
# semanas. Incluso con solo clima, el drift saltó en 5/5 semanas (también en la de menor
# error), así que no predice la degradación: el disparador del retrain es el WAPE.
DRIFT_CATEGORICAL = ["weathersit"]
DRIFT_NUMERICAL = NUMERICAL


def to_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Contrato de entrada del modelo: columnas MODEL_FEATURES, en ese orden, en float64.

    La firma de MLflow declara todas las features como double. MLflow 3.18 rechaza int64
    contra double ("Failed to enforce schema"), así que train Y serving pasan por aquí.
    """
    missing = [c for c in MODEL_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Faltan columnas: {missing}")
    return df[MODEL_FEATURES].astype("float64")


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Devuelve (X, y) con X según el contrato de to_model_input."""
    if TARGET not in df.columns:
        raise KeyError(f"Falta la columna objetivo {TARGET!r}")
    return to_model_input(df), df[TARGET].astype("float64")
