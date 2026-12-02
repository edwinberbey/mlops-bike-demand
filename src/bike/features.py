"""Column definitions: what the model uses, what is monitored and what is dropped."""

from __future__ import annotations

import pandas as pd

TARGET = "cnt"

# casual + registered == cnt: as features, the model would "get it right" without learning.
LEAKAGE = ["casual", "registered"]
# instant is a sequential ID: it would always drift and carries no signal.
ID_COLS = ["instant"]
DATE_COLS = ["dteday", "timestamp"]

CATEGORICAL = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
NUMERICAL = ["temp", "atemp", "hum", "windspeed"]
MODEL_FEATURES = CATEGORICAL + NUMERICAL

# Drift (Phase 4) = DIAGNOSTIC, not an alert: weather only. Calendar columns (yr, mnth,
# season, hr, weekday, workingday, holiday) change by construction between 3-week windows.
# Even with weather only, drift fired in 5/5 weeks (including the lowest-error one), so it
# doesn't predict degradation: the retrain trigger is WAPE.
DRIFT_CATEGORICAL = ["weathersit"]
DRIFT_NUMERICAL = NUMERICAL


def to_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Model input contract: MODEL_FEATURES columns, in that order, as float64.

    The MLflow signature declares every feature as double. MLflow 3.18 rejects int64
    against double ("Failed to enforce schema"), so both training AND serving go through here.
    """
    missing = [c for c in MODEL_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    return df[MODEL_FEATURES].astype("float64")


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Returns (X, y), with X following the to_model_input contract."""
    if TARGET not in df.columns:
        raise KeyError(f"Missing target column {TARGET!r}")
    return to_model_input(df), df[TARGET].astype("float64")
