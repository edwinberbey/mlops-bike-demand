"""Evaluation metrics (the champion vs challenger gate lives in bike.pipeline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    total = float(np.abs(y_true).sum())
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        # WAPE = sum|error| / sum(actual) = MAE / mean demand: relative error, comparable
        # between January (~60 bikes/h) and summer (~300 bikes/h)
        "wape": float(np.abs(y_true - y_pred).sum() / total) if total > 0 else float("nan"),
    }


def seasonal_baseline(train_df: pd.DataFrame, target_df: pd.DataFrame, target: str = "cnt"):
    """Naive prediction: mean of `target` by (hr, workingday) over the training window.

    Without this reference point, an MAE of 13.9 says nothing about whether the model helps.
    """
    keys = ["hr", "workingday"]
    means = train_df.groupby(keys)[target].mean().rename("pred")
    pred = target_df[keys].merge(means, left_on=keys, right_index=True, how="left")["pred"]
    return pred.fillna(train_df[target].mean()).to_numpy()
