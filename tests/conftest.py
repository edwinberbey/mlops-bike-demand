"""Synthetic data with the same columns as hour.csv (for tests without network access)."""

import numpy as np
import pandas as pd
import pytest


def make_hourly(days: int = 70, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2011-01-01", periods=days * 24, freq="h")
    temp = np.clip(0.2 + 0.4 * np.arange(len(ts)) / len(ts) + rng.normal(0, 0.05, len(ts)), 0, 1)
    hr = ts.hour.to_numpy()
    peak = np.where(np.isin(hr, [8, 17, 18]), 250, 40)
    cnt = np.maximum(0, (peak * (0.5 + temp) + rng.normal(0, 15, len(ts)))).round().astype(int)
    casual = (cnt * 0.2).astype(int)
    return pd.DataFrame(
        {
            "instant": np.arange(1, len(ts) + 1),
            "dteday": ts.strftime("%Y-%m-%d"),
            "season": ((ts.month.to_numpy() % 12) // 3 + 1),
            "yr": (ts.year.to_numpy() - 2011),
            "mnth": ts.month.to_numpy(),
            "hr": hr,
            "holiday": 0,
            "weekday": ts.dayofweek.to_numpy(),
            "workingday": (ts.dayofweek.to_numpy() < 5).astype(int),
            "weathersit": rng.integers(1, 4, len(ts)),
            "temp": temp,
            "atemp": temp * 0.95,
            "hum": rng.uniform(0.3, 0.9, len(ts)),
            "windspeed": rng.uniform(0, 0.5, len(ts)),
            "casual": casual,
            "registered": cnt - casual,
            "cnt": cnt,
        }
    )


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    """Temporary data/raw with a synthetic hour.csv."""
    from bike import config

    d = tmp_path / "raw"
    d.mkdir()
    make_hourly().to_csv(d / "hour.csv", index=False)
    monkeypatch.setattr(config, "RAW_DIR", d)
    return d
