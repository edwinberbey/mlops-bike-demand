"""Central project configuration: paths, time protocol, model and thresholds."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

# --- Paths (inside the Airflow container the repo lives at /opt/airflow) ---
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

# --- Time protocol ---
# "Week w" is the 7-day block [DATA_START + 7w, DATA_START + 7(w+1)).
# v1: trains on weeks 0-2 (Jan 1-21, 2011) and is evaluated on week 3 (Jan 22-28),
# which it hasn't seen. Simulated production starts at week 4 (Jan 29, 2011).
DATA_START = date(2011, 1, 1)
TRAIN_WEEKS = 3
V1_TRAIN_START_WEEK = 0
V1_HOLDOUT_WEEK = 3
FIRST_PRODUCTION_WEEK = 4
# Honest policy evaluation: the threshold is SELECTED on 2011 and REPORTED on 2012.
SELECTION_WEEKS = range(4, 52)  # Jan 29, 2011 - Dec 30, 2011
REPORT_WEEKS = range(52, 104)  # Dec 31, 2011 - Dec 28, 2012 (week 104 has 3 days)

# --- Model ---
RANDOM_STATE = 42
RF_PARAMS = {
    "n_estimators": 200,
    "min_samples_leaf": 2,
    "oob_score": True,  # out-of-bag MAE: honest estimate of the training error
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

# --- Simulated production and monitoring (Phase 4) ---
BIKE_DB_URI = os.environ.get("BIKE_DB_URI", f"sqlite:///{DATA_DIR / 'bike.db'}")
API_URL = os.environ.get("API_URL", "http://api:8000")
MONITORING_EXPERIMENT = os.environ.get("MONITORING_EXPERIMENT", "bike-demand-monitoring")

# --- Retrain policy (selected with `python -m bike.offline --grid` and `--grid-hybrid`) ---
# Error is measured with WAPE (MAE / mean demand), not absolute MAE: demand grows ~5x from
# January to summer, and a threshold in bikes/hour fired in 96 of 101 weeks.
# Selected on 2011 (weeks 4-51), reported on 2012 (52-103). Rule fixed BEFORE looking at the
# numbers: lowest 2011 MAE; if two differ by < 2%, the one with fewer retrains; if no hybrid
# beats the pure schedule, the pure schedule.
#   policy (5% margin)          retrains 2011  MAE 2011   retrains 2012  MAE 2012
#   every 5 weeks                     9         37.7           11         56.2
#   every 5 wks or WAPE > 35%  <-    13         35.3           13         56.2
#   every 5 wks or WAPE > 50%        10         37.0           11         56.1
#   WAPE > 30% (error only)          12         39.5            9         56.9
#   static model (v1)                 0           -             0        174.6
# Out of sample (2012) the hybrid TIES the schedule: what reduces error (-68%) is periodic
# retraining with the champion/challenger gate; the error trigger is a safety net with no
# measurable gain on this dataset.
RETRAIN_EVERY_N_WEEKS: int | None = 5  # retrain if 5 weeks have passed since the last one
WAPE_THRESHOLD: float | None = 0.35  # ...or earlier if the weekly WAPE exceeds 35%
PROMOTION_MARGIN: float | None = 0.05  # the challenger must improve MAE by >= 5% (not tuned)
