"""Descarga, verificación y particiones temporales del dataset."""

from __future__ import annotations

import hashlib
import io
import logging
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from bike import config

log = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_dataset(force: bool = False, raw_dir: Path | None = None) -> Path:
    """Baja el zip de UCI a data/raw (una sola vez) y devuelve su ruta."""
    raw_dir = raw_dir or config.RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / config.ZIP_NAME
    if dest.exists() and not force:
        return dest
    tmp = dest.with_suffix(".part")
    log.info("Descargando %s", config.DATASET_URL)
    try:
        with urllib.request.urlopen(config.DATASET_URL, timeout=60) as r, tmp.open("wb") as f:
            f.write(r.read())
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"No se pudo descargar el dataset ({e}). Descárgalo a mano desde "
            f"{config.DATASET_URL} y guárdalo como {dest}"
        ) from e
    tmp.rename(dest)
    return dest


def load_hourly(raw_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    """Carga hour.csv y devuelve (df ordenado por timestamp, sha256 del archivo fuente).

    Usa data/raw/hour.csv si existe (descarga manual); si no, el zip de UCI.
    """
    raw_dir = raw_dir or config.RAW_DIR
    csv_path = raw_dir / config.HOURLY_CSV
    if csv_path.exists():
        source, digest = csv_path, sha256_file(csv_path)
        df = pd.read_csv(csv_path)
    else:
        source = download_dataset(raw_dir=raw_dir)
        digest = sha256_file(source)
        with zipfile.ZipFile(source) as z:
            df = pd.read_csv(io.BytesIO(z.read(config.HOURLY_CSV)))
    log.info("Dataset %s (sha256 %s…), %d filas", source.name, digest[:12], len(df))
    df["dteday"] = pd.to_datetime(df["dteday"])
    df["timestamp"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df.sort_values("timestamp").reset_index(drop=True), digest


def week_bounds(week: int) -> tuple[datetime, datetime]:
    """[inicio, fin) de la semana simulada `week`."""
    start = datetime.combine(config.DATA_START, datetime.min.time()) + timedelta(weeks=week)
    return start, start + timedelta(weeks=1)


def slice_weeks(df: pd.DataFrame, first_week: int, n_weeks: int = 1) -> pd.DataFrame:
    """Filas de las semanas [first_week, first_week + n_weeks)."""
    start, _ = week_bounds(first_week)
    _, end = week_bounds(first_week + n_weeks - 1)
    mask = (df["timestamp"] >= start) & (df["timestamp"] < end)
    return df.loc[mask].reset_index(drop=True)
