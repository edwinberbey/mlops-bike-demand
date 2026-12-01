"""Log de predicciones + valor real (base `bike` en Postgres; sqlite en tests)."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    func,
    select,
)

from bike import config

metadata = MetaData()

predictions = Table(
    "predictions",
    metadata,
    Column("ts", DateTime, primary_key=True),  # hora predicha: una fila por hora
    Column("week", Integer, nullable=False, index=True),
    Column("y_pred", Float, nullable=False),
    Column("y_true", Float, nullable=False),
    Column("model_version", String(16), nullable=False),
    Column("request_id", String(36), nullable=False),
    Column("served_at", DateTime(timezone=True), nullable=False),
)


# Una fila por semana en que se intentó un retrain: estado del calendario + auditoría
retrain_log = Table(
    "retrain_log",
    metadata,
    Column("week", Integer, primary_key=True),
    Column("trigger", String(16), nullable=False),  # "calendario" | "error"
    Column("champion_version", String(16), nullable=False),
    Column("champion_mae", Float, nullable=False),
    Column("challenger_version", String(16), nullable=False),
    Column("challenger_mae", Float, nullable=False),
    Column("promoted", Boolean, nullable=False),
    Column("decided_at", DateTime(timezone=True), nullable=False),
)


def get_engine(uri: str | None = None) -> Engine:
    engine = create_engine(uri or config.BIKE_DB_URI)
    metadata.create_all(engine)
    return engine


def _upsert(engine: Engine, table: Table, key: str, rows: list[dict]) -> int:
    if not rows:
        return 0
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    stmt = insert(table).values(rows)
    cols = {c.name: stmt.excluded[c.name] for c in table.columns if c.name != key}
    with engine.begin() as conn:
        conn.execute(stmt.on_conflict_do_update(index_elements=[key], set_=cols))
    return len(rows)


def upsert_predictions(engine: Engine, rows: list[dict]) -> int:
    """Inserta o reemplaza por `ts`: re-ejecutar una semana no duplica filas."""
    return _upsert(engine, predictions, "ts", rows)


def record_retrain(engine: Engine, row: dict) -> None:
    _upsert(engine, retrain_log, "week", [row])


def get_retrain(engine: Engine, week: int) -> dict | None:
    with engine.connect() as conn:
        r = conn.execute(select(retrain_log).where(retrain_log.c.week == week)).mappings().first()
    return dict(r) if r else None


def last_retrain_week(engine: Engine, before_week: int) -> int | None:
    """Última semana < before_week con intento de retrain (para el calendario)."""
    q = select(func.max(retrain_log.c.week)).where(retrain_log.c.week < before_week)
    with engine.connect() as conn:
        return conn.execute(q).scalar()


def load_week(engine: Engine, week: int) -> pd.DataFrame:
    q = select(predictions).where(predictions.c.week == week).order_by(predictions.c.ts)
    with engine.connect() as conn:
        return pd.read_sql(q, conn)
