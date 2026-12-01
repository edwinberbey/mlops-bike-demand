"""Log de predicciones + valor real (base `bike` en Postgres; sqlite en tests)."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Engine,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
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


def get_engine(uri: str | None = None) -> Engine:
    engine = create_engine(uri or config.BIKE_DB_URI)
    metadata.create_all(engine)
    return engine


def upsert_predictions(engine: Engine, rows: list[dict]) -> int:
    """Inserta o reemplaza por `ts`: re-ejecutar una semana no duplica filas."""
    if not rows:
        return 0
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    stmt = insert(predictions).values(rows)
    cols = {c.name: stmt.excluded[c.name] for c in predictions.columns if c.name != "ts"}
    with engine.begin() as conn:
        conn.execute(stmt.on_conflict_do_update(index_elements=["ts"], set_=cols))
    return len(rows)


def load_week(engine: Engine, week: int) -> pd.DataFrame:
    q = select(predictions).where(predictions.c.week == week).order_by(predictions.c.ts)
    with engine.connect() as conn:
        return pd.read_sql(q, conn)
