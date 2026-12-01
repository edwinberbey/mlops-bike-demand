"""Model Registry: quién es el champion y cómo se mueve el alias."""

from __future__ import annotations

from datetime import UTC, datetime

from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from bike import config


def get_champion(client: MlflowClient | None = None) -> ModelVersion | None:
    client = client or MlflowClient()
    try:
        return client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    except MlflowException:
        return None  # el modelo o el alias todavía no existen


def set_champion(version: str | int, reason: str, client: MlflowClient | None = None) -> None:
    """Mueve @champion a `version` y deja constancia del motivo en la versión."""
    client = client or MlflowClient()
    client.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, str(version))
    client.set_model_version_tag(config.MODEL_NAME, str(version), "promotion_reason", reason)
    client.set_model_version_tag(
        config.MODEL_NAME, str(version), "promoted_at", datetime.now(UTC).isoformat()
    )
