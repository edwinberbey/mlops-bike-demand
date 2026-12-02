"""Model Registry: who the champion is and how the alias moves."""

from __future__ import annotations

from datetime import UTC, datetime

from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from bike import config

_NOT_FOUND_CODES = {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}


def get_champion(client: MlflowClient | None = None) -> ModelVersion | None:
    client = client or MlflowClient()
    try:
        return client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    except MlflowException as e:
        # Missing model: RESOURCE_DOES_NOT_EXIST.
        # Missing alias: INVALID_PARAMETER_VALUE.
        # (verified on MLflow 3.18). Any other error (server down, auth) is re-raised:
        # otherwise an outage would read as "no champion" and any model would get promoted.
        if e.error_code in _NOT_FOUND_CODES:
            return None
        raise


def set_champion(version: str | int, reason: str, client: MlflowClient | None = None) -> None:
    """Moves @champion to `version` and records the reason on the version."""
    client = client or MlflowClient()
    client.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, str(version))
    client.set_model_version_tag(config.MODEL_NAME, str(version), "promotion_reason", reason)
    client.set_model_version_tag(
        config.MODEL_NAME, str(version), "promoted_at", datetime.now(UTC).isoformat()
    )
