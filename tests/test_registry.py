import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos import databricks_pb2

from bike import registry


class _Client:
    def __init__(self, code):
        self.code = code

    def get_model_version_by_alias(self, name, alias):
        raise MlflowException("x", error_code=self.code)


@pytest.mark.parametrize(
    "code", [databricks_pb2.RESOURCE_DOES_NOT_EXIST, databricks_pb2.INVALID_PARAMETER_VALUE]
)
def test_missing_model_or_alias_means_no_champion(code):
    assert registry.get_champion(_Client(code)) is None


@pytest.mark.parametrize(
    "code", [databricks_pb2.INTERNAL_ERROR, databricks_pb2.TEMPORARILY_UNAVAILABLE]
)
def test_other_errors_are_not_swallowed(code):
    with pytest.raises(MlflowException):
        registry.get_champion(_Client(code))
