
"""Unit tests for the data loading and preparation module."""

import pandas as pd
import pytest

from data_loader import load_dataset, validate_data, prepare_features, prepare_machine_input


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create a small dataset for testing."""
    return pd.DataFrame({
        "Type": ["L", "M"],
        "Air temperature [K]": [298.1, 299.0],
        "Process temperature [K]": [308.6, 309.1],
        "Rotational speed [rpm]": [1551, 1408],
        "Torque [Nm]": [42.8, 46.3],
        "Tool wear [min]": [0, 3],
        "Machine failure": [0, 1],
        "TWF": [0, 0],
        "HDF": [0, 0],
        "PWF": [0, 0],
        "OSF": [0, 0],
        "RNF": [0, 0],
    })


def test_validate_data(sample_data: pd.DataFrame) -> None:
    """Check that valid machine data passes validation."""
    validate_data(sample_data)


def test_negative_tool_wear(sample_data: pd.DataFrame) -> None:
    """Check that negative tool wear is rejected."""
    sample_data.loc[0, "Tool wear [min]"] = -5

    with pytest.raises(ValueError):
        validate_data(sample_data)


def test_prepare_features(sample_data: pd.DataFrame) -> None:
    """Check that features exclude failure labels and failure modes."""
    X, y = prepare_features(sample_data)

    assert "Machine failure" not in X.columns
    assert "TWF" not in X.columns
    assert "Type_L" in X.columns
    assert "Type_M" in X.columns
    assert len(X) == len(y)


def test_prepare_machine_input() -> None:
    """Check that machine inputs are encoded in the correct column order."""
    machine_data = pd.DataFrame([{
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 100,
    }])

    feature_columns = pd.Index([
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type_H",
        "Type_L",
        "Type_M",
    ])

    result = prepare_machine_input(machine_data, feature_columns)

    assert result.columns.tolist() == feature_columns.tolist()
    assert result.shape == (1, 8)
    assert result["Type_M"].iloc[0] == 1
    assert result["Type_L"].iloc[0] == 0
    assert result["Type_H"].iloc[0] == 0
    assert result["Torque [Nm]"].iloc[0] == 42.8


def test_prepare_machine_input_invalid_data() -> None:
    """Check that invalid machine measurements are rejected."""
    machine_data = pd.DataFrame([{
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": -10,
        "Tool wear [min]": 100,
    }])

    with pytest.raises(ValueError):
        prepare_machine_input(machine_data, pd.Index(["Torque [Nm]"]))
