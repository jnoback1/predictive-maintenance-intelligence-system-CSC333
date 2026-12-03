"""Unit tests for the data loading and preparation module."""

import pandas as pd
import pytest
from data_loader import validate_data, prepare_features, prepare_machine_input


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create a small dataset for testing."""
    # Create sample machine records that can be reused in multiple tests.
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
    # Verify that the sample dataset passes validation without errors.
    validate_data(sample_data)


def test_negative_tool_wear(sample_data: pd.DataFrame) -> None:
    """Check that negative tool wear is rejected."""
    # Set the tool wear measurement to an invalid negative value.
    sample_data.loc[0, "Tool wear [min]"] = -5

    # Verify that validation rejects the invalid measurement.
    with pytest.raises(ValueError):
        validate_data(sample_data)


def test_prepare_features(sample_data: pd.DataFrame) -> None:
    """Check that features exclude failure labels and failure modes."""
    # Prepare the model inputs and actual failure labels.
    X, y = prepare_features(sample_data)

    # Verify that failure labels and failure modes are excluded from inputs.
    assert "Machine failure" not in X.columns
    assert "TWF" not in X.columns

    # Verify that product types are converted into numeric columns.
    assert "Type_L" in X.columns
    assert "Type_M" in X.columns

    # Check that the inputs and labels contain the same number of records.
    assert len(X) == len(y)


def test_prepare_machine_input() -> None:
    """Check that machine inputs are encoded in the correct column order."""
    # Create sample measurements entered by a user.
    machine_data = pd.DataFrame([{
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 100,
    }])

    # Define the expected columns used during model training.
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

    # Prepare the machine measurements for prediction.
    result = prepare_machine_input(machine_data, feature_columns)

    # Verify that the columns and input dimensions are correct.
    assert result.columns.tolist() == feature_columns.tolist()
    assert result.shape == (1, 8)

    # Check that product type M is encoded correctly.
    assert result["Type_M"].iloc[0] == 1
    assert result["Type_L"].iloc[0] == 0
    assert result["Type_H"].iloc[0] == 0

    # Verify that the original torque measurement is preserved.
    assert result["Torque [Nm]"].iloc[0] == 42.8


def test_prepare_machine_input_invalid_data() -> None:
    """Check that invalid machine measurements are rejected."""
    # Create sample measurements with an invalid negative torque value.
    machine_data = pd.DataFrame([{
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": -10,
        "Tool wear [min]": 100,
    }])

    # Verify that invalid machine inputs raise a ValueError.
    with pytest.raises(ValueError):
        prepare_machine_input(machine_data, pd.Index(["Torque [Nm]"]))
