"""Load, validate, and prepare predictive maintenance data."""

from pathlib import Path

import pandas as pd


SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load the AI4I predictive maintenance dataset.

    Args:
        file_path: Location of the CSV dataset.

    Returns:
        A pandas DataFrame containing the machine records.
    """
    return pd.read_csv(file_path)


def validate_data(data: pd.DataFrame) -> None:
    """Validate the machine measurements and failure labels.

    Args:
        data: DataFrame containing machine records.

    Raises:
        ValueError: If the dataset contains invalid or missing data.
    """
    required_columns = ["Type", *SENSOR_COLUMNS, "Machine failure"]

    # Check for an empty dataset.
    if data.empty:
        raise ValueError("The dataset is empty.")

    # Check for missing columns.
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Check for missing values.
    if data[required_columns].isna().any().any():
        raise ValueError("The dataset contains missing values.")

    # Check that sensor measurements are numeric.
    for column in SENSOR_COLUMNS:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(f"{column} must contain numeric values.")

    # Check for negative sensor measurements.
    if (data[SENSOR_COLUMNS] < 0).any().any():
        raise ValueError("The dataset contains negative sensor measurements.")

    # Check for valid product types.
    if not data["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("The dataset contains invalid product types.")

    # Check for valid failure labels.
    if not data["Machine failure"].isin([0, 1]).all():
        raise ValueError("Machine failure must be either 0 or 1.")


def prepare_features(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare the input features and machine failure labels.

    Args:
        data: Validated DataFrame containing machine records.

    Returns:
        A tuple containing the input features and failure labels.
    """
    feature_columns = ["Type", *SENSOR_COLUMNS]

    # Select the measurements used for prediction.
    X = data[feature_columns].copy()

    # Convert product types into numeric columns.
    X = pd.get_dummies(X, columns=["Type"], dtype=int)

    # Separate the machine failure labels.
    y = data["Machine failure"].copy()

    return X, y


def prepare_machine_input(
    machine_data: pd.DataFrame,
    feature_columns: pd.Index,
) -> pd.DataFrame:
    """Validate and prepare user-entered machine measurements for prediction.

    Args:
        machine_data: DataFrame containing one machine's measurements.
        feature_columns: Feature columns used during model training.

    Returns:
        A DataFrame with the correct features and column order.
    """
    validated_data = machine_data.assign(**{"Machine failure": 0})

    validate_data(validated_data)

    machine_features, _ = prepare_features(validated_data)

    return machine_features.reindex(
        columns=feature_columns,
        fill_value=0,
    )


def summarize_dataset(
    data: pd.DataFrame,
) -> dict[str, int | float | dict[str, float]]:
    """Summarize the machine dataset.

    Args:
        data: Validated DataFrame containing machine records.

    Returns:
        A dictionary containing dataset counts, failure rate,
        and average sensor measurements.
    """
    sensor_averages = {
        column: float(data[column].mean())
        for column in SENSOR_COLUMNS
    }

    return {
        "total_records": len(data),
        "total_failures": int(data["Machine failure"].sum()),
        "failure_rate": float(data["Machine failure"].mean() * 100),
        "sensor_averages": sensor_averages,
    }


def get_range_warnings(
    machine_data: pd.DataFrame,
    reference_data: pd.DataFrame,
) -> list[str]:
    """Check measurements against observed dataset ranges.

    Args:
        machine_data: Validated user-entered machine measurements.
        reference_data: Validated dataset used for comparison.

    Returns:
        A list of warnings for measurements outside observed ranges.
    """
    warnings = []

    for column in SENSOR_COLUMNS:
        value = float(machine_data[column].iloc[0])
        minimum = float(reference_data[column].min())
        maximum = float(reference_data[column].max())

        if value < minimum or value > maximum:
            warnings.append(
                f"{column}: {value:g} is outside the observed "
                f"range ({minimum:g} to {maximum:g})."
            )

    return warnings
