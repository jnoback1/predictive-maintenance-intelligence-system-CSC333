"""Load, validate, and prepare predictive maintenance data."""

from pathlib import Path
import pandas as pd


# List the sensor measurements used throughout the application.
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
    # Read the CSV file into a pandas DataFrame.
    return pd.read_csv(file_path)


def validate_data(data: pd.DataFrame) -> None:
    """Validate the machine measurements and failure labels.

    Args:
        data: DataFrame containing machine records.

    Raises:
        ValueError: If the dataset contains invalid or missing data.
    """
    # Identify the columns required for the application.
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

    # Check for missing values in the required columns.
    if data[required_columns].isna().any().any():
        raise ValueError("The dataset contains missing values.")

    # Make sure all sensor measurements contain numeric values.
    for column in SENSOR_COLUMNS:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(f"{column} must contain numeric values.")

    # Reject negative sensor measurements.
    if (data[SENSOR_COLUMNS] < 0).any().any():
        raise ValueError("The dataset contains negative sensor measurements.")

    # Make sure the product types are valid.
    if not data["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("The dataset contains invalid product types.")

    # Make sure the failure labels are either 0 or 1.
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
    # Select only the columns needed for model training.
    # Failure labels and failure modes are excluded from the inputs.
    feature_columns = ["Type", *SENSOR_COLUMNS]

    X = data[feature_columns].copy()

    # Convert product types into numeric columns for the model.
    X = pd.get_dummies(X, columns=["Type"], dtype=int)

    # Store the actual failure labels separately from the inputs.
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
    # Add a temporary failure label so the existing validation can be reused.
    validated_data = machine_data.assign(**{"Machine failure": 0})

    # Check the entered machine measurements for invalid values.
    validate_data(validated_data)

    # Convert the machine measurements into the model's input format.
    machine_features, _ = prepare_features(validated_data)

    # Match the columns and their order to the original training data.
    # Fill missing product type columns with zero.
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
    # Calculate the average value of each sensor measurement.
    sensor_averages = {
        column: float(data[column].mean())
        for column in SENSOR_COLUMNS
    }

    # Calculate the total records, failures, and overall failure percentage.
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
    # Store warning messages for unusual sensor measurements.
    warnings = []

    # Compare each entered measurement with the dataset's observed range.
    for column in SENSOR_COLUMNS:
        value = float(machine_data[column].iloc[0])
        minimum = float(reference_data[column].min())
        maximum = float(reference_data[column].max())

        # Warn the user when a measurement is outside the observed range.
        if value < minimum or value > maximum:
            warnings.append(
                f"{column}: {value:g} is outside the observed "
                f"range ({minimum:g} to {maximum:g})."
            )

    return warnings
