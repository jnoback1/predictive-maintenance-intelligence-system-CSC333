"""Create interactive visualizations for predictive maintenance data."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter1d

def plot_sensor_distribution(
    data: pd.DataFrame,
    measurement: str,
) -> go.Figure:
    """Plot the distribution of a selected machine measurement.

    Args:
        data: DataFrame containing machine measurements.
        measurement: Name of the measurement to display.

    Returns:
        An interactive Plotly histogram.
    """
    fig = px.histogram(
        data,
        x=measurement,
        nbins=30,
        title=f"Distribution of {measurement}",
    )

    fig.update_layout(
        xaxis_title=measurement,
        yaxis_title="Number of Records",
    )

    return fig


def plot_failure_rates(
    data: pd.DataFrame,
    measurement: str,
) -> go.Figure:
    """Plot failure rates with a smoothed trend line.

    Args:
        data: DataFrame containing machine records.
        measurement: Sensor measurement to analyze.

    Returns:
        An interactive Plotly chart with a SciPy trend line.
    """
    ranges = pd.cut(data[measurement], bins=10)

    rates = (
        data.groupby(ranges, observed=True)["Machine failure"]
        .agg(["mean", "size"])
        .reset_index()
    )

    rates.columns = ["Range", "Failure Rate", "Records"]
    rates["Failure Rate"] *= 100

    # Smooth failure counts and record counts separately.
    failures = (
        rates["Failure Rate"].to_numpy()
        * rates["Records"].to_numpy()
        / 100
    )

    records = rates["Records"].to_numpy(dtype=float)

    smoothed_failures = gaussian_filter1d(failures, sigma=1)
    smoothed_records = gaussian_filter1d(records, sigma=1)

    smoothed_rates = (
        smoothed_failures / smoothed_records * 100
    )

    rates["Range"] = rates["Range"].astype(str)

    fig = px.bar(
        rates,
        x="Range",
        y="Failure Rate",
        hover_data=["Records"],
        title=f"Machine Failure Rate by {measurement}",
    )

    # Add the smoothed trend calculated using SciPy.
    fig.add_trace(
        go.Scatter(
            x=rates["Range"],
            y=smoothed_rates,
            mode="lines+markers",
            name="Smoothed Trend",
            line={"width": 3},
        )
    )

    fig.update_layout(
        xaxis_title=measurement,
        yaxis_title="Failure Rate (%)",
        showlegend=True,
    )

    return fig


def plot_feature_importance(
    importance: pd.Series,
) -> go.Figure:
    """Plot the importance of each model input feature.

    Args:
        importance: Feature importance scores from the model.

    Returns:
        An interactive Plotly bar chart.
    """
    sorted_importance = importance.sort_values()

    fig = px.bar(
        x=sorted_importance.values,
        y=sorted_importance.index,
        orientation="h",
        title="Random Forest Feature Importance",
        labels={
            "x": "Feature Importance Score",
            "y": "Input Feature",
        },
    )

    return fig


def plot_confusion_matrix(
    matrix: list[list[int]],
) -> go.Figure:
    """Plot the model's confusion matrix.

    Args:
        matrix: Two-by-two classification confusion matrix.

    Returns:
        An interactive Plotly heatmap.
    """
    fig = px.imshow(
        matrix,
        x=["Normal (0)", "Failure (1)"],
        y=["Normal (0)", "Failure (1)"],
        text_auto=True,
        color_continuous_scale="Blues",
        title="Machine Failure Confusion Matrix",
    )

    fig.update_layout(
        xaxis_title="Predicted Condition",
        yaxis_title="Actual Condition",
    )

    return fig
