
"""Create interactive visualizations for predictive maintenance data."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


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
    """Plot machine failure rates across measurement ranges.

    Args:
        data: DataFrame containing machine records.
        measurement: Sensor measurement to analyze.

    Returns:
        An interactive Plotly bar chart.
    """
    ranges = pd.cut(data[measurement], bins=10)

    rates = (
        data.groupby(ranges, observed=True)["Machine failure"]
        .agg(["mean", "size"])
        .reset_index()
    )

    rates.columns = ["Range", "Failure Rate", "Records"]
    rates["Range"] = rates["Range"].astype(str)
    rates["Failure Rate"] *= 100

    fig = px.bar(
        rates,
        x="Range",
        y="Failure Rate",
        hover_data=["Records"],
        title=f"Machine Failure Rate by {measurement}",
    )

    fig.update_layout(
        xaxis_title=measurement,
        yaxis_title="Failure Rate (%)",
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
