"""Unit tests for the predictive maintenance visualization module."""

import pandas as pd
import plotly.graph_objects as go
from visualizations import (
    plot_sensor_distribution,
    plot_failure_rates,
    plot_feature_importance,
    plot_confusion_matrix,
)


def test_plot_sensor_distribution() -> None:
    """Check that the sensor distribution function returns a Plotly figure."""
    # Create sample sensor measurements and failure labels.
    data = pd.DataFrame({
        "Torque [Nm]": [30, 40, 50, 60],
        "Machine failure": [0, 0, 1, 1],
    })

    # Generate a histogram using the sample data.
    fig = plot_sensor_distribution(data, "Torque [Nm]")

    # Check that the function returns a figure with the correct title.
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Distribution of Torque [Nm]"


def test_plot_failure_rates() -> None:
    """Check that the failure rate function returns a Plotly figure."""
    # Create sample measurements with known failure labels.
    data = pd.DataFrame({
        "Torque [Nm]": [30, 40, 50, 60],
        "Machine failure": [0, 0, 1, 1],
    })

    # Generate a failure rate chart using the sample data.
    fig = plot_failure_rates(data, "Torque [Nm]")

    # Check that the chart is a Plotly figure with the correct axis label.
    assert isinstance(fig, go.Figure)
    assert fig.layout.yaxis.title.text == "Failure Rate (%)"


def test_plot_feature_importance() -> None:
    """Check that the feature importance function returns a Plotly figure."""
    # Create sample importance scores for two machine measurements.
    importance = pd.Series({
        "Torque [Nm]": 0.6,
        "Tool wear [min]": 0.4,
    })

    # Generate a chart comparing the feature importance scores.
    fig = plot_feature_importance(importance)

    # Check that the chart is a Plotly figure with the correct title.
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Random Forest Feature Importance"


def test_plot_confusion_matrix() -> None:
    """Check that the confusion matrix function returns a Plotly figure."""
    # Create sample results containing correct and incorrect predictions.
    matrix = [[90, 5], [3, 2]]

    # Generate a heatmap using the sample confusion matrix.
    fig = plot_confusion_matrix(matrix)

    # Check that the chart is a Plotly figure with the correct title.
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Machine Failure Confusion Matrix"
