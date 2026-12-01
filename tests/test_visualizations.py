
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
    data = pd.DataFrame({
        "Torque [Nm]": [30, 40, 50, 60],
        "Machine failure": [0, 0, 1, 1],
    })

    fig = plot_sensor_distribution(data, "Torque [Nm]")

    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Distribution of Torque [Nm]"


def test_plot_failure_rates() -> None:
    """Check that the failure rate function returns a Plotly figure."""
    data = pd.DataFrame({
        "Torque [Nm]": [30, 40, 50, 60],
        "Machine failure": [0, 0, 1, 1],
    })

    fig = plot_failure_rates(data, "Torque [Nm]")

    assert isinstance(fig, go.Figure)
    assert fig.layout.yaxis.title.text == "Failure Rate (%)"


def test_plot_feature_importance() -> None:
    """Check that the feature importance function returns a Plotly figure."""
    importance = pd.Series({
        "Torque [Nm]": 0.6,
        "Tool wear [min]": 0.4,
    })

    fig = plot_feature_importance(importance)

    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Random Forest Feature Importance"


def test_plot_confusion_matrix() -> None:
    """Check that the confusion matrix function returns a Plotly figure."""
    matrix = [[90, 5], [3, 2]]

    fig = plot_confusion_matrix(matrix)

    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Machine Failure Confusion Matrix"
