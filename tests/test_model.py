
"""Unit tests for the machine failure prediction module."""

import numpy as np
import pandas as pd
import pytest

from model import train_model, evaluate_model, get_feature_importance


def test_train_model() -> None:
    """Check that the classifier trains and generates predictions."""
    X = pd.DataFrame({
        "Temperature": list(range(20)),
        "Tool wear": [i * 3 for i in range(20)],
    })
    y = pd.Series([0, 1] * 10)

    model, X_test, y_test = train_model(X, y)
    predictions = model.predict(X_test)

    assert len(X_test) == 4
    assert len(predictions) == len(y_test)
    assert set(predictions).issubset({0, 1})

    importance = get_feature_importance(model, X)

    assert len(importance) == len(X.columns)
    assert importance.sum() == pytest.approx(1.0)


def test_evaluate_model() -> None:
    """Check classification metrics using known predictions."""
    actual = pd.Series([0, 0, 1, 1])
    predicted = pd.Series([0, 1, 1, 0])

    results = evaluate_model(actual, predicted)

    assert results["accuracy"] == pytest.approx(0.5)
    assert results["precision"] == pytest.approx(0.5)
    assert results["recall"] == pytest.approx(0.5)
    assert results["f1_score"] == pytest.approx(0.5)
    assert results["confusion_matrix"] == [[1, 1], [1, 1]]
