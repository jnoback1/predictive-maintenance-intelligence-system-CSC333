"""Unit tests for the machine failure prediction module."""

import pandas as pd
import pytest
from model import train_model, evaluate_model, get_feature_importance


def test_train_model() -> None:
    """Check that the classifier trains and generates predictions."""
    # Create sample measurements and failure labels for testing.
    X = pd.DataFrame({
        "Temperature": list(range(20)),
        "Tool wear": [i * 3 for i in range(20)],
    })
    y = pd.Series([0, 1] * 10)

    # Train the model and generate predictions using the testing data.
    model, X_test, y_test = train_model(X, y)
    predictions = model.predict(X_test)

    # Check the testing data size and verify the predicted labels.
    assert len(X_test) == 4
    assert len(predictions) == len(y_test)
    assert set(predictions).issubset({0, 1})

    # Calculate the importance of each input feature.
    importance = get_feature_importance(model, X)

    # Verify that each feature has a score and the scores total 1.
    assert len(importance) == len(X.columns)
    assert importance.sum() == pytest.approx(1.0)


def test_evaluate_model() -> None:
    """Check classification metrics using known predictions."""
    # Create actual and predicted labels with known results.
    actual = pd.Series([0, 0, 1, 1])
    predicted = pd.Series([0, 1, 1, 0])

    # Calculate the evaluation metrics using the sample labels.
    results = evaluate_model(actual, predicted)

    # Verify that each metric matches the expected value.
    assert results["accuracy"] == pytest.approx(0.5)
    assert results["precision"] == pytest.approx(0.5)
    assert results["recall"] == pytest.approx(0.5)
    assert results["f1_score"] == pytest.approx(0.5)

    # Verify the expected confusion matrix values.
    assert results["confusion_matrix"] == [[1, 1], [1, 1]]
