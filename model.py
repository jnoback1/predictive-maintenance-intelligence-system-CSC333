"""Train and evaluate machine failure prediction models."""

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[RandomForestClassifier, pd.DataFrame, pd.Series]:
    """Train a Random Forest classifier to predict machine failure.

    Args:
        X: Input features containing machine measurements.
        y: Actual machine failure labels.

    Returns:
        The trained classifier, testing features, and testing labels.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    )

    model.fit(X_train, y_train)

    return model, X_test, y_test


def evaluate_model(
    y_test: pd.Series,
    predictions: pd.Series | np.ndarray,
) -> dict[str, float | list[list[int]]]:
    """Evaluate the model's machine failure predictions.

    Args:
        y_test: Actual machine failure labels.
        predictions: Predicted machine failure labels.

    Returns:
        A dictionary containing classification metrics.
    """
    results = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
    }

    return results


def get_feature_importance(
    model: RandomForestClassifier,
    X: pd.DataFrame,
) -> pd.Series:
    """Get the importance of each input feature.

    Args:
        model: Trained Random Forest classifier.
        X: DataFrame containing the input features.

    Returns:
        Feature importance scores sorted from highest to lowest.
    """
    importance = pd.Series(
        model.feature_importances_,
        index=X.columns,
    )

    return importance.sort_values(ascending=False)


def predict_failure(
    model: RandomForestClassifier,
    machine_features: pd.DataFrame,
) -> tuple[int, float]:
    """Predict whether a machine will fail.

    Args:
        model: Trained Random Forest classifier.
        machine_features: Prepared machine measurements.

    Returns:
        The predicted condition and estimated failure probability.
    """
    prediction = int(model.predict(machine_features)[0])

    failure_index = list(model.classes_).index(1)
    probability = float(
        model.predict_proba(machine_features)[0][failure_index]
    )

    return prediction, probability