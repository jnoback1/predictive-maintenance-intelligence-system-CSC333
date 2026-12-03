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
    # Split the data into 80 percent training and 20 percent testing.
    # Stratification keeps the proportion of failures similar in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Create a Random Forest with 100 trees.
    # Balanced class weights help account for the smaller number of failures.
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    )

    # Train the model using the training data.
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
    # Compare the predictions with the actual failure labels.
    # Multiple metrics are used because machine failures are uncommon.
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
    # Match each feature with its importance score from the trained model.
    importance = pd.Series(
        model.feature_importances_,
        index=X.columns,
    )

    # Sort the features from most important to least important.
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
    # Predict the machine condition using the entered measurements.
    # A result of 0 means normal operation and 1 means potential failure.
    prediction = int(model.predict(machine_features)[0])

    # Find the position of the failure class in the model output.
    failure_index = list(model.classes_).index(1)

    # Get the model's estimated probability of machine failure.
    probability = float(
        model.predict_proba(machine_features)[0][failure_index]
    )

    return prediction, probability
