import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_model(y_true, y_pred):
    """
    Calculate classification metrics.
    """

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    results = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
    }

    return results


def print_results(results):
    """
    Display evaluation results.
    """

    print("\n===== MODEL EVALUATION =====")

    print(
        f"Accuracy  : {results['accuracy']:.4f}"
    )

    print(
        f"Precision : {results['precision']:.4f}"
    )

    print(
        f"Recall    : {results['recall']:.4f}"
    )

    print(
        f"F1 Score  : {results['f1_score']:.4f}"
    )

    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])