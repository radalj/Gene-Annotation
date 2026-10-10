"""Unweighted evaluation on observed splits; label 1 is the positive class."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)


def ranking_metrics(labels, probabilities):
    """AUPRC uses average precision (AP), not trapezoidal interpolation.

    Return JSON-safe nulls for single-class splits, where comparison of the
    two classes is not meaningful. Scores must be probabilities for label 1.
    """
    if len(np.unique(labels)) < 2:
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
    }


def print_classification_metrics(y_true, y_pred, y_probs=None, prefix=""):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    ranking = (ranking_metrics(y_true, y_probs) if y_probs is not None
               else {"auroc": None, "auprc": None})
    print(f"\n{prefix} Metrics:")
    for name, value in (("Accuracy", acc), ("F1 Score", f1),
                        ("Precision", precision), ("Recall", recall),
                        ("AUROC", ranking["auroc"]), ("AUPRC (AP)", ranking["auprc"])):
        print(f"  {name}: {value:.4f}" if value is not None else f"  {name}: undefined")
    print(f"  Confusion Matrix: {confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()}")
    return f1, acc, precision, recall, ranking["auroc"], ranking["auprc"]
