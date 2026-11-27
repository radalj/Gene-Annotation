#!/usr/bin/env python3
"""Fill classification metrics from saved test predictions without retraining."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def binary_values(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predicted = probabilities >= 0.5
    if len(labels) != len(probabilities) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected aligned binary labels and probabilities for both classes")
    return {
        "rows": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc_average_precision": float(average_precision_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
        "threshold": 0.5,
    }


def clinvar(prediction_path, results_path):
    data = np.load(prediction_path)
    labels = data["labels"]
    results = json.loads(Path(results_path).read_text())
    for head, key in (("neural_head", "neural_probability"),
                      ("random_forest", "rf_probability")):
        results["clinvar"]["test"][head].update(binary_values(labels, data[key]))
    atomic_json(results_path, results)


def binary_csv(prediction_path, results_path):
    with Path(prediction_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = binary_values([int(row["label"]) for row in rows],
                           [float(row["probability_label_1"]) for row in rows])
    saved = json.loads(Path(results_path).read_text())
    saved.update(result)
    atomic_json(results_path, saved)


def screen(prediction_path, results_path):
    saved = json.loads(Path(results_path).read_text())
    classes = saved["classes"]
    frame = pd.read_parquet(prediction_path, columns=["class", *[f"prob_{c}" for c in classes]])
    label_map = {name: i for i, name in enumerate(classes)}
    labels = frame["class"].map(label_map)
    if labels.isna().any():
        raise ValueError("SCREEN predictions contain unknown class labels")
    labels = labels.to_numpy(dtype=np.int64)
    probabilities = frame[[f"prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    if len(labels) == 0 or not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Invalid SCREEN probability table")
    predictions = probabilities.argmax(axis=1)
    one_hot = np.eye(len(classes), dtype=np.int8)[labels]
    per_class = {}
    for index, name in enumerate(classes):
        truth, predicted = labels == index, predictions == index
        per_class[name] = {
            "rows": int(truth.sum()),
            "precision": float(precision_score(truth, predicted, zero_division=0)),
            "recall": float(recall_score(truth, predicted, zero_division=0)),
            "f1": float(f1_score(truth, predicted, zero_division=0)),
            "auroc": float(roc_auc_score(truth, probabilities[:, index])),
            "auprc": float(average_precision_score(truth, probabilities[:, index])),
        }
    saved["test"].update({
        "rows": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_precision": float(precision_score(labels, predictions, labels=range(len(classes)), average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, predictions, labels=range(len(classes)), average="macro", zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, labels=range(len(classes)), average="macro", zero_division=0)),
        "macro_auroc": float(roc_auc_score(one_hot, probabilities, average="macro")),
        "macro_auprc": float(average_precision_score(one_hot, probabilities, average="macro")),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=range(len(classes))).tolist(),
        "per_class": per_class,
    })
    atomic_json(results_path, saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind in ("clinvar", "binary", "screen"):
        command = sub.add_parser(kind)
        command.add_argument("--predictions", type=Path, required=True)
        command.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    {"clinvar": clinvar, "binary": binary_csv, "screen": screen}[args.kind](
        args.predictions, args.results
    )
    print(f"Completed {args.kind} metrics: {args.results}", flush=True)


if __name__ == "__main__":
    main()
