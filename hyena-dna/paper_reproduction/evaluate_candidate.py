"""Evaluate one selected upstream checkpoint and save row-wise test scores."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def evaluate(run, benchmark, index):
    run = Path(run).resolve()
    os.environ["PAPER_RUN"] = str(run)
    upstream = run / "upstream"
    sys.path.insert(0, str(upstream))
    from train import SequenceLightningModule

    candidates = json.loads((run / "code/candidates.json").read_text())
    candidate = candidates[index]
    folder = run / benchmark / candidate["name"]
    result_path = folder / "result.json"
    result = json.loads(result_path.read_text())
    checkpoint_path = Path(result["best_checkpoint"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = folder / checkpoint_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Selected checkpoint is missing: {checkpoint_path}")

    requested_device = os.environ.get("PAPER_EVAL_DEVICE", "auto").lower()
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("PAPER_EVAL_DEVICE must be auto, cpu, or cuda")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PAPER_EVAL_DEVICE=cuda requested but CUDA is unavailable")
    device = torch.device(
        "cpu" if requested_device == "cpu"
        else "cuda" if requested_device == "cuda" or torch.cuda.is_available()
        else "cpu"
    )
    config = OmegaConf.load(folder / "resolved_config.yaml")
    if device.type == "cpu":
        # The authors' fused dropout/add/layer-norm extension is CUDA-only.
        # Its standard PyTorch path computes the same inference operations.
        OmegaConf.update(config, "model.fused_dropout_add_ln", False, force_add=True)
    module = SequenceLightningModule(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    incompat = torch.nn.Module.load_state_dict(module, state, strict=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {incompat}")
    module.to(device).eval()

    loaders = module.val_dataloader()
    if not isinstance(loaders, (list, tuple)):
        loaders = [loaders]
    if len(loaders) != 1:
        raise ValueError(f"Expected one official test-as-validation loader, found {len(loaders)}")

    labels_all, probabilities_all = [], []
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loaders[0]):
            batch = module.transfer_batch_to_device(batch, device, 0)
            module._process_state(batch, batch_idx, train=False)
            logits, labels, _ = module.forward(batch)
            logits = logits.float()
            labels = labels.long()
            if logits.ndim == 3 and logits.shape[1] == 1:
                logits = logits[:, 0, :]
            if labels.ndim > 1:
                labels = labels.reshape(labels.shape[0], -1)[:, 0]
            if logits.ndim != 2 or logits.shape[1] != 2 or labels.ndim != 1:
                raise ValueError(f"Unexpected classifier output/label shapes: {tuple(logits.shape)}, {tuple(labels.shape)}")
            probabilities_all.extend(logits.softmax(dim=-1)[:, 1].cpu().numpy().tolist())
            labels_all.extend(labels.cpu().numpy().tolist())

    labels = np.asarray(labels_all, dtype=np.int64)
    probabilities = np.asarray(probabilities_all, dtype=np.float64)
    expected_rows = {"cohn": 6948, "ensembl": 30970}[benchmark]
    if len(labels) != expected_rows or set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"Unexpected official test shape/classes: {len(labels)}, {np.unique(labels)}")
    predicted = (probabilities >= 0.5).astype(np.int64)
    metrics = {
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
        "selection_note": "The official test split was used for upstream checkpoint selection; these are test-monitored metrics, not an independent test estimate.",
    }
    prediction_path = folder / "test_predictions.csv"
    with prediction_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_row", "label", "probability_label_1"])
        writer.writerows((i, int(label), float(probability))
                         for i, (label, probability) in enumerate(zip(labels, probabilities)))
    result["test_metrics"] = metrics
    result["test_predictions"] = prediction_path.name
    atomic_json(result_path, result)
    print(json.dumps({"benchmark": benchmark, "candidate": candidate["name"],
                      "checkpoint": str(checkpoint_path), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Usage: evaluate_candidate.py RUN_DIRECTORY cohn|ensembl ARRAY_INDEX")
    evaluate(sys.argv[1], sys.argv[2], int(sys.argv[3]))
