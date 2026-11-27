"""Fine-tune the authors' standalone HyenaDNA on Human Regulatory."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from paper_hyenadna import HyenaDNAModel


RATES = ("1e-4", "3e-4", "6e-4")
EPOCHS = 100
BATCH_SIZE = 128
MAX_LENGTH = 1024
TRAIN_SEED = 2222
SPLIT_SEED = 2357
PAPER_ACCURACY = 0.938
EXPECTED_ROWS = {"train": 231348, "test": 57713}
# Published character IDs: [PAD]=4, [UNK]=6, A/C/G/T/N=7/8/9/10/11.
TOKEN_IDS = bytes(dict(zip(b"ACGTN", range(7, 12))).get(i, 6) for i in range(256))


class RegulatoryDataset(Dataset):
    def __init__(self, data_dir, split, annotation=None):
        table = pq.read_table(data_dir / f"{split}.parquet", columns=["seq", "label"])
        self.labels = np.asarray(table["label"].to_numpy(), dtype=np.int64)
        self.sequences = [seq.encode("ascii") for seq in table["seq"].to_pylist()]
        if len(self.labels) != EXPECTED_ROWS[split] or set(self.labels) != {0, 1, 2}:
            raise ValueError(f"Unexpected row or class counts in the {split} split")
        if any(not seq or len(seq) > MAX_LENGTH for seq in self.sequences):
            raise ValueError(f"Found an empty or >{MAX_LENGTH} base sequence in {split}")
        self.annotation = annotation
        if annotation is not None and annotation.shape != (len(self.labels), MAX_LENGTH):
            raise ValueError("Annotation shape differs from the DNA input")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        seq = self.sequences[index].translate(TOKEN_IDS)
        padded = bytes([4]) * (MAX_LENGTH - len(seq)) + seq
        tokens = np.frombuffer(padded, dtype=np.uint8).astype(np.int64)
        if self.annotation is not None:
            tokens += np.asarray(self.annotation[index], dtype=np.int64) * 16
        return tokens, self.labels[index]


def validation_split(labels):
    rng = np.random.default_rng(SPLIT_SEED)
    training, validation = [], []
    for label in range(3):
        rows = rng.permutation(np.flatnonzero(labels == label))
        n_validation = round(0.1 * len(rows))
        validation.extend(rows[:n_validation].tolist())
        training.extend(rows[n_validation:].tolist())
    return sorted(training), sorted(validation)


def loader(data, shuffle=False):
    return DataLoader(
        data, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=3,
        pin_memory=True, persistent_workers=True,
        generator=torch.Generator().manual_seed(TRAIN_SEED),
    )


def build_model(data_dir, rate, method="base_only"):
    cfg = json.loads((data_dir / "pretrained_config.json").read_text())
    cfg["layer"]["lr"] = rate
    model = HyenaDNAModel(**cfg, use_head=True, n_classes=3)
    weights = torch.load(data_dir / "backbone.pt", map_location="cpu", weights_only=True)
    model.backbone.load_state_dict(weights, strict=True)
    if method != "base_only":
        from cohn_annotation_inputs import JointEmbeddings

        model.backbone.embeddings = JointEmbeddings(model.backbone.embeddings)
    return model


def optimizer_for(model, rate):
    groups = {}
    for param in model.parameters():
        settings = tuple(sorted(getattr(param, "_optim", {}).items()))
        groups.setdefault(settings, []).append(param)
    return torch.optim.AdamW(
        [{"params": params, **dict(settings)} for settings, params in groups.items()],
        lr=rate, weight_decay=0.1, betas=(0.9, 0.999),
    )


def set_learning_rate(optimizer, peak_rates, step, total_steps):
    # Upstream cosine schedule measures its period from step zero.
    warmup_steps = 0.01 * total_steps
    for group, peak in zip(optimizer.param_groups, peak_rates):
        if step < warmup_steps:
            rate = 1e-6 + (peak - 1e-6) * step / warmup_steps
        else:
            rate = 0.1 * peak + 0.9 * peak * (1 + math.cos(math.pi * step / total_steps)) / 2
        group["lr"] = rate


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    stats = torch.zeros(2, dtype=torch.float64, device="cuda")
    count = 0
    for tokens, labels in batches:
        labels = labels.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(tokens.cuda(non_blocking=True))
            loss = nn.functional.cross_entropy(logits, labels, reduction="sum")
        stats[0] += loss
        stats[1] += (logits.argmax(dim=1) == labels).sum()
        count += labels.numel()
    loss, correct = stats.tolist()
    if not math.isfinite(loss):
        raise RuntimeError("Evaluation produced non-finite loss")
    return {"rows": count, "loss": loss / count, "accuracy": correct / count}


@torch.inference_mode()
def predict_test(model, batches):
    """Return test labels, class probabilities and summed cross-entropy loss."""
    model.eval()
    labels_all, probabilities_all = [], []
    loss_sum = 0.0
    for tokens, labels in batches:
        labels_gpu = labels.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(tokens.cuda(non_blocking=True))
            loss = nn.functional.cross_entropy(logits, labels_gpu, reduction="sum")
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise RuntimeError("Test prediction produced non-finite values")
        loss_sum += loss.item()
        labels_all.append(labels.numpy())
        probabilities_all.append(logits.float().softmax(dim=1).cpu().numpy())
    return np.concatenate(labels_all), np.concatenate(probabilities_all), loss_sum


def classification_metrics(labels, probabilities):
    predictions = probabilities.argmax(axis=1)
    one_hot = np.eye(3, dtype=np.int8)[labels]
    per_class = {}
    for class_id in range(3):
        truth = labels == class_id
        predicted = predictions == class_id
        per_class[str(class_id)] = {
            "precision": float(precision_score(truth, predicted, zero_division=0)),
            "recall": float(recall_score(truth, predicted, zero_division=0)),
            "f1": float(f1_score(truth, predicted, zero_division=0)),
            "auroc": float(roc_auc_score(truth, probabilities[:, class_id])),
            "auprc_average_precision": float(
                average_precision_score(truth, probabilities[:, class_id])
            ),
            "support": int(truth.sum()),
        }
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_precision": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "macro_auroc_ovr": float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")),
        "macro_auprc_average_precision": float(
            average_precision_score(one_hot, probabilities, average="macro")
        ),
        "per_class": per_class,
    }


def annotated_dataset(run, split, method):
    if method == "base_only":
        return RegulatoryDataset(run / "data", split), None
    from cohn_annotation_inputs import digest

    path = run / "tokens" / method / f"{split}.npy"
    manifest = json.loads((path.parent / "packed_manifest.json").read_text())
    if (manifest["packed_sha256"][split] != digest(path)
            or manifest["benchmark_sha256"][split] != digest(run / "data" / f"{split}.parquet")):
        raise ValueError("Annotation inputs differ from their manifest")
    annotation = np.load(path, mmap_mode="r")
    return RegulatoryDataset(run / "data", split, annotation), manifest


def train(run, rate_name, smoke, method="base_only"):
    data_dir = run / "data"
    root = run if method == "base_only" else run / "hyena" / method
    root.mkdir(parents=True, exist_ok=True)
    out = root / ("smoke" if smoke else rate_name)
    out.mkdir()
    torch.manual_seed(TRAIN_SEED)
    data, token_manifest = annotated_dataset(run, "train", method)
    train_ids, val_ids = validation_split(data.labels)
    if smoke:
        train_ids, val_ids = train_ids[:2 * BATCH_SIZE], val_ids[:BATCH_SIZE]
    train_batches = loader(Subset(data, train_ids), shuffle=True)
    val_batches = loader(Subset(data, val_ids))
    epochs = 1 if smoke else EPOCHS
    config = {
        "dataset": "human_ensembl_regulatory", "epochs": epochs, "seed": TRAIN_SEED,
        "split_seed": SPLIT_SEED, "validation_fraction": 0.1, "learning_rate": float(rate_name),
        "train_rows": len(train_ids), "validation_rows": len(val_ids), "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH, "rc_aug": False, "weight_decay": 0.1,
        "precision": "fp16-mixed", "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(), "smoke": smoke,
        "annotation": method, "token_manifest": token_manifest,
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")

    rate = float(rate_name)
    model = build_model(data_dir, rate, method).cuda()
    optimizer = optimizer_for(model, rate)
    peak_rates = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda")
    total_steps = epochs * len(train_batches)
    best = -math.inf
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = torch.zeros((), device="cuda")
        for batch, (tokens, labels) in enumerate(train_batches):
            step = (epoch - 1) * len(train_batches) + batch
            set_learning_rate(optimizer, peak_rates, step, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(tokens.cuda(non_blocking=True))
                loss = nn.functional.cross_entropy(logits, labels.cuda(non_blocking=True))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.detach()
        validation = evaluate(model, val_batches)
        row = {"epoch": epoch, "train_loss": train_loss.item() / len(train_batches),
               "validation": validation}
        if not math.isfinite(row["train_loss"]):
            raise RuntimeError("Training produced non-finite loss")
        if validation["accuracy"] > best:
            best = validation["accuracy"]
            tmp = out / "best.tmp"
            torch.save({"model": model.state_dict(), "epoch": epoch}, tmp)
            tmp.replace(out / "best.pt")
        with (out / "history.jsonl").open("a") as history:
            history.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def evaluate_winner(run, method="base_only"):
    root = run if method == "base_only" else run / "hyena" / method
    candidates = {}
    for rate in RATES:
        path = root / rate / "history.jsonl"
        history = [json.loads(line) for line in path.read_text().splitlines()]
        if [row["epoch"] for row in history] != list(range(1, EPOCHS + 1)):
            raise ValueError(f"Incomplete training history: {path}")
        best = max(history, key=lambda row: row["validation"]["accuracy"])
        candidates[rate] = {"epoch": best["epoch"], **best["validation"]}
    winner = max(RATES, key=lambda rate: candidates[rate]["accuracy"])
    selection = {"winner": winner, "validation": candidates}
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")

    model = build_model(run / "data", float(winner), method).cuda()
    checkpoint = torch.load(root / winner / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != candidates[winner]["epoch"]:
        raise ValueError("Checkpoint and selected epoch differ")
    model.load_state_dict(checkpoint["model"], strict=True)
    test_data, token_manifest = annotated_dataset(run, "test", method)
    labels, probabilities, loss_sum = predict_test(model, loader(test_data))
    result = classification_metrics(labels, probabilities)
    result.update(rows=len(labels), loss=loss_sum / len(labels),
                  learning_rate=float(winner), best_epoch=checkpoint["epoch"],
                  paper_accuracy=PAPER_ACCURACY,
                  delta_vs_paper_pp=100 * (result["accuracy"] - PAPER_ACCURACY),
                  annotation=method, token_manifest=token_manifest)
    (root / "test_results.json").write_text(json.dumps(result, indent=2) + "\n")
    prediction_path = root / "test_predictions.csv"
    with prediction_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_row", "label", "predicted_label", "probability_class_0",
                         "probability_class_1", "probability_class_2"])
        writer.writerows((i, int(label), int(probabilities[i].argmax()),
                          *[float(x) for x in probabilities[i]])
                         for i, label in enumerate(labels))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train", "evaluate"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--rate", choices=RATES, default="6e-4")
    parser.add_argument("--annotation", choices=("base_only", "kmeans", "vqvae"), default="base_only")
    args = parser.parse_args()
    if args.mode == "evaluate":
        evaluate_winner(args.run, args.annotation)
    else:
        train(args.run, args.rate, smoke=args.mode == "smoke", method=args.annotation)
