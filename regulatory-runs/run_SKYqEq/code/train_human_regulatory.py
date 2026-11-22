"""Fine-tune the authors' standalone HyenaDNA on Human Regulatory."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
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
    def __init__(self, data_dir, split):
        table = pq.read_table(data_dir / f"{split}.parquet", columns=["seq", "label"])
        self.labels = np.asarray(table["label"].to_numpy(), dtype=np.int64)
        self.sequences = [seq.encode("ascii") for seq in table["seq"].to_pylist()]
        if len(self.labels) != EXPECTED_ROWS[split] or set(self.labels) != {0, 1, 2}:
            raise ValueError(f"Unexpected row or class counts in the {split} split")
        if any(not seq or len(seq) > MAX_LENGTH for seq in self.sequences):
            raise ValueError(f"Found an empty or >{MAX_LENGTH} base sequence in {split}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        seq = self.sequences[index].translate(TOKEN_IDS)
        padded = bytes([4]) * (MAX_LENGTH - len(seq)) + seq
        return np.frombuffer(padded, dtype=np.uint8).astype(np.int64), self.labels[index]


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


def build_model(data_dir, rate):
    cfg = json.loads((data_dir / "pretrained_config.json").read_text())
    cfg["layer"]["lr"] = rate
    model = HyenaDNAModel(**cfg, use_head=True, n_classes=3)
    weights = torch.load(data_dir / "backbone.pt", map_location="cpu", weights_only=True)
    model.backbone.load_state_dict(weights, strict=True)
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


def train(run, rate_name, smoke):
    data_dir = run / "data"
    out = run / ("smoke" if smoke else rate_name)
    out.mkdir()
    torch.manual_seed(TRAIN_SEED)
    data = RegulatoryDataset(data_dir, "train")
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
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")

    rate = float(rate_name)
    model = build_model(data_dir, rate).cuda()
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


def evaluate_winner(run):
    candidates = {}
    for rate in RATES:
        path = run / rate / "history.jsonl"
        history = [json.loads(line) for line in path.read_text().splitlines()]
        if [row["epoch"] for row in history] != list(range(1, EPOCHS + 1)):
            raise ValueError(f"Incomplete training history: {path}")
        best = max(history, key=lambda row: row["validation"]["accuracy"])
        candidates[rate] = {"epoch": best["epoch"], **best["validation"]}
    winner = max(RATES, key=lambda rate: candidates[rate]["accuracy"])
    selection = {"winner": winner, "validation": candidates}
    (run / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")

    model = build_model(run / "data", float(winner)).cuda()
    checkpoint = torch.load(run / winner / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != candidates[winner]["epoch"]:
        raise ValueError("Checkpoint and selected epoch differ")
    model.load_state_dict(checkpoint["model"], strict=True)
    result = evaluate(model, loader(RegulatoryDataset(run / "data", "test")))
    result.update(learning_rate=float(winner), best_epoch=checkpoint["epoch"],
                  paper_accuracy=PAPER_ACCURACY,
                  delta_vs_paper_pp=100 * (result["accuracy"] - PAPER_ACCURACY))
    (run / "test_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train", "evaluate"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--rate", choices=RATES, default="6e-4")
    args = parser.parse_args()
    if args.mode == "evaluate":
        evaluate_winner(args.run)
    else:
        train(args.run, args.rate, smoke=args.mode == "smoke")
