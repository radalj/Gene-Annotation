#!/usr/bin/env python3
"""Fine-tune HyenaDNA on Cohn or Ensembl enhancer classification."""

import argparse
import csv
import hashlib
import inspect
import json
import math
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from genome_pretraining import make_optimizer
from standalone_hyenadna import HyenaDNAModel
from cohn_annotation_inputs import DNA_STRIDE, JointEmbeddings, annotation_inputs


SEQUENCE_LENGTH = 500
PAPER_ACCURACY = 0.742
SPLIT_ROWS = {"train": 20843, "test": 6948}
COMPLEMENT = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")
IUPAC_BASES = set("ACGTRYSWKMBDHVN")
# Match the pretrained character vocabulary: A/C/G/T/N = 7/8/9/10/11, UNK = 6.
CHARACTER_IDS = dict(zip(b"ACGTN", range(7, 12)))
BASE_IDS = bytes(CHARACTER_IDS.get(i, 6) for i in range(256))
TOKEN_COMPLEMENT = [0, 1, 2, 3, 4, 5, 6, 10, 9, 8, 7, 11]


def read_split(data_dir, split, benchmark="cohn"):
    path = data_dir / f"{split}.parquet"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run scripts/prepare_cohn_benchmark.sh first.")
    table = pq.read_table(path, columns=["seq", "label"])
    sequences = [seq.upper() for seq in table["seq"].to_pylist()]
    labels = np.array(table["label"].to_pylist(), dtype=np.int64)
    if len(sequences) != (SPLIT_ROWS if benchmark == "cohn" else {"train": 123872, "test": 30970})[split] or set(labels.tolist()) != {0, 1}:
        raise ValueError(f"Unexpected size or labels in the published {split} split")
    if any(not seq or len(seq) > 1026 or set(seq) - IUPAC_BASES
           or (benchmark == "cohn" and len(seq) != SEQUENCE_LENGTH) for seq in sequences):
        raise ValueError(f"Unexpected DNA sequence or length in {path}")
    return sequences, labels


def sequence_groups(sequences):
    """Group exact sequences and reverse complements into one validation unit."""
    return [min(seq, seq.translate(COMPLEMENT)[::-1]) for seq in sequences]


def training_split(sequences, labels, split_seed):
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=split_seed)
    train_rows, val_rows = next(splitter.split(sequences, labels, sequence_groups(sequences)))
    if set(labels[train_rows]) != {0, 1} or set(labels[val_rows]) != {0, 1}:
        raise ValueError("The training and validation partitions must both contain both classes")
    return train_rows, val_rows


def dataset(sequences, labels, annotations=None, annotation_only=False):
    width = annotations.shape[1] if annotations is not None else max(map(len, sequences))
    tokens = np.full((len(sequences), width), 4, dtype=np.int64)
    for i, seq in enumerate(sequences):
        tokens[i, :len(seq)] = 6 if annotation_only else np.frombuffer(
            seq.encode("ascii").translate(BASE_IDS), dtype=np.uint8
        )
    if annotations is not None:
        tokens += annotations.astype(np.int64) * DNA_STRIDE
    return TensorDataset(torch.from_numpy(tokens), torch.from_numpy(labels))


def classify(model, tokens, masked_pool):
    if not masked_pool:
        return model(tokens)
    mask = (tokens % DNA_STRIDE != 4).unsqueeze(-1)
    hidden = model.backbone(tokens)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return model.head.output_transform(pooled)


def build_model():
    return HyenaDNAModel(
        d_model=128, n_layer=2, d_inner=512, vocab_size=12,
        pad_vocab_size_multiple=8, embed_dropout=0.1, resid_dropout=0.0,
        residual_in_fp32=True, use_head=True, n_classes=2,
        layer=dict(l_max=1026, emb_dim=5, filter_order=64, modulate=True,
                   w=10, wd=0.0, lr_pos_emb=0.0),
    )


def load_backbone(model, path):
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run scripts/prepare_cohn_benchmark.sh first.")
    prefix = "hyena.backbone."
    weights = {key.removeprefix(prefix): value for key, value in load_file(path).items()
               if key.startswith(prefix)}
    # The filter shares its sine frequency between several layers of its MLP.
    # Safetensors stores only one entry for each shared parameter.
    params = list(model.backbone.named_parameters(remove_duplicate=False))
    shared = {id(param): weights[name] for name, param in params if name in weights}
    for name, param in params:
        if name not in weights and id(param) in shared:
            weights[name] = shared[id(param)]
    model.backbone.load_state_dict(weights, strict=True)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def get_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Submit to a GPU node with a compatible HYENA_PYTHON.")
    return torch.device(name)


def get_scheduler(optimizer, steps, learning_rate):
    warmup = max(1, int(0.01 * steps))
    start = min(1.0, 1e-6 / learning_rate)

    def scale(step):
        if step < warmup:
            return start + (1 - start) * step / warmup
        progress = min(1.0, (step - warmup) / max(1, steps - warmup))
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


@torch.inference_mode()
def predict(model, batches, device, masked_pool=False):
    model.eval()
    logits, targets = [], []
    for tokens, labels in batches:
        logits.append(classify(model, tokens.to(device), masked_pool).cpu())
        targets.append(labels)
    return torch.cat(logits), torch.cat(targets)


def metrics(logits, targets):
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits in evaluation")
    labels = targets.detach().cpu().numpy()
    probabilities = logits.softmax(dim=1)[:, 1].detach().cpu().numpy()
    predicted = logits.argmax(1).detach().cpu().numpy()
    ranking_defined = len(np.unique(labels)) == 2
    return {
        "rows": len(targets),
        "loss": nn.functional.cross_entropy(logits, targets).item(),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "auroc": float(roc_auc_score(labels, probabilities)) if ranking_defined else None,
        "auprc_average_precision": float(average_precision_score(labels, probabilities)) if ranking_defined else None,
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def train(args, device):
    sequences, labels = read_split(args.data_dir, "train", args.benchmark)
    train_rows, val_rows = training_split(sequences, labels, args.split_seed)
    annotations, token_hash = None, None
    if args.annotation != "base_only":
        annotations, token_hash = annotation_inputs(
            args.codebook_run, args.annotation, "train", sequences, labels, args.data_dir, val_rows, args.benchmark
        )
    train_data = dataset([sequences[i] for i in train_rows], labels[train_rows],
                         None if annotations is None else annotations[train_rows], args.annotation_only)
    val_data = dataset([sequences[i] for i in val_rows], labels[val_rows],
                       None if annotations is None else annotations[val_rows], args.annotation_only)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val_data, batch_size=args.batch_size)

    torch.manual_seed(args.seed)
    model = build_model()
    pretrained = args.data_dir / "model.safetensors"
    load_backbone(model, pretrained)
    if annotations is not None:
        model.backbone.embeddings = JointEmbeddings(model.backbone.embeddings)
    model.to(device)
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    epochs = 1 if args.smoke else args.epochs
    train_steps = min(2, len(train_loader)) if args.smoke else len(train_loader)
    val_steps = min(2, len(val_loader)) if args.smoke else len(val_loader)
    scheduler = get_scheduler(optimizer, epochs * train_steps, args.lr)
    complement = torch.tensor(TOKEN_COMPLEMENT, device=device)

    args.run_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.run_dir / "run_config.json", {
        "seed": args.seed, "split_seed": args.split_seed, "epochs": epochs,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "rc_aug": args.rc_aug, "smoke": args.smoke,
        "benchmark": args.benchmark, "annotation_only": args.annotation_only,
        "pooling": "masked_mean" if args.benchmark == "ensembl" else "mean",
        "annotation": args.annotation, "token_sha256": token_hash,
        "codebook_run": str(args.codebook_run.resolve()) if args.codebook_run else None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "train_sha256": file_hash(args.data_dir / "train.parquet"),
        "pretrained_sha256": file_hash(pretrained),
        "runner_sha256": file_hash(Path(__file__)),
        "backbone_sha256": file_hash(Path(inspect.getfile(HyenaDNAModel))),
    })
    write_json(args.run_dir / "split_rows.json", {
        "train": train_rows.tolist(), "validation": val_rows.tolist(),
    })
    best_accuracy = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, rows_seen = 0.0, 0
        for tokens, targets in islice(train_loader, train_steps):
            tokens, targets = tokens.to(device), targets.to(device)
            if args.rc_aug:
                flip = torch.rand((len(tokens), 1), device=device) < 0.5
                tokens = torch.where(flip, complement[tokens.flip(-1)], tokens)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(classify(model, tokens, args.benchmark == "ensembl"), targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * len(targets)
            rows_seen += len(targets)

        validation = metrics(*predict(model, islice(val_loader, val_steps), device, args.benchmark == "ensembl"))
        record = {"epoch": epoch, "train_loss": train_loss / rows_seen, "validation": validation}
        history.append(record)
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            temporary = args.run_dir / "best.pt.tmp"
            torch.save({"epoch": epoch, "model": model.state_dict()}, temporary)
            temporary.replace(args.run_dir / "best.pt")
        write_json(args.run_dir / "history.json", history)
        print(json.dumps(record), flush=True)


def evaluate(args, device):
    config = json.loads((args.run_dir / "run_config.json").read_text())
    if config.get("benchmark", "cohn") != args.benchmark:
        raise ValueError("Checkpoint benchmark differs from the requested dataset")
    if config["smoke"]:
        raise SystemExit("Choose a full training run for test evaluation.")
    if file_hash(args.data_dir / "train.parquet") != config["train_sha256"]:
        raise ValueError("The training Parquet file differs from the one used by this run")
    sequences, labels = read_split(args.data_dir, "test", args.benchmark)
    training_sequences, _ = read_split(args.data_dir, "train", args.benchmark)
    training_groups = set(sequence_groups(training_sequences))
    overlaps = np.array([key in training_groups for key in sequence_groups(sequences)])

    model = build_model()
    annotations = None
    if config.get("annotation", "base_only") != "base_only":
        annotations, token_hash = annotation_inputs(
            Path(config["codebook_run"]), config["annotation"], "test", sequences, labels, args.data_dir, benchmark=args.benchmark
        )
        if token_hash != config["token_sha256"]:
            raise ValueError("Cohn tokens changed after training")
        model.backbone.embeddings = JointEmbeddings(model.backbone.embeddings)
    checkpoint = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    loader = DataLoader(dataset(sequences, labels, annotations, config.get("annotation_only", False)), batch_size=config["batch_size"])
    logits, targets = predict(model, loader, device, args.benchmark == "ensembl")
    results = metrics(logits, targets)
    paper_accuracy = 0.892 if args.benchmark == "ensembl" else PAPER_ACCURACY
    results.update({
        "best_epoch": checkpoint["epoch"],
        "paper_accuracy": paper_accuracy,
        "annotation": config.get("annotation", "base_only"),
        "annotation_only": config.get("annotation_only", False),
        "delta_vs_paper_pp": 100 * (results["accuracy"] - paper_accuracy),
        "test_rows_with_exact_or_reverse_complement_train_match": int(overlaps.sum()),
        "test_sha256": file_hash(args.data_dir / "test.parquet"),
    })
    if overlaps.any() and not overlaps.all():
        retained = torch.from_numpy(~overlaps)
        results["without_exact_or_reverse_complement_matches"] = metrics(
            logits[retained], targets[retained]
        )
    probabilities = logits.softmax(dim=1)[:, 1].tolist()
    with (args.run_dir / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_row", "label", "probability_label_1"])
        writer.writerows((i, label, prob) for i, (label, prob) in
                         enumerate(zip(labels.tolist(), probabilities)))
    write_json(args.run_dir / "test_results.json", results)
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="fit using only the published training set")
    evaluate_parser = commands.add_parser("evaluate", help="score the best checkpoint on the test set")
    for command in (train_parser, evaluate_parser):
        command.add_argument("--data-dir", type=Path, default=Path.home() / "datasets/hyenadna-cohn")
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--benchmark", choices=["cohn", "ensembl"], default="cohn")
        command.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    train_parser.add_argument("--seed", type=int, default=2222)
    train_parser.add_argument("--split-seed", type=int, default=2357)
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--lr", type=float, default=6e-4)
    train_parser.add_argument("--weight-decay", type=float, default=0.1)
    train_parser.add_argument("--annotation-only", action="store_true")
    train_parser.add_argument("--rc-aug", action="store_true")
    train_parser.add_argument("--annotation", choices=["base_only", "kmeans", "vqvae"], default="base_only")
    train_parser.add_argument("--codebook-run", type=Path)
    train_parser.add_argument("--smoke", action="store_true", help="two train and two validation batches")
    args = parser.parse_args()
    if args.command == "train":
        if args.annotation_only and args.annotation == "base_only":
            parser.error("--annotation-only requires an annotation codebook")
        if args.rc_aug and args.benchmark == "ensembl":
            parser.error("Reverse complement augmentation for padded Ensembl inputs is not implemented")
        if args.annotation != "base_only" and (args.codebook_run is None or args.rc_aug):
            parser.error("Annotation modes require --codebook-run and use the published strand without --rc-aug")
        if args.run_dir.exists():
            parser.error(f"Run directory already exists: {args.run_dir}")
        if not (args.epochs > 0 and args.batch_size > 0 and args.lr > 0 and args.weight_decay >= 0):
            parser.error("Epochs, batch size and learning rate must be positive, and weight decay nonnegative")
        train(args, get_device(args.device))
    else:
        evaluate(args, get_device(args.device))


if __name__ == "__main__":
    main()
