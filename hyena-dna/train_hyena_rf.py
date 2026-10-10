#!/usr/bin/env python3
"""
train_hyena_rf.py - Raw-DNA HyenaDNA Small fine-tuning followed by RF
Full feature set: detailed metrics, feature importance plot, metadata, tuning,
ROC curve, confusion matrix.
Supports --load_model to skip training and only evaluate on test set.
"""

import argparse
import os
import random
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter
from datetime import datetime

import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc
)
import joblib

from binary_metrics import print_classification_metrics

from standalone_hyenadna import CharacterTokenizer
from raw_hyena_training import load_raw_hyena, finetune_raw_hyena, pooled_features

# --------------------------------------------------------------------------
# 1. Dataset
# --------------------------------------------------------------------------
class EmbeddingDataset(Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        seq = ([allele.upper() for allele in sequence]
               if isinstance(sequence, (tuple, list)) else sequence.upper())
        tok = self.tokenizer(
            seq,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        )
        return (
            tok["input_ids"].squeeze(0),
            tok["attention_mask"].squeeze(0),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )
        
def convert_to_python_types(obj):
    """Recursively convert NumPy types to Python native types."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {convert_to_python_types(k): convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_python_types(item) for item in obj]
    else:
        return obj

# --------------------------------------------------------------------------
# 2. Embedding extraction (mean pooling)
# --------------------------------------------------------------------------
def extract_embeddings(dataset, model, device, batch_size, num_workers=0):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda")
    )
    model.eval()
    all_embs, all_labels = [], []

    with torch.no_grad():
        for batch_idx, (input_ids, attn_mask, labels) in enumerate(loader):
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)

            pooled = pooled_features(model, input_ids, attn_mask)

            all_embs.append(pooled.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(loader)}")

    return np.vstack(all_embs), np.array(all_labels)

# --------------------------------------------------------------------------
# 3. Metrics printer is shared via binary_metrics.py
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# 4. Feature importance plot
# --------------------------------------------------------------------------
def plot_feature_importance(rf_model, output_path, top_n=50):
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    plt.figure(figsize=(12, 8))
    plt.barh(range(len(indices)), importances[indices])
    plt.xlabel('Feature Importance')
    plt.ylabel('Feature Index')
    plt.title(f'Top {top_n} Feature Importances')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Feature importance plot saved to: {output_path}")

# --------------------------------------------------------------------------
# 5. ROC curve plot
# --------------------------------------------------------------------------
def plot_roc_curve(y_true, y_prob, output_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"ROC curve saved to: {output_path}")

# --------------------------------------------------------------------------
# 6. Confusion matrix plot
# --------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, output_path, class_names=['Negative', 'Positive']):
    cm = confusion_matrix(y_true, y_pred)
    # Normalize for percentages
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    # Format annotations: count and percentage
    annot = np.empty_like(cm, dtype='U20')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, annot[i, j],
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title('Confusion Matrix')
    fig.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Confusion matrix saved to: {output_path}")

def plot_AUPRC(y_true, y_prob, output_path):
    from sklearn.metrics import precision_recall_curve, average_precision_score

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    avg_precision = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AP = {avg_precision:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Precision-Recall curve saved to: {output_path}")

# --------------------------------------------------------------------------
# 7. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Raw-DNA HyenaDNA + RF from saved GLRB pairs or CSV sequences")
    # Input files
    ap.add_argument("--dataset_dir", help="Hugging Face saved DatasetDict with train/test reference-alt pairs")
    ap.add_argument("--train_csv", help="CSV with 'sequence' and 'label' columns")
    ap.add_argument("--test_csv", help="CSV with 'sequence' and 'label' columns")
    ap.add_argument("--val_frac",  type=float, default=0.1, help="Fraction of train to hold out for validation")

    # Model & tokenizer
    ap.add_argument("--pretrained_model_name", default="hyenadna-small-32k-seqlen")
    ap.add_argument("--window",      type=int, default=None, help="Base limit; default: full GLRB sequences, or 1000 for CSV")
    ap.add_argument("--batch_size",  type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device",      type=str, default=None)
    ap.add_argument("--seed",        type=int, default=42)

    ap.add_argument("--pretrained_dir", default=str(Path(__file__).resolve().parent / "pretrained_models"))
    ap.add_argument("--download_pretrained", action="store_true")
    ap.add_argument("--backbone_mode", choices=["finetune", "frozen"], default="finetune",
                    help="Fine-tune raw-DNA HyenaDNA before RF, or use frozen pretrained features")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=5)

    # Random Forest parameters
    ap.add_argument("--n_estimators",      type=int,   default=100)
    ap.add_argument("--max_depth",         type=int,   default=None)
    ap.add_argument("--min_samples_split", type=int,   default=5)
    ap.add_argument("--min_samples_leaf",  type=int,   default=1)
    ap.add_argument("--max_features",                  default='log2')
    ap.add_argument("--tune", action="store_true",     help="Perform hyperparameter tuning")

    ap.add_argument("--checkpoint_dir", default="./rf_checkpoints/raw_small")
    # NEW: load existing model and skip training
    ap.add_argument("--load_model", action="store_true",
                    help="Load existing RF model from checkpoint_dir and only evaluate (skip training)")
    args = ap.parse_args()

    if args.dataset_dir:
        if args.train_csv or args.test_csv:
            ap.error("Use --dataset_dir OR --train_csv/--test_csv")
    elif not (args.train_csv and args.test_csv):
        ap.error("Provide --dataset_dir or both --train_csv and --test_csv")
    if args.window is not None and args.window < 1:
        ap.error("--window must be positive")
    if not 0 < args.val_frac < 1:
        ap.error("--val_frac must be between 0 and 1")
    if min(args.batch_size, args.epochs, args.patience, args.n_estimators) < 1:
        ap.error("window, batch_size, epochs, patience, and n_estimators must be positive")
    if args.num_workers < 0 or args.lr <= 0 or args.weight_decay < 0:
        ap.error("num_workers and weight_decay must be nonnegative, and lr must be positive")
    if not args.load_model:
        for name in ("random_forest_model.joblib", "hyena_finetuned.pt"):
            if (Path(args.checkpoint_dir) / name).exists():
                ap.error(f"{name} already exists; choose a fresh --checkpoint_dir for retraining")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ---- Reproducibility ----
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---- Device ----
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- Load existing splits; never rebuild the benchmark test split ----
    paired = bool(args.dataset_dir)
    sequence_columns = (["ref_forward_sequence", "alt_forward_sequence"]
                        if paired else ["sequence"])
    columns = sequence_columns + ["label"]
    dropped_train_overlap = 0
    if paired:
        # Share the tokenized pipeline's exact train/val/test source rows and
        # purge rule so both runs measure on the same untouched benchmark test.
        from kmeans_context_data import read_windows, split_windows
        frames, _ = read_windows(args.dataset_dir)
        split_frames, dropped_train_overlap = split_windows(frames, args.val_frac, args.seed)
        train_df, val_df, test_df = (split_frames[name] for name in ("train", "val", "test"))
        print(f"Saved paired dataset: {args.dataset_dir}; "
              f"removed {dropped_train_overlap} train windows overlapping test")
        print(f"Saved paired dataset: {args.dataset_dir}")
    else:
        train_df = pd.read_csv(args.train_csv)
        test_df = pd.read_csv(args.test_csv)
        print(f"CSV dataset: {args.train_csv} (train), {args.test_csv} (test)")

    max_sequence_length = 0
    for name, frame in (("train", train_df), ("test", test_df)):
        missing = set(columns) - set(frame.columns)
        if missing or frame.empty:
            raise ValueError(f"{name} data is empty or missing columns: {sorted(missing)}")
        for column in sequence_columns:
            if not frame[column].map(lambda seq: isinstance(seq, str) and bool(seq)
                                      and set(seq.upper()) <= set("ACGTN")).all():
                raise ValueError(f"{name}.{column} must contain nonempty A/C/G/T/N sequences")
            max_sequence_length = max(max_sequence_length, int(frame[column].str.len().max()))
        if not frame["label"].isin([0, 1]).all() or frame["label"].nunique() != 2:
            raise ValueError(f"{name} labels must contain both binary classes 0 and 1")

    if args.window is None:
        args.window = max_sequence_length if paired else 1000
    if paired and args.window < max_sequence_length:
        raise ValueError(f"--window={args.window} would truncate a reference/alternate allele "
                         f"(maximum length {max_sequence_length}). Omit --window to use full sequences.")
    print(f"Input: {'paired reference/alternate' if paired else 'single sequence'}; "
          f"window: {args.window} bases")
    feature_mode = "ref_alt_delta" if paired else "single_sequence"
    if args.load_model:
        with (Path(args.checkpoint_dir) / "rf_metadata.json").open() as handle:
            previous = json.load(handle)
        if previous.get("feature_mode", "single_sequence") != feature_mode:
            raise ValueError("Input representation does not match the saved model")
        for key in ("window", "pretrained_model_name", "backbone_mode"):
            if previous["args"].get(key) != getattr(args, key):
                raise ValueError(f"--{key} does not match the saved model")

    def sequences(frame):
        if paired:
            return list(frame[sequence_columns].itertuples(index=False, name=None))
        return frame["sequence"].tolist()

    X_all_seq = sequences(train_df)
    X_test_seq = sequences(test_df)
    y_all = train_df["label"].values.astype(int)
    y_test = test_df["label"].values.astype(int)

    print(f"Train samples: {len(X_all_seq)}, Test samples: {len(X_test_seq)}")
    print(f"Train label distribution: {Counter(y_all)}")
    print(f"Test label distribution:  {Counter(y_test)}")

    # ---- Split train into train / val (only needed if not loading model, but we'll still split for val if needed) ----
    if paired:
        X_train_seq, X_val_seq = X_all_seq, sequences(val_df)
        y_train, y_val = y_all, val_df["label"].values.astype(int)
    else:
        X_train_seq, X_val_seq, y_train, y_val = train_test_split(
            X_all_seq, y_all, test_size=args.val_frac, random_state=args.seed,
            stratify=y_all,
        )
    print(f"Train: {len(X_train_seq)}, Val: {len(X_val_seq)}")

    # ---- Load the complete pretrained backbone; Small has checkpoint-wrapped keys ----
    model, cfg = load_raw_hyena(
        args.pretrained_model_name, args.pretrained_dir,
        use_head=(args.backbone_mode == "finetune"), download=args.download_pretrained,
    )
    if args.window + 2 > cfg["layer"]["l_max"]:
        raise ValueError("--window plus CLS/SEP exceeds the model context length")
    if paired and model.use_head:
        model.head.output_transform = torch.nn.Linear(3 * cfg["d_model"], 2)
    model.to(device)
    print(f"Raw DNA | {args.pretrained_model_name} | {cfg['n_layer']} layers | "
          f"width {cfg['d_model']} | backbone mode: {args.backbone_mode}")

    # ---- Tokenizer ----
    tok_max_length = args.window + 2   # +2 for [CLS] / [SEP] tokens
    tokenizer = CharacterTokenizer(
        characters=["A", "C", "G", "T", "N"],
        model_max_length=tok_max_length,
        padding_side="left",
    )

    # ---- Datasets (create all, but we may only use test and val later) ----
    train_ds = EmbeddingDataset(X_train_seq, y_train, tokenizer, tok_max_length)
    val_ds   = EmbeddingDataset(X_val_seq,   y_val,   tokenizer, tok_max_length)
    test_ds  = EmbeddingDataset(X_test_seq,  y_test,  tokenizer, tok_max_length)

    if args.backbone_mode == "finetune":
        if args.load_model:
            model.load_state_dict(torch.load(
                Path(args.checkpoint_dir) / "hyena_finetuned.pt",
                map_location=device, weights_only=True,
            ))
        else:
            finetune_raw_hyena(model, train_ds, val_ds, device, args)
    model.use_head = False
    model.requires_grad_(False)
    model.eval()

    # ---- Extract embeddings ----
    if args.load_model:
        # We only need test and optionally validation embeddings
        print("\n=== Extracting test embeddings (for evaluation) ===")
        X_test, y_test_np = extract_embeddings(test_ds, model, device, args.batch_size, args.num_workers)
        if args.val_frac > 0:
            print("\n=== Extracting validation embeddings ===")
            X_val, y_val_np = extract_embeddings(val_ds, model, device, args.batch_size, args.num_workers)
        else:
            X_val, y_val_np = None, None
        # We still need X_train shape for metadata (but we won't train)
        X_train = y_train_np = None
        embedding_dim = X_test.shape[1]
    else:
        print("\n=== Extracting training embeddings ===")
        X_train, y_train_np = extract_embeddings(train_ds, model, device, args.batch_size, args.num_workers)

        print("\n=== Extracting validation embeddings ===")
        X_val, y_val_np = extract_embeddings(val_ds, model, device, args.batch_size, args.num_workers)

        print("\n=== Extracting test embeddings ===")
        X_test, y_test_np = extract_embeddings(test_ds, model, device, args.batch_size, args.num_workers)

        embedding_dim = X_train.shape[1]

    print(f"Embedding dimension: {embedding_dim}")

    # ---- Random Forest: either load or train ----
    if args.load_model:
        model_path = os.path.join(args.checkpoint_dir, 'random_forest_model.joblib')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        rf = joblib.load(model_path)
        print(f"Loaded model from: {model_path}")
        # Use loaded model; skip training/tuning
    else:
        print("\n=== Training Random Forest ===")

        if args.tune:
            print("Performing hyperparameter tuning...")
            param_grid = {
                'n_estimators':      [100],
                'max_depth':         [30, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf':  [1],
                'max_features':      ['sqrt', 'log2'],
            }

            rf = RandomForestClassifier(
                class_weight='balanced',
                random_state=args.seed,
                n_jobs=-1
            )
            gs = GridSearchCV(rf, param_grid, cv=2, scoring='roc_auc', n_jobs=-1, verbose=1)
            gs.fit(X_train, y_train_np)
            rf = gs.best_estimator_
            print(f"Best params:    {gs.best_params_}")
            print(f"Best CV ROC-AUC: {gs.best_score_:.4f}")

        else:
            total_trees = args.n_estimators
            print(f"Training {total_trees} trees on {X_train.shape[0]} samples...")

            chunk_size = max(10, total_trees // 10)

            rf = RandomForestClassifier(
                n_estimators=chunk_size,
                warm_start=True,
                max_depth=args.max_depth,
                min_samples_split=args.min_samples_split,
                min_samples_leaf=args.min_samples_leaf,
                max_features=args.max_features,
                class_weight='balanced',
                random_state=args.seed,
                n_jobs=-1
            )

            trained = 0
            while trained < total_trees:
                next_n = min(trained + chunk_size, total_trees)
                rf.n_estimators = next_n
                rf.fit(X_train, y_train_np)
                trained = next_n
                print(f"  Trained {trained}/{total_trees} trees")

            print("RF training completed.")

        # Save the trained model (only if not loading)
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        model_path = os.path.join(args.checkpoint_dir, 'random_forest_model.joblib')
        joblib.dump(rf, model_path)
        print(f"Model saved to: {model_path}")

    # ---- Evaluate ----
    # Always evaluate on train if we have X_train (i.e., not in load_model mode)
    if not args.load_model:
        y_train_pred  = rf.predict(X_train)
        y_train_probs = rf.predict_proba(X_train)[:, 1]
        train_f1, train_acc, train_prec, train_rec, train_auc, train_auprc = print_classification_metrics(
            y_train_np, y_train_pred, y_train_probs, prefix="Train"
        )

    # Validation (if available)
    if X_val is not None:
        y_val_pred  = rf.predict(X_val)
        y_val_probs = rf.predict_proba(X_val)[:, 1]
        val_f1, val_acc, val_prec, val_rec, val_auc, val_auprc = print_classification_metrics(
            y_val_np, y_val_pred, y_val_probs, prefix="Val"
        )

    # Test (always available)
    y_test_pred  = rf.predict(X_test)
    y_test_probs = rf.predict_proba(X_test)[:, 1]
    test_f1, test_acc, test_prec, test_rec, test_auc, test_auprc = print_classification_metrics(
        y_test_np, y_test_pred, y_test_probs, prefix="Test"
    )

    # ---- Save results (metadata) ----
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    metadata = {
        'args': vars(args),
        'embedding_dim': embedding_dim,
        'input_representation': 'raw_nucleotides',
        'feature_mode': feature_mode,
        'model_config': cfg,
        'train_samples': len(X_train_seq) if not args.load_model else None,
        'val_samples':   len(X_val_seq) if args.val_frac > 0 else None,
        'test_samples':  len(X_test_seq),
        'split_protocol': ('shared genomic-region split; original test preserved; '
                           'train windows overlapping test removed' if paired else 'stratified row split'),
        'dropped_train_test_overlap': dropped_train_overlap,
        'source_rows': ({name: split_frames[name].source_row.tolist()
                         for name in ('train', 'val', 'test')} if paired else None),
        'test_label_distribution': dict(Counter(y_test_np)),
        'timestamp': datetime.now().isoformat(),
    }

    # Add metrics if computed
    if not args.load_model:
        metadata['train_label_distribution'] = dict(Counter(y_train_np))
        metadata['train_metrics'] = {'f1': train_f1, 'accuracy': train_acc, 'precision': train_prec, 'recall': train_rec, 'auc': train_auc, 'auroc': train_auc, 'auprc': train_auprc}
    if X_val is not None:
        metadata['val_metrics'] = {'f1': val_f1, 'accuracy': val_acc, 'precision': val_prec, 'recall': val_rec, 'auc': val_auc, 'auroc': val_auc, 'auprc': val_auprc}
    metadata['test_metrics'] = {'f1': test_f1, 'accuracy': test_acc, 'precision': test_prec, 'recall': test_rec, 'auc': test_auc, 'auroc': test_auc, 'auprc': test_auprc}
    # Always save feature importance (model is loaded or trained)
    metadata['feature_importance'] = rf.feature_importances_.tolist()

    metadata_path = os.path.join(args.checkpoint_dir,
                                 'rf_evaluation_metadata.json' if args.load_model else 'rf_metadata.json')
    with open(metadata_path, 'w') as f:
        metadata_clean = convert_to_python_types(metadata)
        json.dump(metadata_clean, f, indent=2)
    print(f"Metadata saved to: {metadata_path}")

    # ---- Plots ----
    # AUPRC curve (test set)
    auprc_path = os.path.join(args.checkpoint_dir, 'precision_recall_curve.png')
    plot_AUPRC(y_test_np, y_test_probs, auprc_path)

    # Feature importance (always)
    plot_path = os.path.join(args.checkpoint_dir, 'feature_importance.png')
    plot_feature_importance(rf, plot_path)

    # ROC curve (test set)
    roc_path = os.path.join(args.checkpoint_dir, 'roc_curve.png')
    plot_roc_curve(y_test_np, y_test_probs, roc_path)

    # Confusion matrix (test set)
    cm_path = os.path.join(args.checkpoint_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_test_np, y_test_pred, cm_path, class_names=['Negative', 'Positive'])

    print(f"\nDone. Final test F1={test_f1:.4f}, AUROC={test_auc}, AUPRC={test_auprc}")

if __name__ == "__main__":
    main()
