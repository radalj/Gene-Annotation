#!/usr/bin/env python3
"""Run matched early-fusion ClinVar CADD comparisons from one DNA checkpoint."""

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
from statistics import mean
import shutil
import signal
import time

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from clinvar_subset_data import BASES, FEATURES, FEATURE_FAMILIES, SPLITS, prepare_sites
from cohn_ablation import METHODS, SEEDS, read, report_sweep, run_dir, subset_design, write
from cohn_codebooks import CODES, VQ_PARAMS, train_vqvae
from predict_vqvae import VQVAE
from prepare_cohn_cadd import sha256
from train_tokenized_hyena_rf import SmallJointHyena, classification_metrics


DEVICE = "cuda"
TOKEN_SEED = 42
FIT_CAP = 125000
LEARNING_RATES = (3e-5, 1e-4)
STOP_REQUESTED = False


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def check_stop():
    if STOP_REQUESTED:
        raise SystemExit(75)


def training_arguments(parser):
    parser.add_argument("--stage", choices=("serial", "prepare", "pilot", "sweep", "finalize"),
                        default="serial")
    parser.add_argument("--scope", choices=("complete", "family-removals", "extension"), default="complete")
    parser.add_argument("--pilot-seeds", type=int, choices=range(1, len(SEEDS) + 1), default=len(SEEDS))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--train-rows", type=int, default=0, help="0 uses all eligible training examples")
    parser.add_argument("--val-rows", type=int, default=0, help="0 uses all validation examples")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum epochs per fit")
    parser.add_argument("--min-epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--effective-batch-size", type=int, default=128)
    parser.add_argument("--backbone-lr-factor", type=float, default=.1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--checkpoint-steps", type=int, default=100)


def validate_arguments(parser, args):
    if (min(args.train_rows, args.val_rows) < 0
            or min(args.epochs, args.min_epochs, args.patience, args.batch_size,
                   args.effective_batch_size, args.warmup_steps, args.checkpoint_steps) < 1
            or args.min_epochs > args.epochs or args.effective_batch_size < args.batch_size
            or not 0 < args.backbone_lr_factor <= 1 or args.min_delta < 0
            or not 0 <= args.shard_index < args.shards):
        parser.error("Invalid data limits or optimization settings")
    signal.signal(signal.SIGUSR1, request_stop)


def checkpoint_interval(args):
    """Read the operational cadence without changing the saved training recipe."""
    path = args.run / "checkpoint_policy.json"
    if not path.is_file():
        return args.checkpoint_steps
    interval = read(path)["optimizer_steps"]
    if type(interval) is not int or interval < 1:
        raise ValueError(f"{path}: optimizer_steps must be a positive integer")
    return interval


def stratified_indices(labels, limit):
    indices = np.arange(len(labels))
    if limit and len(labels) > limit:
        sampler = StratifiedShuffleSplit(n_splits=1, train_size=limit, random_state=TOKEN_SEED)
        indices = np.sort(next(sampler.split(indices, labels))[0])
    return indices


def full_subset_design(families):
    columns = [column for group in families.values() for column in group]
    arms, contrasts, interactions = subset_design(columns, families, True)
    arms.update({f"only_{family}": list(group) for family, group in families.items()})
    for family, group in families.items():
        for column in group:
            subset = [name for name in columns if name != column]
            name = next((arm for arm, features in arms.items() if features == subset), f"drop_column_{column}")
            arms[name] = subset
            contrasts.append(dict(kind="column_removal", family=family, feature=column,
                                  **{"with": "full", "without": name}))
    arms["shuffled"] = columns
    contrasts.extend([
        dict(kind="coverage_gain", family=None, feature=None, **{"with": "coverage", "without": "dna"}),
        dict(kind="beyond_coverage", family=None, feature=None, **{"with": "full", "without": "coverage"}),
        dict(kind="beyond_shuffle", family=None, feature=None, **{"with": "full", "without": "shuffled"}),
        *[dict(kind="family_alone", family=family, feature=None,
               **{"with": f"only_{family}", "without": "coverage"}) for family in families],
    ])
    return arms, contrasts, interactions


def prune_extension_plan(plan):
    """Keep new ClinVar controls and ablations; two-family removals are excluded."""
    families = plan["families"]
    keep = {"full", "shuffled"}
    keep.update(f"drop_{family}" for family in families)
    keep.update(f"only_{family}" for family in families)
    keep.update(f"drop_column_{column}" for group in families.values() for column in group)
    keep.update(f"restore_{column}" for group in families.values() for column in group)
    plan["arms"] = {name: features for name, features in plan["arms"].items() if name in keep}
    plan["contrasts"] = [contrast for contrast in plan["contrasts"]
                         if contrast["kind"] != "family_pair"]
    plan["interactions"] = []
    plan["extension"] = {
        "reused_arms": ["full", *(f"drop_{family}" for family in families)],
        "new_tests": ["dna", "coverage", "shuffled", "family_alone", "column_removal", "column_restore"],
        "two_family_removals": False,
    }
    return plan


def build_plan(run, manifest, checkpoint, args, *, dataset="ClinVar GRCh38 2026-10-04",
               families=FEATURE_FAMILIES):
    arms, contrasts, interactions = full_subset_design(families)
    plan = {
        "protocol_version": 3, "dataset": dataset, "families": {key: list(cols) for key, cols in families.items()},
        "arms": arms, "contrasts": contrasts, "interactions": interactions,
        "seeds": list(SEEDS), "controls": ["dna", "coverage"], "test_rows": manifest["splits"]["test"],
        "test_sha256": manifest["test_sha256"], "dna_checkpoint": str(checkpoint),
        "dna_checkpoint_sha256": sha256(checkpoint), "tokenizer_seed": TOKEN_SEED,
        "tokenizer_fit_cap_per_reference_base": FIT_CAP,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr_candidates": list(LEARNING_RATES),
        "optimization": {key: getattr(args, key) for key in (
            "min_epochs", "patience", "min_delta", "effective_batch_size",
            "backbone_lr_factor", "warmup_steps", "checkpoint_steps")},
        "train_example_cap": args.train_rows, "validation_example_cap": args.val_rows,
        "site_manifest_sha256": sha256(run / "data_manifest.json"),
        "protocol": "All family and column contrasts fixed before training; full-data fine-tuning with validation stopping",
    }
    if args.pilot_seeds != len(SEEDS):
        plan["pilot_seeds"] = list(SEEDS[:args.pilot_seeds])
    if args.scope == "extension":
        plan = prune_extension_plan(plan)
    path = run / "plan.json"
    if path.is_file() and read(path) != plan:
        raise ValueError("Run inputs or settings changed; choose a fresh run directory")
    if not path.is_file():
        write(path, plan)
    return plan


def encode_subset(run, arm, method, feature_names, sites, fit_indices, feature_columns=FEATURES):
    folder = run / "codebooks" / method / arm
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(features=list(feature_names), tokenizer_seed=TOKEN_SEED,
                fit_counts=[len(indices) for indices in fit_indices], method=method)
    manifest = folder / "manifest.json"
    if manifest.is_file() and read(manifest) != spec:
        raise ValueError(f"Codebook settings changed for {folder}")
    write(manifest, spec)
    destination = folder / "site_codes.npy"
    if destination.is_file():
        return np.load(destination, mmap_mode="r")
    columns = [feature_columns.index(name) for name in feature_names]
    data = sites["features"]
    pending = folder / "site_codes.pending.npy"
    progress_path = folder / "encoding_progress.json"
    if pending.is_file() and progress_path.is_file():
        progress = read(progress_path)
        codes = np.load(pending, mmap_mode="r+")
        if codes.shape != (len(data),) or codes.dtype != np.int16:
            raise ValueError(f"Cached token array has unexpected size or type: {pending}")
        print(f"Resuming {method}/{arm} token encoding at {progress}", flush=True)
    else:
        progress_path.unlink(missing_ok=True)
        progress = {"base_index": 0, "row": 0}
        codes = np.lib.format.open_memmap(pending, mode="w+", dtype=np.int16, shape=(len(data),))
    if not 0 <= progress["base_index"] <= len(BASES) or not 0 <= progress["row"] <= len(data):
        raise ValueError(f"Invalid encoding checkpoint: {progress_path}")

    def save_encoding_position(base_index, row):
        codes.flush()
        write(progress_path, dict(base_index=base_index, row=row))

    chunk_size = 65536
    last_save = time.monotonic()
    for i in range(progress["base_index"], len(BASES)):
        check_stop()
        ref = BASES[i]
        model_path = folder / f"{ref}.joblib"
        weights_path = folder / f"{ref}.pt"
        if model_path.is_file() and (method == "kmeans" or weights_path.is_file()):
            fitted = joblib.load(model_path)
            median, scaler = fitted["median"], fitted["scaler"]
            book = fitted.get("model")
        else:
            fit = data[fit_indices[i]][:, columns]
            median = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
                               for col in fit.T], dtype=np.float32)
            fit = np.where(np.isfinite(fit), fit, median)
            scaler = StandardScaler().fit(fit)
            train = scaler.transform(fit)
            fitted = dict(scaler=scaler, median=median)
            if method == "kmeans":
                book = MiniBatchKMeans(n_clusters=CODES, random_state=TOKEN_SEED, batch_size=8192,
                                       n_init=3, max_iter=30).fit(train)
                fitted["model"] = book
            else:
                weights = train_vqvae(train, TOKEN_SEED, 5, DEVICE)
                save_checkpoint(weights_path, weights)
            joblib.dump(fitted, model_path.with_suffix(".pending"))
            model_path.with_suffix(".pending").replace(model_path)
        if method == "vqvae":
            book = VQVAE(len(columns), **VQ_PARAMS).to(DEVICE).eval()
            book.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        first_row = progress["row"] if i == progress["base_index"] else 0
        for start in range(first_row, len(data), chunk_size):
            if STOP_REQUESTED:
                save_encoding_position(i, start)
                check_stop()
            stop = min(start + chunk_size, len(data))
            selected = np.flatnonzero(sites["covered"][start:stop] & (sites["site_ref"][start:stop] == ref)) + start
            if not len(selected):
                continue
            values = data[selected][:, columns]
            values = scaler.transform(np.where(np.isfinite(values), values, median))
            if method == "kmeans":
                chosen = book.predict(values)
            else:
                chosen = book.encode_to_indices_batched(values, batch_size=2048).numpy()
            if np.any((chosen < 0) | (chosen >= CODES)):
                raise ValueError("Invalid local token IDs")
            codes[selected] = 1 + i * CODES + chosen
            if time.monotonic() - last_save >= 300:
                save_encoding_position(i, stop)
                last_save = time.monotonic()
        save_encoding_position(i + 1, 0)
        last_save = time.monotonic()
    if np.any((codes > 0) != sites["covered"]):
        raise ValueError("Token coverage changed between feature subsets")
    codes.flush()
    del codes
    pending.replace(destination)
    progress_path.unlink(missing_ok=True)
    return np.load(destination, mmap_mode="r")


class CenterEmbedding(nn.Module):
    """Add the CADD embedding at the variant center in either sequence direction."""

    def __init__(self, dna, width):
        super().__init__()
        self.dna = dna
        self.stride = dna.word_embeddings.num_embeddings
        self.annotation = nn.Embedding(1 + len(BASES) * CODES, width, padding_idx=0)
        nn.init.zeros_(self.annotation.weight)

    def forward(self, packed, position_ids=None):
        embedding = self.dna(packed.remainder(self.stride), position_ids)
        length = packed.shape[1]
        # Reversing an even-length window moves the variant one position left.
        center = slice((length - 1) // 2, length // 2 + 1)
        codes = packed[:, center].div(self.stride, rounding_mode="floor")
        embedding[:, center] = embedding[:, center] + self.annotation(codes)
        return embedding


def build_model(pretrained, seed):
    torch.manual_seed(seed)
    config = pretrained["model_config"]
    if config["token_mode"] != "base_only" or config["pretraining_objective"] != "causal_next_nucleotide":
        raise ValueError("Expected the DNA-only causal ClinVar checkpoint")
    model = SmallJointHyena(**config)
    model.load_state_dict(pretrained["state_dict"], strict=True)
    backbone = model.backbone.backbone
    backbone.embeddings = CenterEmbedding(backbone.embeddings, config["d_model"])
    model.nucleotide_head.requires_grad_(False)
    nn.init.normal_(model.classifier.weight, std=.02)
    nn.init.zeros_(model.classifier.bias)
    return model


def pack_centers(ids, codes, stride):
    ids[:, :, ids.shape[-1] // 2] += stride * codes[:, None]
    return ids


def shuffle_sites(codes, sites):
    rng = np.random.default_rng(TOKEN_SEED)
    covered = np.flatnonzero(sites["covered"])
    sort_keys = [sites[key][covered] for key in ("site_ref", "site_chrom", "site_split")]
    order = np.lexsort(sort_keys)
    edges = np.unique(np.concatenate([
        np.flatnonzero(key[order][1:] != key[order][:-1]) + 1 for key in sort_keys
    ]))
    shuffled = codes.copy()
    for group in np.split(covered[order], edges):
        shuffled[group] = rng.permutation(codes[group])
    return shuffled


class VariantSplit:
    def __init__(self, path, labels, limit):
        self.ids = np.load(path, mmap_mode="r")
        self.labels = labels
        if self.ids.shape[:2] != (len(labels), 2):
            raise ValueError(f"Unexpected DNA shape for {path}: {self.ids.shape}")
        self.indices = stratified_indices(labels, limit)

    def batch(self, rows, codes, stride):
        ids = torch.from_numpy(self.ids[rows].astype(np.int64)).to(DEVICE)
        codes = torch.from_numpy(codes[rows].astype(np.int64)).to(DEVICE)
        return pack_centers(ids, codes, stride)


def embedding_stride(model):
    if hasattr(model, "annotation_stride"):
        return model.annotation_stride
    return model.backbone.backbone.embeddings.stride


def save_checkpoint(path, state):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


@torch.inference_mode()
def probabilities(model, split, codes, batch_size):
    model.eval()
    stride = embedding_stride(model)
    result = []
    for start in range(0, len(split.indices), batch_size):
        check_stop()
        rows = split.indices[start:start + batch_size]
        ids = split.batch(rows, codes, stride)
        prob = model.variant_logits(ids).float().softmax(dim=1)
        result.append((prob[:, 1] if prob.shape[1] == 2 else prob).cpu().numpy())
    return np.concatenate(result)


def optimizer_for_sweep(model, learning_rate, args):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        newly_learned = ".annotation." in name or ".head." in name or name.startswith("classifier.") or ".classifier." in name
        rate = learning_rate if newly_learned else learning_rate * args.backbone_lr_factor
        decay = getattr(parameter, "_optim", {}).get("weight_decay", 0. if parameter.ndim < 2 else .01)
        groups.setdefault((rate, decay), []).append(parameter)
    return torch.optim.AdamW([
        dict(params=params, lr=rate / args.warmup_steps, target_lr=rate, weight_decay=decay)
        for (rate, decay), params in groups.items()
    ], betas=(.9, .999))


def prediction_diagnostics(labels, probabilities):
    classes = int(labels.max()) + 1
    matrix = np.column_stack((1 - probabilities, probabilities)) if probabilities.ndim == 1 else probabilities
    predictions = matrix.argmax(axis=1)
    frequencies = np.bincount(labels, minlength=classes) / len(labels)
    return dict(
        class_prevalence=frequencies.tolist(),
        predicted_class_fraction=(np.bincount(predictions, minlength=classes) / len(labels)).tolist(),
        recall_by_class=[float((predictions[labels == c] == c).mean()) for c in range(classes)],
        probability_std=matrix.std(axis=0).tolist(),
        unweighted_loss=float(-np.log(np.clip(matrix[np.arange(len(labels)), labels], 1e-12, 1)).mean()),
        prevalence_ap=float(frequencies[1]) if classes == 2 else float(frequencies.mean()),
    )


def train_variant(directory, seed, pretrained, splits, codes, args, learning_rate, *,
                  factory=build_model, measure=classification_metrics):
    result_path = directory / "validation.json"
    if result_path.is_file():
        return read(result_path)
    check_stop()
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Training {directory.relative_to(args.run)} at lr={learning_rate}", flush=True)
    train, val = splits[:2]
    settings = dict(seed=seed, learning_rate=learning_rate, training_rows=len(train.indices),
                    validation_rows=len(val.indices), **{
                        name: getattr(args, name) for name in (
                            "epochs", "min_epochs", "patience", "min_delta", "batch_size",
                            "effective_batch_size", "backbone_lr_factor", "warmup_steps", "checkpoint_steps")})
    config_path = directory / "training_config.json"
    if config_path.is_file() and read(config_path) != settings:
        raise ValueError(f"Training settings changed for {directory}")
    write(config_path, settings)
    save_steps = checkpoint_interval(args)
    model = factory(pretrained, seed).to(DEVICE)
    optimizer = optimizer_for_sweep(model, learning_rate, args)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=2, threshold=args.min_delta, threshold_mode="abs",
    )
    count = np.bincount(train.labels[train.indices], minlength=2)
    if not count.all():
        raise ValueError("The training split must contain every class")
    weights = len(train.indices) / (len(count) * count)
    weight = torch.tensor(weights, device=DEVICE, dtype=torch.float32)
    stride = embedding_stride(model)
    latest = directory / "latest.pt"
    best = directory / "best.pt"
    state = dict(epoch=1, offset=0, step=0, history=[], significant_best=-1., stale=0,
                 loss_sum=0., loss_weight=0., stop_reason=None)

    def checkpoint():
        save_checkpoint(latest, dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            progress=state, cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if DEVICE == "cuda" else [],
        ))

    if latest.is_file():
        resume = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        state = resume["progress"]
        print(f"Resuming {directory.relative_to(args.run)} at epoch {state['epoch']}, "
              f"row {state['offset']:,}, optimizer step {state['step']:,}", flush=True)
        torch.set_rng_state(resume["cpu_rng"])
        if DEVICE == "cuda":
            torch.cuda.set_rng_state_all(resume["cuda_rng"])
    for epoch in range(state["epoch"], args.epochs + 1):
        if state["stop_reason"]:
            break
        if state["offset"] == 0:
            torch.manual_seed(seed + epoch)
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(train.indices)
        for start in range(state["offset"], len(order), args.effective_batch_size):
            effective = order[start:start + args.effective_batch_size]
            denominator = float(weights[train.labels[effective]].sum())
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.
            for micro in range(0, len(effective), args.batch_size):
                rows = effective[micro:micro + args.batch_size]
                ids = train.batch(rows, codes[0], stride)
                target = torch.from_numpy(train.labels[rows]).to(DEVICE)
                loss = nn.functional.cross_entropy(model.variant_logits(ids), target, weight=weight, reduction="sum")
                (loss / denominator).backward()
                loss_value += float(loss.detach())
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if state["step"] < args.warmup_steps:
                factor = (state["step"] + 1) / args.warmup_steps
                for group in optimizer.param_groups:
                    group["lr"] = group["target_lr"] * factor
            optimizer.step()
            state.update(epoch=epoch, offset=start + len(effective), step=state["step"] + 1,
                         loss_sum=state["loss_sum"] + loss_value,
                         loss_weight=state["loss_weight"] + denominator)
            if state["step"] % save_steps == 0 or STOP_REQUESTED:
                checkpoint()
                write(directory / "live_progress.json", dict(
                    epoch=epoch, rows_completed=state["offset"], optimizer_steps=state["step"],
                    checkpoint_interval_steps=save_steps,
                    train_weighted_loss=state["loss_sum"] / state["loss_weight"]))
                check_stop()
        # Save before validation so an interruption can resume at the epoch boundary.
        checkpoint()
        probability = probabilities(model, val, codes[1], args.batch_size)
        scores = measure(val.labels[val.indices], probability)
        diagnostics = prediction_diagnostics(val.labels[val.indices], probability)
        if not np.isfinite(scores["auprc"]):
            raise ValueError("Validation average precision is non-finite")
        history = state["history"]
        if not history or scores["auprc"] > max(row["auprc"] for row in history):
            save_checkpoint(best, model.state_dict())
        improved = scores["auprc"] > state["significant_best"] + args.min_delta
        state["stale"] = 0 if improved else state["stale"] + 1
        if improved:
            state["significant_best"] = scores["auprc"]
        history.append(dict(epoch=epoch, train_weighted_loss=state["loss_sum"] / state["loss_weight"],
                            learning_rates=[group["lr"] for group in optimizer.param_groups],
                            diagnostics=diagnostics, **scores))
        if state["step"] >= args.warmup_steps:
            scheduler.step(scores["auprc"])
        if epoch >= args.min_epochs and state["stale"] >= args.patience:
            state["stop_reason"] = "validation_plateau"
        elif epoch == args.epochs:
            state["stop_reason"] = "maximum_epochs"
        state.update(epoch=epoch + 1, offset=0, loss_sum=0., loss_weight=0.)
        checkpoint()
        write(directory / "history.json", history)
        print(f"epoch={epoch} val_AP={scores['auprc']:.5f} predicted={diagnostics['predicted_class_fraction']}", flush=True)
        check_stop()
    result = dict(max(state["history"], key=lambda row: row["auprc"]))
    flags = []
    if state["stop_reason"] == "maximum_epochs":
        flags.append("training_budget_exhausted")
    if result["auprc"] <= result["diagnostics"]["prevalence_ap"]:
        flags.append("ranking_at_or_below_prevalence")
    if max(result["diagnostics"]["predicted_class_fraction"]) >= .99:
        flags.append("at_least_99_percent_predictions_in_one_class")
    result.update(stop_reason=state["stop_reason"], epochs_trained=len(state["history"]), quality_flags=flags)
    write(result_path, result)
    return result


def score_test(directory, seed, pretrained, split, codes, args, digest, *,
               factory=build_model, measure=classification_metrics):
    output = directory / "test_results.json"
    if output.is_file():
        return
    validation = read(directory / "validation.json")
    model = factory(pretrained, seed).to(DEVICE)
    model.load_state_dict(torch.load(directory / "best.pt", map_location="cpu", weights_only=True))
    prob = probabilities(model, split, codes, args.batch_size)
    scores = measure(split.labels, prob)
    scores["diagnostics"] = prediction_diagnostics(split.labels, prob)
    scores["training_quality_flags"] = validation["quality_flags"]
    scores["epochs_trained"] = validation["epochs_trained"]
    scores.update(auprc_average_precision=scores["auprc"], rows=len(prob), test_sha256=digest,
                  best_epoch=validation["epoch"], best_validation_auprc=validation["auprc"])
    key = "probability_label_1" if prob.ndim == 1 else "class_probabilities"
    np.savez_compressed(directory / "test_predictions.npz", label=split.labels, **{key: prob})
    write(output, scores)
    print(f"Scored {directory.relative_to(args.run)} on {len(prob):,} test rows", flush=True)


def bootstrap_gain(run, split, test_blocks, *, multiclass=False):
    path = run / "primary_ap_block_bootstrap.json"
    if path.is_file():
        return
    _, blocks = np.unique(test_blocks, return_inverse=True)
    count = blocks.max() + 1
    rng = np.random.default_rng(TOKEN_SEED)
    samples = [np.bincount(rng.integers(count, size=count), minlength=count) for _ in range(200)]
    target = np.eye(split.labels.max() + 1)[split.labels] if multiclass else split.labels
    result = {}
    for method in METHODS:
        predictions = []
        for seed in SEEDS:
            pair = []
            for arm_method, arm in (("base_only", "dna"), (method, "full")):
                with np.load(run_dir(run, arm_method, arm, seed) / "test_predictions.npz") as saved:
                    if not np.array_equal(saved["label"], split.labels):
                        raise ValueError("The paired predictions do not use the locked test row order")
                    key = "class_probabilities" if multiclass else "probability_label_1"
                    pair.append(saved[key])
            predictions.append(pair)
        effects = []
        for sample in samples:
            check_stop()
            weight = sample[blocks]
            if len(np.unique(split.labels[weight > 0])) < 2:
                continue
            effects.append(100 * mean(
                average_precision_score(target, annotated, sample_weight=weight)
                - average_precision_score(target, dna, sample_weight=weight)
                for dna, annotated in predictions
            ))
        if effects:
            result[method] = dict(replicates=len(effects), blocks=int(count),
                                  interval_95_pp=np.quantile(effects, [0.025, 0.975]).tolist())
    write(path, result)


@contextmanager
def sweep_lock(run):
    with (run / "parallel-report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def comparison_tasks(plan):
    tasks = [("base_only", arm) for arm in plan["controls"]]
    ordered = [arm for arm in ("full", "shuffled") if arm in plan["arms"]]
    ordered += [arm for arm in plan["arms"] if arm not in ordered]
    tasks += [(method, arm) for arm in ordered for method in METHODS]
    return tasks


def fit_complete(run, method, arm, seed):
    return (run_dir(run, method, arm, seed) / "test_results.json").is_file()


def refresh_parallel_reports(run, tasks, selection):
    with sweep_lock(run):
        report_sweep(run, selection=selection)
        quality = []
        for method, arm in tasks:
            for seed in SEEDS:
                if fit_complete(run, method, arm, seed):
                    result = read(run_dir(run, method, arm, seed) / "validation.json")
                    quality.append(dict(method=method, arm=arm, seed=seed,
                                        stop_reason=result["stop_reason"], epochs_trained=result["epochs_trained"],
                                        diagnostics=result["diagnostics"], flags=result["quality_flags"]))
        write(run / "training_quality.json", quality)


def run_comparisons(args, plan, pretrained, splits, row_codes, *,
                    factory=build_model, measure=classification_metrics):
    run = args.run
    locked = run / "test_plan.json"
    if args.scope == "extension":
        if not locked.is_file():
            raise RuntimeError("Prepare the fixed extension test_plan.json before workers start")
        selection = read(locked)
        if (set(selection.get("arms", {})) != set(METHODS)
                or selection.get("controls") != plan["controls"]
                or selection["arms"][METHODS[0]] != selection["arms"][METHODS[1]]
                or any(arm not in plan["arms"] for method in METHODS for arm in selection["arms"][method])
                or any("_and_" in arm for method in METHODS for arm in selection["arms"][method])):
            raise ValueError("The ClinVar extension plan is invalid or contains two-family tests")
    else:
        selection = dict(arms={method: list(plan["arms"]) for method in METHODS},
                         selection="Every planned contrast, fixed before fitting")
    if locked.is_file() and read(locked) != selection:
        raise ValueError("The fixed comparison plan changed on resume")
    if not locked.is_file():
        write(locked, selection)
    if args.scope == "extension":
        ordered = [arm for arm in ("full", "shuffled") if arm in plan["arms"]]
        ordered += [arm for arm in selection["arms"][METHODS[0]] if arm not in ordered]
        tasks = [("base_only", arm) for arm in selection["controls"]]
        tasks += [(method, arm) for arm in ordered for method in METHODS
                  if arm in selection["arms"][method]]
    else:
        tasks = comparison_tasks(plan)
    if args.scope == "family-removals":
        arms = ["full", *(f"drop_{family}" for family in plan["families"])]
        selection = dict(arms={method: arms for method in METHODS}, controls=[],
                         selection="Full profile and one family removed at a time")
        # Preserve the original locked plan and record the restricted submission separately.
        family_plan = run / "family_test_plan.json"
        with sweep_lock(run):
            if family_plan.is_file() and read(family_plan) != selection:
                raise ValueError("The family removal plan changed on resume")
            if not family_plan.is_file():
                write(family_plan, selection)
        tasks = [task for task in tasks if task[0] in METHODS and task[1] in arms]
    if args.stage == "prepare":
        return
    if args.stage == "finalize":
        refresh_parallel_reports(run, tasks, selection)
        if not read(run / "sweep_progress.json")["complete"]:
            raise RuntimeError("Cannot finalize while test evaluations are missing")
        return

    pilot_seeds = SEEDS[:args.pilot_seeds]
    pilot_tasks = [(rate, seed) for rate in LEARNING_RATES for seed in pilot_seeds]
    if args.stage in ("serial", "pilot"):
        if args.stage == "pilot" and (run / "selected_lr.json").is_file():
            return
        zero_codes = row_codes("base_only", "dna")
        for rate, seed in pilot_tasks[args.shard_index::args.shards]:
            directory = run / "lr_pilot" / str(rate) / f"seed_{seed}"
            progress = "training_progress.json" if args.stage == "serial" else f"pilot_progress_{args.shard_index}.json"
            write(run / progress, dict(phase="learning_rate_pilot", seed=seed, learning_rate=rate,
                  current_fit=str(directory.relative_to(run))))
            train_variant(directory, seed, pretrained, splits, zero_codes, args, rate,
                          factory=factory, measure=measure)
        if args.stage == "pilot":
            return

    with sweep_lock(run):
        lr_path = run / "selected_lr.json"
        if lr_path.is_file():
            learning_rate = read(lr_path)["learning_rate"]
        else:
            pilot = {}
            for rate in LEARNING_RATES:
                scores = [read(run / "lr_pilot" / str(rate) / f"seed_{seed}" / "validation.json")["auprc"]
                          for seed in pilot_seeds]
                pilot[str(rate)] = dict(mean_ap=mean(scores), seed_ap=scores)
            learning_rate = max(LEARNING_RATES, key=lambda rate: pilot[str(rate)]["mean_ap"])
            write(lr_path, dict(learning_rate=learning_rate,
                  backbone_learning_rate=learning_rate * args.backbone_lr_factor, validation=pilot))
        for seed in pilot_seeds if args.scope == "complete" else ():
            source = run / "lr_pilot" / str(learning_rate) / f"seed_{seed}"
            target = run_dir(run, "base_only", "dna", seed)
            target.mkdir(parents=True, exist_ok=True)
            for name in ("best.pt", "history.json", "validation.json", "training_config.json"):
                if not (target / name).is_file():
                    pending = target / f"{name}.copying"
                    shutil.copy2(source / name, pending)
                    pending.replace(target / name)

    # Evaluate each completed fit without using test scores to select later arms.
    # Start with the controls and full-profile models so their stability is visible early.
    quality = []
    progress = "training_progress.json" if args.stage == "serial" else f"sweep_progress_{args.shard_index}.json"
    # Full and shuffled share a codebook. Assign both to the same worker.
    assigned = [task for index, task in enumerate(tasks)
                if (tasks.index((task[0], "full")) if task[1] == "shuffled" else index)
                % args.shards == args.shard_index]
    for index, (method, arm) in enumerate(assigned):
        check_stop()
        if args.stage == "sweep" and all(fit_complete(run, method, arm, seed) for seed in SEEDS):
            continue
        codes = row_codes(method, arm)
        for seed in SEEDS:
            if args.stage == "sweep" and fit_complete(run, method, arm, seed):
                continue
            directory = run_dir(run, method, arm, seed)
            write(run / progress, dict(phase="sweep", completed_arms=index,
                  planned_arms=len(assigned), method=method, arm=arm, seed=seed,
                  current_fit=str(directory.relative_to(run))))
            result = train_variant(directory, seed, pretrained, splits, codes, args, learning_rate,
                                   factory=factory, measure=measure)
            score_test(directory, seed, pretrained, splits[2], codes[2], args, plan["test_sha256"],
                       factory=factory, measure=measure)
            if args.stage == "serial":
                quality.append(dict(method=method, arm=arm, seed=seed,
                                    stop_reason=result["stop_reason"], epochs_trained=result["epochs_trained"],
                                    diagnostics=result["diagnostics"], flags=result["quality_flags"]))
                write(run / "training_quality.json", quality)
                report_sweep(run, selection=selection)
            else:
                refresh_parallel_reports(run, tasks, selection)
    write(run / progress, dict(phase="evaluated", completed_arms=len(assigned)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dna_run", type=Path)
    parser.add_argument("cadd_dir", type=Path)
    training_arguments(parser)
    args = parser.parse_args()
    validate_arguments(parser, args)
    if args.stage in ("serial", "pilot", "sweep") and not torch.cuda.is_available():
        raise RuntimeError("ClinVar sweep requires a CUDA GPU")
    torch.set_float32_matmul_precision("high")
    run = args.run
    checkpoint = args.dna_run / "pretrain_best.pt"
    if args.stage in ("serial", "prepare"):
        prepare_sites(run, args.dna_run, args.cadd_dir)
    elif not (run / "test_plan.json").is_file():
        raise RuntimeError("Run the preparation stage before the workers")
    manifest = read(run / "data_manifest.json")
    plan = build_plan(run, manifest, checkpoint, args)
    pretrained = (torch.load(checkpoint, map_location="cpu", weights_only=True)
                  if args.stage in ("serial", "pilot", "sweep") else None)

    with np.load(run / "sites.npz", allow_pickle=False) as packed:
        sites = {name: packed[name] for name in packed.files}
    masks = [sites["row_splits"] == i for i in range(len(SPLITS))]
    splits = [VariantSplit(args.dna_run / "data" / f"{name}_tokens.npy", sites["labels"][mask], limit)
              for name, mask, limit in zip(SPLITS, masks, (args.train_rows, args.val_rows, len(sites["labels"])))]
    sample_path = run / "sampled_rows.npz"
    if args.stage in ("serial", "prepare"):
        np.savez_compressed(sample_path, train=splits[0].indices, validation=splits[1].indices)
    print(f"Matched rows: train={len(splits[0].indices):,}, validation={len(splits[1].indices):,}, "
          f"test={len(splits[2].indices):,}", flush=True)
    if args.stage == "prepare":
        run_comparisons(args, plan, None, None, None)
        return
    rng = np.random.default_rng(TOKEN_SEED)
    fit_indices = []
    train_sites = np.zeros(len(sites["covered"]), dtype=bool)
    train_sites[sites["inverse"][np.flatnonzero(masks[0])[splits[0].indices]]] = True
    for ref in BASES if args.stage in ("serial", "sweep") else ():
        eligible = np.flatnonzero(sites["covered"] & (sites["site_ref"] == ref) & train_sites)
        if len(eligible) < CODES:
            raise ValueError(f"Only {len(eligible)} eligible training sites for reference {ref}")
        fit_indices.append(rng.choice(eligible, min(len(eligible), FIT_CAP), replace=False))

    def row_codes(method, arm):
        if method == "base_only":
            by_site = sites["covered"].astype(np.int16) if arm == "coverage" else np.zeros(len(sites["covered"]), np.int16)
        else:
            source = "full" if arm == "shuffled" else arm
            by_site = encode_subset(run, source, method, plan["arms"][source], sites, fit_indices)
            if arm == "shuffled":
                shuffled = shuffle_sites(by_site, sites)
                write(run / f"{method}_shuffle.json", dict(changed_sites=int(np.count_nonzero(shuffled != by_site))))
                by_site = shuffled
        codes = by_site[sites["inverse"]]
        return [codes[mask] for mask in masks]

    run_comparisons(args, plan, pretrained, splits, row_codes)
    if args.stage not in ("serial", "finalize"):
        return
    if args.scope == "family-removals":
        write(run / "training_progress.json", dict(
            phase="complete", scope=args.scope, planned_arms=len(METHODS) * (1 + len(plan["families"]))))
        return
    if args.scope == "extension":
        progress = read(run / "sweep_progress.json")
        if not progress["complete"]:
            raise RuntimeError("Cannot complete the ClinVar extension while evaluations are missing")
        write(run / "training_progress.json", dict(
            phase="complete", scope=args.scope,
            planned_evaluations=progress["planned_evaluations"]))
        return
    test_sites = sites["inverse"][masks[2]]
    blocks = np.char.add(np.char.add(sites["site_chrom"][test_sites], ":"),
                         ((sites["site_pos"][test_sites] - 1) // 1048576).astype(str))
    bootstrap_gain(run, splits[2], blocks)
    write(run / "training_progress.json", dict(phase="complete", planned_arms=2 + 2 * len(plan["arms"])))


if __name__ == "__main__":
    main()
