"""Matched position-level CADD ablations for sequence classifiers."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch import nn

from clinvar_subset_sweep import (
    BASES, DEVICE, FIT_CAP, METHODS, TOKEN_SEED, bootstrap_gain, build_plan, check_stop, encode_subset,
    run_comparisons, shuffle_sites, stratified_indices, training_arguments, validate_arguments,
)
from cohn_ablation import FAMILIES, read, write
from prepare_cohn_cadd import IndexedFasta, benchmark_reference_window, position_index, scan_chromosome, sha256
from train_cohn_hyena import BASE_IDS, build_model as build_enhancer, load_backbone
from train_screen_hyena import ScreenHyena

SPLITS = ("train", "validation", "test")
DNA_COMPLEMENT = bytes.maketrans(b"ACGTRYSWKMBDHVN", b"TGCAYRSWMKVHDBN")
SCREEN_BASE_IDS = np.full(256, 1, dtype=np.uint16)
SCREEN_BASE_IDS[np.frombuffer(b"ACGT", dtype=np.uint8)] = (3, 260, 517, 774)


def sample(frame, limit):
    if limit == 0 or len(frame) - limit < frame.label.nunique():
        return frame
    sampler = StratifiedShuffleSplit(n_splits=1, train_size=limit, random_state=TOKEN_SEED)
    chosen, _ = next(sampler.split(np.zeros(len(frame)), frame.label))
    return frame.iloc[np.sort(chosen)]


def remove_overlap(candidates, heldout):
    keep = np.ones(len(candidates), dtype=bool)
    for chrom, group in heldout.groupby("chromosome"):
        coordinates = group.sort_values("start")
        left = np.searchsorted(coordinates.start, candidates.end, side="left") - 1
        max_end = np.maximum.accumulate(coordinates.end.to_numpy())
        blocked = (left >= 0) & (max_end[left] > candidates.start.to_numpy())
        keep &= ~((candidates.chromosome == chrom).to_numpy() & blocked)
    return candidates.iloc[np.flatnonzero(keep)]


def sequence(fasta, row, dataset):
    dna = benchmark_reference_window(fasta, dataset, row.chromosome, row.start, row.end)
    return dna if row.strand == "+" else dna.translate(DNA_COMPLEMENT)[::-1]


def get_windows(args):
    frame = pq.read_table(args.windows).to_pandas()
    if args.dataset == "screen":
        frame["chromosome"] = "chr" + frame.chromosome.astype(str).str.removeprefix("chr")
        frame["dataset_id"] = frame.region_id.astype(str)
        frame["start"] = frame.window_start
        frame["end"] = frame.start + 512
        frame["strand"] = "+"
        frame["split"] = frame.split.replace({"val": "validation"})
    elif args.windows.with_name("mapping.json").is_file():
        mapping = read(args.windows.with_name("mapping.json"))
        if (mapping.get("benchmark", "cohn") != args.dataset or sha256(args.windows) != mapping["windows_sha256"]
                or Path(mapping["reference"]).resolve() != args.reference.resolve()):
            raise ValueError("Saved windows differ from the requested benchmark mapping")
    else:
        raise ValueError("The enhancer or regulatory windows need a mapping manifest")
    required = {"dataset_id", "chromosome", "start", "end", "strand", "label", "split"}
    if not required <= set(frame.columns) or set(frame.split) != set(SPLITS):
        raise ValueError("Unexpected benchmark window schema or splits")
    return frame


def prepare_examples(args, fasta):
    frame = get_windows(args)
    holdout_keys = set()
    retained = {}
    sequences = {}
    counts = {}
    for split, cap in zip(reversed(SPLITS), (len(frame), args.val_rows, args.train_rows)):
        pool = frame.loc[frame.split == split]
        initial = len(pool)
        for heldout in retained.values():
            pool = remove_overlap(pool, heldout)
        nonoverlapping = len(pool)
        candidates = sample(pool, cap * 2)
        source = []
        kept = []
        keys = []
        for row in candidates.itertuples():
            check_stop()
            dna = sequence(fasta, row, args.dataset)
            key = hashlib.blake2b(min(dna, dna.translate(DNA_COMPLEMENT)[::-1]), digest_size=16).digest()
            if key not in holdout_keys:
                source.append(dna)
                kept.append(row.Index)
                keys.append(key)
        pool = candidates.loc[kept]
        clean_candidates = len(pool)
        retained[split] = sample(pool, cap)
        dna_by_index = dict(zip(kept, zip(source, keys)))
        sequences[split] = [dna_by_index[i][0] for i in retained[split].index]
        holdout_keys.update(dna_by_index[i][1] for i in retained[split].index)
        counts[split] = dict(original=initial, after_overlap_filter=nonoverlapping,
                             sequence_checked=len(candidates), clean_candidates=clean_candidates,
                             retained=len(retained[split]))
        if set(retained[split].label) != set(frame.label):
            raise ValueError(f"Genomic holdout filtering removed a class in {split}: {counts[split]}")
        print(f"{args.dataset} {split}: {counts[split]}", flush=True)
    return retained, sequences, counts


def recover_chromosome_count(archive, offsets, group, first_site):
    """Validate the mapping in a chromosome saved by the original runner."""
    with np.load(archive, allow_pickle=False) as saved:
        split_ids = saved["site_split"]
    positions = np.zeros(len(split_ids), dtype=np.int32)
    for row in group.itertuples():
        mapped = offsets[row.Index, :row.end - row.start]
        local = np.flatnonzero(mapped)
        ids = mapped[local] - first_site
        if np.any((ids < 0) | (ids >= len(positions))):
            return None
        if np.any(split_ids[ids] != SPLITS.index(row.split)):
            return None
        coords = row.start + local + 1 if row.strand == "+" else row.end - local
        previous = positions[ids]
        if np.any((previous != 0) & (previous != coords)):
            return None
        positions[ids] = coords
    if np.any(positions == 0) or np.any(positions[1:] <= positions[:-1]):
        return None
    return len(positions)


def prepare_arrays(args, columns):
    manifest_path = args.run / "data_manifest.json"
    path = args.run / "arrays"
    path.mkdir(exist_ok=True)
    reference_index = Path(f"{args.reference}.fai")
    provenance = dict(format_version=2, dataset=args.dataset, window_sha256=sha256(args.windows), cadd_directory=str(args.cadd),
                      fasta_index_sha256=sha256(reference_index), train_cap=args.train_rows,
                      validation_cap=args.val_rows, columns=list(columns))
    if manifest_path.is_file():
        if read(manifest_path)["inputs"] != provenance:
            raise ValueError("Cached sequence and CADD arrays differ from the requested inputs")
        return
    partial_path = path / "preparation_checkpoint.json"
    settings_path = args.run / "checkpoint_policy.json"
    reuse_legacy = (args.dataset == "screen" and settings_path.is_file()
                    and read(settings_path).get("reuse_legacy_screen_arrays", False))
    partial = read(partial_path) if partial_path.is_file() else None
    if partial is not None and partial["inputs"] != provenance:
        raise ValueError("Partial sequence and CADD arrays differ from the requested inputs")
    shards = defaultdict(list)
    for shard in sorted(args.cadd.glob("chr*_*.parquet")):
        shards[shard.stem.split("_", 1)[0]].append(shard)
    with IndexedFasta(args.reference) as fasta:
        retained, sequences, counts = prepare_examples(args, fasta)
        windows = pd.concat([retained[split] for split in SPLITS], ignore_index=True)
        windows["fit_window"] = windows.split == "train"
        width = max(windows.end - windows.start)
        screen = args.dataset == "screen"
        dna_path, offsets_path = path / "dna.npy", path / "offsets.npy"
        shape = (len(windows), width)
        if partial is not None or (reuse_legacy and dna_path.is_file() and offsets_path.is_file()):
            dna = np.load(dna_path, mmap_mode="r")
            offsets = np.load(offsets_path, mmap_mode="r+")
            if dna.shape != shape or dna.dtype != np.uint16 or offsets.shape != shape or offsets.dtype != np.int32:
                raise ValueError("Partial sequence arrays have unexpected shapes or types")
            if partial is None:
                partial = dict(inputs=provenance, chromosomes={}, imported_legacy=True)
                write(partial_path, partial)
        else:
            dna = np.lib.format.open_memmap(dna_path, mode="w+", dtype=np.uint16, shape=shape)
            dna[:] = 0 if screen else 4
            offsets = np.lib.format.open_memmap(offsets_path, mode="w+", dtype=np.int32, shape=shape)
            offsets[:] = 0
            for index, seq in enumerate(seq for split in SPLITS for seq in sequences[split]):
                encoded = SCREEN_BASE_IDS[np.frombuffer(seq, np.uint8)] if screen else np.frombuffer(seq.translate(BASE_IDS), np.uint8)
                dna[index, :len(seq)] = encoded
            dna.flush()
            offsets.flush()
            partial = dict(inputs=provenance, chromosomes={}, imported_legacy=False)
            write(partial_path, partial)
        del sequences
        chromosome_files = []
        total_sites = 0
        next_site = 1
        for chrom, group in windows.groupby("chromosome", sort=True):
            check_stop()
            chromosome_path = path / f"{chrom}.npz"
            previous = partial["chromosomes"].get(chrom)
            count = None
            if chromosome_path.is_file():
                if previous is not None and previous["first_site"] == next_site:
                    count = previous["sites"]
                elif previous is None and partial["imported_legacy"]:
                    count = recover_chromosome_count(chromosome_path, offsets, group, next_site)
                    if count is not None:
                        offsets.flush()
                        partial["chromosomes"][chrom] = dict(first_site=next_site, sites=count)
                        write(partial_path, partial)
            if count is not None:
                chromosome_files.append((chrom, chromosome_path, count))
                total_sites += count
                next_site += count
                print(f"{chrom}: reused checkpoint with {count:,} valid CADD positions", flush=True)
                continue
            positions, reference, _ = position_index(group.to_dict("records"), fasta, chrom, args.dataset)
            if chrom not in shards:
                raise ValueError(f"No CADD shards for {chrom}")
            values, seen, bad = scan_chromosome(shards[chrom], positions, reference, chrom, columns)
            keep = seen & ~bad
            positions, values, reference = positions[keep], values[keep], reference[keep]
            groups = np.full(len(positions), -1, dtype=np.int8)
            for row in group.itertuples():
                offsets[row.Index] = 0
                left, right = np.searchsorted(positions, [row.start + 1, row.end + 1])
                local = positions[left:right] - row.start - 1
                if row.strand == "-":
                    local = row.end - row.start - 1 - local
                offsets[row.Index, local] = np.arange(left, right) + next_site
                split = SPLITS.index(row.split)
                placed = groups[left:right]
                if ((placed >= 0) & (placed != split)).any():
                    raise ValueError(f"Annotation positions shared across splits on {chrom}")
                placed[:] = split
            if (groups < 0).any():
                raise ValueError(f"Unmapped annotation loci on {chrom}")
            temporary = path / f"{chrom}.pending.npz"
            np.savez(temporary, features=values, site_ref=reference.view("S1").astype("U1"), site_split=groups)
            offsets.flush()
            temporary.replace(chromosome_path)
            partial["chromosomes"][chrom] = dict(first_site=next_site, sites=len(reference))
            write(partial_path, partial)
            chromosome_files.append((chrom, chromosome_path, len(reference)))
            total_sites += len(reference)
            next_site += len(reference)
            print(f"{chrom}: {len(reference):,} valid CADD positions", flush=True)
            check_stop()
    shapes = {"features": (total_sites, len(columns)), "site_ref": (total_sites,),
              "site_split": (total_sites,), "site_chrom": (total_sites,)}
    types = dict(features=np.float32, site_ref="U1", site_split=np.int8, site_chrom=np.int16)
    stores = {name: np.lib.format.open_memmap(path / f"{name}.npy", mode="w+", dtype=types[name], shape=shape)
              for name, shape in shapes.items()}
    cursor = 0
    for chrom_id, (chrom, chromosome_path, count) in enumerate(chromosome_files):
        check_stop()
        with np.load(chromosome_path, allow_pickle=False) as shard:
            for name in ("features", "site_ref", "site_split"):
                stores[name][cursor:cursor + count] = shard[name]
        stores["site_chrom"][cursor:cursor + count] = chrom_id
        cursor += count
    for array in stores.values():
        array.flush()
    del stores
    split_indices = np.array([SPLITS.index(split) for split in windows.split], dtype=np.int8)
    blocks = np.char.add(np.char.add(windows.chromosome.to_numpy(dtype="U5"), ":"),
                         (windows.start.to_numpy() // 1048576).astype(str))
    columns_for_hash = ["dataset_id", "chromosome", "start", "end", "strand", "label"]
    digest = hashlib.sha256(pd.util.hash_pandas_object(
        windows.loc[split_indices == 2, columns_for_hash], index=False).to_numpy().tobytes()).hexdigest()
    windows.to_csv(args.run / "example_splits.csv", index=False)
    for name, values in dict(labels=windows.label.to_numpy(dtype=np.int64),
                             split=split_indices, blocks=blocks).items():
        np.save(path / f"{name}.npy", values)
    manifest = dict(inputs=provenance, split_audit=counts, test_sha256=digest,
                    splits={split: counts[split]["retained"] for split in SPLITS},
                    chromosome_names=[chrom for chrom, _, _ in chromosome_files])
    lengths = (windows.end - windows.start).to_numpy()
    annotated = np.count_nonzero(offsets, axis=1)
    labels = windows.label.to_numpy()
    coverage = {}
    for idx, split in enumerate(SPLITS):
        coverage[split] = {}
        for label in np.unique(labels):
            rows = (split_indices == idx) & (labels == label)
            coverage[split][str(label)] = float(annotated[rows].sum() / lengths[rows].sum())
    manifest["position_coverage"] = coverage
    write(manifest_path, manifest)


def prepare_sampled_arrays(args, columns):
    source = args.prepared_arrays_from
    source_manifest = read(source / "data_manifest.json")
    if source_manifest["inputs"]["dataset"] != args.dataset or source_manifest["inputs"]["columns"] != list(columns):
        raise ValueError("The prepared source uses a different dataset or feature profile")
    if source_manifest["inputs"]["window_sha256"] != sha256(args.windows):
        raise ValueError("The prepared source uses different benchmark windows")
    if source.resolve() == args.run.resolve() or not (args.train_rows and args.val_rows):
        raise ValueError("Compacting prepared arrays requires a new run and positive train and validation caps")
    inputs = dict(source_run=str(source), source_manifest_sha256=sha256(source / "data_manifest.json"),
                  train_cap=args.train_rows, validation_cap=args.val_rows, sample_seed=TOKEN_SEED)
    manifest_path = args.run / "data_manifest.json"
    if manifest_path.is_file():
        if read(manifest_path)["inputs"] != inputs:
            raise ValueError("The compact array inputs changed on resume")
        return

    def source_array(name):
        return np.load(source / "arrays" / f"{name}.npy", mmap_mode="r")

    arrays = args.run / "arrays"
    arrays.mkdir(exist_ok=True)
    labels, split_ids = source_array("labels"), source_array("split")
    selected = []
    for split, limit in enumerate((args.train_rows, args.val_rows, 0)):
        rows = np.flatnonzero(split_ids == split)
        if len(rows) != source_manifest["splits"][SPLITS[split]]:
            raise ValueError(f"Wrong row count in shared {SPLITS[split]} arrays")
        selected.append(rows[stratified_indices(labels[rows], limit)])
    rows = np.concatenate(selected)
    offsets = source_array("offsets")[rows]
    # Offset 0 is the missing annotation sentinel. Every other offset is one-based.
    site_ids, inverse = np.unique(np.r_[np.int32(0), offsets.ravel()], return_inverse=True)
    np.save(arrays / "offsets.npy", inverse[1:].reshape(offsets.shape).astype(np.int32))
    del offsets, inverse
    np.save(arrays / "source_rows.npy", rows)
    for name in ("dna", "labels", "split", "blocks"):
        check_stop()
        np.save(arrays / f"{name}.npy", source_array(name)[rows])
    for name in ("features", "site_ref", "site_chrom", "site_split"):
        original = source_array(name)
        compact = np.lib.format.open_memmap(
            arrays / f"{name}.npy", mode="w+", dtype=original.dtype, shape=(len(site_ids) - 1, *original.shape[1:]))
        for start in range(0, len(compact), 262144):
            check_stop()
            stop = min(start + 262144, len(compact))
            compact[start:stop] = original[site_ids[start + 1:stop + 1] - 1]
        compact.flush()
    splits = {name: len(split_rows) for name, split_rows in zip(SPLITS, selected)}
    manifest = dict(inputs=inputs, splits=splits, test_sha256=source_manifest["test_sha256"],
                    chromosome_names=source_manifest["chromosome_names"], annotated_sites=len(site_ids) - 1)
    write(manifest_path, manifest)
    print(f"Prepared compact arrays: {splits}, annotated sites={len(site_ids) - 1:,}", flush=True)


class WindowSplit:
    def __init__(self, dna, loci, labels, source_rows):
        self.dna, self.loci, self.labels = dna, loci, labels
        self.source_rows = source_rows
        self.indices = np.arange(len(labels))

    def batch(self, rows, codes, stride):
        source = self.source_rows[rows]
        annotations = codes[self.loci[source]].astype(np.int64)
        packed = self.dna[source].astype(np.int64) + stride * annotations
        return torch.from_numpy(packed).to(DEVICE)


class SequenceEmbedding(nn.Module):
    def __init__(self, dna):
        super().__init__()
        self.dna = dna
        self.stride = dna.word_embeddings.num_embeddings
        self.annotation = nn.Embedding(1025, dna.word_embeddings.embedding_dim, padding_idx=0)
        nn.init.zeros_(self.annotation.weight)

    def forward(self, packed, position_ids=None):
        return self.dna(packed.remainder(self.stride), position_ids) + self.annotation(
            packed.div(self.stride, rounding_mode="floor"))


class SequenceClassifier(nn.Module):
    def __init__(self, model, screen):
        super().__init__()
        self.model = model
        self.screen = screen
        backbone = model.backbone.backbone if screen else model.backbone
        backbone.embeddings = SequenceEmbedding(backbone.embeddings)
        self.annotation_stride = backbone.embeddings.stride

    def variant_logits(self, ids):
        if self.screen:
            return self.model.region_logits(ids)
        hidden = self.model.backbone(ids)
        valid = (ids.remainder(self.annotation_stride) != 4).unsqueeze(-1)
        pooled = (hidden * valid).sum(1) / valid.sum(1).clamp_min(1)
        return self.model.head.output_transform(pooled)


def build_sequence_model(spec, seed):
    torch.manual_seed(seed)
    dataset, checkpoint = spec
    if dataset == "screen":
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = saved["model_config"]
        if config["token_mode"] != "base_only" or config["pretraining_objective"] != "causal_next_nucleotide":
            raise ValueError("SCREEN requires its DNA-only genome checkpoint")
        model = ScreenHyena(SimpleNamespace(**config, pretrain_length=config["length"]))
        model.load_state_dict(saved["state_dict"], strict=True)
        model.nucleotide_head.requires_grad_(False)
        nn.init.normal_(model.classifier.weight, std=.02)
        nn.init.zeros_(model.classifier.bias)
    elif dataset == "regulatory":
        from train_human_regulatory import build_model as build_regulatory

        model = build_regulatory(checkpoint.parent, 3e-4)
    else:
        model = build_enhancer()
        load_backbone(model, checkpoint)
    return SequenceClassifier(model, dataset == "screen")


def metrics(labels, prob):
    if prob.ndim == 1:
        truth = labels
        predicted = prob >= .5
        auroc = roc_auc_score(labels, prob)
        f1 = f1_score(labels, predicted, zero_division=0)
    else:
        truth = np.eye(prob.shape[1])[labels]
        predicted = prob.argmax(axis=1)
        auroc = roc_auc_score(truth, prob, average="macro")
        f1 = f1_score(labels, predicted, average="macro", zero_division=0)
    score = dict(auprc=float(average_precision_score(truth, prob, average="macro")), auroc=float(auroc),
                 accuracy=float(accuracy_score(labels, predicted)), f1=float(f1),
                 balanced_accuracy=float(balanced_accuracy_score(labels, predicted)))
    if prob.ndim == 2:
        score["per_class_average_precision"] = average_precision_score(truth, prob, average=None).tolist()
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cohn", "ensembl", "regulatory", "screen"))
    for name in ("run", "windows", "reference", "cadd", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prepared-arrays-from", type=Path)
    training_arguments(parser)
    args = parser.parse_args()
    validate_arguments(parser, args)
    if args.stage in ("serial", "pilot", "sweep") and not torch.cuda.is_available():
        raise RuntimeError("The matched sweep requires CUDA")
    torch.set_float32_matmul_precision("high")
    families = dict(FAMILIES)
    if args.dataset == "regulatory":
        families["mirna"] = ("targetScan", "mirSVR-Score", "mirSVR-E", "mirSVR-Aln")
    columns = tuple(column for family in families.values() for column in family)
    if args.stage in ("serial", "prepare"):
        if args.prepared_arrays_from is None:
            prepare_arrays(args, columns)
        else:
            prepare_sampled_arrays(args, columns)
    elif not (args.run / "test_plan.json").is_file():
        raise RuntimeError("Run the preparation stage before the workers")
    manifest = read(args.run / "data_manifest.json")
    plan = build_plan(args.run, manifest, args.checkpoint, args, dataset=args.dataset, families=families)
    if args.stage == "prepare":
        run_comparisons(args, plan, None, None, None)
        return
    arrays = args.run / "arrays"
    sites = {key: np.load(arrays / f"{key}.npy", mmap_mode="r")
             for key in ("features", "site_ref", "site_chrom", "site_split")}
    sites["covered"] = np.ones(len(sites["site_ref"]), dtype=bool)
    dna, loci, labels, split_id, blocks = (np.load(arrays / f"{key}.npy", mmap_mode="r")
                                         for key in ("dna", "offsets", "labels", "split", "blocks"))
    splits = [WindowSplit(dna, loci, labels[split_id == i], np.flatnonzero(split_id == i))
              for i in range(len(SPLITS))]
    rng = np.random.default_rng(TOKEN_SEED)
    fit_indices = []
    for ref in BASES if args.stage in ("serial", "sweep") else ():
        eligible = np.flatnonzero((sites["site_ref"] == ref) & (sites["site_split"] == 0))
        if len(eligible) < 256:
            raise ValueError(f"Only {len(eligible)} eligible training sites for reference {ref}")
        fit_indices.append(rng.choice(eligible, min(len(eligible), FIT_CAP), replace=False))

    def row_codes(method, arm):
        if method == "base_only":
            codes = np.full(len(sites["covered"]), arm == "coverage", dtype=np.int16)
        else:
            source = "full" if arm == "shuffled" else arm
            codes = encode_subset(args.run, source, method, plan["arms"][source], sites, fit_indices, columns)
            if arm == "shuffled":
                changed = shuffle_sites(codes, sites)
                write(args.run / f"{method}_shuffle.json", dict(changed_sites=int(np.count_nonzero(codes != changed))))
                codes = changed
        return (np.r_[np.int16(0), codes],) * 3

    run_comparisons(args, plan, (args.dataset, args.checkpoint), splits, row_codes,
                    factory=build_sequence_model, measure=metrics)
    if args.stage not in ("serial", "finalize"):
        return
    if args.scope == "family-removals":
        write(args.run / "training_progress.json", dict(
            phase="complete", scope=args.scope, planned_arms=len(METHODS) * (1 + len(plan["families"]))))
        return
    bootstrap_gain(args.run, splits[2], blocks[split_id == 2], multiclass=len(set(labels)) > 2)
    write(args.run / "training_progress.json", dict(phase="complete", planned_arms=2 + 2 * len(plan["arms"])))


if __name__ == "__main__":
    main()
