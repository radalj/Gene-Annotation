#!/usr/bin/env python3
"""Match enhancer benchmark rows to GRCh38 and extract conservative CADD features."""

import argparse
import csv
import gzip
import hashlib
import json
import mmap
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from config import enhancer_columns


COORDINATE_REVISION = "605d8539830e16c85abe7826990958303ffc5e1c"
# The published Ensembl enhancer sequences mask these GRCh38 chrY regions.
# Coordinates are zero-based and half-open.
ENSEMBL_CHRY_PAR = ((10000, 2781479), (56887902, 57217415))
BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
CHROMOSOME, POSITION, REFERENCE = "chromosome", "Pos", "Ref"
FIT = "fit_eligible"


def locus_schema(columns):
    return pa.schema([
        (CHROMOSOME, pa.string()), (POSITION, pa.int32()), (REFERENCE, pa.string()),
        (FIT, pa.bool_()), *((column, pa.float32()) for column in columns),
    ])


class IndexedFasta:
    def __init__(self, path):
        self.path = path
        self.entries = {}
        with Path(f"{path}.fai").open() as index:
            for line in index:
                name, length, offset, bases, width = line.split()[:5]
                self.entries[name] = tuple(map(int, (length, offset, bases, width)))

    def __enter__(self):
        self.stream = self.path.open("rb")
        self.mapping = mmap.mmap(self.stream.fileno(), 0, access=mmap.ACCESS_READ)
        return self

    def __exit__(self, *exc):
        self.mapping.close()
        self.stream.close()

    def read(self, chrom, start, end):
        length, offset, bases, width = self.entries[chrom]
        if not 0 <= start < end <= length:
            raise ValueError(f"Invalid reference interval: {chrom}:{start}-{end}")
        left = offset + start // bases * width + start % bases
        last = end - 1
        right = offset + last // bases * width + last % bases + 1
        return self.mapping[left:right].replace(b"\n", b"").replace(b"\r", b"").upper()


def ensembl_masked_spans(chrom, start, end):
    if chrom != "chrY":
        return ()
    return tuple((max(start, left) - start, min(end, right) - start)
                 for left, right in ENSEMBL_CHRY_PAR if start < right and left < end)


def benchmark_reference_window(fasta, benchmark, chrom, start, end):
    sequence = fasta.read(chrom, start, end)
    if benchmark == "ensembl":
        for left, right in ensembl_masked_spans(chrom, start, end):
            sequence = sequence[:left] + b"N" * (right - left) + sequence[right:]
    return sequence


def ensembl_reference_mask():
    return {"chromosome": "chrY", "intervals_zero_based_half_open": [list(x) for x in ENSEMBL_CHRY_PAR],
            "masked_base": "N", "annotations_at_masked_positions": "missing"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def map_rows(args):
    # Use the baseline's exact split implementation and dataset row order.
    from train_cohn_hyena import COMPLEMENT, read_split, sequence_groups, training_split

    train_seqs, train_labels = read_split(args.benchmark_dir, "train", args.benchmark)
    test_seqs, test_labels = read_split(args.benchmark_dir, "test", args.benchmark)
    train_indices, val_indices = training_split(train_seqs, train_labels, args.split_seed)
    train_keys, test_keys = sequence_groups(train_seqs), sequence_groups(test_seqs)
    heldout_keys = {train_keys[i] for i in val_indices} | set(test_keys)
    train_selection = set(train_indices.tolist())
    records = []
    coordinate_hashes = {}
    with IndexedFasta(args.reference) as fasta:
        for official_split, sequences, labels, groups in (
            ("train", train_seqs, train_labels, train_keys),
            ("test", test_seqs, test_labels, test_keys),
        ):
            by_sequence = defaultdict(deque)
            for label, label_name in enumerate(("negative", "positive")):
                path = args.coordinates / f"{official_split}_{label_name}.csv.gz"
                coordinate_hashes[path.name] = sha256(path)
                with gzip.open(path, "rt") as stream:
                    for row in csv.DictReader(stream):
                        chrom = row["region"]
                        start, end = int(row["start"]), int(row["end"])
                        strand = row["strand"]
                        if end <= start or strand not in ("+", "-"):
                            raise ValueError(f"Unexpected benchmark interval: {row}")
                        seq = benchmark_reference_window(fasta, args.benchmark, chrom, start, end).decode("ascii")
                        if strand == "-":
                            seq = seq.translate(COMPLEMENT)[::-1]
                        by_sequence[seq, label].append((row["id"], chrom, start, end, strand))
            unmatched = 0
            for i, (seq, label) in enumerate(zip(sequences, labels)):
                hits = by_sequence.get((seq, int(label)))
                if not hits:
                    unmatched += 1
                    continue
                seq_id, chrom, start, end, strand = hits.popleft()
                split = official_split
                if official_split == "train" and i not in train_selection:
                    split = "validation"
                fit = split == "train" and groups[i] not in heldout_keys
                records.append(dict(
                    official_split=official_split, dataset_row=i, dataset_id=seq_id,
                    split=split, label=int(label), chromosome=chrom, start=start,
                    end=end, strand=strand, fit_window=fit,
                ))
            remaining = sum(map(len, by_sequence.values()))
            if unmatched or remaining:
                raise ValueError(f"{official_split}: {unmatched} benchmark rows unmatched, "
                                 f"{remaining} coordinate rows unused. Check reference and label mapping.")
    args.output.mkdir(parents=True, exist_ok=True)
    windows = args.output / "windows.parquet"
    pq.write_table(pa.Table.from_pylist(records), windows)
    summary = {
        "benchmark": args.benchmark, "coordinate_revision": COORDINATE_REVISION, "coordinate_sha256": coordinate_hashes,
        "reference": str(args.reference.resolve()), "split_seed": args.split_seed,
        "benchmark_sha256": {split: sha256(args.benchmark_dir / f"{split}.parquet")
                             for split in ("train", "test")},
        "windows_sha256": sha256(windows),
        "windows_by_split": {split: sum(row["split"] == split for row in records)
                             for split in ("train", "validation", "test")},
        "train_windows_excluded_for_heldout_sequence_match":
            sum(row["split"] == "train" and not row["fit_window"] for row in records),
    }
    if args.benchmark == "ensembl":
        summary["reference_mask"] = ensembl_reference_mask()
        summary["masked_windows_by_official_split"] = {
            split: sum(bool(ensembl_masked_spans(row["chromosome"], row["start"], row["end"]))
                       for row in records if row["official_split"] == split)
            for split in ("train", "test")
        }
    write_json(args.output / "mapping.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def position_index(windows, fasta, chrom, benchmark="cohn"):
    positions, refs, blocked = [], [], []
    for row in windows:
        start, end = row["start"], row["end"]
        positions.append(np.arange(start + 1, end + 1, dtype=np.int32))
        refs.append(np.frombuffer(benchmark_reference_window(fasta, benchmark, chrom, start, end), dtype=np.uint8))
        blocked.append(np.full(end - start, not row["fit_window"]))
    positions = np.concatenate(positions)
    order = positions.argsort(kind="stable")
    ordered = positions[order]
    unique = np.r_[0, 1 + np.flatnonzero(ordered[:-1] != ordered[1:])]
    # Held-out membership wins whenever windows overlap at a position.
    fit = ~np.logical_or.reduceat(np.concatenate(blocked)[order], unique)
    return ordered[unique], np.concatenate(refs)[order[unique]], fit


def overlapping_groups(parquet, positions):
    pos_column = parquet.schema.names.index(POSITION)
    groups = []
    for i in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(i).column(pos_column).statistics
        if stats is None or not stats.has_min_max:
            groups.append(i)
            continue
        first = np.searchsorted(positions, stats.min)
        if first < len(positions) and positions[first] <= stats.max:
            groups.append(i)
    return groups


def scan_chromosome(shards, positions, refs, chrom, feature_columns):
    values = np.full((len(positions), len(feature_columns)), np.nan, dtype=np.float32)
    seen = np.zeros(len(positions), dtype=bool)
    bad = np.zeros_like(seen)
    for path in shards:
        parquet = pq.ParquetFile(path)
        chrom_col = "#Chrom" if "#Chrom" in parquet.schema.names else "Chrom"
        columns = [POSITION, REFERENCE, chrom_col, *feature_columns]
        missing = set(columns) - set(parquet.schema.names)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        groups = overlapping_groups(parquet, positions)
        for batch in parquet.iter_batches(batch_size=262144, row_groups=groups, columns=columns):
            raw_pos = batch[POSITION].to_numpy()
            offsets = np.searchsorted(positions, raw_pos)
            rows = np.flatnonzero(offsets < len(positions))
            rows = rows[positions[offsets[rows]] == raw_pos[rows]]
            if not len(rows):
                continue
            offsets = offsets[rows]
            selected = batch.take(pa.array(rows))
            actual_chroms = {str(name).removeprefix("chr") for name in selected[chrom_col].unique().to_pylist()}
            if actual_chroms != {chrom.removeprefix("chr")}:
                raise ValueError(f"{path}: unexpected CADD chromosome {actual_chroms}")
            ref_strings = selected[REFERENCE].to_pylist()
            expected = np.isin(refs[offsets], BASES)
            actual_refs = np.array([ord(ref.upper()) if isinstance(ref, str) and len(ref) == 1
                                    else 0 for ref in ref_strings], dtype=np.int32)
            mismatch = expected & (refs[offsets] != actual_refs)
            if mismatch.any():
                raise ValueError(f"{path}: CADD Ref differs from GRCh38 at {chrom}:"
                                 f"{positions[offsets[mismatch][0]]}")
            data = np.column_stack([
                selected[column].to_numpy(zero_copy_only=False) for column in feature_columns
            ])
            data = data.astype(np.float32, copy=False)
            valid = expected & np.isfinite(data).all(axis=1)
            bad[offsets[~valid]] = True
            offsets, data = offsets[valid], data[valid]
            if not len(offsets):
                continue
            _, first = np.unique(offsets, return_index=True)
            first = first[~seen[offsets[first]]]
            values[offsets[first]] = data[first]
            seen[offsets[first]] = True
            # These position-level features should agree across alternate alleles.
            conflict = (values[offsets] != data).any(axis=1)
            bad[offsets[conflict]] = True
    return values, seen, bad


def extract_loci(args):
    feature_columns = enhancer_columns(args.benchmark)
    schema = locus_schema(feature_columns)
    mapping = json.loads((args.output / "mapping.json").read_text())
    windows_file = args.output / "windows.parquet"
    if (mapping.get("benchmark", "cohn") != args.benchmark
            or sha256(windows_file) != mapping["windows_sha256"]
            or str(args.reference.resolve()) != mapping["reference"]):
        raise ValueError("Window manifest or reference path differs from the verified mapping")
    if args.benchmark == "ensembl" and mapping.get("reference_mask") != ensembl_reference_mask():
        raise ValueError("Ensembl windows must be mapped with the current GRCh38 chrY PAR mask")
    windows_by_chrom, shards_by_chrom = defaultdict(list), defaultdict(list)
    for row in pq.read_table(windows_file).to_pylist():
        windows_by_chrom[row["chromosome"]].append(row)
    for path in sorted(args.cadd_dir.glob("*.parquet")):
        shards_by_chrom[path.stem.split("_", 1)[0]].append(path)
    if not shards_by_chrom:
        raise ValueError(f"No CADD Parquet shards in {args.cadd_dir}")

    totals = {chr(base): 0 for base in BASES}
    chrom_stats = {}
    pending = args.output / "loci.parquet.tmp"
    with IndexedFasta(args.reference) as fasta, pq.ParquetWriter(pending, schema) as writer:
        for chrom, windows in sorted(windows_by_chrom.items()):
            positions, refs, fit = position_index(windows, fasta, chrom, args.benchmark)
            if args.benchmark == "ensembl" and chrom == "chrY":
                # Keep benchmark-masked sites out of both codebook fitting and token generation.
                canonical = np.isin(refs, BASES)
                positions, refs, fit = positions[canonical], refs[canonical], fit[canonical]
            shards = shards_by_chrom[chrom]
            values, seen, bad = scan_chromosome(shards, positions, refs, chrom, feature_columns)
            keep = seen & ~bad
            for base in BASES:
                totals[chr(base)] += int((keep & fit & (refs == base)).sum())
            chrom_stats[chrom] = {
                "shards": [p.name for p in shards], "requested_positions": len(positions),
                "usable_positions": int(keep.sum()), "fit_positions": int((keep & fit).sum()),
                "invalid_or_conflicting": int(bad.sum()),
            }
            print(chrom, json.dumps(chrom_stats[chrom]), flush=True)
            if keep.any():
                ref_strings = refs[keep].view("S1").astype("U1")
                writer.write_table(pa.Table.from_arrays([
                    pa.repeat(pa.scalar(chrom), int(keep.sum())),
                    pa.array(positions[keep]), pa.array(ref_strings.tolist()), pa.array(fit[keep]),
                    *(pa.array(values[keep, i]) for i in range(len(feature_columns))),
                ], schema=schema))
    if min(totals.values()) < 256:
        raise ValueError(f"Insufficient training loci per base: {totals}")
    loci = args.output / "loci.parquet"
    pending.replace(loci)
    write_json(args.output / "manifest.json", {
        "feature_profile": args.benchmark, "features": feature_columns,
        "mapping": mapping, "cadd_dir": str(args.cadd_dir.resolve()),
        "loci_sha256": sha256(loci), "fit_counts": totals, "chromosomes": chrom_stats,
    })
    print(f"Training loci per reference base: {totals}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["map", "extract"])
    parser.add_argument("--benchmark", choices=["cohn", "ensembl"], default="cohn")
    parser.add_argument("--benchmark-dir", required=True, type=Path)
    parser.add_argument("--coordinates", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--cadd-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-seed", default=2357, type=int)
    args = parser.parse_args()
    if args.stage == "map":
        if args.coordinates is None:
            parser.error("--coordinates is required for map")
        map_rows(args)
    else:
        if args.cadd_dir is None:
            parser.error("--cadd-dir is required for extract")
        extract_loci(args)


if __name__ == "__main__":
    main()
