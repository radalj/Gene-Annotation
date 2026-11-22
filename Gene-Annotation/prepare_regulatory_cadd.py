"""Audit CADD fields and map the original Human Regulatory benchmark to GRCh38."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from config import REGULATORY_NUMERICAL_COLS
from prepare_cohn_cadd import COORDINATE_REVISION, IndexedFasta, extract_loci, sha256, write_json


COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
EXCLUDED = {
    "excluded_neighborhood_summary": {
        "GC", "CpG", "Dist2Mutation",
        "Freq100bp", "Rare100bp", "Sngl100bp",
        "Freq1000bp", "Rare1000bp", "Sngl1000bp",
        "Freq10000bp", "Rare10000bp", "Sngl10000bp",
    },
    "join_metadata": {"#Chrom", "Chrom", "Pos", "Ref", "Alt", "Type", "Length"},
    "label_related_transcript_annotation": {
        "AnnoType", "Consequence", "ConsScore", "ConsDetail", "GeneID", "FeatureID",
        "GeneName", "CCDS", "Intron", "Exon", "cDNApos", "relcDNApos", "CDSpos",
        "relCDSpos", "protPos", "relProtPos", "Domain", "Dst2Splice", "Dst2SplType",
        "minDistTSS", "minDistTSE", "EnsembleRegulatoryFeature",
    },
    "regulatory_motif_annotation": {
        "motifECount", "motifEName", "motifEHIPos", "motifEScoreChng",
        "tOverlapMotifs", "motifDist",
    },
    "transcript_or_variant_specific_scores": {
        "oAA", "nAA", "SIFTcat", "SIFTval", "PolyPhenCat", "PolyPhenVal",
        "Grantham", "Roulette-MR", "Roulette-AR",
        "SpliceAI-acc-gain", "SpliceAI-acc-loss", "SpliceAI-don-gain", "SpliceAI-don-loss",
        "MMSp_acceptorIntron", "MMSp_acceptor", "MMSp_exon", "MMSp_donor",
        "MMSp_donorIntron", "dbscSNV-ada_score", "dbscSNV-rf_score", "EsmScoreMissense",
        "EsmScoreInFrame", "EsmScoreFrameshift", "Aparent2",
    },
    "composite_score_including_excluded_features": {"RawScore", "PHRED"},
    "technical_filter": {"Roulette-FILTER"},
}


def audit(args):
    shards = sorted(args.cadd_dir.glob("*.parquet"))
    if not shards:
        raise ValueError("No CADD files found")
    columns = set()
    for path in shards:
        names = pq.ParquetFile(path).schema_arrow.names
        missing = set(REGULATORY_NUMERICAL_COLS) - set(names)
        if missing:
            raise ValueError(f"{path}: missing selected fields {missing}")
        columns.update(names)
    decisions = {}
    for name in sorted(columns):
        if name in REGULATORY_NUMERICAL_COLS:
            reason = "selected_reference_level_conservation_mutation_population_composition_or_mirna"
        elif name.startswith(("cHmm_", "Encode", "RemapOverlap", "RegSeq")):
            reason = "regulatory_state_or_activity_related_to_target"
        else:
            reasons = [reason for reason, members in EXCLUDED.items() if name in members]
            if len(reasons) != 1:
                raise ValueError(f"Field needs an explicit audit decision: {name}")
            reason = reasons[0]
        decisions[name] = {"selected": name in REGULATORY_NUMERICAL_COLS, "reason": reason}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "feature_audit.json", {
        "target": ["enhancer", "ocr", "promoter"], "shards_checked": len(shards),
        "features": REGULATORY_NUMERICAL_COLS, "feature_count": len(REGULATORY_NUMERICAL_COLS),
        "decisions": decisions,
        "scope": "Reference-position numeric annotations independent of regulatory label construction.",
        "limitations": [
            "Excluding direct label families does not establish absence of indirect label proxies.",
            "Composition and population windows may extend outside the DNA input and are for sequence classification.",
            "Transcript and allele-specific scores need a separately defined site aggregation and provenance audit.",
        ],
        "sources": [
            "https://cadd.gs.washington.edu/static/ReleaseNotes_CADD_v1.7.pdf",
            "https://github.com/kircherlab/CADD-scripts/blob/master/src/scripts/lib/Annotations.py",
            "https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks/tree/" + COORDINATE_REVISION + "/datasets/human_ensembl_regulatory",
        ],
    })


def map_rows(args):
    from train_human_regulatory import RegulatoryDataset, validation_split

    audit(args)
    coordinates = args.output / "coordinates"
    coordinates.mkdir(exist_ok=True)
    base = ("https://raw.githubusercontent.com/ML-Bioinfo-CEITEC/genomic_benchmarks/"
            + COORDINATE_REVISION + "/datasets/human_ensembl_regulatory")
    labels = ["enhancer", "ocr", "promoter"]
    coordinate_rows, hashes = {}, {}
    for split in ("train", "test"):
        coordinate_rows[split] = {}
        for label in labels:
            dest = coordinates / f"{split}_{label}.csv.gz"
            if not dest.exists():
                with urlopen(f"{base}/{split}/{label}.csv.gz", timeout=60) as response:
                    content = response.read()
                pending = dest.with_suffix(".tmp")
                pending.write_bytes(content)
                pending.replace(dest)
            hashes[dest.name] = sha256(dest)
            with gzip.open(dest, "rt") as stream:
                for row in csv.DictReader(stream):
                    key = (label, row["id"])
                    if key in coordinate_rows[split]:
                        raise ValueError(f"Duplicate coordinate key {split}: {key}")
                    coordinate_rows[split][key] = row

    datasets = {split: RegulatoryDataset(args.benchmark_dir, split) for split in ("train", "test")}
    train_rows, val_rows = validation_split(datasets["train"].labels)
    training = set(train_rows)

    def canonical(sequence):
        return min(sequence, sequence.translate(COMPLEMENT)[::-1])

    heldout = {canonical(datasets["train"].sequences[i].decode()) for i in val_rows}
    heldout.update(canonical(seq.decode()) for seq in datasets["test"].sequences)
    members = defaultdict(list)
    with ZipFile(args.benchmark_dir / "human_ensembl_regulatory_v0.zip") as archive:
        for member in archive.infolist():
            parts = Path(member.filename).parts
            if not member.is_dir() and len(parts) == 4 and parts[-3] in datasets:
                members[parts[-3]].append((parts[-2], member.filename))
    records = []
    with IndexedFasta(args.reference) as fasta:
        for official_split, data in datasets.items():
            ordered = sorted(members[official_split])
            if len(ordered) != len(data):
                raise ValueError(f"Archive row count differs for {official_split}")
            for i, (label_name, path) in enumerate(ordered):
                label = labels.index(label_name)
                if data.labels[i] != label:
                    raise ValueError("Archive order and benchmark class labels differ")
                key = (label_name, Path(path).stem)
                row = coordinate_rows[official_split].pop(key)
                chrom = row["region"]
                start, end = int(row["start"]), int(row["end"])
                sequence = data.sequences[i].decode()
                ref = fasta.read(chrom, start, end).decode()
                strand = row.get("strand") or "+"
                if strand == "-":
                    ref = ref.translate(COMPLEMENT)[::-1]
                if ref != sequence:
                    raise ValueError(f"Reference mismatch at {official_split} row {i}, {key}")
                split = official_split
                if official_split == "train" and i not in training:
                    split = "validation"
                fit = split == "train" and canonical(sequence) not in heldout
                records.append({
                    "official_split": official_split, "dataset_row": i, "dataset_id": key[1],
                    "split": split, "label": label, "chromosome": chrom, "start": start,
                    "end": end, "strand": strand, "fit_window": fit,
                })
            if coordinate_rows[official_split]:
                raise ValueError(f"Unused {official_split} coordinate rows")
    path = args.output / "windows.parquet"
    pq.write_table(pa.Table.from_pylist(records), path)
    write_json(args.output / "mapping.json", {
        "benchmark": "regulatory", "coordinate_revision": COORDINATE_REVISION,
        "coordinate_sha256": hashes, "reference": str(args.reference.resolve()),
        "split_seed": 2357,
        "benchmark_sha256": {s: sha256(args.benchmark_dir / f"{s}.parquet") for s in datasets},
        "windows_sha256": sha256(path),
        "windows_by_split": {s: sum(row["split"] == s for row in records)
                             for s in ("train", "validation", "test")},
        "train_windows_excluded_for_heldout_sequence_match":
            sum(row["split"] == "train" and not row["fit_window"] for row in records),
    })
    print(f"Verified all {len(records):,} benchmark sequences against GRCh38", flush=True)


def pack(args):
    from cohn_annotation_inputs import annotation_inputs
    from train_human_regulatory import MAX_LENGTH, RegulatoryDataset, validation_split

    mapping = json.loads((args.output / "mapping.json").read_text())
    packed_hashes, coverage = {}, {}
    for split in ("train", "test"):
        data = RegulatoryDataset(args.benchmark_dir, split)
        seqs = [seq.decode() for seq in data.sequences]
        val_rows = validation_split(data.labels)[1] if split == "train" else None
        ids, token_hash = annotation_inputs(
            args.run, args.method, split, seqs, data.labels, args.benchmark_dir,
            val_rows=val_rows, benchmark="regulatory",
        )
        directory = args.run / "tokens" / args.method
        path = directory / f"{split}.npy"
        pending = directory / f"{split}.tmp"
        padded = np.lib.format.open_memmap(pending, mode="w+", dtype=np.int16,
                                          shape=(len(data), MAX_LENGTH))
        padded[:] = 0
        coverage[split] = {}
        for i, seq in enumerate(seqs):
            padded[i, -len(seq):] = ids[i, :len(seq)]
        for label in range(3):
            selected = data.labels == label
            coverage[split][str(label)] = float(np.count_nonzero(ids[selected]) /
                                                sum(len(seqs[i]) for i in np.flatnonzero(selected)))
        padded.flush()
        del padded
        pending.replace(path)
        packed_hashes[split] = sha256(path)
    write_json(directory / "packed_manifest.json", {
        "method": args.method, "feature_profile": "regulatory",
        "features": REGULATORY_NUMERICAL_COLS, "token_sha256": token_hash,
        "packed_sha256": packed_hashes, "benchmark_sha256": mapping["benchmark_sha256"],
        "windows_sha256": mapping["windows_sha256"], "coverage": coverage,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "map", "extract", "pack"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--method", choices=("kmeans", "vqvae"))
    args = parser.parse_args()
    args.benchmark = "regulatory"
    args.output = args.run / "data"
    args.benchmark_dir = args.output
    args.cadd_dir = Path.home() / "datasets/cadd"
    args.reference = Path.home() / "datasets/reference/hg38.fa"
    args.split_seed = 2357
    {"audit": audit, "map": map_rows, "extract": extract_loci, "pack": pack}[args.stage](args)
