"""Extract one allele-consistent CADD annotation vector per ClinVar center site."""

import hashlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_from_disk

from cohn_ablation import read, write
from prepare_cohn_cadd import overlapping_groups, sha256


SPLITS = ("train", "val", "test")
BASES = "ACGT"
FEATURE_FAMILIES = {
    "phastcons": ("priPhCons", "mamPhCons", "verPhCons"),
    "phylop": ("priPhyloP", "mamPhyloP", "verPhyloP", "ZooPriPhyloP", "ZooVerPhyloP"),
    "gerp": ("GerpRS", "GerpRSpval", "GerpN", "GerpS"),
    "other_constraint": ("bStatistic", "ZooRoCC", "ZooUCE"),
    "mirna": ("targetScan", "mirSVR-Score", "mirSVR-E", "mirSVR-Aln"),
    "transcript_distance": ("Dst2Splice", "minDistTSS", "minDistTSE"),
}
FEATURES = tuple(column for columns in FEATURE_FAMILIES.values() for column in columns)


def dna_ids(bases, stride):
    codes = pd.Series(bases).map({base: 3 + i * stride for i, base in enumerate(BASES)})
    if codes.isna().any():
        raise ValueError("ClinVar center allele is not A/C/G/T")
    return codes.to_numpy(dtype=np.uint16)


def read_centers(dna_run):
    cache = dna_run / "data"
    manifest = read(cache / "manifest.json")
    genome = read(dna_run / "genome_manifest.json")["settings"]
    if (manifest["token_mode"] != "base_only" or genome["token_mode"] != "base_only"
            or genome["tokens"] or not genome["excluded_clinvar_val_test_intervals"]):
        raise ValueError("Expected the DNA-only cache with held-out ClinVar intervals excluded")
    dataset = load_from_disk(manifest["dataset_dir"])
    frame_parts = []
    for split_index, name in enumerate(SPLITS):
        frame = dataset[name].select_columns(["chromosome", "position", "ref", "alt", "label"]).to_pandas()
        ids = np.load(cache / f"{name}_tokens.npy", mmap_mode="r")
        stride = manifest["clusters_per_base"] + 1
        center = manifest["window"] // 2
        info = manifest["splits"][name]
        labels = np.load(cache / f"{name}_labels.npy")
        if (ids.shape != (len(frame), 2, manifest["window"]) or info["rows"] != len(frame)
                or not np.array_equal(info["source_rows"], np.arange(len(frame)))
                or not np.array_equal(frame["label"], labels)
                or not np.array_equal(ids[:, 0, center], dna_ids(frame["ref"], stride))
                or not np.array_equal(ids[:, 1, center], dna_ids(frame["alt"], stride))):
            raise ValueError(f"Cached DNA tensors and dataset row order disagree for {name}")
        frame["chromosome"] = "chr" + frame["chromosome"].astype(str).str.removeprefix("chr")
        frame["split"] = split_index
        frame_parts.append(frame)
    rows = pd.concat(frame_parts, ignore_index=True)
    # The prepared benchmark uses whole 1-Mb blocks, including at window boundaries.
    start = rows["position"] - 1 - manifest["window"] // 2
    block = start // 1048576
    if (np.any(start < 0) or np.any(block != (start + manifest["window"] - 1) // 1048576)
            or rows.groupby([rows["chromosome"], block])["split"].nunique().max() != 1):
        raise ValueError("ClinVar windows cross block or split boundaries")
    return rows


def scan_chromosome(shards, targets, refs):
    low = np.full((len(targets), len(FEATURES)), np.inf, dtype=np.float32)
    high = np.full_like(low, -np.inf)
    observed = np.zeros(len(targets), dtype=np.int32)
    available = np.zeros(low.shape, dtype=np.int32)
    ref_conflict = np.zeros(len(targets), dtype=bool)
    for shard in shards:
        pf = pq.ParquetFile(shard)
        groups = overlapping_groups(pf, targets)
        for batch in pf.iter_batches(batch_size=262144, row_groups=groups,
                                    columns=["Pos", "Ref", *FEATURES]):
            pos = batch["Pos"].to_numpy()
            offset = np.searchsorted(targets, pos)
            indices = np.flatnonzero(offset < len(targets))
            indices = indices[pos[indices] == targets[offset[indices]]]
            if not len(indices):
                continue
            at = offset[indices]
            selected = batch.take(pa.array(indices))
            match_refs = np.asarray(selected["Ref"].to_pylist(), dtype="U1") == refs[at]
            if not match_refs.all():
                ref_conflict[at[~match_refs]] = True
            values = np.column_stack([selected[c].to_numpy(zero_copy_only=False) for c in FEATURES])
            finite = np.isfinite(values)
            np.add.at(observed, at, 1)
            np.add.at(available, at, finite)
            np.minimum.at(low, at, np.where(finite, values, np.inf))
            np.maximum.at(high, at, np.where(finite, values, -np.inf))
    same = (available == observed[:, None]) & (available > 0) & (low == high) & ~ref_conflict[:, None]
    return np.where(same, low, np.nan), int(ref_conflict.sum())


def prepare_sites(run, dna_run, cadd_dir):
    output = run / "sites.npz"
    if output.is_file() and (run / "data_manifest.json").is_file():
        with np.load(output, allow_pickle=False) as saved:
            if {"site_chrom", "site_pos"} <= set(saved.files):
                return
    rows = read_centers(dna_run)
    keys = ["chromosome", "position", "ref"]
    sites = rows[keys + ["split"]].drop_duplicates()
    if sites.duplicated(subset=keys[:2]).any():
        raise ValueError("Multiple reference alleles or splits for one ClinVar site")
    sites = sites.sort_values(keys).reset_index(drop=True)
    site_map = pd.Series(sites.index, index=pd.MultiIndex.from_frame(sites[keys]))
    inverse = site_map.loc[pd.MultiIndex.from_frame(rows[keys])].to_numpy()
    features = np.full((len(sites), len(FEATURES)), np.nan, dtype=np.float32)
    files = sorted(cadd_dir.glob("chr*_*.parquet"))
    if not files:
        raise ValueError(f"No unprojected CADD shards in {cadd_dir}")
    mismatches = {}
    for chrom, group in sites.groupby("chromosome", sort=False):
        shards = [p for p in files if p.stem.split("_", 1)[0] == chrom]
        if shards:
            features[group.index], mismatches[chrom] = scan_chromosome(
                shards, group["position"].to_numpy(), group["ref"].to_numpy())
        print(f"{chrom}: {np.isfinite(features[group.index]).any(axis=1).sum()}/{len(group)} sites covered", flush=True)
    covered = np.isfinite(features).any(axis=1)
    if min(np.count_nonzero(covered & (sites["split"] == 0) & (sites["ref"] == ref))
           for ref in BASES) < 256:
        raise ValueError("Too few covered training sites for a reference-base codebook")
    temporary = run / "sites.tmp.npz"
    np.savez(temporary, features=features, inverse=inverse, covered=covered,
             site_split=sites["split"].to_numpy(), site_ref=sites["ref"].to_numpy(dtype="U1"),
             site_chrom=sites["chromosome"].to_numpy(dtype="U5"),
             site_pos=sites["position"].to_numpy(dtype=np.int64),
             labels=rows["label"].to_numpy(dtype=np.int64),
             row_splits=rows["split"].to_numpy())
    temporary.replace(output)
    test = rows.loc[rows["split"] == 2, keys + ["alt", "label"]]
    # This fingerprint is tied to the benchmark row identities and order.
    digest = hashlib.sha256(pd.util.hash_pandas_object(test, index=False).to_numpy().tobytes()).hexdigest()
    write(run / "data_manifest.json", {
        "dna_cache_manifest_sha256": sha256(dna_run / "data" / "manifest.json"),
        "cadd_directory": str(cadd_dir), "columns": FEATURES, "test_sha256": digest,
        "splits": {name: int((rows["split"] == i).sum()) for i, name in enumerate(SPLITS)},
        "site_coverage": {name: float(covered[sites["split"] == i].mean()) for i, name in enumerate(SPLITS)},
        "covered_values_per_column": dict(zip(FEATURES, np.isfinite(features).sum(axis=0).tolist())),
        "sites_masked_for_reference_disagreement": mismatches,
        "agreement": "same finite value across all matching reference-site rows",
        "source_limit": "Site-level Parquets omit Alt and contain some upstream standardized fields.",
    })
