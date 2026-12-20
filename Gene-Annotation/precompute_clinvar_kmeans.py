#!/usr/bin/env python3
"""Prepare reusable K-means codebooks and site codes for a ClinVar sweep."""

import argparse
import errno
import os
from pathlib import Path
import signal

import numpy as np

from clinvar_subset_sweep import (
    BASES,
    CODES,
    FEATURES,
    FIT_CAP,
    TOKEN_SEED,
    check_stop,
    encode_subset,
    request_stop,
    stratified_indices,
)
from cohn_ablation import read


def precompute(run, index, shards):
    plan = read(run / "plan.json")
    manifest = read(run / "data_manifest.json")
    if (plan["test_sha256"] != manifest["test_sha256"]
            or manifest["columns"] != list(FEATURES)
            or plan["tokenizer_seed"] != TOKEN_SEED
            or plan["tokenizer_fit_cap_per_reference_base"] != FIT_CAP):
        raise ValueError(f"Unexpected ClinVar tokenizer inputs in {run}")

    with np.load(run / "sites.npz", allow_pickle=False) as packed:
        sites = {name: packed[name] for name in (
            "features", "labels", "row_splits", "inverse", "covered", "site_ref")}
    train_rows = np.flatnonzero(sites["row_splits"] == 0)
    sample = stratified_indices(sites["labels"][train_rows], plan["train_example_cap"])
    with np.load(run / "sampled_rows.npz", allow_pickle=False) as saved:
        if not np.array_equal(sample, saved["train"]):
            raise ValueError("CPU and sweep tokenizer training rows differ")

    train_sites = np.zeros(len(sites["covered"]), dtype=bool)
    train_sites[sites["inverse"][train_rows[sample]]] = True
    rng = np.random.default_rng(TOKEN_SEED)
    fit_indices = []
    for base in BASES:
        eligible = np.flatnonzero(sites["covered"] & (sites["site_ref"] == base) & train_sites)
        if len(eligible) < CODES:
            raise ValueError(f"Only {len(eligible)} eligible training sites for reference {base}")
        fit_indices.append(rng.choice(eligible, min(len(eligible), FIT_CAP), replace=False))

    output = run / "codebooks" / "kmeans"
    output.mkdir(parents=True, exist_ok=True)
    staging = run / "cpu_tokenizer_staging"
    arms = [arm for arm in read(run / "test_plan.json")["arms"]["kmeans"] if arm != "shuffled"]
    for arm in arms[index::shards]:
        check_stop()
        destination = output / arm
        if destination.exists():
            print(f"Skipping {arm}: sweep cache already exists", flush=True)
            continue
        print(f"Preparing K-means/{arm}", flush=True)
        codes = encode_subset(staging, arm, "kmeans", plan["arms"][arm], sites, fit_indices)
        del codes
        candidate = staging / "codebooks" / "kmeans" / arm
        try:
            # Publish the entire cache at once. A sweep that started writing
            # its own nonempty directory keeps ownership of that cache.
            candidate.rename(destination)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            print(f"Skipping publish for {arm}: sweep worker already writing it", flush=True)
        else:
            print(f"Published K-means/{arm} for the GPU sweep", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("index must be between zero and shards - 1")
    signal.signal(signal.SIGUSR1, request_stop)
    precompute(args.run, args.index, args.shards)
