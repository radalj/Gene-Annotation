"""Generate full-data VQ-VAE tokens in independent reference-base shards."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import signal

import numpy as np
import torch

import clinvar_subset_sweep as sweep
from cohn_ablation import read, write


def load_sites(plan):
    source = Path(plan["source"])
    if plan["dataset"] == "screen":
        def array(name):
            return np.load(source / "arrays" / f"{name}.npy", mmap_mode="r")
        refs = array("site_ref")
        return dict(site_ref=refs, features=array("features"),
                    covered=np.ones(len(refs), dtype=bool), site_split=array("site_split"))
    with np.load(source / "sites.npz", allow_pickle=False) as packed:
        return {key: packed[key] for key in ("site_ref", "features", "covered", "inverse", "row_splits")}


def shard(run, index):
    plan = read(run / "plan.json")
    sites = load_sites(plan)
    bases = sweep.BASES
    ref = bases[index]
    if plan["dataset"] == "screen":
        training = sites["site_split"] == 0
    else:
        training = np.zeros(len(sites["covered"]), dtype=bool)
        training[sites["inverse"][sites["row_splits"] == 0]] = True
    rng = np.random.default_rng(plan["tokenizer_seed"])
    fit = None
    # Draw in the same order as the original sequential tokenizer.
    for base in bases:
        eligible = np.flatnonzero(training & sites["covered"] & (sites["site_ref"] == base))
        if len(eligible) < sweep.CODES:
            raise ValueError(f"Too few training sites for {base}")
        indices = rng.choice(eligible, min(len(eligible), plan["tokenizer_fit_cap_per_reference_base"]),
                             replace=False)
        if base == ref:
            fit = indices
    del training, eligible, indices
    sites["covered"] = sites["covered"] & (sites["site_ref"] == ref)
    sweep.BASES = ref
    sweep.DEVICE = "cpu"
    columns = plan["arms"]["full"]
    sweep.encode_subset(run / "vqvae_cpu_shards" / ref, "full", "vqvae", columns, sites, [fit],
                        plan.get("feature_columns", columns))
    print(f"Completed CPU shard {ref}", flush=True)


def combine(run):
    plan = read(run / "plan.json")
    sites = load_sites(plan)
    refs, covered = sites["site_ref"], sites["covered"]
    target = run / "codebooks" / "vqvae" / "full"
    target.mkdir(parents=True, exist_ok=True)
    destination = target / "site_codes.npy"
    if destination.exists():
        raise ValueError("Combined codes already exist")
    shards, manifests = [], []
    for ref in sweep.BASES:
        folder = run / "vqvae_cpu_shards" / ref / "codebooks" / "vqvae" / "full"
        shards.append(np.load(folder / "site_codes.npy", mmap_mode="r"))
        manifests.append(read(folder / "manifest.json"))
        if shards[-1].shape != refs.shape or shards[-1].dtype != np.int16:
            raise ValueError(f"Invalid shard {ref}")
    pending = target / "site_codes.cpu_pending.npy"
    out = np.lib.format.open_memmap(pending, mode="w+", dtype=np.int16, shape=refs.shape)
    for start in range(0, len(refs), 65536):
        stop = min(start + 65536, len(refs))
        result = np.zeros(stop - start, dtype=np.int16)
        for i, ref in enumerate(sweep.BASES):
            codes = shards[i][start:stop]
            selected = codes > 0
            expected = covered[start:stop] & (refs[start:stop] == ref)
            if not np.array_equal(selected, expected) or np.any(codes[selected] > sweep.CODES):
                raise ValueError(f"Invalid coverage or IDs for {ref} at {start}")
            result[selected] = codes[selected] + i * sweep.CODES
        out[start:stop] = result
    out.flush()
    del out
    for ref in sweep.BASES:
        folder = run / "vqvae_cpu_shards" / ref / "codebooks" / "vqvae" / "full"
        for extension in ("pt", "joblib"):
            shutil.copy2(folder / f"{ref}.{extension}", target / f"{ref}.{extension}")
    write(target / "manifest.json", dict(features=plan["arms"]["full"], tokenizer_seed=sweep.TOKEN_SEED,
          fit_counts=[m["fit_counts"][0] for m in manifests], method="vqvae"))
    pending.replace(destination)
    print(f"Published {len(refs)} VQ-VAE site codes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("stage", choices=("shard", "combine"))
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, sweep.request_stop)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    with (args.run / f"vqvae_cpu_{args.stage}_{args.index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "shard":
            if args.index not in range(4):
                raise ValueError("Invalid shard index")
            shard(args.run, args.index)
        else:
            combine(args.run)
