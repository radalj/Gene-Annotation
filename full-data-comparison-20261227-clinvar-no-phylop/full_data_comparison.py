"""Run the three primary conditions on uncapped, previously prepared splits."""
import argparse
import fcntl
import signal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import clinvar_subset_sweep as sweep
from cohn_ablation import read, run_dir, write
from prepare_cohn_cadd import sha256

METHODS = ("base_only", "kmeans", "vqvae")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(source, reference, output):
    plan = read(source / "plan.json")
    manifest = read(source / "data_manifest.json")
    sample = read(reference / "plan.json")
    lr = read(reference / "selected_lr.json")
    require(plan["train_example_cap"] == plan["validation_example_cap"] == 0, "Capped split")
    require(sha256(source / "data_manifest.json") == plan["site_manifest_sha256"], "Manifest changed")
    for key in ("seeds", "dna_checkpoint_sha256", "test_sha256", "test_rows", "families"):
        require(plan[key] == sample[key], f"Mismatch in {key}")
    require(plan["arms"]["full"] == sample["arms"]["full"], "Feature mismatch")
    require(plan["seeds"] == list(sweep.SEEDS), "Seed mismatch")
    require(lr["learning_rate"] == max(map(float, lr["validation"]),
            key=lambda rate: lr["validation"][str(rate)]["mean_ap"]), "Invalid selected rate")
    require(manifest["splits"]["test"] == plan["test_rows"], "Wrong test size")
    require(sha256(Path(plan["dna_checkpoint"])) == plan["dna_checkpoint_sha256"], "Wrong checkpoint")
    plan.update(arms={"full": plan["arms"]["full"]}, controls=["dna"], interactions=[],
                contrasts=[c for c in plan["contrasts"] if c["kind"] == "token_gain"],
                source=str(source), rate_source=str(reference), learning_rate=lr["learning_rate"])
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("plan.json", plan), ("data_manifest.json", manifest),
                       ("test_plan.json", {"controls": ["dna"], "arms": {m: ["full"] for m in METHODS[1:]}}),
                       ("checkpoint_policy.json", {"optimizer_steps": 100})):
        path = output / name
        if path.exists():
            require(read(path) == data, f"Changed {path}")
        else:
            write(path, data)
    print(plan["dataset"], manifest["splits"], lr["learning_rate"], flush=True)


def inputs(plan, manifest, encode):
    source = Path(plan["source"])
    checkpoint = Path(plan["dna_checkpoint"])
    if plan["dataset"] == "screen":
        import sequence_cadd_sweep as sequence

        def array(name):
            return np.load(source / "arrays" / f"{name}.npy", mmap_mode="r")

        ids, labels = array("split"), array("labels")
        dna, offsets = array("dna"), array("offsets")
        splits = [sequence.WindowSplit(dna, offsets, labels[ids == i], np.flatnonzero(ids == i))
                  for i in range(3)]
        sites = {"site_ref": array("site_ref")}
        if encode:
            sites.update(features=array("features"), site_split=array("site_split"),
                         covered=np.ones(len(sites["site_ref"]), dtype=bool))
        model = ("screen", checkpoint)
        functions = dict(factory=sequence.build_sequence_model, measure=sequence.metrics)
    else:
        with np.load(source / "sites.npz", allow_pickle=False) as packed:
            keys = ["row_splits", "labels", "inverse", "covered"]
            if encode:
                keys.extend(["site_ref", "features"])
            sites = {name: packed[name] for name in keys}
        ids = sites["row_splits"]
        data = checkpoint.parent / "data"
        splits = [sweep.VariantSplit(data / f"{name}_tokens.npy", sites["labels"][ids == i], 0)
                  for i, name in enumerate(("train", "val", "test"))]
        for name, split in zip(("train", "val", "test"), splits):
            require(np.array_equal(split.labels, np.load(data / f"{name}_labels.npy")), "Label order changed")
        model = None if encode else torch.load(checkpoint, map_location="cpu", weights_only=True)
        functions = {}
    sizes = manifest["splits"]
    require([len(s.indices) for s in splits] == [sizes["train"], sizes.get("val", sizes.get("validation")),
                                                sizes["test"]], "Unexpected split sizes")
    return sites, splits, model, functions


def tokenize(output, plan, sites, method):
    if plan["dataset"] == "screen":
        training = sites["site_split"] == 0
    else:
        training = np.zeros(len(sites["covered"]), dtype=bool)
        training[sites["inverse"][sites["row_splits"] == 0]] = True
    rng = np.random.default_rng(plan["tokenizer_seed"])
    fits = []
    for base in sweep.BASES:
        eligible = np.flatnonzero(training & sites["covered"] & (sites["site_ref"] == base))
        require(len(eligible) >= sweep.CODES, "Too few training sites")
        fits.append(rng.choice(eligible, min(len(eligible), plan["tokenizer_fit_cap_per_reference_base"]),
                               replace=False))
    columns = plan["arms"]["full"]
    codes = sweep.encode_subset(output, "full", method, columns, sites, fits,
                                plan.get("feature_columns", columns))
    require(len(codes) == len(training), "Invalid site count")
    print("Encoded", method, len(codes), "sites", flush=True)


def worker(output, task, encode):
    plan = read(output / "plan.json")
    manifest = read(output / "data_manifest.json")
    if not (encode and task == 0):
        require(torch.cuda.is_available(), "GPU unavailable")
    signal.signal(signal.SIGUSR1, sweep.request_stop)
    torch.set_float32_matmul_precision("high")
    sites, splits, model, functions = inputs(plan, manifest, encode)
    if encode:
        tokenize(output, plan, sites, METHODS[task + 1])
        return
    method, seed = METHODS[task // 3], plan["seeds"][task % 3]
    arm = "dna" if method == "base_only" else "full"
    target = run_dir(output, method, arm, seed)
    if method == "base_only":
        count = len(sites["site_ref"] if plan["dataset"] == "screen" else sites["covered"])
        codes = np.zeros(count, dtype=np.int16)
    else:
        codes = np.load(output / "codebooks" / method / "full" / "site_codes.npy", mmap_mode="r")
    if plan["dataset"] == "screen":
        split_codes = [np.r_[np.int16(0), codes]] * 3
    else:
        rows = codes[sites["inverse"]]
        split_codes = [rows[sites["row_splits"] == i] for i in range(3)]
    args = SimpleNamespace(run=output, epochs=plan["epochs"], batch_size=plan["batch_size"],
                           **plan["optimization"])
    sweep.train_variant(target, seed, model, splits, split_codes, args, plan["learning_rate"], **functions)
    sweep.score_test(target, seed, model, splits[2], split_codes[2], args, plan["test_sha256"], **functions)
    with sweep.sweep_lock(output):
        sweep.report_sweep(output)
    print("Published", method, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("prepare", "encode", "train"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.source, args.reference, args.output)
    else:
        with (args.output / f"{args.stage}_{args.task}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            worker(args.output, args.task, args.stage == "encode")
