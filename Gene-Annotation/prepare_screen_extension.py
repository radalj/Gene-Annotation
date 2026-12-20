#!/usr/bin/env python3
"""Seed the broader SCREEN plan from a finished December family sweep."""

import argparse
import hashlib
import shutil
from pathlib import Path

from cohn_ablation import METHODS, SEEDS, read, report_sweep, run_dir, write


def copy_tree(source, target):
    shutil.copytree(source, target, dirs_exist_ok=True)


def prepare_extension(source, run):
    if source.resolve() == run.resolve():
        raise ValueError("The extension needs its own run directory")

    plan = read(source / "plan.json")
    manifest_path = source / "data_manifest.json"
    manifest = read(manifest_path)
    with manifest_path.open("rb") as stream:
        manifest_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        plan["dataset"] != "screen"
        or manifest["splits"] != {"train": 150_000, "validation": 16_000, "test": 97_951}
        or manifest["test_sha256"] != plan["test_sha256"]
        or plan["site_manifest_sha256"] != manifest_hash
        or plan["epochs"] != 8
        or plan["optimization"]["min_epochs"] != 8
        or plan["seeds"] != list(SEEDS)
        or plan["pilot_seeds"] != [SEEDS[0]]
    ):
        raise ValueError("The source run does not match the December SCREEN recipe")
    progress = read(source / "sweep_progress.json")
    if progress != {"saved_evaluations": 36, "planned_evaluations": 36, "complete": True}:
        raise ValueError("The source family sweep must finish all 36 evaluations")
    original = read(source / "family_test_plan.json")
    expected_arms = {"full", *(f"drop_{family}" for family in plan["families"])}
    if original["controls"] or any(set(original["arms"][method]) != expected_arms for method in METHODS):
        raise ValueError("The source family plan does not match the complete plan")

    for method in METHODS:
        for arm in expected_arms:
            for seed in SEEDS:
                directory = run_dir(source, method, arm, seed)
                result = read(directory / "test_results.json")
                if result["test_sha256"] != plan["test_sha256"] or result["rows"] != plan["test_rows"]:
                    raise ValueError(f"Unexpected test split for {directory}")
                for name in ("validation.json", "test_predictions.npz"):
                    if not (directory / name).is_file():
                        raise ValueError(f"Missing reusable evaluation artifact: {directory / name}")

    arrays = run / "arrays"
    source_arrays = (source / "arrays").resolve()
    if not (source_arrays / "source_rows.npy").is_file():
        raise ValueError("The source is missing the sampled row index")
    if arrays.is_symlink() and arrays.resolve() == source_arrays:
        pass
    elif not arrays.exists() and not arrays.is_symlink():
        arrays.symlink_to(source_arrays, target_is_directory=True)
    else:
        raise ValueError(f"Unexpected array path: {arrays}")

    for name in ("data_manifest.json", "plan.json", "test_plan.json", "selected_lr.json", "checkpoint_policy.json"):
        shutil.copy2(source / name, run / name)
    for directory in ("lr_pilot", "codebooks", "hyena"):
        copy_tree(source / directory, run / directory)
    write(run / "extension_source.json", dict(
        source=str(source), carried_evaluations=36, test_sha256=plan["test_sha256"],
        new_evaluations=258, total_evaluations=294))
    report_sweep(run)
    expected = {"saved_evaluations": 36, "planned_evaluations": 294, "complete": False}
    if read(run / "sweep_progress.json") != expected:
        raise RuntimeError("The extension did not import the expected 36 of 294 evaluations")
    print("Reused 36 evaluations. 258 remain in the complete SCREEN plan.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    prepare_extension(args.source, args.run)
