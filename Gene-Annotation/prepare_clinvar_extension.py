#!/usr/bin/env python3
"""Prepare a ClinVar extension that reuses completed family sweeps."""

import argparse
import copy
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from clinvar_subset_sweep import METHODS, SEEDS, build_plan, prune_extension_plan, run_dir
from cohn_ablation import read, report_sweep, write


def link_tree(source, target):
    """Hard-link immutable parent results and fall back to a local copy."""
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        destination = target / relative
        if item.is_dir() and not item.is_symlink():
            destination.mkdir(parents=True, exist_ok=True)
        elif item.is_symlink():
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists() and not destination.is_symlink():
                destination.symlink_to(os.readlink(item))
        elif item.is_file() and not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item, destination)
            except OSError:
                shutil.copy2(item, destination)


def prepare_extension(source, run):
    source, run = Path(source).resolve(), Path(run).resolve()
    if source == run or source in run.parents:
        raise ValueError("The extension must have a separate run directory")
    source_plan = read(source / "plan.json")
    manifest = read(source / "data_manifest.json")
    source_progress = read(source / "sweep_progress.json")
    if (source_plan["dataset"] != "ClinVar GRCh38 2026-10-04"
            or manifest["splits"].get("test") != 143_761
            or source_plan["train_example_cap"] != 100_000
            or source_plan["validation_example_cap"] != 16_000
            or manifest["test_sha256"] != source_plan["test_sha256"]
            or source_progress != {"saved_evaluations": 42, "planned_evaluations": 42, "complete": True}
            or source_plan["epochs"] != 8
            or source_plan["optimization"]["min_epochs"] != 8
            or source_plan["seeds"] != list(SEEDS)
            or source_plan.get("pilot_seeds") != [SEEDS[0]]):
        raise ValueError("The source is not the completed December ClinVar family-removal sweep")

    original_family_plan = read(source / "family_test_plan.json")
    expected_old = ["full", *(f"drop_{family}" for family in source_plan["families"])]
    if (original_family_plan["controls"]
            or any(original_family_plan["arms"][method] != expected_old for method in METHODS)):
        raise ValueError("The parent sweep does not match the expected full plus family-removal design")
    for method in METHODS:
        for arm in expected_old:
            for seed in SEEDS:
                directory = run_dir(source, method, arm, seed)
                result = read(directory / "test_results.json")
                if result["test_sha256"] != source_plan["test_sha256"] or result["rows"] != source_plan["test_rows"]:
                    raise ValueError(f"Unexpected held-out split at {directory}")
                for filename in ("validation.json", "test_predictions.npz"):
                    if not (directory / filename).is_file():
                        raise ValueError(f"Missing reusable result file {directory / filename}")

    run.mkdir(parents=True, exist_ok=True)
    for name in ("sites.npz", "sampled_rows.npz"):
        source_file = source / name
        if source_file.exists():
            target = run / name
            if not target.exists():
                target.symlink_to(source_file)
    for name in ("data_manifest.json", "selected_lr.json", "checkpoint_policy.json"):
        shutil.copy2(source / name, run / name)
    link_tree(source / "lr_pilot", run / "lr_pilot")
    link_tree(source / "codebooks", run / "codebooks")
    link_tree(source / "hyena", run / "hyena")

    settings = SimpleNamespace(
        train_rows=source_plan["train_example_cap"],
        val_rows=source_plan["validation_example_cap"],
        epochs=source_plan["epochs"],
        batch_size=source_plan["batch_size"],
        pilot_seeds=len(source_plan.get("pilot_seeds", SEEDS)),
        scope="extension",
        **source_plan["optimization"],
    )
    plan = build_plan(run, manifest, Path(source_plan["dna_checkpoint"]), settings)
    expected_plan = prune_extension_plan(copy.deepcopy(source_plan))
    if plan != expected_plan:
        raise ValueError("Extension plan settings differ from the verified ClinVar source")

    selected = [*expected_old, "shuffled"]
    selected.extend(f"only_{family}" for family in source_plan["families"])
    columns = [column for group in source_plan["families"].values() for column in group]
    selected.extend(f"drop_column_{column}" for column in columns)
    selected.extend(f"restore_{column}" for column in columns)
    if any(arm not in plan["arms"] for arm in selected) or any("_and_" in arm for arm in selected):
        raise ValueError("The extension contains a missing arm or a two-family removal")
    selection = {
        "arms": {method: selected for method in METHODS},
        "controls": list(plan["controls"]),
        "selection": "Reuse completed ClinVar full/family-removal fits; add controls, family-alone, shuffled, and single-column tests; omit all two-family removals",
    }
    write(run / "test_plan.json", selection)
    write(run / "extension_source.json", {
        "source": str(source), "test_sha256": plan["test_sha256"],
        "reused_evaluations": 42, "new_evaluations": 312,
        "total_evaluations": 354, "two_family_removals": False,
        "new_tests": ["dna", "coverage", "shuffled", "family_alone", "column_removal", "column_restore"],
    })
    report_sweep(run, selection=selection)
    expected_progress = {"saved_evaluations": 42, "planned_evaluations": 354, "complete": False}
    if read(run / "sweep_progress.json") != expected_progress:
        raise RuntimeError("Imported ClinVar scores did not match the extension plan")
    print("Imported 42 completed evaluations; 312 new evaluations remain; two-family removals excluded.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    prepare_extension(args.source, args.run)
