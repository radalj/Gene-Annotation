"""Plan and summarize Cohn CADD family ablations without changing the loci or splits."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from config import COHN_NUMERICAL_COLS


FAMILIES = {
    "phastcons": ("priPhCons", "mamPhCons", "verPhCons"),
    "phylop": ("priPhyloP", "mamPhyloP", "verPhyloP", "ZooPriPhyloP", "ZooVerPhyloP"),
    "gerp": ("GerpRS", "GerpRSpval", "GerpN", "GerpS"),
    "background_selection": ("bStatistic",),
    "zoonomia_constraint": ("ZooRoCC", "ZooUCE"),
}
METHODS = ("kmeans", "vqvae")
SEEDS = (2222, 2223, 2224)
METRICS = ("accuracy", "auroc", "auprc_average_precision", "f1")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def subset_design(columns, families, include_pairs):
    members = [name for family in families.values() for name in family]
    if sorted(members) != sorted(columns):
        raise ValueError("Families must partition the selected features")
    arms = {"full": columns}
    contrasts = [{"kind": "token_gain", "family": None, "feature": None,
                  "with": "full", "without": "dna"}]
    for family, names in families.items():
        drop = f"drop_{family}"
        arms[drop] = [name for name in columns if name not in names]
        contrasts.append({"kind": "family", "family": family, "feature": None,
                          "with": "full", "without": drop})
        for name in names:
            # For a singleton, restoring its only column is the full recipe.
            add = "full" if len(names) == 1 else f"restore_{name}"
            if add != "full":
                arms[add] = [col for col in columns if col not in names or col == name]
            contrasts.append({"kind": "column_restore", "family": family, "feature": name,
                              "with": add, "without": drop})

    interactions = []
    if include_pairs:
        for left, right in combinations(families, 2):
            drop = f"drop_{left}_and_{right}"
            removed = set(families[left]) | set(families[right])
            arms[drop] = [name for name in columns if name not in removed]
            contrasts.append({"kind": "family_pair", "family": f"{left} + {right}", "feature": None,
                              "with": "full", "without": drop})
            interactions.append({"left": left, "right": right, "drop_both": drop})
    return arms, contrasts, interactions


def plan(run, source, include_pairs=False):
    columns = list(COHN_NUMERICAL_COLS)
    data = (source / "data").resolve(strict=True)
    manifest = read(data / "manifest.json")
    mapping = read(data / "mapping.json")
    if (manifest["feature_profile"] != "cohn" or manifest["features"] != columns
            or manifest["mapping"] != mapping or mapping["split_seed"] != 2357):
        raise ValueError("Expected the verified 15-column Cohn source with split seed 2357")
    arms, contrasts, interactions = subset_design(columns, FAMILIES, include_pairs)

    for name in arms:
        folder = run / "arms" / name
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "data").symlink_to(data, target_is_directory=True)
    write(run / "plan.json", {"source": str(data), "families": FAMILIES, "arms": arms,
                             "contrasts": contrasts, "interactions": interactions, "seeds": SEEDS,
                             "loci_sha256": manifest["loci_sha256"],
                             "windows_sha256": mapping["windows_sha256"]})


def run_dir(run, method, arm, seed):
    return run / "hyena" / ("base_only" if arm == "dna" else method) / arm / f"seed_{seed}"


def validation(run, method, arm):
    directory = run_dir(run, method, arm, SEEDS[0])
    history = read(directory / "history.json")
    if len(history) != read(directory / "run_config.json")["epochs"]:
        raise ValueError(f"Incomplete training: {directory}")
    return max(history, key=lambda r: r["validation"]["accuracy"])["validation"]


def score_deltas(with_result, without_result):
    return {metric: 100 * (with_result[metric] - without_result[metric]) for metric in METRICS}


def csv_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def select(run):
    spec = read(run / "plan.json")
    rows, confirmation = [], {}
    for method in METHODS:
        scores = {arm: validation(run, method, arm) for arm in ["dna", *spec["arms"]]}
        effects = [dict(method=method, **contrast, **{
            f"delta_{metric}_pp": value for metric, value in
            score_deltas(scores[contrast["with"]], scores[contrast["without"]]).items()
        }) for contrast in spec["contrasts"]]
        rows.extend(effects)
        chosen = [effect for effect in effects if effect["kind"] != "column_restore"]
        for family in spec["families"]:
            choices = [effect for effect in effects
                       if effect["kind"] == "column_restore" and effect["family"] == family]
            chosen.append(max(choices, key=lambda r: abs(r["delta_accuracy_pp"])))
        arms = list(dict.fromkeys(a for c in chosen for a in (c["with"], c["without"]) if a != "dna"))
        confirmation[method] = {"arms": arms, "contrasts": chosen}
    csv_rows(run / "validation_effects.csv", rows)
    write(run / "confirmation.json", confirmation)


def summarize(run):
    confirmation = read(run / "confirmation.json")
    detail, aggregates = [], []
    for method, choice in confirmation.items():
        for contrast in choice["contrasts"]:
            fields = {k: contrast[k] for k in ("kind", "family", "feature", "with", "without")}
            effects = []
            for seed in SEEDS:
                results = [read(run_dir(run, method, contrast[key], seed) / "test_results.json")
                           for key in ("with", "without")]
                if results[0]["test_sha256"] != results[1]["test_sha256"]:
                    raise ValueError("Cannot pair results from different test splits")
                deltas = score_deltas(*results)
                effects.append(deltas)
                detail.append(dict(method=method, seed=seed, **fields, **{
                    **{f"with_{m}_pct": 100 * results[0][m] for m in METRICS},
                    **{f"without_{m}_pct": 100 * results[1][m] for m in METRICS},
                    **{f"delta_{m}_pp": deltas[m] for m in METRICS},
                }))
            aggregates.append(dict(method=method, **fields, n_seeds=len(effects), **{
                f"{stat}_{m}_pp": fn(e[m] for e in effects)
                for m in METRICS for stat, fn in (("mean", mean), ("seed_sd", stdev))
            }))
    csv_rows(run / "test_effects_by_seed.csv", detail)
    csv_rows(run / "test_effects.csv", aggregates)


def report_sweep(run, *, selection=None):
    """Refresh the exploratory reports from all evaluations saved so far."""
    spec = read(run / "plan.json")
    if selection is None:
        selection_path = run / "family_test_plan.json"
        if not selection_path.is_file():
            selection_path = run / "test_plan.json"
        selection = read(selection_path) if selection_path.is_file() else {
            "arms": {method: spec["arms"] for method in METHODS},
        }
    selected = selection["arms"]
    scores, rows = {}, []
    test_digest = spec.get("test_sha256")
    controls = {name: [] for name in selection.get("controls", spec.get("controls", ["dna"]))}
    for method in ("base_only", *METHODS):
        arms = controls if method == "base_only" else {arm: spec["arms"][arm] for arm in selected[method]}
        for arm, features in arms.items():
            for seed in SEEDS:
                p = run_dir(run, method, arm, seed) / "test_results.json"
                if not p.is_file():
                    continue
                result = read(p)
                if result["rows"] != spec.get("test_rows", 6948) or (test_digest and result["test_sha256"] != test_digest):
                    raise ValueError(f"Unexpected test split: {p}")
                test_digest = result["test_sha256"]
                scores[method, arm, seed] = result
                rows.append(dict(method=method, arm=arm, seed=seed, columns=" ".join(features),
                                 test_rows=result["rows"], best_epoch=result["best_epoch"],
                                 **{k: result[k] for k in METRICS}))

    def score(method, arm, seed):
        return scores.get(("base_only" if arm in controls else method, arm, seed))

    def collect(method, labels, coefficients):
        paired = []
        for seed in SEEDS:
            results = [(w, score(method, arm, seed)) for arm, w in coefficients.items()]
            if all(result is not None for _, result in results):
                paired.append({m: 100 * sum(w * result[m] for w, result in results) for m in METRICS})
        if not paired:
            return None
        return dict(method=method, **labels, n_seeds=len(paired), **{
            f"mean_{m}_pp": mean(p[m] for p in paired) for m in METRICS
        }, **{
            f"seed_sd_{m}_pp": stdev(p[m] for p in paired) if len(paired) > 1 else None
            for m in METRICS
        })

    effects, interactions = [], []
    for method in METHODS:
        for contrast in spec["contrasts"]:
            effect = collect(method, contrast, {contrast["with"]: 1, contrast["without"]: -1})
            if effect:
                effects.append(effect)
        for pair in spec["interactions"]:
            interaction = collect(method, pair, {"full": 1, f"drop_{pair['left']}": -1,
                                                 f"drop_{pair['right']}": -1, pair["drop_both"]: 1})
            if interaction:
                interactions.append(interaction)

    for name, records in (("subset_scores.csv", rows), ("subset_effects.csv", effects),
                          ("family_interactions.csv", interactions)):
        if records:
            csv_rows(run / name, records)
    planned = len(SEEDS) * (len(controls) + sum(map(len, selected.values())))
    write(run / "sweep_progress.json", {"saved_evaluations": len(rows), "planned_evaluations": planned,
                                       "complete": len(rows) == planned})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "arms", "features", "confirm-arms", "select", "summary", "report-sweep"))
    parser.add_argument("run", type=Path)
    parser.add_argument("value", nargs="?")
    parser.add_argument("--include-pairs", action="store_true")
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.run, Path(args.value), include_pairs=args.include_pairs)
    elif args.stage == "arms":
        print(*read(args.run / "plan.json")["arms"])
    elif args.stage == "features":
        print(*read(args.run / "plan.json")["arms"][args.value])
    elif args.stage == "confirm-arms":
        print(*read(args.run / "confirmation.json")[args.value]["arms"])
    elif args.stage == "select":
        select(args.run)
    elif args.stage == "report-sweep":
        report_sweep(args.run)
    else:
        summarize(args.run)


if __name__ == "__main__":
    main()
