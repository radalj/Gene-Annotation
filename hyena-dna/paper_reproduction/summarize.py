"""Summarize completed upstream sweeps without calling their scores independent tests."""
import argparse
import json
from pathlib import Path


def summarize(run, benchmark):
    candidates = json.loads((run / "code/candidates.json").read_text())
    rows = []
    for candidate in candidates:
        folder = run / benchmark / candidate["name"]
        path = folder / "result.json"
        row = dict(candidate)
        row["status"] = "complete" if path.exists() else "missing_or_failed"
        if path.exists():
            row.update(json.loads(path.read_text()))
        rows.append(row)
    complete = [row for row in rows if row["status"] == "complete"]
    best = max(complete, key=lambda row: row["best_official_test_accuracy_monitored_as_validation"]) if complete else None
    report = {
        "benchmark": benchmark, "paper_top1_accuracy": {"cohn": 0.742, "ensembl": 0.892}[benchmark],
        "protocol": "upstream official-test-as-validation", "independent_test_score": False,
        "upstream_commit": "d553021b483b82980aa4b868b37ec2d4332e198a",
        "exact_paper_winning_hyperparameters_available": False,
        "sweep": "12 predeclared candidates covering published axes, not the authors' undisclosed search grid",
        "completed": len(complete), "planned": len(rows), "best": best, "runs": rows,
    }
    (run / benchmark / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if len(complete) != len(rows):
        raise SystemExit("Sweep incomplete: inspect Slurm logs before reporting a final result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("benchmark", choices=["cohn", "ensembl"])
    args = parser.parse_args()
    summarize(args.run, args.benchmark)
