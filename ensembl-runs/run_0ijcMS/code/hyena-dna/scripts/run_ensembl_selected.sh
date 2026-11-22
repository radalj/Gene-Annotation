#!/usr/bin/env bash
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=48:00:00

set -euo pipefail
run=$1
runner="$HYENA_DIR/scripts/run_cohn_hyena.sh"
lr=$(python3 - "$run" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
rates = ("6e-4", "3e-4")
def best(rate):
    history = json.loads((run / f"base_{rate}" / "history.json").read_text())
    return max(row["validation"]["accuracy"] for row in history)
print(max(rates, key=best))
PY
)
task=${SLURM_ARRAY_TASK_ID:?}
if (( task == 0 )); then
    output="$run/base_$lr"
else
    seed=$((2222 + (task - 1) % 3))
    extra=()
    if (( task <= 2 )); then
        seed=$((2222 + task))
        output="$run/base_${lr}_$seed"
    else
        group=$(((task - 3) / 3))
        seed=$((2222 + (task - 3) % 3))
        method=kmeans
        if (( group >= 2 )); then method=vqvae; fi
        mode=combined
        if (( group % 2 )); then mode=token_only; extra+=(--annotation-only); fi
        extra+=(--annotation "$method" --codebook-run "$run")
        output="$run/${method}_${mode}_$seed"
    fi
    bash "$runner" train --benchmark ensembl --seed "$seed" --lr "$lr" \
        --run-dir "$output" "${extra[@]}"
fi
exec bash "$runner" evaluate --benchmark ensembl --run-dir "$output"
