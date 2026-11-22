#!/usr/bin/env bash
set -eo pipefail
source /etc/profile
module load python/3.12.9
set -u
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
stage=$1
run=$2
benchmark=$3
method=${4:-}
export PYTHONPATH="$run/code"
python="$HOME/vqvae-gpu/bin/python"
cd "$run/code"
case "$stage" in
project)
    exec "$python" project_cadd_profile.py "$5" "$run" "$benchmark" ;;
fit)
    if [[ "$method" == vqvae ]]; then module load cuda/12.8; fi
    args=()
    if [[ "$benchmark" == regulatory ]]; then args=(--max-fit-per-base 1000000); fi
    exec "$python" cohn_codebooks.py train "$method" --benchmark "$benchmark" --run-dir "$run" "${args[@]}" ;;
generate)
    if [[ "$method" == vqvae ]]; then module load cuda/12.8; fi
    "$python" cohn_codebooks.py generate "$method" --benchmark "$benchmark" --run-dir "$run"
    if [[ "$benchmark" == regulatory ]]; then
        "$python" prepare_regulatory_cadd.py pack --run "$run" --method "$method"
    fi ;;
train)
    module load cuda/12.8
    if [[ "$benchmark" == regulatory ]]; then
        rates=(1e-4 3e-4 6e-4)
        exec "$python" train_human_regulatory.py train "$run" --annotation "$method" --rate "${rates[${SLURM_ARRAY_TASK_ID:?}]}"
    else
        rates=(3e-4 6e-4)
        rate=${rates[${SLURM_ARRAY_TASK_ID:?}]}
        exec "$python" train_cohn_hyena.py train --data-dir "$HOME/datasets/hyenadna-cohn" --run-dir "$run/hyena/$method/$rate" --annotation "$method" --codebook-run "$run" --lr "$rate"
    fi ;;
test)
    module load cuda/12.8
    if [[ "$benchmark" == regulatory ]]; then
        exec "$python" train_human_regulatory.py evaluate "$run" --annotation "$method"
    else
        rate=$("$python" -c 'import json,sys; from pathlib import Path; root=Path(sys.argv[1]); rates=("3e-4","6e-4"); print(max(rates,key=lambda r:max(e["validation"]["accuracy"] for e in json.loads((root/r/"history.json").read_text()))))' "$run/hyena/$method")
        exec "$python" train_cohn_hyena.py evaluate --data-dir "$HOME/datasets/hyenadna-cohn" --run-dir "$run/hyena/$method/$rate"
    fi ;;
esac
