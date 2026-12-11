#!/usr/bin/env bash
set -euo pipefail

stage=${1:?Specify the ablation stage}
run=${2:?Specify an absolute run directory}
method=${3:-}
code="$run/code"
export HYENA_DIR="$code/hyena-dna"
export COHN_DATA_DIR="${COHN_DATA_DIR:-$HOME/datasets/hyenadna-cohn}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"
ablation="$code/Gene-Annotation/cohn_ablation.py"

if type module >/dev/null 2>&1; then
    module load python/3.12.9
fi

if [[ "$stage" == select || "$stage" == summary ]]; then
    exec "$python" "$ablation" "$stage" "$run"
fi

task=${COHN_ABLATION_SLOT:-${SLURM_ARRAY_TASK_ID:?}}
if [[ -z ${COHN_ABLATION_SLOT:-} && "$stage" =~ ^(tokenize|screen|confirm)$ ]]; then
    if [[ "$stage" == confirm ]]; then
        read -r -a batch <<< "$("$python" "$ablation" confirm-arms "$run" "$method")"
        total=$((${#batch[@]} * 3))
    else
        read -r -a batch <<< "$("$python" "$ablation" arms "$run")"
        total=${#batch[@]}
    fi
    # The two-worker arrays distribute arms over two jobs. An earlier submitted
    # array still assigns one arm to each task.
    if [[ ${SLURM_ARRAY_TASK_COUNT:-1} == 2 ]]; then
        for ((slot = task; slot < total; slot += 2)); do
            COHN_ABLATION_SLOT=$slot bash "$HYENA_DIR/scripts/run_cohn_ablation.sh" "$stage" "$run" "$method"
        done
        exit 0
    fi
fi
if [[ "$stage" == tokenize || "$stage" == screen ]]; then
    read -r -a arms <<< "$("$python" "$ablation" arms "$run")"
    arm=${arms[$task]}
fi
if [[ "$stage" == tokenize ]]; then
    if [[ "$method" == vqvae ]] && type module >/dev/null 2>&1; then
        module load cuda/12.8
    fi
    read -r -a features <<< "$("$python" "$ablation" features "$run" "$arm")"
    codebooks="$code/Gene-Annotation/cohn_codebooks.py"
    book_run="$run/arms/$arm"
    "$python" "$codebooks" train "$method" --benchmark cohn --run-dir "$book_run" \
        --seed 42 --max-fit-per-base 1000000 --features "${features[@]}"
    exec "$python" "$codebooks" generate "$method" --benchmark cohn --run-dir "$book_run" \
        --features "${features[@]}"
fi

runner="$HYENA_DIR/scripts/run_cohn_hyena.sh"
case "$stage" in
    screen) seed=2222 ;;
    confirm)
        read -r -a arms <<< "$("$python" "$ablation" confirm-arms "$run" "$method")"
        arm=${arms[$((task / 3))]}
        seed=$((2222 + task % 3)) ;;
    dna-train|dna-test)
        method=base_only
        arm=dna
        seed=$((2222 + task)) ;;
    *) printf 'Unknown stage %s\n' "$stage" >&2; exit 2 ;;
esac

output="$run/hyena/$method/$arm/seed_$seed"
extra=()
if [[ "$method" != base_only ]]; then
    extra+=(--annotation "$method" --codebook-run "$run/arms/$arm")
fi
if [[ "$stage" == screen || "$stage" == dna-train || ( "$stage" == confirm && "$seed" != 2222 ) ]]; then
    bash "$runner" train --benchmark cohn --seed "$seed" --split-seed 2357 \
        --lr 6e-4 --batch-size 128 --epochs 100 --run-dir "$output" "${extra[@]}"
fi
if [[ "$stage" == confirm || "$stage" == dna-test ]]; then
    exec bash "$runner" evaluate --benchmark cohn --run-dir "$output"
fi
