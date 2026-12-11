#!/usr/bin/env bash
#SBATCH --job-name=cohn_subsets
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=4-00:00:00
#SBATCH --exclude=cn04,cn05,cn06,cn11,gpu01

set -euo pipefail
run=${1:?Specify the absolute sweep run directory}
source_run=${2:?Specify the corrected 15-column Cohn run directory}
code="$run/code"
export HYENA_DIR="$code/hyena-dna"
export COHN_DATA_DIR="${COHN_DATA_DIR:-$HOME/datasets/hyenadna-cohn}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

if type module >/dev/null 2>&1; then
    module load python/3.12.9 cuda/12.8
fi
python="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"
ablation="$code/Gene-Annotation/cohn_ablation.py"
codebooks="$code/Gene-Annotation/cohn_codebooks.py"
hyena="$HYENA_DIR/scripts/run_cohn_hyena.sh"
[[ "$run" == /* && -s "$COHN_DATA_DIR/train.parquet" && -s "$COHN_DATA_DIR/test.parquet" ]]
[[ -s "$COHN_DATA_DIR/model.safetensors" ]]
exec 9>"$run/worker.lock"
flock -n 9

if [[ ! -s "$run/plan.json" ]]; then
    "$python" "$ablation" plan "$run" "$source_run" --include-pairs
fi

archive_incomplete() {
    local folder=$1 archive
    if [[ -d "$folder" ]]; then
        mkdir -p "$run/incomplete_attempts"
        archive=$(mktemp -d "$run/incomplete_attempts/${folder##*/}.XXXXXX")
        mv -- "$folder" "$archive/"
    fi
}

evaluate() {
    local method=$1 arm=$2 seed=$3 output
    output="$run/hyena/$method/$arm/seed_$seed"
    if [[ -s "$output/test_results.json" && -s "$output/test_predictions.csv" ]]; then
        return
    fi
    if [[ ! -e "$output/training_complete" || ! -s "$output/best.pt" ]]; then
        local extra=()
        if [[ "$method" != base_only ]]; then
            extra+=(--annotation "$method" --codebook-run "$run/arms/$arm")
        fi
        archive_incomplete "$output"
        bash "$hyena" train --benchmark cohn --seed "$seed" --split-seed 2357 \
            --lr 6e-4 --batch-size 128 --epochs 100 --run-dir "$output" "${extra[@]}"
        touch "$output/training_complete"
    fi
    bash "$hyena" evaluate --benchmark cohn --run-dir "$output"
    "$python" "$ablation" report-sweep "$run"
}

seeds=(2222 2223 2224)
for seed in "${seeds[@]}"; do
    evaluate base_only dna "$seed"
done

read -r -a arms <<< "$("$python" "$ablation" arms "$run")"
for arm in "${arms[@]}"; do
    book_run="$run/arms/$arm"
    read -r -a features <<< "$("$python" "$ablation" features "$run" "$arm")"
    for method in kmeans vqvae; do
        printf '\n%s %s: %s\n' "$arm" "$method" "${features[*]}"
        if [[ ! -s "$book_run/models/$method/manifest.json" ]]; then
            archive_incomplete "$book_run/models/$method"
            "$python" "$codebooks" train "$method" --benchmark cohn --run-dir "$book_run" \
                --seed 42 --max-fit-per-base 1000000 --features "${features[@]}"
        fi
        if [[ ! -s "$book_run/tokens/$method/manifest.json" || ! -s "$book_run/tokens/$method/cohn.parquet" ]]; then
            archive_incomplete "$book_run/tokens/$method"
            "$python" "$codebooks" generate "$method" --benchmark cohn --run-dir "$book_run" \
                --features "${features[@]}"
        fi
        for seed in "${seeds[@]}"; do
            evaluate "$method" "$arm" "$seed"
        done
    done
done

"$python" "$ablation" report-sweep "$run"
