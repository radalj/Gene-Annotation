#!/usr/bin/env bash
set -euo pipefail

run=${1:?Usage: submit_ensembl_par_comparison.sh ABSOLUTE_RUN_DIR [compare]}
[[ "$run" == /* && -d "$run/code" ]]
export ENHANCER_REPO="$run/code"
export HYENA_DIR="$ENHANCER_REPO/hyena-dna"
export ENSEMBL_DATA_DIR="${ENSEMBL_DATA_DIR:-$HOME/datasets/hyenadna-ensembl}"
export COHN_DATA_DIR="$ENSEMBL_DATA_DIR"
export PYTHONNOUSERSITE=1

if [[ ${2:-} == compare ]]; then
    task=${SLURM_ARRAY_TASK_ID:?}
    methods=(base_only kmeans vqvae)
    method=${methods[$((task / 3))]}
    seed=$((2222 + task % 3))
    output="$run/hyena/$method/seed_$seed"
    runner="$HYENA_DIR/scripts/run_cohn_hyena.sh"
    extra=()
    if [[ "$method" != base_only ]]; then
        extra+=(--annotation "$method" --codebook-run "$run")
    fi
    mkdir -p "$(dirname "$output")"
    bash "$runner" train --benchmark ensembl --seed "$seed" --split-seed 2357 \
        --lr 1e-4 --batch-size 128 --epochs 100 --run-dir "$output" "${extra[@]}"
    exec bash "$runner" evaluate --benchmark ensembl --run-dir "$output"
fi

[[ $# == 1 && -s "$ENSEMBL_DATA_DIR/train.parquet" && -s "$ENSEMBL_DATA_DIR/test.parquet" ]]
[[ -s "$ENSEMBL_DATA_DIR/model.safetensors" ]]
mkdir -p "$run/logs"
(set -o noclobber; printf 'stage\tjob_id\n' > "$run/jobs.tsv")
runner="$HYENA_DIR/scripts/run_ensembl_codebooks.sh"
script="$HYENA_DIR/scripts/submit_ensembl_par_comparison.sh"
cpu=(--account=adelab --partition=genomics --qos=adelab --cpus-per-task=8 --mem=48G --time=24:00:00)
gpu=(--account=cuda --partition=cuda --qos=cuda --gres=gpu:1 --cpus-per-task=4 --mem=24G
     --time=48:00:00 --exclude=cn04,cn05,cn06,cn11,gpu01)

submit() {
    local name=$1 result
    shift
    result=$(sbatch --parsable --job-name="$name" --kill-on-invalid-dep=yes \
        --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" "$@") || return
    result=${result%%;*}
    [[ "$result" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$name" "$result" >> "$run/jobs.tsv"
    printf '%s\n' "$result"
}

map=$(submit ens_par_map "${cpu[@]}" --time=01:00:00 "$runner" map "$run")
extract=$(submit ens_par_extract "${cpu[@]}" --dependency="afterok:$map" "$runner" extract "$run")
km_fit=$(submit ens_par_km_fit "${cpu[@]}" --dependency="afterok:$extract" "$runner" train "$run" kmeans)
vq_fit=$(submit ens_par_vq_fit "${gpu[@]}" --dependency="afterok:$extract" "$runner" train "$run" vqvae)
km_tokens=$(submit ens_par_km_tokens "${cpu[@]}" --dependency="afterok:$km_fit" "$runner" generate "$run" kmeans)
vq_tokens=$(submit ens_par_vq_tokens "${gpu[@]}" --dependency="afterok:$vq_fit" "$runner" generate "$run" vqvae)
submit ens_par_compare "${gpu[@]}" --array=0-8%2 --dependency="afterok:$km_tokens:$vq_tokens" "$script" "$run" compare > /dev/null
cat "$run/jobs.tsv"
