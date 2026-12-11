#!/usr/bin/env bash
set -euo pipefail

run=${1:?Usage: submit_cohn_ablation.sh RUN_DIRECTORY CORRECTED_COHN_RUN}
source_run=${2:?Specify the corrected 15-column Cohn run directory}
[[ "$run" == /* && "$source_run" == /* && -d "$run/code" ]]
export COHN_DATA_DIR="${COHN_DATA_DIR:-$HOME/datasets/hyenadna-cohn}"
[[ -s "$COHN_DATA_DIR/train.parquet" && -s "$COHN_DATA_DIR/test.parquet" && -s "$COHN_DATA_DIR/model.safetensors" ]]

ablation="$run/code/Gene-Annotation/cohn_ablation.py"
runner="$run/code/hyena-dna/scripts/run_cohn_ablation.sh"
python="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"
if [[ ! -s "$run/plan.json" ]]; then
    "$python" "$ablation" plan "$run" "$source_run"
fi
worker_array="0-1%1"
mkdir -p "$run/logs"
if [[ ! -e "$run/jobs.tsv" ]]; then
    (set -o noclobber; printf 'stage\tjob_id\n' > "$run/jobs.tsv")
fi

cpu=(--account=adelab --partition=genomics --qos=adelab --cpus-per-task=8 --mem=24G --time=24:00:00)
gpu=(--account=cuda --partition=cuda --qos=cuda --gres=gpu:1 --cpus-per-task=4 --mem=24G
     --time=4-00:00:00 --exclude=cn04,cn05,cn06,cn11,gpu01)

submit() {
    local name=$1 result
    shift
    result=$(awk -v name="$name" '$1 == name {print $2}' "$run/jobs.tsv")
    if [[ -z "$result" ]]; then
        result=$(timeout 90s sbatch --parsable --job-name="$name" --kill-on-invalid-dep=yes \
        --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" "$@") || return
        result=${result%%;*}
        [[ "$result" =~ ^[0-9]+$ ]] || return 1
        printf '%s\t%s\n' "$name" "$result" >> "$run/jobs.tsv"
    fi
    printf '%s\n' "$result"
}

dna=$(submit cohn_ab_dna "${gpu[@]}" --array=0-2%1 "$runner" dna-train "$run")
km_tokens=$(submit cohn_ab_km_tok "${cpu[@]}" --array="$worker_array" "$runner" tokenize "$run" kmeans)
vq_tokens=$(submit cohn_ab_vq_tok "${gpu[@]}" --array="$worker_array" "$runner" tokenize "$run" vqvae)
km_screen=$(submit cohn_ab_km_scr "${gpu[@]}" --array="$worker_array" --dependency="afterok:$km_tokens" "$runner" screen "$run" kmeans)
vq_screen=$(submit cohn_ab_vq_scr "${gpu[@]}" --array="$worker_array" --dependency="afterok:$vq_tokens" "$runner" screen "$run" vqvae)
select=$(submit cohn_ab_select "${cpu[@]}" --time=00:20:00 --dependency="afterok:$dna:$km_screen:$vq_screen" "$runner" select "$run")
km_test=$(submit cohn_ab_km_eval "${gpu[@]}" --array="$worker_array" --dependency="afterok:$select" "$runner" confirm "$run" kmeans)
vq_test=$(submit cohn_ab_vq_eval "${gpu[@]}" --array="$worker_array" --dependency="afterok:$select" "$runner" confirm "$run" vqvae)
dna_test=$(submit cohn_ab_dna_eval "${gpu[@]}" --array=0-2%1 --dependency="afterok:$select" "$runner" dna-test "$run")
submit cohn_ab_summary "${cpu[@]}" --time=00:20:00 --dependency="afterok:$km_test:$vq_test:$dna_test" "$runner" summary "$run" > /dev/null
cat "$run/jobs.tsv"
