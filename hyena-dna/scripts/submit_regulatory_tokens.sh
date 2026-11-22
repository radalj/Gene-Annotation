#!/usr/bin/env bash
set -euo pipefail
run=${1:?Usage: submit_regulatory_tokens.sh ABSOLUTE_RUN_DIRECTORY}
[[ "$run" == /* && -s "$run/data/train.parquet" && -s "$run/code/paper_hyenadna.py" ]]
mkdir -p "$run/logs"
cd "$run"
(set -o noclobber; printf 'stage\tjob_id\n' > jobs.tsv)
runner="$run/code/run_regulatory_tokens.sh"
cpu=(--account=adelab --partition=genomics --qos=adelab --cpus-per-task=8 --mem=64G --time=2-00:00:00)
gpu=(--account=cuda --partition=cuda --qos=cuda --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=4-00:00:00 --exclude=cn04,cn05,cn06,cn11,gpu01)
submit() {
    local stage=$1 result
    shift
    result=$(sbatch --parsable --job-name="$stage" --kill-on-invalid-dep=yes \
        --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" "$@") || return
    [[ "${result%%;*}" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$stage" "${result%%;*}" >> jobs.tsv
    printf '%s\n' "${result%%;*}"
}
mapping=$(submit reg_tok_map "${cpu[@]}" --time=01:00:00 "$runner" map "$run")
extract=$(submit reg_tok_extract "${cpu[@]}" --dependency="afterok:$mapping" "$runner" extract "$run")
for method in kmeans vqvae; do
    resources=("${cpu[@]}")
    if [[ "$method" == vqvae ]]; then resources=("${gpu[@]}"); fi
    fit=$(submit "reg_${method}_fit" "${resources[@]}" --dependency="afterok:$extract" "$runner" fit "$run" "$method")
    generate=$(submit "reg_${method}_tokens" "${resources[@]}" --dependency="afterok:$fit" "$runner" generate "$run" "$method")
    smoke=$(submit "reg_${method}_smoke" "${gpu[@]}" --time=00:30:00 --dependency="afterok:$generate" "$runner" hyena_smoke "$run" "$method")
    train=$(submit "reg_${method}_hyena" "${gpu[@]}" --array=0-2%1 --dependency="afterok:$smoke" "$runner" hyena_train "$run" "$method")
    submit "reg_${method}_test" "${gpu[@]}" --time=02:00:00 --dependency="afterok:$train" "$runner" hyena_test "$run" "$method"
done
cat jobs.tsv
