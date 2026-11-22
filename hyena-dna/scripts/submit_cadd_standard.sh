#!/usr/bin/env bash
set -euo pipefail
run=$1
benchmark=$2
source_run=$3
cd "$run"
mkdir -p logs
(set -o noclobber; printf 'stage\tjob_id\n' > jobs.tsv)
cpu=(--account=adelab --partition=genomics --qos=adelab --cpus-per-task=4 --mem=48G --time=12:00:00)
gpu=(--account=cuda --partition=cuda --qos=cuda --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=4-00:00:00 --exclude=cn04,cn05,cn06,cn11,gpu01)
runner="$run/code/run_cadd_standard.sh"
submit() {
 local stage=$1 result
 shift
 result=$(sbatch --parsable --job-name="$stage" --kill-on-invalid-dep=yes --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" "$@") || return
 [[ "${result%%;*}" =~ ^[0-9]+$ ]] || return 1
 printf '%s\t%s\n' "$stage" "${result%%;*}" >> jobs.tsv
 printf '%s\n' "${result%%;*}"
}
project=$(submit "${benchmark}_project" "${cpu[@]}" "$runner" project "$run" "$benchmark" none "$source_run")
last=1
if [[ "$benchmark" == regulatory ]]; then last=2; fi
for method in kmeans vqvae; do
 resources=("${cpu[@]}")
 if [[ "$method" == vqvae ]]; then resources=("${gpu[@]}"); fi
 fit=$(submit "${benchmark}_${method}_fit" "${resources[@]}" --dependency="afterok:$project" "$runner" fit "$run" "$benchmark" "$method")
 gen=$(submit "${benchmark}_${method}_tokens" "${resources[@]}" --dependency="afterok:$fit" "$runner" generate "$run" "$benchmark" "$method")
 train=$(submit "${benchmark}_${method}_train" "${gpu[@]}" --array="0-$last%1" --dependency="afterok:$gen" "$runner" train "$run" "$benchmark" "$method")
 submit "${benchmark}_${method}_test" "${gpu[@]}" --time=02:00:00 --dependency="afterok:$train" "$runner" test "$run" "$benchmark" "$method"
done
cat jobs.tsv
