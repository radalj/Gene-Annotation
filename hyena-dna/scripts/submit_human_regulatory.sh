#!/usr/bin/env bash
set -euo pipefail
run=${1:?Usage: submit_human_regulatory.sh ABSOLUTE_RUN_DIRECTORY}
[[ "$run" == /* && -s "$run/code/paper_hyenadna.py" ]]
cd "$run"
mkdir -p logs
# An existing manifest means at least one job may have been submitted.
(set -o noclobber; printf 'stage\tjob_id\n' > jobs.tsv)
runner="$run/code/run_human_regulatory.sh"
submit() {
    local stage=$1 result
    shift
    result=$(sbatch --parsable --job-name="$stage" \
        --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" "$@") || return
    [[ "${result%%;*}" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$stage" "${result%%;*}" >> jobs.tsv
    printf '%s\n' "${result%%;*}"
}

gpu=(--exclude=cn04,cn05,cn06,cn11,gpu01 --kill-on-invalid-dep=yes)
prep=$(submit reg_prep "$run/code/prepare_human_regulatory.sh" "$run")
smoke=$(submit reg_smoke "${gpu[@]}" --time=00:20:00 --dependency="afterok:$prep" "$runner" smoke "$run")
train=$(submit reg_train "${gpu[@]}" --array=0-2%2 --dependency="afterok:$smoke" "$runner" train "$run")
evaluation=$(submit reg_test "${gpu[@]}" --time=02:00:00 --dependency="afterok:$train" "$runner" evaluate "$run")
cat jobs.tsv
squeue -j "$prep,$smoke,$train,$evaluation"
