#!/usr/bin/env bash
# Submit smoke tests, complete paper-range sweeps, and result summaries.
set -euo pipefail
run=${1:?Usage: submit.sh RUN_DIRECTORY SETUP_JOB_ID}
setup=${2:?}
[[ "$setup" =~ ^[0-9]+$ ]]
test -f "$run/SETUP_OK"
test -f "$run/CLI_PREFLIGHT_OK"
test -f "$run/AUDIT_CHECK_OK"
cd "$run"
(set -o noclobber; printf 'stage\tjob_id\nsetup\t%s\n' "$setup" > jobs.tsv)
gpu=(--account=cuda --partition=cuda --qos=cuda --gres=gpu:1
    --cpus-per-task=4 --mem=24G
    --exclude=cn02,cn03,cn05,cn06,cn09,cn10,cn18,cn21)
submit() {
    local stage=$1 result
    shift
    result=$(sbatch --parsable --kill-on-invalid-dep=yes --job-name="$stage" \
        --output="$run/logs/%x-%A_%a.out" --error="$run/logs/%x-%A_%a.err" "$@")
    result=${result%%;*}
    [[ "$result" =~ ^[0-9]+$ ]]
    printf '%s\t%s\n' "$stage" "$result" >> jobs.tsv
    printf '%s\n' "$result"
}
for benchmark in cohn ensembl; do
    smoke=$(submit "paper_${benchmark}_smoke" "${gpu[@]}" --time=00:30:00 \
        --dependency="afterok:$setup" "$run/code/run.sh" "$run" "$benchmark" smoke)
    sweep=$(submit "paper_${benchmark}" "${gpu[@]}" --time=1-00:00:00 --array=0-11%1 \
        --dependency="afterok:$smoke" "$run/code/run.sh" "$run" "$benchmark" train)
    submit "paper_${benchmark}_summary" --account=adelab --partition=genomics --qos=adelab \
        --cpus-per-task=1 --mem=4G --time=00:15:00 --dependency="afterany:$sweep" \
        --wrap="'$run/env/bin/python' '$run/code/summarize.py' '$run' '$benchmark'"
done
cat jobs.tsv
