#!/usr/bin/env bash
# Submit new ClinVar controls and column/family tests after the family sweep.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
{
    cat <<'PROLOGUE'
set -euo pipefail
helper=$(mktemp)
pipeline=$(mktemp)
trap 'rm -f -- "$helper" "$pipeline"' EXIT
base64 -d > "$helper" <<'CLINVAR_EXTENSION_HELPER'
PROLOGUE
    base64 "$root/Gene-Annotation/prepare_clinvar_extension.py"
    printf '%s\n' CLINVAR_EXTENSION_HELPER
    cat <<'PIPELINE_PROLOGUE'
base64 -d > "$pipeline" <<'CLINVAR_EXTENSION_PIPELINE'
PIPELINE_PROLOGUE
    base64 "$root/Gene-Annotation/clinvar_subset_sweep.py"
    printf '%s\n' CLINVAR_EXTENSION_PIPELINE
    cat <<'REMOTE'
project="$HOME/Gene-Annotation"
source="$project/clinvar-runs/clinvar_december_20261209_WYTue9"
parent="$project/clinvar-runs"
dna_run="$project/hyena-dna/rf_tokenized_checkpoints/base_only_glrb_4255049"
cadd="$HOME/datasets/cadd"
registry="$source/extension_jobs.tsv"
exec 7>"$source/extension_submission.lock"
flock -n -x 7
if [[ -f "$registry" ]]; then
    cat "$registry"
    exit 0
fi

test -s "$source/plan.json"
test -s "$source/family_test_plan.json"
test -s "$source/selected_lr.json"
test -s "$source/data_manifest.json"
test -s "$dna_run/pretrain_best.pt"
test -s "$source/sites.npz"
test -d "$cadd"

dependency=()
if ! grep -Eq '"complete":[[:space:]]*true' "$source/sweep_progress.json"; then
    parent_job=$(awk '$1 == "finalize" {print $2}' "$source/jobs.tsv")
    [[ "$parent_job" =~ ^[0-9]+$ ]]
    test -n "$(squeue -h -j "$parent_job" -o %i)"
    dependency=(--dependency="afterok:$parent_job")
fi

run=$(mktemp -d "$parent/clinvar_extended_$(TZ=Asia/Tehran date +%Y%m%d)_XXXXXX")
mkdir "$run/logs" "$run/parallel_code"
cp -a "$source/parallel_code/." "$run/parallel_code/"
cp -- "$helper" "$run/parallel_code/Gene-Annotation/prepare_clinvar_extension.py"
cp -- "$pipeline" "$run/parallel_code/Gene-Annotation/clinvar_subset_sweep.py"
launcher="$run/parallel_code/hyena-dna/scripts/run_parallel_cadd_sweep.sh"
loader="$run/parallel_code/Gene-Annotation/prepare_clinvar_extension.py"
python="$HOME/vqvae-gpu/bin/python"
(cd "$run/parallel_code"; sha256sum Gene-Annotation/*.py hyena-dna/*.py hyena-dna/scripts/*.sh) \
    > "$run/code_sha256sums.txt"
inputs=("$dna_run" "$cadd" --train-rows 100000 --val-rows 16000 --epochs 8 --min-epochs 8 \
        --pilot-seeds 1 --scope extension)
logs=("--output=$run/logs/%x-%j.out" "--error=$run/logs/%x-%j.err")
printf -v setup_cmd 'PYTHONPATH=%q %q %q %q %q' \
    "$run/parallel_code/hyena-dna" "$python" "$loader" "$source" "$run"

# Two shared controls plus two methods times 58 arms, including 42 reused scores.
shards=118
jobs=()
submit() {
    local response
    response=$(sbatch --parsable --hold "${logs[@]}" "$@") || return
    response=${response%%;*}
    [[ "$response" =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "$response"
}
rollback() {
    if (( ${#jobs[@]} )); then scancel --state=PENDING "${jobs[@]}"; fi
}
trap 'rollback; rm -f -- "$helper" "$pipeline"' EXIT
prepare=$(submit --job-name=clinvar_ext_prepare --account=cuda --partition=cuda --qos=cuda \
    --cpus-per-task=2 --mem=12G --time=4:00:00 "${dependency[@]}" --wrap="$setup_cmd")
jobs+=("$prepare")
sweep=$(submit --job-name=clinvar_ext_sweep --dependency="afterok:$prepare" \
    --mem=48G --time=15-00:00:00 --gres=gpu:1 --array="0-$((shards - 1))%8" \
    "$launcher" "$run" clinvar sweep "$shards" "${inputs[@]}")
jobs+=("$sweep")
final=$(submit --job-name=clinvar_ext_finalize --dependency="afterok:$sweep" \
    --mem=8G --time=4:00:00 "$launcher" "$run" clinvar finalize 1 "${inputs[@]}")
jobs+=("$final")

printf 'stage\tjob_id\ttime_limit\nprepare\t%s\t4:00:00\nsweep\t%s\t15-00:00:00\nfinalize\t%s\t4:00:00\n' \
    "$prepare" "$sweep" "$final" > "$run/jobs.tsv"
printf 'run\t%s\nprepare\t%s\nsweep\t%s\nfinalize\t%s\nworkers\t8\nnew_evaluations\t312\ntwo_family_removals\texcluded\n' \
    "$run" "$prepare" "$sweep" "$final" > "$registry.pending"
mv "$registry.pending" "$registry"
trap 'rm -f -- "$helper" "$pipeline"' EXIT
for id in "${jobs[@]}"; do scontrol release "$id"; done
cat "$registry"
TZ=Asia/Tehran squeue -j "$prepare,$sweep,$final" -o '%.22i %.26j %.9T %.11l %.22R %.19S %E'
REMOTE
} | ssh -F "$HOME/.ssh/config" -o BatchMode=yes -o ConnectTimeout=12 \
    -o HostName=10.3.5.102 -o HostKeyAlias=tosun.sabanciuniv.edu -o StrictHostKeyChecking=yes \
    rad.jar83@tosun.sabanciuniv.edu bash -s
