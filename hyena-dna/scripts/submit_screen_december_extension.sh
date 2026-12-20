#!/usr/bin/env bash
# Submit the complete SCREEN plan using the fixed December sample and saved fits.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
{
    cat <<'PROLOGUE'
set -euo pipefail
helper=$(mktemp)
trap 'rm -f -- "$helper"' EXIT
base64 -d > "$helper" <<'SCREEN_EXTENSION_HELPER'
PROLOGUE
    base64 "$root/Gene-Annotation/prepare_screen_extension.py"
    printf '%s\n' SCREEN_EXTENSION_HELPER
    cat <<'REMOTE'
project="$HOME/Gene-Annotation"
data="$HOME/datasets"
parent="$project/cadd-protocol-runs"
source="$parent/screen_december_20261209_GzTEwC"
base="$project/hyena-dna/screen_checkpoints/base_only/run_4255376_0"
registry="$source/extension_jobs.tsv"
exec 7>"$source/extension_submission.lock"
flock -n -x 7
if [[ -f "$registry" ]]; then
    cat "$registry"
    exit 0
fi

test -s "$source/plan.json"
test -s "$source/selected_lr.json"
test -s "$source/data_manifest.json"
test -s "$base/pretrain_best.pt"
dependency=()
if ! grep -Eq '"complete":[[:space:]]*true' "$source/sweep_progress.json"; then
    parent_job=$(awk '$1 == "retry_finalize" {print $2}' "$source/jobs.tsv")
    [[ "$parent_job" =~ ^[0-9]+$ ]]
    test -n "$(squeue -h -j "$parent_job" -o %i)"
    dependency=(--dependency="afterok:$parent_job")
fi

run=$(mktemp -d "$parent/screen_extended_$(TZ=Asia/Tehran date +%Y%m%d)_XXXXXX")
mkdir "$run/logs" "$run/parallel_code"
cp -a "$source/parallel_code/." "$run/parallel_code/"
cp -- "$helper" "$run/parallel_code/Gene-Annotation/prepare_screen_extension.py"
launcher="$run/parallel_code/hyena-dna/scripts/run_parallel_cadd_sweep.sh"
loader="$run/parallel_code/Gene-Annotation/prepare_screen_extension.py"
python="$HOME/vqvae-gpu/bin/python"
(cd "$run/parallel_code"; sha256sum Gene-Annotation/*.py hyena-dna/*.py hyena-dna/scripts/*.sh) \
    > "$run/code_sha256sums.txt"
inputs=("$base/screen_windows.parquet" "$data/reference/hg38.fa" "$data/cadd" "$base/pretrain_best.pt"
        --train-rows 150000 --val-rows 16000 --epochs 8 --min-epochs 8 --pilot-seeds 1 --scope complete)
logs=("--output=$run/logs/%x-%j.out" "--error=$run/logs/%x-%j.err")
printf -v setup_cmd '%q ' "$python" "$loader" "$source" "$run"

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
trap 'rollback; rm -f -- "$helper"' EXIT
prepare=$(submit --job-name=screen_ext_prepare --account=cuda --partition=cuda --qos=cuda \
    --cpus-per-task=2 --mem=8G --time=2:00:00 "${dependency[@]}" --wrap="$setup_cmd")
jobs+=("$prepare")
sweep=$(submit --job-name=screen_ext_sweep --dependency="afterok:$prepare" \
    --mem=48G --time=2-00:00:00 --gres=gpu:1 --array=0-23%2 \
    "$launcher" "$run" screen sweep 24 "${inputs[@]}")
jobs+=("$sweep")
final=$(submit --job-name=screen_ext_finalize --dependency="afterok:$sweep" \
    --mem=8G --time=4:00:00 "$launcher" "$run" screen finalize 1 "${inputs[@]}")
jobs+=("$final")

printf 'stage\tjob_id\ttime_limit\nprepare\t%s\t2:00:00\nsweep\t%s\t2-00:00:00\nfinalize\t%s\t4:00:00\n' \
    "$prepare" "$sweep" "$final" > "$run/jobs.tsv"
printf 'run\t%s\nprepare\t%s\nsweep\t%s\nfinalize\t%s\n' "$run" "$prepare" "$sweep" "$final" \
    > "$registry.pending"
mv "$registry.pending" "$registry"
trap 'rm -f -- "$helper"' EXIT
for id in "${jobs[@]}"; do scontrol release "$id"; done
cat "$registry"
TZ=Asia/Tehran squeue -j "$prepare,$sweep,$final" -o '%.22i %.26j %.9T %.11l %.22R %.19S %E'
REMOTE
} | ssh -F "$HOME/.ssh/config" -o BatchMode=yes -o ConnectTimeout=12 \
    rad.jar83@tosun.sabanciuniv.edu bash -s
