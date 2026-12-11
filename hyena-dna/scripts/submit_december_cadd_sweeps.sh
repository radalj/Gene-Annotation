#!/usr/bin/env bash
# Submit the December SCREEN and ClinVar family-removal studies on Tosun.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
bundle=$(mktemp)
trap 'rm -f -- "$bundle"' EXIT
tar -cf "$bundle" -C "$root" -- \
    Gene-Annotation/{clinvar_subset_sweep,sequence_cadd_sweep,cohn_ablation}.py \
    hyena-dna/scripts/run_parallel_cadd_sweep.sh

{
    cat <<'PROLOGUE'
set -euo pipefail
bundle=$(mktemp)
trap 'rm -f -- "$bundle"' EXIT
base64 -d > "$bundle" <<'DECEMBER_CADD_BUNDLE'
PROLOGUE
    base64 "$bundle"
    printf '%s\n' DECEMBER_CADD_BUNDLE
    cat <<'REMOTE'
project="$HOME/Gene-Annotation"
data="$HOME/datasets"
registry="$project/december_cadd_jobs.tsv"
exec 7>"$project/december_cadd_submission.lock"
flock -n -x 7
if [[ -e "$registry" ]]; then
    printf 'December jobs have already been recorded in %s\n' "$registry" >&2
    exit 1
fi

queue_stage() {
    local stage=$1 count=$2 memory=$3 limit=$4 dependency=$5
    shift 5
    local job deps=()
    if [[ -n "$dependency" ]]; then deps=(--dependency="$dependency"); fi
    job=$(timeout 90s sbatch --parsable --hold --mem="$memory" --time="$limit" \
        --job-name="${dataset}_dec_${stage}" \
        --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" \
        "${deps[@]}" "$@" "$launcher" "$run" "$dataset" "$stage" "$count" "${inputs[@]}") || return
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\t%s\n' "$stage" "$job" "$limit" >> "$run/jobs.tsv"
    printf '%s\t%s\t%s\t%s\n' "$dataset" "$stage" "$job" "$run" >> "$registry"
    printf '%s\n' "$job"
}

for dataset in screen clinvar; do
    if [[ "$dataset" == screen ]]; then
        source="$project/cadd-protocol-runs/screen_complete_20261202_h9gTV4"
        base="$project/hyena-dna/screen_checkpoints/base_only/run_4255376_0"
        parent="$project/cadd-protocol-runs"
        inputs=("$base/screen_windows.parquet" "$data/reference/hg38.fa" "$data/cadd" "$base/pretrain_best.pt"
                --prepared-arrays-from "$source" --train-rows 150000)
        test -s "$source/arrays/offsets.npy"
        shards=12
        prep_mem=48G
        gpu_mem=48G
    else
        source="$project/clinvar-runs/complete_columns_20261202_fjD6JF"
        dna="$project/hyena-dna/rf_tokenized_checkpoints/base_only_glrb_4255049"
        parent="$project/clinvar-runs"
        inputs=("$dna" "$data/cadd" --train-rows 100000)
        test -s "$source/sites.npz"
        test -s "$dna/pretrain_best.pt"
        shards=14
        prep_mem=8G
        gpu_mem=32G
    fi
    inputs+=(--val-rows 16000 --epochs 8 --min-epochs 8 --pilot-seeds 1 --scope family-removals)
    test -s "$source/data_manifest.json"
    run=$(mktemp -d "$parent/${dataset}_december_$(TZ=Asia/Tehran date +%Y%m%d)_XXXXXX")
    mkdir "$run/parallel_code" "$run/logs"
    cp -a "$source/parallel_code/." "$run/parallel_code/"
    tar -xf "$bundle" -C "$run/parallel_code"
    (cd "$run/parallel_code"; sha256sum Gene-Annotation/*.py hyena-dna/*.py hyena-dna/scripts/*.sh) \
        > "$run/code_sha256sums.txt"
    if [[ "$dataset" == clinvar ]]; then
        ln -s "$source/sites.npz" "$run/sites.npz"
        cp -- "$source/data_manifest.json" "$run/data_manifest.json"
    fi
    printf '{"optimizer_steps":25}\n' > "$run/checkpoint_policy.json"
    launcher="$run/parallel_code/hyena-dna/scripts/run_parallel_cadd_sweep.sh"
    printf 'stage\tjob_id\ttime_limit\n' > "$run/jobs.tsv"
    prepare=$(queue_stage prepare 1 "$prep_mem" 12:00:00 '')
    pilot=$(queue_stage pilot 2 "$gpu_mem" 1-12:00:00 "afterok:$prepare" --gres=gpu:1 --array=0-1%2)
    sweep=$(queue_stage sweep "$shards" "$gpu_mem" 2-00:00:00 "afterok:$pilot" \
        --gres=gpu:1 "--array=0-$((shards - 1))%2")
    queue_stage finalize 1 8G 4:00:00 "afterok:$sweep" >/dev/null
done

# Preserve the full-data runs while giving the December jobs the GPU slots.
for job in 4355260 4355263; do
    if [[ "$(squeue -h -j "$job" -o %T)" != PENDING ]]; then
        printf 'Original pilot %s is no longer wholly pending. New jobs remain held.\n' "$job" >&2
        exit 1
    fi
    scontrol hold "$job"
done
while IFS=$'\t' read -r dataset stage job run; do
    scontrol release "$job"
done < "$registry"
cat "$registry"
REMOTE
} | ssh -F "$HOME/.ssh/config" -o BatchMode=yes -o ConnectTimeout=12 \
    rad.jar83@tosun.sabanciuniv.edu bash -s
