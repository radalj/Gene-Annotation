#!/usr/bin/env bash
# Upload one immutable code bundle and submit one independent job per dataset.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
bundle=$(mktemp)
remote=$(mktemp)
trap 'rm -f -- "$bundle" "$remote"' EXIT
tar -cf "$bundle" -C "$root" -- \
    Gene-Annotation/{sequence_cadd_sweep,test_sequence_cadd_sweep,clinvar_subset_data,clinvar_subset_sweep,test_complete_cadd_sweep,cohn_ablation,cohn_codebooks,prepare_cohn_cadd,config,feature_profiles,predict_vqvae}.py \
    hyena-dna/{train_cohn_hyena,cohn_annotation_inputs,train_human_regulatory,train_screen_hyena,train_tokenized_hyena_rf,standalone_hyenadna,binary_metrics,kmeans_context_data,genome_token_data,genome_pretraining}.py \
    hyena-dna/scripts/run_sequence_cadd_sweep.sh

cat > "$remote" <<'REMOTE'
set -euo pipefail
project="$HOME/Gene-Annotation"
data="$HOME/datasets"
reference="$data/reference/hg38.fa"
cadd="$data/cadd"
test -s "$reference" && test -s "$reference.fai" && test -d "$cadd"
mkdir -p "$project/cadd-protocol-runs"

for dataset in "$@"; do
    paper_code=
    case "$dataset" in
        cohn)
            windows="$project/cohn-codebooks/run_15col_vmFx9q/data/windows.parquet"
            checkpoint="$data/hyenadna-cohn/model.safetensors"
            ;;
        ensembl)
            windows="$project/ensembl-runs/par_masked_20261127_z1ZSpk/data/windows.parquet"
            checkpoint="$data/hyenadna-ensembl/model.safetensors"
            ;;
        regulatory)
            base="$project/regulatory-runs/run_SKYqEq"
            annotated="$base/annotations_19col_g41HFX"
            windows="$annotated/data/windows.parquet"
            checkpoint="$base/data/backbone.pt"
            paper_code="$base/code/paper_hyenadna.py"
            if [[ -s "$annotated/code/paper_hyenadna.py" ]]; then paper_code="$annotated/code/paper_hyenadna.py"; fi
            ;;
        screen)
            base="$project/hyena-dna/screen_checkpoints/base_only/run_4255376_0"
            windows="$base/screen_windows.parquet"
            checkpoint="$base/pretrain_best.pt"
            ;;
        *) printf 'Unknown dataset %s\n' "$dataset" >&2; exit 2 ;;
    esac
    if [[ ! -s "$windows" || ! -s "$checkpoint" || ( -n "$paper_code" && ! -s "$paper_code" ) ]]; then
        printf '%s missing inputs: %s %s %s\n' "$dataset" "$windows" "$checkpoint" "$paper_code" >&2
        missing=1
        continue
    fi
    run=$(mktemp -d "$project/cadd-protocol-runs/${dataset}_complete_$(TZ=Asia/Tehran date +%Y%m%d)_XXXXXX")
    mkdir -p "$run/code" "$run/logs"
    tar -xf "$bundle_path" -C "$run/code"
    if [[ -n "$paper_code" ]]; then cp -- "$paper_code" "$run/code/hyena-dna/paper_hyenadna.py"; fi
    (cd "$run/code"; sha256sum Gene-Annotation/*.py hyena-dna/*.py hyena-dna/scripts/*.sh) > "$run/code_sha256sums.txt"
    job=$(timeout 90s sbatch --parsable --job-name="${dataset}_all_columns" \
        --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" \
        "$run/code/hyena-dna/scripts/run_sequence_cadd_sweep.sh" "$dataset" "$run" "$windows" "$reference" "$cadd" "$checkpoint") || {
        printf '%s submission failed in %s\n' "$dataset" "$run" >&2
        missing=1
        continue
    }
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    printf 'stage\tjob_id\nsubset_sweep\t%s\n' "$job" > "$run/jobs.tsv"
    printf '%s\t%s\t%s\n' "$dataset" "$job" "$run"
done
exit "${missing:-0}"
REMOTE

if (( $# == 0 )); then set -- cohn ensembl regulatory screen; fi
for dataset in "$@"; do
    case "$dataset" in cohn|ensembl|regulatory|screen) ;; *) exit 2 ;; esac
done
# Send the remote script and archive as one stream so only one SSH action is needed.
{
    cat <<'PROLOGUE'
set -euo pipefail
bundle_path=$(mktemp)
trap 'rm -f -- "$bundle_path"' EXIT
base64 -d > "$bundle_path" <<'CODE_BUNDLE'
PROLOGUE
    base64 "$bundle"
    printf '%s\n' CODE_BUNDLE
    cat "$remote"
} | ssh -F "$HOME/.ssh/config" -o BatchMode=yes -o ConnectTimeout=12 \
    rad.jar83@tosun.sabanciuniv.edu bash -s -- "$@"
