#!/usr/bin/env bash
# Queue parallel continuations of the existing December 2 sweeps on Tosun.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
bundle=$(mktemp)
trap 'rm -f -- "$bundle"' EXIT
tar -cf "$bundle" -C "$root" -- \
    Gene-Annotation/{clinvar_subset_sweep,sequence_cadd_sweep}.py \
    hyena-dna/scripts/run_parallel_cadd_sweep.sh

if (( $# == 0 )); then set -- ensembl regulatory screen clinvar; fi
for dataset in "$@"; do
    case "$dataset" in ensembl|regulatory|screen|clinvar) ;; *) exit 2 ;; esac
done

{
    cat <<'PROLOGUE'
set -euo pipefail
bundle=$(mktemp)
trap 'rm -f -- "$bundle"' EXIT
base64 -d > "$bundle" <<'CODE_BUNDLE'
PROLOGUE
    base64 "$bundle"
    printf '%s\n' CODE_BUNDLE
    cat <<'REMOTE'
project="$HOME/Gene-Annotation"
data="$HOME/datasets"
reference="$data/reference/hg38.fa"
cadd="$data/cadd"

queue_stage() {
    local stage=$1 predecessor=$2 dependency=$3 count=$4 array=$5 memory=$6 time=$7
    shift 7
    local job
    job=$(timeout 90s sbatch --parsable --dependency="$dependency:$predecessor" \
        --job-name="${dataset}_$stage" --time="$time" --mem="$memory" \
        --output="$run/logs/parallel_%x-%j.out" --error="$run/logs/parallel_%x-%j.err" \
        "$@" "$array" "$run" "$dataset" "$stage" "$count" "${inputs[@]}") || return
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\t%s\n' "$stage" "$job" "$time" >> "$run/parallel_jobs.tsv"
    printf '%s\n' "$job"
}

for dataset in "$@"; do
    memory=128G
    entry=sequence_cadd_sweep.py
    case "$dataset" in
        ensembl)
            legacy=4330292
            run="$project/cadd-protocol-runs/ensembl_complete_20261202_Kgh4uS"
            inputs=("$project/ensembl-runs/par_masked_20261127_z1ZSpk/data/windows.parquet"
                    "$reference" "$cadd" "$data/hyenadna-ensembl/model.safetensors")
            ;;
        regulatory)
            legacy=4330293
            run="$project/cadd-protocol-runs/regulatory_complete_20261202_kYFOVu"
            base="$project/regulatory-runs/run_SKYqEq"
            inputs=("$base/annotations_19col_g41HFX/data/windows.parquet" "$reference" "$cadd" "$base/data/backbone.pt")
            ;;
        screen)
            legacy=4330294
            run="$project/cadd-protocol-runs/screen_complete_20261202_h9gTV4"
            base="$project/hyena-dna/screen_checkpoints/base_only/run_4255376_0"
            inputs=("$base/screen_windows.parquet" "$reference" "$cadd" "$base/pretrain_best.pt")
            ;;
        clinvar)
            legacy=4330295
            run="$project/clinvar-runs/complete_columns_20261202_fjD6JF"
            inputs=("$project/hyena-dna/rf_tokenized_checkpoints/base_only_glrb_4255049" "$cadd")
            entry=clinvar_subset_sweep.py
            memory=32G
            ;;
    esac
    (
        flock -n -x 7
        if [[ -s "$run/parallel_jobs.tsv" || -e "$run/parallel_handoff" ]]; then
            printf 'Parallel jobs already recorded for %s\n' "$dataset" >&2
            exit 1
        fi
        test -n "$(squeue -h -j "$legacy" -o %i)"
        mkdir "$run/parallel_code"
        cp -a "$run/code/." "$run/parallel_code/"
        tar -xf "$bundle" -C "$run/parallel_code"
        (cd "$run/parallel_code"; sha256sum Gene-Annotation/*.py hyena-dna/*.py hyena-dna/scripts/*.sh) \
            > "$run/parallel_code_sha256sums.txt"
        launcher="$run/parallel_code/hyena-dna/scripts/run_parallel_cadd_sweep.sh"
        printf 'stage\tjob_id\ttime_limit\nlegacy\t%s\t4-00:00:00\n' "$legacy" > "$run/parallel_jobs.tsv"
        predecessor=$legacy
        dependency=afterany
        if [[ ! -s "$run/test_plan.json" ]]; then
            predecessor=$(queue_stage prepare "$predecessor" "$dependency" 1 "$launcher" "$memory" 15-00:00:00)
            dependency=afterok
        fi
        if [[ ! -s "$run/selected_lr.json" ]]; then
            predecessor=$(queue_stage pilot "$predecessor" "$dependency" 6 "$launcher" "$memory" 15-00:00:00 \
                --gres=gpu:1 --array=0-5%2)
            dependency=afterok
        fi
        sweep=$(queue_stage sweep "$predecessor" "$dependency" 4 "$launcher" "$memory" 15-00:00:00 \
            --gres=gpu:1 --array=0-3%2)
        queue_stage finalize "$sweep" afterok 1 "$launcher" "$memory" 4-00:00:00 >/dev/null

        # Slurm has already loaded the running Python process. The guard applies
        # only when the old batch job starts a new process after requeueing.
        original="$run/code/Gene-Annotation/$entry"
        cp -p "$original" "$run/$entry.serial"
        awk -v job="$legacy" '
            /^    main\(\)$/ {
                print "    import os"
                print "    handoff = Path(__file__).resolve().parents[2] / \"parallel_handoff\""
                print "    if os.environ.get(\"SLURM_JOB_ID\") == \"" job "\" and handoff.is_file():"
                print "        print(\"Continuing this run through the queued parallel workers.\", flush=True)"
                print "        raise SystemExit(0)"
                guards++
            }
            { print }
            END { if (guards != 1) exit 1 }
        ' "$original" > "$original.handoff"
        mv "$original.handoff" "$original"
        printf '%s\n' "$sweep" > "$run/parallel_handoff.pending"
        mv "$run/parallel_handoff.pending" "$run/parallel_handoff"
        printf '%s %s\n' "$dataset" "$run"
        cat "$run/parallel_jobs.tsv"
    ) 7>"$run/parallel_submission.lock"
done
REMOTE
} | ssh -F "$HOME/.ssh/config" -o BatchMode=yes -o ConnectTimeout=12 \
    rad.jar83@tosun.sabanciuniv.edu bash -s -- "$@"
