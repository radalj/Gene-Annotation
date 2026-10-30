#!/usr/bin/env bash
#SBATCH --job-name=hyena_scratch
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=125G
#SBATCH --time=72:00:00
#SBATCH --output=hyena_scratch_%j.out
#SBATCH --error=hyena_scratch_%j.err

# First job: MODE=finetune (or PRETRAIN_ONLY=1).
# Later modes: reuse its GENOME_CACHE and PRETRAIN_CHECKPOINT=.../pretrain_best.pt.
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${HYENA_DIR:-}" ]]; then
    SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
    for candidate in "$SUBMIT_DIR" "$SUBMIT_DIR/hyena-dna" "$SUBMIT_DIR/.." "$SCRIPT_DIR/.."; do
        if [[ -f "$candidate/train_scratch_hyenadna.py" ]]; then
            HYENA_DIR="$(cd -- "$candidate" && pwd)"
            break
        fi
    done
fi
: "${HYENA_DIR:?Set HYENA_DIR to the directory containing train_scratch_hyenadna.py}"
if type module >/dev/null 2>&1; then
    module load cuda/12.8
    module load python/3.12.9
fi
PYTHON="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"
DATASET_DIR="${DATASET_DIR:-$HOME/datasets/datasets_by_task/variant_effect_prediction/glrb/variant_effect_pathogenic_clinvar}"
GENOME_PATH="${GENOME_PATH:-$HOME/datasets/reference/hg38.fa}"
MODE="${MODE:-finetune}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$HYENA_DIR/rf_tokenized_checkpoints/scratch_hyena_${MODE}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
GENOME_CACHE="${GENOME_CACHE:-$CHECKPOINT_DIR/genome_data}"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 1; }
[[ -f "$GENOME_PATH" ]] || { echo "Missing hg38 FASTA: $GENOME_PATH" >&2; exit 1; }
[[ -f "$DATASET_DIR/dataset_dict.json" ]] || { echo "Missing ClinVar DatasetDict: $DATASET_DIR" >&2; exit 1; }
[[ ! -e "$CHECKPOINT_DIR" || -z "$(find "$CHECKPOINT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
    echo "Checkpoint directory is not empty: $CHECKPOINT_DIR" >&2; exit 1;
}
"$PYTHON" -c 'import torch, torchvision, datasets, pandas, pyarrow, sklearn, einops, transformers, matplotlib'
if [[ "$MODE" == probe ]]; then
    "$PYTHON" -c 'import xgboost, joblib' || {
        echo 'Probe mode requires xgboost and joblib in HYENA_PYTHON.' >&2; exit 1;
    }
fi
args=(
    --dataset_dir "$DATASET_DIR"
    --genome_path "$GENOME_PATH"
    --checkpoint_dir "$CHECKPOINT_DIR"
    --genome_cache "$GENOME_CACHE"
    --mode "$MODE"
    --context_length "${CONTEXT_LENGTH:-2048}"
    --prompt_tokens "${PROMPT_TOKENS:-100}"
    --pooling "${POOLING:-auto}"
    --pretrain_length "${PRETRAIN_LENGTH:-32768}"
    --pretrain_epochs "${PRETRAIN_EPOCHS:-1}"
    --pretrain_steps "${PRETRAIN_STEPS:-0}"
    --pretrain_batch_size "${PRETRAIN_BATCH_SIZE:-1}"
    --grad_accum_steps "${GRAD_ACCUM_STEPS:-64}"
    --batch_size "${BATCH_SIZE:-4}"
    --epochs "${EPOCHS:-20}"
    --lr "${FINETUNE_LR:-0.00005}"
    --seed "${SEED:-42}"
    --num_workers "${NUM_WORKERS:-0}"
    --device cuda
)
if [[ -n "${PRETRAIN_CHECKPOINT:-}" ]]; then
    [[ -f "$PRETRAIN_CHECKPOINT" ]] || { echo "Missing own pretraining checkpoint: $PRETRAIN_CHECKPOINT" >&2; exit 1; }
    args+=(--pretrain_checkpoint "$PRETRAIN_CHECKPOINT")
fi
if [[ "${RC_AUG:-0}" == 1 ]]; then args+=(--rc_aug); fi
if [[ "${PRETRAIN_ONLY:-0}" == 1 ]]; then args+=(--pretrain_only); fi
cd "$HYENA_DIR"
"$PYTHON" -u train_scratch_hyenadna.py "${args[@]}" "$@"
