#!/usr/bin/env bash
#SBATCH --job-name=hyena_screen
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=125G
#SBATCH --time=7-00:00:00
#SBATCH --output=hyena_screen_%A_%a.out
#SBATCH --error=hyena_screen_%A_%a.err

# Submit --array=0-1 for matched base-only and K-means runs.
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
HYENA_DIR="${HYENA_DIR:-$HOME/Gene-Annotation/hyena-dna}"
cd "$HYENA_DIR"
MODE="${SCREEN_TOKEN_MODE:-}"
if [[ -z "$MODE" ]]; then
    case "${SLURM_ARRAY_TASK_ID:-0}" in
        0) MODE=base_only ;;
        1) MODE=kmeans ;;
        *) echo 'Use --array=0-1 or set SCREEN_TOKEN_MODE explicitly' >&2; exit 2 ;;
    esac
fi
case "$MODE" in
    base_only) TOKENS='' ;;
    kmeans) TOKENS="${SCREEN_TOKENS_DIR:-$HOME/Gene-Annotation/Gene-Annotation/tokens/Kmeans/screen}" ;;
    vqvae) TOKENS="${SCREEN_TOKENS_DIR:-$HOME/Gene-Annotation/Gene-Annotation/tokens/VQVAE/screen}" ;;
    *) echo 'SCREEN_TOKEN_MODE must be base_only, kmeans, or vqvae' >&2; exit 2 ;;
esac
RUN_ID="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)_$$}_${SLURM_ARRAY_TASK_ID:-single}"
OUTPUT_ROOT="${SCREEN_OUTPUT_ROOT:-$HYENA_DIR/screen_checkpoints}"
OUTPUT="$OUTPUT_ROOT/$MODE/run_$RUN_ID"
mkdir -p "$HYENA_DIR/screen_logs" "$OUTPUT_ROOT/$MODE"
LOG_STEM="$HYENA_DIR/screen_logs/${MODE}_$RUN_ID"
exec > >(tee "$LOG_STEM.out") 2> >(tee "$LOG_STEM.err" >&2)
BED="${SCREEN_BED:-$HOME/datasets/screen_ccre_grch38_registry_v4/GRCh38-cCREs.all.bed}"
FASTA="${SCREEN_GENOME_PATH:-$HOME/datasets/reference/hg38.fa}"
[[ -f "$BED" && -e "$FASTA" ]] || { echo 'SCREEN BED or reference FASTA is missing' >&2; exit 1; }
[[ ! -e "$OUTPUT" ]] || { echo "Output already exists: $OUTPUT" >&2; exit 1; }
if [[ "$MODE" != base_only ]]; then
    [[ -d "$TOKENS" ]] || { echo "Missing SCREEN tokens: $TOKENS" >&2; exit 1; }
    count=$(find "$TOKENS" -maxdepth 1 -type f -name '*.parquet' | wc -l)
    [[ "$count" -eq "${SCREEN_EXPECTED_TOKEN_CHUNKS:-240}" ]] || {
        echo "Incomplete token stream: $count chunks in $TOKENS" >&2; exit 1;
    }
fi
if type module >/dev/null 2>&1; then
    module load cuda/12.8
    module load python/3.12.9
fi
PYTHON="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"
# Reuse the working environment without modifying packages used by running jobs.
"$PYTHON" - <<'PY'
import torch, torchvision, pandas, pyarrow, sklearn
from train_tokenized_hyena_rf import SmallJointHyena
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable in HYENA_PYTHON')
major, minor = torch.cuda.get_device_capability(0)
if f'sm_{major}{minor}' not in torch.cuda.get_arch_list():
    raise SystemExit('Installed PyTorch does not support the allocated GPU; use a compatible HYENA_PYTHON')
x = torch.randn(16, 16, device='cuda', requires_grad=True)
x.square().sum().backward()
torch.cuda.synchronize()
print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__)
PY
echo "SCREEN mode=$MODE; BED=$BED; tokens=$TOKENS; output=$OUTPUT"
"$PYTHON" -u train_screen_hyena.py \
    --screen_bed "$BED" --genome_path "$FASTA" \
    --token_mode "$MODE" --tokens_dir "$TOKENS" --checkpoint_dir "$OUTPUT" \
    --length "${SCREEN_LENGTH:-512}" --seed "${SCREEN_SEED:-42}" \
    --epochs "${SCREEN_EPOCHS:-20}" --batch_size "${SCREEN_BATCH_SIZE:-16}" \
    --num_workers "${SCREEN_NUM_WORKERS:-0}" \
    --pretrain_epochs "${SCREEN_PRETRAIN_EPOCHS:-1}" \
    --pretrain_length "${SCREEN_PRETRAIN_LENGTH:-32768}" \
    --pretrain_batch_size "${SCREEN_PRETRAIN_BATCH_SIZE:-1}" \
    --grad_accum_steps "${SCREEN_GRAD_ACCUM_STEPS:-64}" \
    "$@"
