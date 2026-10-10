#!/usr/bin/env bash
#SBATCH --job-name=hyena_vqvae_glrb
#SBATCH --account=cuda
#SBATCH --output=hyena_vqvae_glrb_%j.out
#SBATCH --error=hyena_vqvae_glrb_%j.err
#SBATCH --time=72:00:00
#SBATCH --mem=125G
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Genome-wide nucleotide pretraining followed by ClinVar fine-tuning.
# Use sbatch --array=0-2 to run base_only, vqvae and kmeans with common settings.
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${HYENA_DIR:-}" ]]; then
    SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
    for candidate in "$SUBMIT_DIR" "$SUBMIT_DIR/hyena-dna" "$SUBMIT_DIR/.." "$SCRIPT_DIR/.."; do
        if [[ -f "$candidate/train_tokenized_hyena_rf.py" ]]; then
            HYENA_DIR="$(cd -- "$candidate" && pwd)"
            break
        fi
    done
fi
: "${HYENA_DIR:?Set HYENA_DIR to the directory containing train_tokenized_hyena_rf.py}"
cd "$HYENA_DIR"

DATASET_DIR="${DATASET_DIR:-$HOME/datasets/datasets_by_task/variant_effect_prediction/glrb/variant_effect_pathogenic_clinvar}"
if [[ -z "${TOKEN_MODE:-}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    case "$SLURM_ARRAY_TASK_ID" in
        0) TOKEN_MODE=base_only ;;
        1) TOKEN_MODE=vqvae ;;
        2) TOKEN_MODE=kmeans ;;
        *) echo "Use --array=0-2 for the three representations" >&2; exit 1 ;;
    esac
fi
TOKEN_MODE="${TOKEN_MODE:-vqvae}"
GENOME_PATH="${GENOME_PATH:-$HOME/Gene-Annotation/Gene-Annotation/reconstructed_genome_from_tokens}"
case "$TOKEN_MODE" in
    vqvae) DEFAULT_TOKENS_DIR="$HOME/Gene-Annotation/Gene-Annotation/tokens/VQVAE" ;;
    kmeans) DEFAULT_TOKENS_DIR="$HOME/Gene-Annotation/Gene-Annotation/tokens/Kmeans" ;;
    base_only) DEFAULT_TOKENS_DIR="" ;;
    *) echo "TOKEN_MODE must be vqvae, kmeans, or base_only" >&2; exit 1 ;;
esac
TOKENS_DIR="${TOKENS_DIR:-$DEFAULT_TOKENS_DIR}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$HYENA_DIR/rf_tokenized_checkpoints/${TOKEN_MODE}_glrb_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
if [[ -n "${GENOME_CACHE_ROOT:-}" ]]; then
    GENOME_CACHE="$GENOME_CACHE_ROOT/$TOKEN_MODE"
else
    GENOME_CACHE="${GENOME_CACHE:-$CHECKPOINT_DIR/genome_data}"
fi

[[ -f "$DATASET_DIR/dataset_dict.json" ]] || { echo "Missing GLRB dataset: $DATASET_DIR" >&2; exit 1; }
[[ -e "$GENOME_PATH" ]] || {
    echo "Missing genome FASTA file/directory: $GENOME_PATH" >&2
    echo "Reconstruct it with Gene-Annotation/reconstruct_hg38.py or set GENOME_PATH to your reference FASTA." >&2
    exit 1
}
if [[ "$TOKEN_MODE" != base_only ]]; then
    [[ -d "$TOKENS_DIR" ]] || { echo "Missing $TOKEN_MODE token directory: $TOKENS_DIR" >&2; exit 1; }
    find "$TOKENS_DIR" -maxdepth 1 -type f -name '*.parquet' -print -quit | grep -q . || {
        echo "No token Parquet files found directly under: $TOKENS_DIR" >&2
        exit 1
    }
fi
[[ ! -e "$CHECKPOINT_DIR" || -z "$(find "$CHECKPOINT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
    echo "Checkpoint directory is not empty: $CHECKPOINT_DIR" >&2
    echo "Set CHECKPOINT_DIR to a new directory; existing runs are protected." >&2
    exit 1
}

if type module >/dev/null 2>&1; then
    module load cuda/12.8
    module load python/3.12.9
fi

VQVAE_VENV="${VQVAE_VENV:-$HOME/vqvae-gpu}"
if [[ ! -x "$VQVAE_VENV/bin/python" ]]; then
    echo "Creating the shared VQ-VAE GPU environment: $VQVAE_VENV"
    python3 -m venv "$VQVAE_VENV"
fi
PYTHON="${HYENA_PYTHON:-$VQVAE_VENV/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Python executable not found: $PYTHON" >&2; exit 1; }
export PIP_REQUIRE_VIRTUALENV=true

# Reuse the CUDA-enabled PyTorch build used by VQ-VAE token generation.
# CUDA 11.8 wheels run on the cluster's CUDA 12.8 module and support V100.
if ! "$PYTHON" - <<'PYTORCH'
import torch
if torch.version.cuda is None:
    raise SystemExit("PyTorch is CPU-only")
if torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0):
    if "sm_70" not in torch.cuda.get_arch_list():
        raise SystemExit("PyTorch wheel does not support the allocated V100")
PYTORCH
then
    echo "Installing VQ-VAE-compatible CUDA PyTorch and torchvision."
    "$PYTHON" -m pip install --upgrade pip
    "$PYTHON" -m pip install --upgrade \
        "torch==2.7.1" "torchvision==0.22.1" \
        --index-url https://download.pytorch.org/whl/cu118
fi

HYENA_REQUIREMENTS=(
    numpy pandas pyarrow scikit-learn matplotlib einops omegaconf packaging
    'transformers>=4.40,<5' 'huggingface_hub>=0.34,<1'
    'datasets>=4.8,<5' 'dill>=0.4.1,<0.4.2'
)
check_training_dependencies() {
    "$PYTHON" - "${HYENA_REQUIREMENTS[@]}" <<'PYDEPS'
import sys
from importlib.metadata import version
from packaging.requirements import Requirement
for spec in sys.argv[1:]:
    requirement = Requirement(spec)
    installed = version(requirement.name)
    if not requirement.specifier.contains(installed):
        raise SystemExit(f"Need {spec}; found {installed}")
import numpy, pandas, pyarrow, sklearn, matplotlib, einops, omegaconf, joblib
import transformers, huggingface_hub, datasets, dill, torchvision
from torchvision.ops import StochasticDepth
from standalone_hyenadna import CharacterTokenizer, HyenaDNAModel
PYDEPS
}
if ! check_training_dependencies; then
    echo "Installing missing or incompatible HyenaDNA training dependencies."
    "$PYTHON" -m pip install "${HYENA_REQUIREMENTS[@]}"
    # torchvision must match the VQ-VAE PyTorch CUDA wheel.
    "$PYTHON" -m pip install "torchvision==0.22.1" \
        --index-url https://download.pytorch.org/whl/cu118
    check_training_dependencies
fi

"$PYTHON" - <<'PYGPU'
import sys, torch
print(f"Python: {sys.executable}; torch {torch.__version__}; CUDA build {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; check the Slurm GPU allocation and NVIDIA driver")
torch.cuda.synchronize()
print(f"GPU check passed: {torch.cuda.get_device_name(0)}")
PYGPU

printf 'Genome: %s\nClinVar: %s\nToken mode: %s\nAnnotation tokens: %s\nOutput: %s\n' \
    "$GENOME_PATH" "$DATASET_DIR" "$TOKEN_MODE" "$TOKENS_DIR" "$CHECKPOINT_DIR"
mkdir -p "$CHECKPOINT_DIR"
"$PYTHON" -u train_tokenized_hyena_rf.py \
    --dataset_dir "$DATASET_DIR" \
    --genome_path "$GENOME_PATH" \
    --genome_cache "$GENOME_CACHE" \
    --tokens_dir "$TOKENS_DIR" \
    --token_mode "$TOKEN_MODE" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --device cuda \
    --val_frac "${VAL_FRAC:-0.1}" \
    --seed "${SEED:-42}" \
    --num_workers "${NUM_WORKERS:-0}" \
    --batch_size "${BATCH_SIZE:-4}" \
    --pretrain_epochs "${PRETRAIN_EPOCHS:-1}" \
    --pretrain_steps "${PRETRAIN_STEPS:-0}" \
    --pretrain_length "${PRETRAIN_LENGTH:-2048}" \
    --pretrain_lr "${PRETRAIN_LR:-0.0006}" \
    --grad_accum_steps "${GRAD_ACCUM_STEPS:-16}" \
    --pretrain_eval_every "${PRETRAIN_EVAL_EVERY:-1000}" \
    --pretrain_eval_windows "${PRETRAIN_EVAL_WINDOWS:-2048}" \
    --weight_decay "${WEIGHT_DECAY:-0.1}" \
    --warmup_fraction "${WARMUP_FRACTION:-0.1}" \
    --lr "${FINETUNE_LR:-0.00005}" \
    --epochs "${EPOCHS:-20}" \
    --d_model "${D_MODEL:-256}" \
    --n_layer "${N_LAYER:-4}" \
    --d_inner "${D_INNER:-1024}" \
    "$@"
