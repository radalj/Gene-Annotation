#!/usr/bin/env bash
#SBATCH --job-name=hyena_glrb
#SBATCH --account=cuda
#SBATCH --output=hyena_glrb_%j.out
#SBATCH --error=hyena_glrb_%j.err
#SBATCH --time=72:00:00
#SBATCH --mem=125G
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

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
GENOME_PATH="${GENOME_PATH:-$HOME/datasets/reference/hg38.fa}"
PRETRAIN_LENGTH="${PRETRAIN_LENGTH:-32768}"
case "$TOKEN_MODE" in
    vqvae) DEFAULT_TOKENS_DIR="$HOME/Gene-Annotation/Gene-Annotation/tokens/VQVAE" ;;
    kmeans) DEFAULT_TOKENS_DIR="$HOME/Gene-Annotation/Gene-Annotation/tokens/Kmeans" ;;
    base_only) DEFAULT_TOKENS_DIR="" ;;
    *) echo "TOKEN_MODE must be vqvae, kmeans, or base_only" >&2; exit 1 ;;
esac
# Slurm reads #SBATCH lines before shell variables are set. Write the actual
# training output to mode-specific files after the array task selects its mode.
LOG_DIR="${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}"
RUN_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    RUN_ID="${RUN_ID}_${SLURM_ARRAY_TASK_ID}"
fi
LOG_STEM="$LOG_DIR/hyena_${TOKEN_MODE}_glrb_${RUN_ID}"
exec > >(tee "$LOG_STEM.out") 2> >(tee "$LOG_STEM.err" >&2)
if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v scontrol >/dev/null 2>&1; then
    scontrol update "JobId=$SLURM_JOB_ID" "JobName=hyena_${TOKEN_MODE}_glrb" >/dev/null 2>&1 || true
fi
printf 'Mode-specific logs: %s.out and %s.err\n' "$LOG_STEM" "$LOG_STEM"
TOKENS_DIR="${TOKENS_DIR:-$DEFAULT_TOKENS_DIR}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$HYENA_DIR/rf_tokenized_checkpoints/${TOKEN_MODE}_glrb_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
if [[ -n "${GENOME_CACHE_ROOT:-}" ]]; then
    GENOME_CACHE="$GENOME_CACHE_ROOT/$TOKEN_MODE/length_${PRETRAIN_LENGTH}"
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

# Ensure that the installed PyTorch wheel supports the ALLOCATED GPU.
# In particular, NVIDIA Blackwell (sm_120) needs a CUDA 12.8-enabled wheel.
# Simply detecting the GPU or calling torch.cuda.synchronize() is not enough.
check_torch_gpu() {
    "$PYTHON" - <<'PYTORCH'
import sys
try:
    import torch
    import torchvision
    from torchvision.ops import StochasticDepth

    print(f"Python: {sys.executable}")
    print(f"PyTorch: {torch.__version__}; torchvision: {torchvision.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("No CUDA-enabled PyTorch / CUDA GPU is available")

    major, minor = torch.cuda.get_device_capability(0)
    gpu_arch = f"sm_{major}{minor}"
    wheel_arches = torch.cuda.get_arch_list()
    print(f"Allocated GPU: {torch.cuda.get_device_name(0)} ({gpu_arch})")
    print(f"Wheel architectures: {wheel_arches}")
    if gpu_arch not in wheel_arches:
        raise RuntimeError(f"PyTorch does not contain CUDA kernels for {gpu_arch}")

    # Exercise real GPU kernels, including the operations used in genome_pretraining.py.
    x = torch.arange(1000, device="cuda", dtype=torch.long)
    z = ((x - 3) // 9).masked_fill(x < 3, -100)
    assert z[0].item() == -100
    a = torch.randn(64, 64, device="cuda", requires_grad=True)
    (a @ a).square().mean().backward()
    torch.cuda.synchronize()
    print("PyTorch/torchvision GPU test PASSED")
except Exception as exc:
    print(f"PyTorch/torchvision GPU test FAILED: {exc}", file=sys.stderr)
    sys.exit(1)
PYTORCH
}

if check_torch_gpu; then
    echo "Compatible PyTorch and torchvision already installed; skipping installation."
else
    # PyTorch 2.7.1 + torchvision 0.22.1 have matching official cu128 wheels.
    # If compute nodes cannot reach the wheel server, install these packages
    # into $VQVAE_VENV on the LOGIN node and then resubmit.
    echo "Installing PyTorch 2.7.1 and torchvision 0.22.1 (CUDA 12.8)..."
    if ! "$PYTHON" -m pip install --force-reinstall \
        'torch==2.7.1' 'torchvision==0.22.1' \
        --index-url https://download.pytorch.org/whl/cu128; then
        echo "ERROR: CUDA 12.8 PyTorch installation failed." >&2
        echo "If compute nodes have no internet access, install in $VQVAE_VENV from a login node, then resubmit." >&2
        exit 1
    fi
    if ! check_torch_gpu; then
        echo "ERROR: PyTorch installation completed, but CUDA kernels still cannot execute on this GPU." >&2
        exit 1
    fi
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
    # Do not reinstall a CUDA 11.8 torchvision wheel here: doing so could
    # silently pull torch back to an incompatible CUDA build on Blackwell.
    check_training_dependencies
fi

# Dependency installation should not have changed the PyTorch CUDA build.
check_torch_gpu || { echo "ERROR: CUDA compatibility was lost after installing dependencies." >&2; exit 1; }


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
    --pretrain_length "$PRETRAIN_LENGTH" \
    --pretrain_batch_size "${PRETRAIN_BATCH_SIZE:-1}" \
    --pretrain_lr "${PRETRAIN_LR:-0.0006}" \
    --grad_accum_steps "${GRAD_ACCUM_STEPS:-64}" \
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
