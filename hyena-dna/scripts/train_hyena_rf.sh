#!/bin/bash
#SBATCH --job-name=hyena_raw_small
#SBATCH --account=cuda	
#SBATCH --output=hyena_rf%j.out
#SBATCH --error=hyena_rf%j.err
#SBATCH --time=72:00:00
#SBATCH --mem=100G
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Raw nucleotide baseline: no VQ-VAE/k-means tokens or reconstructed genome.
# Submit from hyena-dna, its scripts directory, or the Turkey project root.
set -euo pipefail
export PYTHONUNBUFFERED=1

if type module >/dev/null 2>&1; then
    module load cuda/12.8
    module load python/3.12.9
fi

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
if [[ -z "${HYENA_DIR:-}" ]]; then
    for candidate in "$SUBMIT_DIR" "$SUBMIT_DIR/hyena-dna" "$SUBMIT_DIR/.."; do
        if [[ -f "$candidate/train_hyena_rf.py" ]]; then
            HYENA_DIR="$(cd -- "$candidate" && pwd)"
            break
        fi
    done
fi
: "${HYENA_DIR:?Set HYENA_DIR to the directory containing train_hyena_rf.py}"
cd "$HYENA_DIR"

DATASET_DIR="${DATASET_DIR:-$HOME/datasets/datasets_by_task/variant_effect_prediction/glrb/variant_effect_pathogenic_clinvar}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-./rf_checkpoints/raw_small_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
if [[ -n "${TRAIN_CSV:-}" || -n "${TEST_CSV:-}" ]]; then
    : "${TRAIN_CSV:?Set both TRAIN_CSV and TEST_CSV for CSV mode}"
    : "${TEST_CSV:?Set both TRAIN_CSV and TEST_CSV for CSV mode}"
    for input in "$TRAIN_CSV" "$TEST_CSV"; do
        [[ -f "$input" ]] || { echo "Missing CSV: $input" >&2; exit 1; }
    done
    INPUT_ARGS=(--train_csv "$TRAIN_CSV" --test_csv "$TEST_CSV")
else
    [[ -f "$DATASET_DIR/dataset_dict.json" ]] || {
        echo "Missing saved dataset: $DATASET_DIR. Set DATASET_DIR to its location." >&2
        exit 1
    }
    INPUT_ARGS=(--dataset_dir "$DATASET_DIR")
fi
if [[ -n "${WINDOW:-}" ]]; then
    INPUT_ARGS+=(--window "$WINDOW")
fi

# Match the environments used by VQ-VAE, preferring its persistent GPU venv.
# Disable user-site imports so a CPU-only ~/.local torch cannot shadow it.
export PYTHONNOUSERSITE=1
export PIP_REQUIRE_VIRTUALENV=true
if [[ -n "${HYENA_PYTHON:-}" ]]; then
    if ! command -v "$HYENA_PYTHON" >/dev/null 2>&1; then
        echo "ERROR: HYENA_PYTHON does not exist: $HYENA_PYTHON" >&2
        echo "Unset HYENA_PYTHON to enable automatic environment selection." >&2
        exit 1
    fi
else
    if [[ -z "${HYENA_VENV:-}" ]]; then
        for candidate in \
            "${VQVAE_VENV:-$HOME/vqvae-gpu}" \
            "$HOME/Gene-Annotation/venv" \
            "$HOME/Gene-Annotation/Gene-Annotation/venv" \
            "$HOME/myenv"; do
            if [[ -x "$candidate/bin/python" ]]; then
                HYENA_VENV="$candidate"
                break
            fi
        done
        HYENA_VENV="${HYENA_VENV:-${VQVAE_VENV:-$HOME/vqvae-gpu}}"
    fi
    if [[ ! -x "$HYENA_VENV/bin/python" ]]; then
        echo "Creating GPU environment: $HYENA_VENV"
        python3 -m venv "$HYENA_VENV"
    fi
    HYENA_PYTHON="$HYENA_VENV/bin/python"
fi
printf 'Using Python: %s\n' "$HYENA_PYTHON"

# CUDA runtime libraries come with the PyTorch wheel; loading a CUDA module
# alone does not install them. Use the same V100-compatible build as VQ-VAE.
if ! "$HYENA_PYTHON" - <<'PYTORCH'
import torch
import torchvision
from torchvision.ops import StochasticDepth
if torch.version.cuda is None:
    raise SystemExit("Installed PyTorch is CPU-only")
if torch.cuda.is_available():
    capability = torch.cuda.get_device_capability()
    if capability == (7, 0) and "sm_70" not in torch.cuda.get_arch_list():
        raise SystemExit("Installed PyTorch does not support the allocated V100")
print(f"GPU libraries found: torch {torch.__version__}, torchvision {torchvision.__version__}")
PYTORCH
then
    echo "Installing CUDA PyTorch 2.7.1 and matching torchvision 0.22.1 (CUDA 11.8)."
    "$HYENA_PYTHON" -m pip install --upgrade pip
    if ! "$HYENA_PYTHON" -m pip install --upgrade --force-reinstall \
        "torch==2.7.1" "torchvision==0.22.1" \
        --index-url https://download.pytorch.org/whl/cu118; then
        echo "ERROR: CUDA package installation failed; check network access and disk space." >&2
        exit 1
    fi
fi

# Resolve these together: newer datasets/transformers releases can require
# incompatible huggingface_hub versions. Do not use the unrelated full repo
# requirements freeze, which also installs a different PyTorch build.
HYENA_REQUIREMENTS=(
    numpy pandas pyarrow scikit-learn matplotlib einops omegaconf packaging
    'transformers>=4.40,<5' 'huggingface_hub>=0.34,<1'
    'datasets>=4.8,<5' 'dill>=0.4.1,<0.4.2'
)
check_training_dependencies() {
    "$HYENA_PYTHON" - "${HYENA_REQUIREMENTS[@]}" <<'PYDEPS'
import sys
from importlib.metadata import version
from packaging.requirements import Requirement
for spec in sys.argv[1:]:
    requirement = Requirement(spec)
    installed = version(requirement.name)
    if not requirement.specifier.contains(installed):
        raise SystemExit(f"Need {spec}; found {installed}")
import numpy, pandas, pyarrow, sklearn, matplotlib, einops, omegaconf, joblib
import transformers, huggingface_hub, datasets, dill
from standalone_hyenadna import CharacterTokenizer, HyenaDNAModel
PYDEPS
}
if ! check_training_dependencies; then
    echo "Installing missing or incompatible Hyena training dependencies."
    "$HYENA_PYTHON" -m pip install "${HYENA_REQUIREMENTS[@]}"
    check_training_dependencies
fi

# Verify actual CUDA kernels, cuBLAS, cuFFT and backward before loading data.
# Driver or GPU-allocation problems must fail here, never fall back to CPU.
"$HYENA_PYTHON" - <<'PYGPU'
import sys
import torch
print(f"Python: {sys.executable}; PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: PyTorch cannot access CUDA. Check the Slurm GPU allocation and driver.")
x = torch.randn(2, 128, device="cuda", requires_grad=True)
y = torch.fft.irfft(torch.fft.rfft(x), n=128)
(y.square().mean() + (x @ x.T).square().mean()).backward()
torch.cuda.synchronize()
print(f"CUDA forward/backward check passed: {torch.cuda.get_device_name(0)}")
PYGPU

printf 'Raw-DNA Small training: %s\nOutput: %s\n' "$(date)" "$CHECKPOINT_DIR"
"$HYENA_PYTHON" -u train_hyena_rf.py \
    "${INPUT_ARGS[@]}" \
    --pretrained_model_name hyenadna-small-32k-seqlen \
    --download_pretrained \
    --backbone_mode "${BACKBONE_MODE:-finetune}" \
    --val_frac "${VAL_FRAC:-0.1}" \
    --seed "${SEED:-42}" \
    --batch_size "${BATCH_SIZE:-4}" \
    --epochs "${EPOCHS:-20}" \
    --lr 5e-5 \
    --weight_decay 0.1 \
    --device cuda \
    --n_estimators 100 \
    --max_features sqrt \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    "$@"
echo "Training completed at $(date)"
