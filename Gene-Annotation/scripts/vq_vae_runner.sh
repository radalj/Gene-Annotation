#!/bin/bash
#SBATCH --job-name=vqvae_gpu
#SBATCH --account=cuda
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=vqvae_gpu_%j.out
#SBATCH --error=vqvae_gpu_%j.err
#SBATCH --mem=100GB

set -euo pipefail

# SLURM_SUBMIT_DIR is normally scripts/, but allow submission from the project
# root too.
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -f "$SUBMIT_DIR/VQ-VAE.py" ]; then
    PROJECT_DIR="$SUBMIT_DIR"
else
    PROJECT_DIR="$(cd "$SUBMIT_DIR/.." && pwd)"
fi
if [ ! -f "$PROJECT_DIR/VQ-VAE.py" ]; then
    echo "ERROR: Could not find VQ-VAE.py from $SUBMIT_DIR" >&2
    exit 1
fi
cd "$PROJECT_DIR"

echo "========================================="
echo "Starting VQ-VAE Training at $(date)"
echo "========================================="
echo "Node: $SLURM_NODELIST"
echo "Partition: $SLURM_JOB_PARTITION"
echo "========================================="

export PYTHONUNBUFFERED=1

# Load modules
module load cuda/12.8
module load python/3.12.9

# Keep a dedicated environment so a CPU-only user-site PyTorch cannot shadow
# the CUDA build. Reuse it on later jobs; set VQVAE_VENV to override the path.
export VQVAE_VENV="${VQVAE_VENV:-$HOME/vqvae-gpu}"
export PYTHONNOUSERSITE=1
if [ ! -f "$VQVAE_VENV/bin/activate" ]; then
    echo "Creating GPU environment: $VQVAE_VENV"
    python -m venv "$VQVAE_VENV"
fi
source "$VQVAE_VENV/bin/activate"
python -m pip install --upgrade pip

# Install/repair CUDA-enabled PyTorch only when missing or CPU-only. This wheel
# supports Ampere GPUs such as the RTX A5000 and also works with the loaded 12.8
# driver through CUDA's backward compatibility.
if ! python - <<'PY'
import torch
if torch.version.cuda is None:
    raise SystemExit("PyTorch is missing or CPU-only")
PY
then
    echo "Installing CUDA-enabled PyTorch 2.7.1 (CUDA 11.8 wheel)."
    python -m pip install --upgrade "torch==2.7.1" \
        --index-url https://download.pytorch.org/whl/cu118
fi

# Ensure all third-party imports used by VQ-VAE.py are available. The local
# evaluate.py and config.py are project files and do not come from PyPI.
if ! python - <<'PY'
import importlib.util
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version
modules = ("numpy", "pandas", "pyarrow", "matplotlib", "umap", "sklearn", "numexpr", "bottleneck")
missing = [name for name in modules if importlib.util.find_spec(name) is None]
for package, minimum in (("numexpr", "2.10.2"), ("bottleneck", "1.4.2")):
    try:
        if Version(version(package)) < Version(minimum):
            missing.append(package)
    except PackageNotFoundError:
        missing.append(package)
if missing:
    raise SystemExit(1)
PY
then
    echo "Installing missing VQ-VAE Python dependencies."
    python -m pip install numpy pandas pyarrow matplotlib umap-learn scikit-learn \
        'numexpr>=2.10.2' 'bottleneck>=1.4.2'
fi

# CUDA-enabled PyTorch is not enough: require a working GPU and execute a real
# CUDA kernel before starting the long training job.
python - <<'PY'
import sys
import torch
print(f"Python: {sys.executable}")
print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}")
if torch.version.cuda is None or not torch.cuda.is_available():
    raise SystemExit("ERROR: PyTorch cannot access CUDA; refusing to run training on CPU.")
torch.ones(1, device="cuda").add_(1)
torch.cuda.synchronize()
print(f"GPU check passed: {torch.cuda.get_device_name(0)}")
PY

echo "=== GPU Information ==="
nvidia-smi
echo "======================="

# ============================================================
# Paths
# ============================================================
# CADD PCA parquet chunks (override with CADD_PCA_DIR if stored elsewhere).
INPUT_PATH="${CADD_PCA_DIR:-$HOME/datasets/cadd_pca}"
echo "Input path: $INPUT_PATH"
echo "Training one pathogenic downstream model for each Ref base (A/T/G/C)."
echo "======================="

python -u "$PROJECT_DIR/VQ-VAE.py" "$INPUT_PATH" \
    --pca \
    --no-autotune \
    --num-embeddings 256 \
    --embedding-dim 64 \
    --hidden-dim 128 \
    --batch-size 512 \
    --epochs-per-chunk 1

status=$?

if [ $status -eq 0 ]; then
    echo "========================================="
    echo "VQ-VAE completed successfully at $(date)"
    echo "========================================="
else
    echo "========================================="
    echo "VQ-VAE failed with exit code $status"
    echo "========================================="
    exit $status
fi
