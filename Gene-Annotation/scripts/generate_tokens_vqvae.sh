#!/bin/bash
#SBATCH --job-name=tokens_vqvae
#SBATCH --account=cuda
#SBATCH --output=tokens_vqvae_%j.out
#SBATCH --error=tokens_vqvae_%j.err
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=96:00:00

set -eo pipefail

# SLURM runs a temporary copy of this script, so resolve the project from the
# submission directory (either the repository root or its scripts directory).
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${GENE_ANNOTATION_DIR:-}" ]; then
    PROJECT_DIR="$GENE_ANNOTATION_DIR"
elif [ -f "$SUBMIT_DIR/predict_vqvae.py" ]; then
    PROJECT_DIR="$SUBMIT_DIR"
else
    PROJECT_DIR="$(cd "$SUBMIT_DIR/.." && pwd)"
fi
if [ ! -f "$PROJECT_DIR/predict_vqvae.py" ]; then
    echo "ERROR: set GENE_ANNOTATION_DIR to the project containing predict_vqvae.py"
    exit 1
fi
cd "$PROJECT_DIR"

echo "========================================="
echo "Starting VQ-VAE Token Generation at $(date)"
echo "========================================="
echo "Node: $SLURM_NODELIST"
echo "Partition: $SLURM_JOB_PARTITION"
echo "========================================="

export PYTHONUNBUFFERED=1

# Load modules
module load cuda/12.8
module load python/3.12.9

# Use an isolated, persistent environment so the module/user-site CPU-only
# torch installation cannot shadow our GPU packages. Reuse it on later jobs.
export VQVAE_VENV="${VQVAE_VENV:-$HOME/vqvae-gpu}"
export PYTHONNOUSERSITE=1
if [ ! -f "$VQVAE_VENV/bin/activate" ]; then
    echo "Creating GPU environment: $VQVAE_VENV"
    python -m venv "$VQVAE_VENV"
fi
source "$VQVAE_VENV/bin/activate"

echo "Checking GPU libraries in $VQVAE_VENV"
if ! python - <<'PY'
import torch
if torch.version.cuda is None:
    raise SystemExit("Installed PyTorch is CPU-only")
# V100 is sm_70; some newer CUDA wheels omit this architecture.
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) == (7, 0) and "sm_70" not in torch.cuda.get_arch_list():
        raise SystemExit("Installed PyTorch wheel does not support this V100")
PY
then
    echo "Installing V100-compatible CUDA-enabled PyTorch (2.7.1, CUDA 11.8)."
    python -m pip install --upgrade pip
    if ! python -m pip install --upgrade "torch==2.7.1" \
        --index-url https://download.pytorch.org/whl/cu118; then
        echo "ERROR: GPU library installation failed; check network access and disk space."
        exit 1
    fi
fi

if ! python -c 'import numpy, pandas, pyarrow'; then
    echo "Installing token-generation dependencies."
    python -m pip install numpy pandas pyarrow
fi

# A CUDA build alone is insufficient: verify an actual GPU kernel before
# reading any of the large input chunks. Driver/allocation failures stop here.
python - <<'PY'
import sys
import torch
print(f"Python: {sys.executable}; PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA-enabled PyTorch cannot access the GPU. Check the GPU allocation and driver.")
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
source "$PROJECT_DIR/scripts/feature_profile.sh"
MODEL_DIR="$VQVAE_MODEL_PATH"
MODEL_A="$MODEL_DIR/${MODEL_PREFIX}_A_pathogenic_downstream_vqvae_256emb_64dim_chunked.pt"
MODEL_T="$MODEL_DIR/${MODEL_PREFIX}_T_pathogenic_downstream_vqvae_256emb_64dim_chunked.pt"
MODEL_C="$MODEL_DIR/${MODEL_PREFIX}_C_pathogenic_downstream_vqvae_256emb_64dim_chunked.pt"
MODEL_G="$MODEL_DIR/${MODEL_PREFIX}_G_pathogenic_downstream_vqvae_256emb_64dim_chunked.pt"
OUTPUT_DIR="$VQVAE_TOKEN_PATH"

echo "Input path: $INPUT_DIR"
echo "Model directory: $MODEL_DIR"
echo "Output path: $OUTPUT_DIR"

for model_path in "$MODEL_A" "$MODEL_T" "$MODEL_C" "$MODEL_G"; do
    if [ ! -f "$model_path" ]; then
        echo "ERROR: expected model file not found at $model_path"
        exit 1
    fi
done
echo "======================="

# ============================================================
# RUN TOKEN GENERATION (GPU inference, matching training features)
# ============================================================
status=0
python -u "$PROJECT_DIR/predict_vqvae.py" \
    "$INPUT_DIR" \
    "$MODEL_A" \
    "$OUTPUT_DIR" \
    --model-t "$MODEL_T" \
    --model-c "$MODEL_C" \
    --model-g "$MODEL_G" \
    --device cuda \
    --log-every 1 \
    "${FEATURE_ARGS[@]}" \
    --pattern "$INPUT_PATTERN" \
    --compression "snappy" || status=$?

if [ $status -eq 0 ]; then
    echo "========================================="
    echo "VQ-VAE token generation completed successfully at $(date)"
    echo "========================================="
else
    echo "========================================="
    echo "VQ-VAE token generation failed with exit code $status"
    echo "========================================="
    exit $status
fi
