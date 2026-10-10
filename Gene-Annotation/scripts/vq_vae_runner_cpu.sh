#!/bin/bash
#SBATCH --job-name=vqvae_cpu
#SBATCH --output=vq-vae.out
#SBATCH --error=vq-vae.err
#SBATCH --time=48:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --partition=long_mdbf
#SBATCH --qos=long_mdbf
#SBATCH --ntasks=1

cd "$SLURM_SUBMIT_DIR"

echo "========================================="
echo "Starting VQ-VAE (CPU) at $(date)"
echo "========================================="

export PYTHONUNBUFFERED=1

module load python/3.12

# Activate environment
source "$HOME/myenv/bin/activate" 2>/dev/null || \
source venv/bin/activate 2>/dev/null

# Force PyTorch to use CPU
export CUDA_VISIBLE_DEVICES=""

python3 -u ../VQ-VAE.py \
    ../data/whole_genome_first10G_noheader_Cleaned.tsv

if [ $? -eq 0 ]; then
    echo "========================================="
    echo "VQ-VAE completed successfully at $(date)"
    echo "========================================="
else
    echo "========================================="
    echo "ERROR: VQ-VAE failed at $(date)"
    echo "========================================="
    exit 1
fi
