#!/bin/bash
#SBATCH --job-name=data_cleaner_pca
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --time=48:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --partition=long_mdbf
#SBATCH --qos=long_mdbf

cd $SLURM_SUBMIT_DIR

echo "========================================="
echo "Starting Data Cleaner with PCA at $(date)"
echo "========================================="

export PYTHONUNBUFFERED=1

module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null

# Run with PCA (30 components)
python3 -u ../data_cleaner.py ../data/whole_genome_first10G_noheader.tsv \
    --n-components 30

# Or with different number of components
# python3 -u ../data_cleaner.py ../data/whole_genome_first10G_noheader.tsv \
#     --fill-defaults \
#     --n-components 100 \
#     --output-path ../data/cleaned_pca100.tsv

if [ $? -eq 0 ]; then
    echo "========================================="
    echo "Data cleaning with PCA completed at $(date)"
    echo "========================================="
else
    echo "========================================="
    echo "ERROR: Job failed at $(date)"
    echo "========================================="
    exit 1
fi
