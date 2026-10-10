#!/bin/bash
#SBATCH --job-name=kmeans_feature
#SBATCH --output=kmeans_feature.out
#SBATCH --error=kmeans_feature.err
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --partition=mid_mdbf
#SBATCH --qos=mid_mdbf

cd $SLURM_SUBMIT_DIR

echo "========================================="
echo "Starting KMEANS at $(date)"
echo "========================================="

export PYTHONUNBUFFERED=1

module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null

# Activate environment
source $HOME/myenv/bin/activate 2>/dev/null || source venv/bin/activate 2>/dev/null

# Run with parameters
python3 -u ../minibatch_Kmeans.py ../data/whole_genome_first10G_noheader_Cleaned.tsv \

# Check status
if [ $? -eq 0 ]; then
    echo "========================================="
    echo "KMEANS completed successfully at $(date)"
    echo "========================================="
else
    echo "========================================="
    echo "ERROR: KMEANS failed at $(date)"
    echo "========================================="
    exit 1
fi

