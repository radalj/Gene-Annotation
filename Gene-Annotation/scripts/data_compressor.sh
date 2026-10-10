#!/bin/bash
#SBATCH --job-name=cadd_pca
#SBATCH --account=adelab
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=512G
#SBATCH --time=200:00:00
#SBATCH --output=cadd_pca%j.out
#SBATCH --error=cadd_pca%j.err

WORK_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$WORK_DIR"

if [ -f "../data_pca_runner.py" ]; then
    PCA_RUNNER="../data_pca_runner.py"
elif [ -f "data_pca_runner.py" ]; then
    PCA_RUNNER="data_pca_runner.py"
else
    echo "ERROR: Cannot find data_pca_runner.py from submission directory: $WORK_DIR"
    exit 2
fi

echo "========================================="
echo "Starting PCA at $(date)"
echo "========================================="
echo "Host: $(hostname)"
echo "CPU Cores: $(nproc)"
echo "Memory: $(free -h | awk '/Mem:/ {print $2}')"
echo "========================================="

export PYTHONUNBUFFERED=1

# Load Python
module load python/3.12 2>/dev/null || \
module load python/3.11 2>/dev/null || \
module load python/3.9 2>/dev/null

echo "Running PCA..."

python "$PCA_RUNNER" "$HOME/datasets/cadd" \
    --variance-threshold 0.90 \
    --sample-files 10 \
    --output-dir "$HOME/datasets/cadd_pca" \
    --save-model

status=$?

echo "========================================="
if [ $status -eq 0 ]; then
    echo "PCA completed successfully."
else
    echo "PCA failed with exit code $status."
fi
echo "Finished at $(date)"
echo "========================================="

exit $status
