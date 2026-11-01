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

FEATURE_PROFILE="${FEATURE_PROFILE:-clinvar}"
case "$FEATURE_PROFILE" in
    clinvar) DEFAULT_PCA_OUTPUT="$HOME/datasets/cadd_pca" ;;
    screen)
        echo 'SCREEN uses its 15 features without PCA. Submit kmeans_runner.sh or vq_vae_runner.sh with FEATURE_PROFILE=screen.' >&2
        exit 2 ;;
    *) echo "FEATURE_PROFILE must be clinvar or screen" >&2; exit 2 ;;
esac
CADD_INPUT_DIR="${CADD_INPUT_DIR:-$HOME/datasets/cadd}"
CADD_PCA_OUTPUT_DIR="${CADD_PCA_OUTPUT_DIR:-$DEFAULT_PCA_OUTPUT}"

python "$PCA_RUNNER" "$CADD_INPUT_DIR" \
    --feature-profile "$FEATURE_PROFILE" \
    --variance-threshold 0.90 \
    --sample-files 10 \
    --output-dir "$CADD_PCA_OUTPUT_DIR" \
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
