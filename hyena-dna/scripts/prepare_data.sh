#!/bin/bash
#SBATCH --job-name=prepare_clinvar_data
#SBATCH --account=adelab
#SBATCH --output=prepare_data_%j.out
#SBATCH --error=prepare_data_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --partition=genomics
#SBATCH --qos=adelab

cd $SLURM_SUBMIT_DIR

echo "Starting data preparation at $(date)"
export PYTHONUNBUFFERED=1

module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python/3.10 2>/dev/null

# Set paths
GENOME_DIR="../../reconstructed_genome"
TSV_FILE="../../test_data/clinAD_0p1_301225.tsv"  # Adjust if needed
OUTPUT_DIR="../data/clinvar"

# Optional parameters
WINDOW=1000
TEST_FRAC=0.2
SEED=42

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

# Check if files exist
if [ ! -f "$TSV_FILE" ]; then
    echo "Error: TSV file not found at $TSV_FILE"
    echo "Looking for TSV files in ../.."
    find ../.. -name "*.tsv" -type f 2>/dev/null | head -10
    exit 1
fi

if [ ! -d "$GENOME_DIR" ]; then
    echo "Error: Genome directory not found at $GENOME_DIR"
    ls -la ../../reconstructed_genome/*.fa 2>/dev/null | head -5
    exit 1
fi

echo "Running prepare_data.py with:"
echo "  TSV file: $TSV_FILE"
echo "  Genome dir: $GENOME_DIR"
echo "  Window size: $WINDOW"
echo "  Test fraction: $TEST_FRAC"
echo "  Seed: $SEED"
echo "  Output dir: $OUTPUT_DIR"
echo ""

# Run the Python script
python ../prepare_data.py \
    --tsv "$TSV_FILE" \
    --genome_dir "$GENOME_DIR" \
    --window "$WINDOW" \
    --out_dir "$OUTPUT_DIR" \
    --test_frac "$TEST_FRAC" \
    --seed "$SEED"

echo "Data preparation completed at $(date)"