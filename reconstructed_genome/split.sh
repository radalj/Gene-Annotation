#!/bin/bash
#SBATCH --job-name=split_fasta
#SBATCH --account=adelab
#SBATCH --output=split_fasta_%j.out
#SBATCH --error=split_fasta_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --partition=genomics
#SBATCH --qos=adelab

# Set paths
COMBINED_FASTA="../reconstructed_genome/hg38_reconstructed_combined.fa"
OUTPUT_DIR="../reconstructed_genome"

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "Starting FASTA splitting at $(date)"

# Run the splitter
python split_fasta.py "$COMBINED_FASTA" "$OUTPUT_DIR"

echo "FASTA splitting completed at $(date)"
echo "Files created:"
ls -lh "$OUTPUT_DIR"/*.fa 2>/dev/null | head -20 || echo "No files found"