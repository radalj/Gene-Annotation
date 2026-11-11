#!/bin/bash
#SBATCH --job-name=rsync_transfer
#SBATCH --output=rsync_%j.out
#SBATCH --error=rsync_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --account=adelab

rsync -avh --progress \
  --exclude='full_data_pca/' \
  full_data Gene-Annotation hyena-dna reconstructed_genome test_data venv \
  mabdulrahman@tosun.sabanciuniv.edu:/cta/users/mabdulrahman/Pure_files/
