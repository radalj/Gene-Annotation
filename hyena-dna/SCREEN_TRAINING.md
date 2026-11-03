# SCREEN Hyena comparison

The SCREEN entry point is `train_screen_hyena.py`, launched by
`scripts/train_screen_hyena.sh`. It trains a new eight-class region classifier
(PLS, pELS, dELS, CA-CTCF, CA-H3K4me3, CA-TF, CA, TF), using 512 bp windows
centered on each BED region. It uses the GRCh38 FASTA as the coordinate authority.
Base-only and annotation modes use the same architecture, seed, initialization,
region splits, optimization settings, and causal genome-pretraining objective.

The existing ClinVar entry point is separate. SCREEN writes each run under
`screen_checkpoints/<base_only|kmeans|vqvae>/run_<job-id>_<task>/`. It refuses
existing run directories and uses a separate genome cache inside each run.
Logs go under `screen_logs/`, with job-specific Slurm logs in the submit directory.
`CHECKPOINT_DIR`, `DATASET_DIR`, `TOKENS_DIR`, and `GENOME_CACHE_ROOT` variables
from the ClinVar launcher are not used by the SCREEN launcher.

## Submit

Sync the new files to `~/Gene-Annotation/hyena-dna/` on Tosun, then:

```bash
cd ~/Gene-Annotation/hyena-dna/scripts
sbatch --array=0-1 train_screen_hyena.sh
```

Task 0 runs base-only; task 1 uses
`~/Gene-Annotation/Gene-Annotation/tokens/Kmeans/screen/`. The launcher requires
240 token chunks. It reuses `~/vqvae-gpu/bin/python` and checks actual GPU support;
set `HYENA_PYTHON` to another compatible environment if needed.
Later, when the VQ-VAE stream is complete, submit:

```bash
sbatch --export=ALL,SCREEN_TOKEN_MODE=vqvae train_screen_hyena.sh
```

SCREEN-specific overrides include `SCREEN_BED`, `SCREEN_GENOME_PATH`,
`SCREEN_OUTPUT_ROOT`, `SCREEN_TOKENS_DIR`, `SCREEN_LENGTH`, `SCREEN_BATCH_SIZE`,
`SCREEN_EPOCHS`, `SCREEN_SEED`, and `SCREEN_PRETRAIN_EPOCHS`. The Python entry
point also provides `--val_chromosomes`, `--test_chromosomes`, and `--prepare_only`.

## Splits and interpretation

Chromosome 8 is validation, chromosome 9 is test, and all other reference
chromosomes with SCREEN regions are training. These entire held-out chromosomes
are excluded from genome pretraining. Genome-pretraining validation and test
windows are separately selected from the other chromosomes. Regions without
an in-bounds reference window or with >10% unknown bases are excluded identically
across representations. The retained region IDs, counts, and hashes are saved
for checking that the experiments match.

The current SCREEN annotation codebooks were fit using random Parquet-chunk
splits across chromosomes. Results using those codebooks are exploratory;
strict chromosome-independent evaluation requires refitting annotation scalers
and codebooks using only the downstream training chromosomes, then regenerating
tokens for every chromosome using those frozen codebooks. The causal validity
of the remaining conservation annotations also needs a provenance audit before
interpreting next-base pretraining improvements as evidence without leakage.

## Results

`pretrain_best.pt` and `genome_pretraining_metrics.json` describe nucleotide
pretraining. Fine-tuning uses inverse-frequency training-class weights and
selects `screen_best.pt` by validation macro one-vs-rest average precision, with
patience 5. `screen_history.json` records each epoch. `screen_results.json`
contains final test accuracy, balanced accuracy, macro F1, macro AUROC/AP,
per-class AP, and the confusion matrix. `screen_test_predictions.parquet` stores
test probabilities in BED row order. This entry point uses a neural region
classifier; it does not train the ClinVar random-forest stage.
