# Genome pretraining, then ClinVar fine-tuning

`train_tokenized_hyena_rf.py` and `scripts/train_tokenized_hyena_rf.sh` now run
the same two stages for `base_only`, `vqvae`, and `kmeans`:

1. Train a fresh HyenaDNA on reference-genome windows using causal
   **next-nucleotide prediction**. Each input contains preceding base/cluster
   tokens; the target is the following A/C/G/T base. The target's own base and
   cluster are never supplied at its prediction position. No ClinVar labels
   participate in pretraining.
2. Load the best genome validation checkpoint, then fine-tune on ClinVar
   reference/alternate pairs. Select the classifier by validation AUPRC, then
   fit/evaluate the random forest as before.

The base-only control sets cluster zero at every nucleotide. VQ-VAE and K-means
use their respective genome annotations. All three have the same vocabulary
size, architecture, random initialization, genome window coordinates/order,
optimizer schedule, and ClinVar split when run with the same settings.
Both the language head and classifier use normal initialization with standard
deviation 0.02 and zero biases; the backbone retains HyenaDNA initialization.

## Reconstruct the reference from tokens

The requested script is `Gene-Annotation/reconstruct_hg38.py`. Despite the
requested filename, its default chromosome lengths are **hg38**, matching the
existing project. Reconstruction preserves one-based coordinates and writes
`chr1.fa` through `chr22.fa`, `chrX.fa`, and `chrY.fa` plus a coverage manifest.
It streams Parquet batches into disk-backed arrays and rejects conflicting Ref
bases. It reads chromosome, Pos and Ref; cluster IDs are not used to infer DNA.

```bash
cd /path/to/Gene-Annotation
$HOME/vqvae-gpu/bin/python reconstruct_hg38.py \
  --tokens_dir tokens/VQVAE \
  --output_dir reconstructed_genome_from_tokens
```

Or submit `scripts/reconstruct_genome_from_tokens.sh` from Gene-Annotation.
Set `HYENA_PYTHON` if your environment is elsewhere. One token directory is
enough if it contains all CADD rows. Repeat `--tokens_dir` to combine directories;
duplicate rows with the same Ref base are accepted.

Positions absent from all token files remain **N**, including chromosome ends.
Their actual DNA cannot be recovered from tokens alone. Pretraining ignores N
targets and rejects windows with more than 10% ambiguous bases. An original
reference FASTA can be substituted to include known DNA at unannotated positions;
those bases receive cluster zero instead. Reference/annotation mismatches fail
with a coordinate/build error.

## Submit all three runs

After reconstruction completes, use a single Slurm job array:

```bash
cd /path/to/hyena-dna
export GENOME_PATH=/path/to/Gene-Annotation/reconstructed_genome_from_tokens
export DATASET_DIR=/path/to/variant_effect_pathogenic_clinvar
export HYENA_PYTHON=$HOME/vqvae-gpu/bin/python
export GENOME_CACHE_ROOT=/path/to/scratch/hyena_genome_caches
unset TOKEN_MODE CHECKPOINT_DIR
sbatch --array=0-2 scripts/train_tokenized_hyena_rf.sh
```

Tasks 0/1/2 train base-only/VQ-VAE/K-means respectively. The launcher selects
`$HOME/Gene-Annotation/Gene-Annotation/tokens/VQVAE` and `.../tokens/Kmeans`
by default. If your directories differ, submit individual jobs with
`TOKEN_MODE=... TOKENS_DIR=...` and identical remaining settings. Use the SAME
reconstructed FASTA for all three runs. Do not set one shared `TOKENS_DIR` when
submitting the array.

CADD can contain multiple alternate-allele rows at one reference position.
Identical cluster assignments are accepted. If cluster assignments disagree,
the position retains its DNA base and receives cluster zero for both stages;
the genome manifest records these ambiguous positions. This is independent of
file order. Use `--annotation_conflicts error` to require a unique assignment
at every annotated position instead.

| Setting | Shared default |
| --- | --- |
| Model | 4 layers, width 256, MLP width 1024 |
| Seed | 42 |
| Genome context | 32768 input bases, one following target base (Small model maximum) |
| Genome budget | 1 complete shuffled pass over eligible training windows |
| Genome microbatch / accumulation | 1 / 64 (effective batch 64) |
| Genome LR | 6e-4 |
| ClinVar batch / maximum epochs / LR | 4 / 20 / 5e-5 |
| Optimizer | AdamW, betas 0.9 and 0.999 |
| Schedule | 10% warmup followed by cosine decay in each stage |
| Weight decay / gradient clipping | 0.1 with Hyena-declared and bias/norm exemptions / 1.0 |
| Embedding / residual dropout | 0.1 / 0 |
| ClinVar selection / patience | Validation AUPRC / 5 epochs |

Set `PRETRAIN_EPOCHS`, `PRETRAIN_LENGTH`, `PRETRAIN_BATCH_SIZE`, `PRETRAIN_LR`,
`GRAD_ACCUM_STEPS`, `BATCH_SIZE`, `EPOCHS`, `FINETUNE_LR`, and `SEED` before submitting the array
to change settings equally. `PRETRAIN_STEPS=0` uses complete epochs; a positive
value caps optimizer updates and can stop before all genome windows are seen.
One epoch is a default budget, not a claim of convergence. Inspect
`pretraining_history.json` before deciding whether more passes are needed.

Genome windows are tiled within chromosomes and deterministic 1 MiB blocks.
Blocks are assigned to train/validation/test with fractions 98%/1%/1%; windows
never cross chromosome or block boundaries. ClinVar validation/test intervals
are excluded from ALL genome splits before indexing. No windows are selected
using their annotations, so coordinates stay identical across representations.
At most 2048 fixed genome windows per validation/test split are evaluated by
default; set `PRETRAIN_EVAL_WINDOWS=0` for the full splits. Validation runs every
1000 optimizer updates and at the end.

This excludes held-out ClinVar loci from Hyena pretraining; it does not refit
your existing PCA, VQ-VAE, or K-means codebooks or establish their independence
from ClinVar labels. Their training provenance remains a separate requirement.

The cache uses roughly 2 bytes per reference position per representation
(about 6.2 GB for hg38), plus small window indices. Arrays are memory-mapped;
the complete genome is not loaded into RAM. Caches can be reused only when
their recorded sources and split settings match. Nonempty run directories and
incomplete/mismatched caches are protected from overwrite.
Annotation preparation temporarily needs another byte per position (about
3.1 GB) to track contradictory alternate-allele rows; that file is removed
when preparation finishes.

## Direct run and outputs

```bash
python train_tokenized_hyena_rf.py \
  --genome_path /path/to/reconstructed_genome_from_tokens \
  --dataset_dir /path/to/variant_effect_pathogenic_clinvar \
  --token_mode vqvae --tokens_dir /path/to/tokens/VQVAE \
  --genome_cache /scratch/hyena_genome_caches/vqvae \
  --checkpoint_dir ./rf_tokenized_checkpoints/vqvae_genome_run1
```

`--prepare_only` builds the genome/ClinVar data without training.
`--pretrain_only` stops after genome training and evaluation.

Outputs include `training_config.json`, `genome_manifest.json`,
`pretraining_history.json`, `pretrain_best.pt`, `genome_pretraining_metrics.json`,
`clinvar_history.json`, `clinvar_best.pt`, and `evaluation_metrics.json`.
Compare `initial_state_sha256`, genome split `window_index_sha256` values,
and ClinVar `data/manifest.json` source rows across all three runs.

New language metrics are next-nucleotide NLL, perplexity, accuracy and macro F1.
They are not interchangeable with the old masked-token scores.
`evaluate_motif_predictions.py` automatically uses next-nucleotide predictions
from `pretrain_best.pt`; legacy `mlm_best.pt` runs remain supported separately.
Mixing causal and masked-LM checkpoints in one motif comparison is rejected.
