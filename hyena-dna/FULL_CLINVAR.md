# Prepare a larger ClinVar training set

`download_prepare_clinvar.sh` downloads the pinned **2026-10-04 ClinVar GRCh38 VCF** from NCBI, checks the published MD5, and prepares a Hugging Face `DatasetDict` for the current Hyena trainer. It also downloads NCBI's comprehensive VCV XML release, validates the gzip stream, and records its SHA-256 and retrieval time. The VCF, XML, indexes, and checksums stay in `$HOME/datasets/clinvar_grch38_20261004` by default. Set `CLINVAR_RELEASE=YYYYMMDD` to pin another available VCF release. The XML `latest` file may be from a different release date; only the pinned VCF feeds this training dataset.

NCBI's VCF contains precisely mapped short variants, rather than every ClinVar record. The current Hyena input requires equal-length reference and alternate sequences, so preparation selects biallelic SNVs with an unambiguous benign/likely benign or pathogenic/likely pathogenic label and at least one review star. Other VCF records remain in the downloaded source. Set `MIN_REVIEW_STARS=0` to include unreviewed but unambiguous labels, or `2` for a more stringent benchmark. The preparation manifest reports exclusions and final split sizes.

```bash
export GENOME_PATH="$HOME/datasets/reference/hg38.fa"
export HYENA_PYTHON="$HOME/vqvae-gpu/bin/python"
sbatch /path/to/hyena-dna/scripts/download_prepare_clinvar.sh
```

The job uses the uncompressed hg38 FASTA to check every retained SNV's reference allele and build 2,048-base reference/alternate windows. Whole 1-Mb genomic blocks are assigned deterministically to train, validation, or test. Windows crossing a block boundary are excluded. The trainer verifies that the saved splits have no cross-split nucleotide overlap before training.

After the preparation job completes, submit the three training runs with the generated dataset and the **same** reference FASTA:

```bash
export DATASET_DIR="$HOME/datasets/clinvar_grch38_20261004/hyena_snv_window_2048"
export GENOME_PATH="$HOME/datasets/reference/hg38.fa"
export GENOME_CACHE_ROOT="$HOME/datasets/hyena_full_clinvar_caches"
sbatch --array=0-2 /path/to/hyena-dna/scripts/train_tokenized_hyena_rf.sh
```

Use new genome caches and checkpoint directories for a new ClinVar release or split. Full ClinVar SNV training is much larger than the former GLRB run; inspect Slurm runtime and adjust the training allocation if needed. The test split remains separate from validation and should be evaluated only after model selection.

## ClinVar early-fusion CADD subset sweep

The first early-fusion sweep, job `4328283`, wrote to
`clinvar-runs/early_fusion_20261130_WGBajb`. It used capped training data,
three epochs and shortlisted add-backs. Its unstable results prompted the
complete-column revision described below. The revised sweep starts
from a shared DNA-only checkpoint and adds a zero-initialized CADD embedding
at the center of both the reference and alternate windows. It fine-tunes
the Hyena backbone, CADD embeddings, and classifier together.

The revised runner uses all eligible training and validation variants and
three paired model seeds. A DNA-only pilot compares `3e-5` and `1e-4` across
all three seeds to select a shared learning rate. The pretrained backbone
uses one tenth of that rate. Effective batches contain 128 variants, with
microbatches of eight, 500 warm-up updates and validation-driven decay.
Training lasts at least eight epochs and stops after six validation checks
without significant improvement, up to 30 epochs. Positive-class validation
average precision selects checkpoints. Every planned comparison is evaluated
on all 143,761 test variants using the existing 1-Mb genomic block split.

The 22 numeric columns are grouped into six families. The runner includes
all family removals, family-only arms, every single-column removal and
family-conditioned add-back, and all pairwise family removals. The complete
test plan is fixed before fitting. Each feature set gets fresh reference-base K-means
and VQ-VAE codebooks fitted on up to 125,000 unique training sites per
reference base. Scaling and imputation also use training sites only.
Controls include DNA-only, annotation coverage and tokens shuffled within
the same split, chromosome and reference base.

Token inputs represent the center site. The source CADD Parquets omit `Alt`,
so a feature must agree across the available rows for the reference site.
A conflicting value is treated as missing. GC, CpG, Freq/Rare/Sngl windows,
and composite pathogenicity scores are excluded. Some source columns were
already standardized upstream, so interpret the comparisons as exploratory.

Read `training_progress.json` during fitting, `test_plan.json` for locked
comparisons, and `subset_scores.csv`, `subset_effects.csv`, and
`family_interactions.csv` for results. The primary full-profile versus
DNA-only AUPRC effects also get paired block-bootstrap intervals. The test
split has been used in earlier experiments, so treat new contribution
rankings on it as exploratory.

`training_quality.json` records class-collapse and training-budget warnings.
Each fit saves losses, learning rates, class-wise recall and predicted class
fractions. Mid-epoch checkpoints include optimizer and random state; a job
approaching its four-day allocation limit requests continuation through Slurm.
See [the shared contribution protocol](../CADD_TOKEN_EXPERIMENT_PROTOCOL.md)
for the exact controls and interpretation rules.
