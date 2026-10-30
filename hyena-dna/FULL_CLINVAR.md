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
