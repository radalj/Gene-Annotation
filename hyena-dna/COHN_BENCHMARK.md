# Human Enhancers Cohn

This benchmark asks whether a 500-base human DNA sequence is an enhancer.
The HyenaDNA paper reports **74.2% top-1 accuracy**. This project uses that
number as the target for a sequence-only reproduction, then tests separately
whether CADD annotations improve the classifier. [HyenaDNA paper, Table 4.1](https://arxiv.org/html/2306.15794#S4.SS2)

## Sequence baseline

The runner fine-tunes the authors' public tiny 1k checkpoint, a two-layer
HyenaDNA model with width 128. It mean-pools the sequence representation and
feeds it to a linear classifier. The defaults are 100 epochs, a batch size of
128, AdamW with learning rate `6e-4` and weight decay `0.1`, and cosine decay.
These are public configuration defaults. The paper gives tuning ranges for
the benchmark suite. [Public checkpoint](https://huggingface.co/LongSafari/hyenadna-tiny-1k-seqlen-hf)

| Split | Windows | Use |
|---|---:|---|
| Training | 18,758 | Fit the model |
| Validation | 2,085 | Select settings and checkpoints |
| Published test | 6,948 | Final evaluation |

Validation comes from the published training split, with exact matches and
reverse complements grouped together. The test set is scored in a separate
command after model selection. That command reports exact and reverse
complement matches with the published training set. It does not check partial
interval overlap or exposure during the checkpoint's reference-genome
pretraining. [Published dataset](https://huggingface.co/datasets/katarinagresova/Genomic_Benchmarks_human_enhancers_cohn)

### Run on Tosun

From the `hyena-dna` directory in the HPC checkout, prepare the pinned inputs
and run a short check before submitting the full baseline.

```bash
bash scripts/prepare_cohn_benchmark.sh
sbatch scripts/run_cohn_hyena.sh train --smoke --batch-size 8 --run-dir outputs/cohn/smoke
```

After the smoke job succeeds, submit the baseline:

```bash
sbatch scripts/run_cohn_hyena.sh train --run-dir outputs/cohn/baseline-2222
```

Inspect `history.json` for validation scores. Use a separate run directory for each configuration and
keep the split fixed when comparing learning rates or reverse complement
augmentation. Repeat the baseline and the selected configuration across the
same training seeds. Evaluate each selected run with:

```bash
sbatch scripts/run_cohn_hyena.sh evaluate --run-dir outputs/cohn/baseline-2222
```

Training saves the settings, split row indices, validation history and best
checkpoint. Evaluation writes `test_results.json` and `test_predictions.csv`.
Set `COHN_DATA_DIR` to use a different dataset directory or `HYENA_PYTHON` to
select a different PyTorch environment.

## Annotation experiment

The corrected profile from 20 November 2026 has 15 conservation fields.
Dist2Mutation and the nine Freq/Rare/Sngl neighborhood summaries were removed
under the shared policy. The fresh codebook/token/classifier run is
`cohn-codebooks/run_15col_vmFx9q`, with training arrays 4279204 and 4279208
and dependent test jobs 4279205 and 4279209. The 25-field experiment described
below is the historical completed comparison.

The [Cohn feature profile](../Gene-Annotation/config.py) contains 25
conservation, background selection and population variation features. It
excludes histone and accessibility tracks, regulatory labels and model
predictions, TF binding, and composite CADD scores because they may reveal
enhancer activity. Chromosome and position are join keys. The reference base
selects one of four codebooks. [CADD feature definitions](https://cadd.bihealth.org/static/ReleaseNotes_CADD_v1.7.pdf)

The preparation code matched all 27,791 published sequences to GRCh38
intervals. Extraction reads the selected CADD columns once for both methods,
keeps one row per position, and drops positions with inconsistent feature
values across alternate alleles. A position shared by a training window and
a held-out window is excluded from fitting. The two methods fit separate
scalers and codebooks on the same eligible training loci, then apply those
frozen models to the prepared loci in all three splits.

| Run artifact | Contents |
|---|---|
| `data/windows.parquet` | Benchmark row, split, strand, and zero-based, half-open GRCh38 interval |
| `data/manifest.json` | Feature coverage, split provenance, and fitting counts |
| `models/{kmeans,vqvae}/` | One scaler and codebook per reference base |
| `tokens/{kmeans,vqvae}/cohn.parquet` | Chromosome, one-based position, reference base, and code ID (1–256 within each base) |
| `tokens/{kmeans,vqvae}/manifest.json` | Token counts, code usage, and checksums |

The comparison launcher trains and evaluates DNA only, DNA plus kmeans, or
DNA plus VQ-VAE. It joins tokens by genomic position and strand, keeps the
genomic reference base as the codebook identity, and uses a zero annotation
embedding for missing positions. Both annotation modes add a learned token
embedding to the pretrained DNA embedding. Population variation features
include downstream context. Use these tokens for classification and keep them out of causal
next-base pretraining.

See the [reproduction checklist](../HYENADNA_REPRODUCTION_TODO.md#first-experiment-human-enhancers-cohn) for the test scores and learning-rate comparison.

## CADD feature family ablation

The ablation uses the corrected 15-column profile. The Freq, Rare and Sngl
window summaries remain excluded. The five groups are PhastCons, PhyloP
(including the two Zoonomia PhyloP scores), GERP, background selection, and
the two other Zoonomia constraint scores.

For each tokenizer, the pipeline fits the full profile, five profiles that
each omit a family, and 14 profiles that restore one member to its omitted
family. Restoring the single background-selection column is equivalent to
the full profile. Each profile uses the same prepared loci, train/validation
split, codebook seed and sample of up to one million training loci per
reference base. The codebooks are reused across Hyena seeds.

The full profile minus the family removal gives the estimated family
effect. Restoring a column to the family removal estimates how much signal
that column recovers by itself when its relatives are absent. These effects
can overlap. The DNA-only arm measures the overall benefit of tokens.

All Hyena arms use the same starting DNA checkpoint, batch size 128, peak
learning rate `6e-4`, and 100 epochs. The screening phase uses seed 2222 and
internal validation. The confirmation phase adds seeds 2223 and 2224 for
all family comparisons and for the strongest absolute validation-accuracy
add-back in each family. The test set is scored after selection.

The Tosun run is `cohn-codebooks/group_ablation_20261127_7LjbgL`. Its
`jobs.tsv` records the submitted stages. The last job, 4308236, writes
`test_effects.csv` and `test_effects_by_seed.csv`. The earlier selection job
writes `validation_effects.csv` for all columns and families. Scores are
paired by seed and reported as percentage point differences.

### Single job subset sweep

Tosun job `4328249` runs under `cohn-codebooks/subset_sweep_20261130_QKEybN`.
It evaluates all 20 earlier feature sets plus the ten ways to remove two of
the five families together. Each of the 30 sets gets fresh K-means and
VQ-VAE fits, then three Hyena seeds. The job also reruns the DNA-only
control. All runs share the previous Cohn split and fixed training settings.

The job saves each model's `test_results.json` and `test_predictions.csv`.
It refreshes `subset_scores.csv`, `subset_effects.csv`,
`family_interactions.csv`, and `sweep_progress.json` as scores come in.
For a pair A and B, the interaction is the full score minus both
single-removal scores plus the score after removing both. Positive values
indicate a larger combined effect under this setup. This is an exploratory
analysis on a previously inspected benchmark and measures effects on the
predictor. Establishing biological causation would require other evidence.

The [submission script](scripts/submit_cohn_subset_sweep.sh) packages the
code and submits one job from the local checkout.
