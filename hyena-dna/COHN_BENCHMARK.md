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
