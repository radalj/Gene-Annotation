# Human Regulatory

Human Regulatory is the three-class `human_ensembl_regulatory` task in
GenomicBenchmarks. The paper reports **93.8% top-1 test accuracy**.
[HyenaDNA Table 4.1 and Appendix A.2.1](https://arxiv.org/html/2306.15794#A2.SS1)

The runner uses the authors' standalone implementation at commit
`d553021b483b82980aa4b868b37ec2d4332e198a` and their public tiny 1k checkpoint.
It fine-tunes the two-layer, width-128 backbone and a pooled linear classifier
using DNA sequence. The preparation script verifies the original v0 archive
used by the upstream loader and repacks its 231,348 training and 57,713 test
rows as Parquet without changing split membership.
[Upstream model code](https://github.com/HazyResearch/hyena-dna/blob/d553021b483b82980aa4b868b37ec2d4332e198a/standalone_hyenadna.py) ·
[Original checkpoint](https://huggingface.co/LongSafari/hyenadna-tiny-1k-seqlen/tree/eed1f6737819a3f79b415a42fb1911fa61ef33e9) ·
[GenomicBenchmarks archive](https://zenodo.org/records/16605299)

The paper gives a suite-wide learning-rate range and a 100-epoch cosine
schedule. The exact Human Regulatory settings are unspecified. This run
compares `1e-4`, `3e-4`, and `6e-4` with batch size 128, model weight
decay 0.1, no decay on the filter parameters that carry optimizer overrides,
embedding dropout 0.1, and reverse-complement augmentation off. The loader
uses the upstream character IDs, left padding to 1,024, and pooling over
the full padded input. The training loop uses the upstream standalone
PyTorch layers in place of the legacy Lightning and fused CUDA stack.

The published training split supplies a fixed stratified 10% validation
holdout. This differs from the upstream GenomicBenchmarks loader, which
aliases the published test split as validation. The runner selects a rate
and epoch by internal validation accuracy, then evaluates that checkpoint
once on the published test split.

## Run on Tosun

From the local checkout, stage the new code and the pinned upstream model.

```bash
stage=$(mktemp -d)
curl -fLsS https://raw.githubusercontent.com/HazyResearch/hyena-dna/d553021b483b82980aa4b868b37ec2d4332e198a/standalone_hyenadna.py -o "$stage/paper_hyenadna.py"
printf '%s  %s\n' 9121af5eb03ae68ed104d381046418453a8483d4cdbfe94a5ddb016d669a4c53 "$stage/paper_hyenadna.py" | sha256sum -c
cp hyena-dna/train_human_regulatory.py hyena-dna/scripts/{prepare,run,submit}_human_regulatory.sh "$stage/"
run=$(ssh tosun.sabanciuniv.edu 'mkdir -p "$HOME/Gene-Annotation/regulatory-runs" && mktemp -d "$HOME/Gene-Annotation/regulatory-runs/run_XXXXXX"')
ssh tosun.sabanciuniv.edu "mkdir -p '$run/code'"
rsync -a "$stage/" "tosun.sabanciuniv.edu:$run/code/"
ssh tosun.sabanciuniv.edu "bash '$run/code/submit_human_regulatory.sh' '$run'"
```

`jobs.tsv` lists data preparation, the short GPU check, a three-task
training array, and the test job. The test job starts after the full array
succeeds. Each rate
writes its settings and epoch history to its own directory. The test job
writes `selection.json` and `test_results.json` at the top of the run folder.

## Annotation-assisted comparison

On 20 November 2026 the shared policy was updated to exclude GC, CpG,
Dist2Mutation, and all Freq/Rare/Sngl neighborhood summaries. Other existing
columns remain eligible unless they directly reveal the task labels.
The corrected Human Regulatory profile has 19 fields: the 15 conservation
fields plus targetScan and the three mirSVR fields. Its rerun is
`annotations_19col_g41HFX`, with training arrays 4279213 and 4279217 and
dependent test jobs 4279214 and 4279218.
The 31-field description below records the historical completed experiment.

The completed DNA baseline scored 93.3758% on the 57,713 official test rows,
using the validation-selected `3e-4` checkpoint from epoch 87.

The annotation pipeline uses a dedicated `REGULATORY_NUMERICAL_COLS` profile.
The 31 inputs comprise the 25 conservation and mutation/population fields
used for Cohn, GC and CpG, and targetScan plus three mirSVR fields. These are
reference-position annotations whose source definitions do not directly
encode enhancer, OCR, or promoter labels. The profile excludes chromatin
states, ENCODE activity tracks, ReMap, RegSeq, transcription-start proximity,
transcript/consequence annotations and TF motif annotations. Composite CADD
scores also incorporate excluded information. Roulette and other
allele-specific scores require a separate aggregation definition and are
excluded from this reference-position comparison.
[CADD annotation implementation](https://github.com/kircherlab/CADD-scripts/blob/master/src/scripts/lib/Annotations.py)

The audit checks the schemas of every CADD shard and assigns each available
column a selection decision and reason in `data/feature_audit.json`. This
records a provenance-based feature selection. Correlation and missingness
can still provide indirect class information. GC/CpG and population windows
also include context beyond individual bases, so these inputs serve
whole-sequence classification.

Every benchmark row is matched by its archive ID to the published coordinate
record, and its strand-adjusted GRCh38 sequence must match exactly. The
scaler and codebooks fit on training loci only. Validation and test loci win
when coordinates overlap. Training windows that exactly match a held-out
sequence or its reverse complement are excluded from codebook fitting.
The Hyena split remains identical to the existing DNA baseline.

Each tokenizer fits four codebooks of 256 codes, one per reference base.
Codebook fitting uses a reproducible uniform sample of up to one million
eligible unique loci per base. Both methods use the same sample seed and
fit their own training-only scaler. The VQ-VAE trains for five epochs.
Frozen codebooks generate tokens for all available benchmark loci. The
pipeline records token coverage by split and class.

Both DNA plus k-means and DNA plus VQ-VAE sweep the same three learning rates
and train for 100 epochs. Their zero-initialized annotation embeddings are
added to the pretrained DNA embeddings. Each method's final test job selects
its rate and epoch using internal validation accuracy. The published HyenaDNA
93.8% result uses DNA inputs; these new experiments include CADD annotations.

Stage the following files in a fresh run's `code/` directory: the pinned
`paper_hyenadna.py`, `train_human_regulatory.py`,
`cohn_annotation_inputs.py`, `config.py`, `prepare_cohn_cadd.py`,
`prepare_regulatory_cadd.py`, `cohn_codebooks.py`, `predict_vqvae.py`,
`feature_profiles.py`, and the two `*_regulatory_tokens.sh` scripts.
Link the existing baseline's train/test Parquet, archive, pretrained config,
backbone tensors and label list into the new run's `data/` directory.

```bash
bash "$run/code/submit_regulatory_tokens.sh" "$run"
```

The manifest lists mapping, extraction, codebook fitting, token generation,
GPU checks, training arrays and test jobs. Selected test results appear at
`hyena/kmeans/test_results.json` and `hyena/vqvae/test_results.json`.
The current annotation run is
`regulatory-runs/run_SKYqEq/annotations_31col_WyrQ32` on Tosun.
