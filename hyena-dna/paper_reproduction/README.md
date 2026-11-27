# Cohn and Ensembl with the authors' training implementation

These runs call `train.main()` from the unmodified HazyResearch HyenaDNA
repository, commit `d553021b483b82980aa4b868b37ec2d4332e198a` (3 December 2023).
They replace the custom Cohn/Ensembl trainer for this reproduction attempt.
The wrapper only registers a callback that records metrics and checks the
runtime configuration. It does not implement an optimizer, scheduler, model,
dataset, pooling operation, loss, or training loop.

## What matches

- The authors' `hg38/genomic_benchmark` experiment, 2 layers, width 128.
- Full backbone fine-tuning with a pooled linear classification head.
- Original character tokenizer, left padding, no EOS, unmasked pooling.
- Original AdamW parameter groups, including the Hyena `_optim` settings.
- Original `TimmCosineLRScheduler`, 1% warmup from `1e-6`, minimum LR 10% of peak.
- Original schedule horizon based on the configured `dataset.train_len`.
  That upstream metadata is 27,791 for Cohn and 154,842 for Ensembl, including
  both official splits. It is deliberately preserved, even though the actual
  training splits are smaller.
- FP16 mixed precision, residuals in FP32, fused dropout/add/layer norm,
  gradient clipping at 1.0, seed 2222, and 100 epochs without early stopping.
- The authors' pinned FlashAttention submodule
  `9818f85fee29ac6b60c9214bce841f8109a18b1b` and its fused layer-norm extension.
- Their documented Torch 1.13 family, Lightning 1.8.6 and Transformers 4.26.1.

`setup.sh` makes a separate Python 3.10 environment. It leaves the existing
training environment in place. Supporting packages have explicit compatible
versions, recorded in `requirements.txt` and the HPC `environment.txt`.
Those supporting version choices are ours because upstream did not pin all
of them.

The build also unpacks GCC 11 and hash-verified NVIDIA CUDA 11.7 packages into
the run directory. CUDA 11.6 on the site fails to compile against the available
GCC 11 headers. The isolated 11.7 toolkit matches the PyTorch wheel's CUDA
version. No system compiler or toolkit installation changes.

The layer-norm build includes the original ordinary and parallel kernels with
dispatch width 256. The original dispatcher maps hidden width 128 to that
kernel size. `build_layer_norm.py` filters build targets without editing the
kernel or dispatcher source, avoiding compilation of unused larger widths.
The build manifest records the five original source hashes. This environment's
norm extension is intended for hidden widths up to 256.

## Data and scoring protocol

The original GenomicBenchmarkDataset maps `val` to the official `test` split.
This run follows that implementation: all official training examples train the
model, and the official test split supplies epoch/checkpoint selection.
Consequently, the resulting number is **test-monitored accuracy**, not a new
independent held-out test estimate. Historical runs with internal validation
holdouts remain separately recorded.

| Dataset | Official training | Official test / upstream validation | Input length |
| --- | ---: | ---: | ---: |
| Human Enhancers Cohn | 20,843 | 6,948 | 500 |
| Human Enhancers Ensembl | 123,872 | 30,970 | 573 |

The input lengths retain every base in the v0 files. Cohn's length also matches
the README example. The authors do not provide the exact winning Ensembl input
length. The filter length stays 1,026 to match the public pretrained checkpoint.

The official v0 ZIP archives come from the dataset authors' Zenodo mirror.
Preparation checks their published MD5 sums and verifies every sequence/label
and split against our cached parquet data, including duplicate multiplicities.
The original loader reads the ZIP's text files without our own normalization.
The manifest records file ordering and class mapping.

The upstream loader derives integer labels from the filesystem's class-directory
order separately for each split. BeeGFS initially returned opposite orders for
Cohn training and test. Preparation therefore aligns both parents' directory
entries to `negative, positive`, moving whole class directories without changing
their files or their internal ordering. The original loader stays unchanged.
Both preparation and the runtime callback check this invariant. The callback
also records the actual sequence ordering, which the original loader does not
sort and the paper does not specify.

The checkpoint is the authors' tiny-1k release, revision
`eed1f6737819a3f79b415a42fb1911fa61ef33e9`, SHA-256
`1aab9cfb42b3c8deb60dfec94cc8df9dcacbe3a23b8e346e3c18cec3b764b0ad`.
Its identity with the authors' unpublished local checkpoint path cannot be
established from the public materials.

## Hyperparameter search

`candidates.json` fixes 12 candidates before these jobs run. The first uses the
public configuration defaults. Other candidates vary one setting at a time:
LR `1e-4`, `3e-4`, `6e-4`; batch 128, 256, 512, 1024; weight decay 0, 0.1, 0.2;
embedding dropout 0, 0.1, 0.3; residual dropout 0, 0.3; and reverse-complement
augmentation off/on. These cover the tuning axes and endpoints in Table A.3.
They do not reconstruct the authors' undisclosed grid or its interactions.
The RC candidate preserves the upstream behavior of augmenting both training
and validation examples.

The paper gives ranges and says it sweeps these settings, but does not publish
the exact winning per-task settings or complete search grid. We therefore
describe these as **reproductions using the original public implementation**,
not exact recovery of the runs that produced 74.2% and 89.2%.

This stage reproduces the paper's DNA-only baselines. CADD token models are
separate extensions and are not part of the original paper's recipe.

## HPC execution

Run directory: `~/Gene-Annotation/paper-reproduction/run_20261122_upstream`.
The setup/data-check job is 4291894. The 22 November smoke jobs 4291929 and
4291932 failed before training because Hydra could not locate `configs` when
the original entry point was called from the wrapper. Their dependent training
arrays 4291930 and 4291933 never started. Those failed outputs are preserved
under `failed_attempts/20261122` on the HPC.

On 23 November, `run.sh` gained an explicit absolute `--config-path` pointing to
the pinned upstream configuration directory. The original trainer stays
unchanged. `preflight.sh` now executes the actual launch command with
`--cfg job --resolve` for every recipe, using zero only for the GPU-memory
logging field so it can run on CPUs. Job 4295466 passed all 24 CLI checks.
An additional smoke attempt reached GPU model setup but failed when the audit
callback tried to write the optimizer's OmegaConf `ListConfig` values as JSON.
The callback now converts configuration values only for serialization. A
regression check with the original optimizer confirms that its values and
Torch RNG state remain unchanged. Job 4295567 passed this check.

`submit.sh` requires setup, CLI and audit-check success markers. Current Cohn
smoke/training/summary jobs are 4295574 / 4295575 / 4295576; Ensembl jobs are
4295577 / 4295578 / 4295579. The
[recovery record](../../paper-reproduction/run_20261122_upstream/recovery_20261123.json)
lists replacement jobs. The [initial submission record](../../paper-reproduction/run_20261122_upstream/submission.json)
preserves the earlier jobs and setup attempts.

The setup job runs on CPUs. Each benchmark has a GPU smoke job and a dependent
12-task training array, capped at one GPU per array. Only the site's Volta and
Ampere nodes are eligible for the legacy Torch/CUDA stack. An unsuccessful setup or smoke test
prevents its dependent full training jobs from running.

The original source archive contains no local project `.git` directory. Source
hashes, resolved Hydra configurations, commands, environment versions, runtime
optimizer groups, epoch metrics, learning rates and final summaries stay in the
run directory. Weights and large datasets stay on the HPC.

```bash
run="$HOME/Gene-Annotation/paper-reproduction/run_20261122_upstream"
cat "$run/jobs.tsv"
squeue -u "$USER"
```

## Primary sources

- [HyenaDNA Appendix A.2.1 and Table A.3](https://arxiv.org/html/2306.15794#A2.SS1)
- [Pinned authors' training implementation](https://github.com/HazyResearch/hyena-dna/tree/d553021b483b82980aa4b868b37ec2d4332e198a)
- [Original experiment configuration](https://github.com/HazyResearch/hyena-dna/blob/d553021b483b82980aa4b868b37ec2d4332e198a/configs/experiment/hg38/genomic_benchmark.yaml)
- [Official GenomicBenchmarks archive mirror](https://zenodo.org/records/16605299)
