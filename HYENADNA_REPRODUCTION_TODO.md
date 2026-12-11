# HyenaDNA reproduction checklist

The targets below come from Nguyen et al., NeurIPS 2023. Record the dataset
version, split, checkpoint, configuration, seeds and compute for each run.
Select settings on validation data and report test scores across the same seeds
for the baseline and the proposed improvement. [HyenaDNA paper](https://papers.neurips.cc/paper_files/paper/2023/file/86ab6927ee4ae9bde4247793c46797c7-Paper-Conference.pdf)

## Original-implementation reruns (22 November 2026)

- [x] Commit the existing code, results, audits and report sources before changing the training workflow (`73d8471`, `2672fe7`).
- [x] Pin the original authors' source and FlashAttention submodule and prepare an isolated legacy environment with a matching CUDA toolkit.
- [x] Prepare DNA-only Cohn and Ensembl arrays, each with 12 predeclared configurations and 100 epochs. Setup/data verification passed in job 4291894. Configuration discovery and logging errors stopped the initial smoke attempts before training. Actual CLI checks passed for all 24 recipes in job 4295466, and the logging regression check passed in job 4295567. Replacement full arrays are Cohn 4295575 and Ensembl 4295578, gated by smoke jobs 4295574 and 4295577. See the [23 November recovery record](paper-reproduction/run_20261122_upstream/recovery_20261123.json).
- [x] Verify both GPU smoke tests: jobs 4295574 and 4295577 passed three training steps and validation using the original full-backbone FP16/fused configuration.
- [x] Complete the Cohn original-implementation sweep: all 12 candidates finished in job 4295575, and the CPU metrics retry 4301446 saved per-example test predictions and full metrics for every candidate. The selected candidate's validation monitor was 73.19%; evaluation used the official test split for checkpoint selection, so this is test-monitored.
- [x] Complete the Ensembl original-implementation sweep. All 12 configurations completed 100 epochs and saved predictions. The zero weight decay candidate scored 90.11% accuracy on the official test data used for checkpoint selection. [Sweep summary](paper-reproduction/run_20261122_upstream/ensembl/summary.json) · [Saved evaluation](paper-reproduction/run_20261122_upstream/ensembl/wd0/result.json)
- [x] Compare the default and selected sweep configurations with the paper's 74.2% / 89.2% in the [benchmark comparison tables](BENCHMARK_RESULTS.md#dna-only-sweeps-using-the-authors-code). Keep the test-monitored scores separate from the runs with internal validation.

These runs use the authors' original training loop, scheduler, optimizer groups,
fused operations, FP16 and dataset loader. That loader uses the official test
split as validation throughout training. The paper provides tuning ranges but
does not publish the exact winning task configurations or full search grid.
See the [implementation and protocol record](hyena-dna/paper_reproduction/README.md).
The historical internal-validation results below remain separate.

## First experiment: Human Enhancers Cohn

- [x] Prepare the pinned sequence data and checkpoint and run a short CPU check.
- [x] Match the benchmark sequences to GRCh38 intervals and record the split.
- [x] Run the sequence-only baseline and both 25-feature CADD models on the same 6,948 test examples.
- [x] Compare learning rates `3e-4` and `6e-4` on the same validation split and seed.
- [x] Evaluate all three `3e-4` checkpoints on the official test set.
- [ ] Repeat the selected sequence-only configuration and both annotation models across matched seeds. Report mean and spread.
- [ ] Add an annotation-only control and report token coverage by class before attributing the gain to combining sequence with annotations.

| Input | Test accuracy |
|---|---:|
| [DNA only](cohn-codebooks/run_25col_yRsEvV/hyena/base_only/test_results.json) | 71.89% |
| [DNA + kmeans](cohn-codebooks/run_25col_yRsEvV/hyena/kmeans/test_results.json) | 76.89% |
| [DNA + VQ-VAE](cohn-codebooks/run_25col_yRsEvV/hyena/vqvae/test_results.json) | 78.37% |

The corrected 15-feature runs are also archived. On the same 6,948 test rows,
[k-means](cohn-codebooks/run_15col_vmFx9q/hyena/kmeans/3e-4/test_results.json)
scored 78.57% at `3e-4` and
[VQ-VAE](cohn-codebooks/run_15col_vmFx9q/hyena/vqvae/6e-4/test_results.json)
scored 77.75% at `6e-4`. The shared sequence-only baseline scored 71.89% at
`6e-4`. Each score is from one seed.

| Input | Best validation at `6e-4` | Best validation at `3e-4` |
|---|---:|---:|
| DNA only | **73.14%** | 73.00% |
| DNA + kmeans | 79.23% | **79.90%** |
| DNA + VQ-VAE | **79.18%** | 78.71% |

The test results above are from the original `6e-4` runs. At `3e-4`,
test accuracy was 72.81% for DNA only, 78.24% for DNA + kmeans, and
77.68% for DNA + VQ-VAE. Validation favors `3e-4` for kmeans and
`6e-4` for DNA only and VQ-VAE.

The sequence-only run is 2.31 percentage points below the paper's 74.2%.
The annotation runs use extra CADD inputs and are single-seed results.

See the [Cohn run guide](hyena-dna/COHN_BENCHMARK.md) for commands, artifacts and the evaluation protocol.

## GenomicBenchmarks (Table 4.1 and Appendix A.2)

HyenaDNA targets are top-1 accuracy in percent.

- [ ] Mouse Enhancers: 85.1
- [ ] Coding vs Intergenic: 91.3 (DNABERT reached 92.5)
- [ ] Human vs Worm: 96.6
- [ ] Human Enhancers Cohn: 74.2 (first experiment above)
- [x] Human Enhancers Ensembl: finished the sequence-only reproduction attempt. The checkpoint selected on validation (`1e-4`, epoch 5) scored 82.77% on the official test split, 6.43 percentage points short of the paper's 89.2%. The saved audit flags 11,784 of 30,970 test rows with an exact or reverse-complement training match. Accuracy on the other 19,186 rows was 82.34%. [Test results](ensembl-runs/run_0ijcMS/schedule_sweep/base_1e-4/test_results.json)
- [x] Human Regulatory DNA baseline: 93.38% official test accuracy against the paper's 93.8%, using the validation-selected `3e-4` checkpoint at epoch 87. [Results](regulatory-runs/run_SKYqEq/test_results.json)
- [x] Human Regulatory corrected 19-feature comparison: all six learning-rate runs completed 100 epochs. On the same 57,713 official test examples, DNA-only scored 93.38%, DNA + k-means 91.72%, and DNA + VQ-VAE 92.67%. DNA-only remains best. [K-means results](regulatory-runs/run_SKYqEq/annotations_19col_g41HFX/hyena/kmeans/test_results.json), [VQ-VAE results](regulatory-runs/run_SKYqEq/annotations_19col_g41HFX/hyena/vqvae/test_results.json). The earlier 31-feature run remains historical.
- [ ] Human Non-TATA Promoters: 96.6
- [ ] Human OCR Ensembl: 80.9
- [ ] Reproduce the CNN, DNABERT and GPT comparisons and the Table A.4 scratch, pretraining, 6-mer, and bidirectional ablations.

## Nucleotide Transformer benchmarks (Table 4.2 and Appendix A.2)

Targets are the paper's HyenaDNA scores on a 0–100 reporting scale.

- [ ] Enhancer MCC: Enhancer 62.6, Enhancer types 55.7.
- [ ] Histone MCC: H3 81.7, H3K4me1 57.1, H3K4me2 53.9, H3K4me3 61.2, H3K9ac 65.1, H3K14ac 66.3, H3K36me3 65.3, H3K79me3 71.6, H4 79.6, H4ac 63.7.
- [ ] Promoter F1: all 96.5, non-TATA 96.6, TATA 96.7.
- [ ] Splice F1: acceptor 96.6, donor 97.3, all 97.9.
- [ ] Match the paper's task versions and metric implementations. Record the three NT comparators and reproduce the GPT and scratch HyenaDNA ablations in Table A.6.

## Pretraining and efficiency

- [ ] Reproduce human reference genome next-nucleotide perplexity versus context, tokens, and time (Fig. 1.2, §4.1, Tables A.1–A.2). Compare model depth and width and include the FlashAttention GPT baseline.
- [ ] Reproduce forward and backward runtime versus context on matched hardware (Fig. 4.1). The paper reports 160× at 1M tokens on an A100 80 GB under its timing setup.
- [ ] Reproduce the 450k species classification warm-up comparison (Fig. 3.2): reported 40% less training time and +7.5 percentage points of accuracy.

## Prompting (§4.3 and Appendix A.3)

- [ ] Reproduce soft-prompt accuracy curves for OCR Ensembl, Non-TATA Promoters, Enhancers Cohn, Enhancers Ensembl, and Ensembl Regulatory across prompt lengths (Fig. 4.2).
- [ ] Reproduce the instruction-tuned few-shot sweep across demonstration counts and tuning sample counts (Fig. A.1, Table A.7).

## Long-context benchmarks (§4.4)

- [ ] **DeepSEA chromatin profiles:** 919 labels. Reproduce median AUROC for TF / DHS / histone marks: **96.4 / 93.0 / 86.3** at 1k and **95.5 / 91.7 / 89.3** at 8k. Include the DeepSEA CNN and BigBird comparisons (Tables 4.3 and A.8).
- [ ] **Ensembl biotype embeddings:** reproduce the ten-class XGBoost evaluation and t-SNE plot. HyenaDNA target is **72.0 weighted F1** on the paper's scale. Compare DNABERT and Nucleotide Transformer (Fig. 4.3, Tables 4.4 and A.9).
- [ ] **Five-species classification:** reproduce HyenaDNA top-1 accuracy at 1k / 32k / 250k / 450k / 1M: **61.1 / 93.4 / 97.9 / 99.4 / 99.5%**. Include the feasible Transformer comparisons and the scratch versus pretrained ablation (Tables 4.5, A.10–A.11).

The [SCREEN results](README.md#screen-results) measure eight-class regulatory element classification. The Cohn benchmark measures binary enhancer classification.
