# HyenaDNA reproduction checklist

The targets below come from Nguyen et al., NeurIPS 2023. Record the dataset
version, split, checkpoint, configuration, seeds and compute for each run.
Select settings on validation data and report test scores across the same seeds
for the baseline and the proposed improvement. [HyenaDNA paper](https://papers.neurips.cc/paper_files/paper/2023/file/86ab6927ee4ae9bde4247793c46797c7-Paper-Conference.pdf)

## First experiment: Human Enhancers Cohn

- [x] Prepare the pinned sequence data and checkpoint and run a short CPU check.
- [x] Match the benchmark sequences to GRCh38 intervals and record the split.
- [ ] Run the GPU baseline and compare test accuracy with the published 74.2%.
- [ ] Compare a validation-selected sequence-only variant with the baseline across matched seeds.
- [ ] Finish the 25-feature CADD codebooks and compare the annotation-assisted models on the same split.

See the [Cohn run guide](hyena-dna/COHN_BENCHMARK.md) for commands, artifacts and the evaluation protocol.

## GenomicBenchmarks (Table 4.1 and Appendix A.2)

HyenaDNA targets are top-1 accuracy in percent.

- [ ] Mouse Enhancers: 85.1
- [ ] Coding vs Intergenic: 91.3 (DNABERT reached 92.5)
- [ ] Human vs Worm: 96.6
- [ ] Human Enhancers Cohn: 74.2 (first experiment above)
- [ ] Human Enhancers Ensembl: 89.2
- [ ] Human Regulatory: 93.8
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
