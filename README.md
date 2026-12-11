# Gene Annotation with HyenaDNA

This project tests whether tokens derived from genomic annotations improve
HyenaDNA classifiers. The comparison uses raw DNA as a control and encodes
CADD features with either kmeans or a vector-quantized autoencoder (VQ-VAE).

The [benchmark comparison tables](BENCHMARK_RESULTS.md) cover ClinVar, SCREEN,
Cohn, Ensembl Enhancers, and Human Regulatory. They include the published
HyenaDNA accuracy references and the scores from our runs using the authors' code.

## SCREEN results

The SCREEN experiment classifies 512-base GRCh38 windows into eight candidate
cis-regulatory element classes. All three runs used the same 97,951 test windows.

| Input | Test accuracy | Macro F1 | Macro AUROC | Macro AUPRC |
|---|---:|---:|---:|---:|
| [DNA only](hyena-dna/screen_checkpoints/base_only/run_4255376_0/screen_results.json) | 37.81% | 26.81% | 73.24% | 28.30% |
| [DNA + K-means tokens](hyena-dna/screen_checkpoints/kmeans/run_4256767_single/screen_results.json) | 42.54% | 30.32% | 76.33% | 31.94% |
| [DNA + VQ-VAE tokens](hyena-dna/screen_checkpoints/vqvae/run_4256768_single/screen_results.json) | 44.76% | 30.56% | 76.27% | 32.07% |

These results are exploratory. The SCREEN codebooks were fitted on shuffled
CADD chunks across chromosomes, so their fitting may have included positions
from the downstream validation and test chromosomes. The [SCREEN run
guide](hyena-dna/SCREEN_TRAINING.md) describes the splits and controls.

## Reproduction and code

- [Human Enhancers Cohn](hyena-dna/COHN_BENCHMARK.md) describes the sequence-only
  baseline, the 25-feature annotation experiment, and how to run them.
- [HyenaDNA reproduction checklist](HYENADNA_REPRODUCTION_TODO.md) lists the
  published benchmark targets and remaining experiments.
- [CADD preprocessing and tokenization](Gene-Annotation/README.md) documents
  feature profiles and the ClinVar and SCREEN codebook workflows.
