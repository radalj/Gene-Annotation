# Scratch HyenaDNA comparison

`train_scratch_hyenadna.py` builds the **HyenaDNA Small architecture from random
initialization** (4 layers, width 256, MLP width 1024, long Hyena filters with a
32,768-base limit). It never downloads or loads official pretrained weights.
Genome pretraining is causal next-nucleotide prediction on hg38; the best genome
validation NLL checkpoint initializes the ClinVar stage.

The model vocabulary is `PAD=0, A=1, C=2, G=3, T=4, N=5, SEP=6`. The existing
FASTA cache has compact disk codes; these are converted to the stated DNA IDs
before entering the embedding layer. No VQ-VAE, k-means, or CADD features enter
this baseline. Genome and ClinVar reference windows are checked against the
same FASTA. ClinVar validation/test windows are excluded from genome
pretraining, and train/validation/test classification windows do not overlap
across splits.

Each ClinVar example is a centered reference/alternate SNV window. The model
encodes both alleles with shared weights, pools each sequence (mean at contexts
under 8,000 bases, last token at 8,000+ by default), and applies one linear
binary head to `[ref, alt, alt-ref]`. This is a variant-pair adaptation of the
Hyena sequence classifier. The single-label task uses weighted cross-entropy,
AdamW, and cosine learning-rate decay. `--rc_aug` enables deterministic
reverse-complement augmentation of both alleles during training only.

Modes:

- `finetune`: train the entire backbone and linear head.
- `prompt`: freeze the genome-pretrained backbone, prepend trainable embeddings,
  and train those embeddings and the linear head. DNA plus prompt length must
  fit the model's 32k context.
- `probe`: freeze the genome-pretrained backbone and fit XGBoost to its paired
  sequence features. This mode requires `xgboost` and `joblib`.

Submit the first job (it pretrains once and then fine-tunes):

```bash
DATASET_DIR="$HOME/datasets/clinvar_grch38_20261004/hyena_snv_window_2048" \
GENOME_PATH="$HOME/datasets/reference/hg38.fa" \
sbatch hyena-dna/scripts/train_scratch_hyenadna.sh
```

To compare other modes from **your own** pretraining checkpoint, set both the
genome cache and checkpoint from the first run, plus a fresh output directory:

```bash
MODE=prompt PROMPT_TOKENS=100 \
GENOME_CACHE=/path/to/first-run/genome_data \
PRETRAIN_CHECKPOINT=/path/to/first-run/pretrain_best.pt \
CHECKPOINT_DIR=/path/to/new-prompt-run \
sbatch hyena-dna/scripts/train_scratch_hyenadna.sh
```

Use `MODE=probe` for XGBoost. `CONTEXT_LENGTH=1000` crops each original ClinVar
window symmetrically around the SNV. Any context shorter than the available
window is supported; for 8k context, first prepare an 8k ClinVar dataset. Set
`PRETRAIN_ONLY=1` to stop after genome pretraining, or
`PRETRAIN_CHECKPOINT=/path/to/pretrain_best.pt` to skip it later. Reused genome
caches are verified against FASTA, data splits, and preparation settings.

The one-epoch default is a runnable starting point, **not** the published
HyenaDNA pretraining budget. For a defensible comparison, record genome
pretraining tokens/steps, use the same ClinVar release and split as the
competing runs, and report the held-out AUROC/AUPRC. This script does not yet
train a multi-label chromatin task; its ClinVar labels are binary.
