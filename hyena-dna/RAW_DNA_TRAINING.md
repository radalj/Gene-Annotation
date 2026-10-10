# Raw-DNA Small rerun

`scripts/train_hyena_rf.sh` now runs `train_hyena_rf.py` with raw nucleotide
sequences, without VQ-VAE/k-means annotation tokens. Standard HyenaDNA character
encoding (A/C/G/T/N plus special/padding IDs) remains necessary for the model.

The default model is `hyenadna-small-32k-seqlen`: 4 layers, width 256, and MLP
width 1024, versus the previous Tiny's 2 layers, width 128, and MLP width 512.
The [official Small configuration](https://huggingface.co/LongSafari/hyenadna-small-32k-seqlen/blob/main/config.json)
supports 32k context. Saved GLRB datasets use complete supplied sequences, with
length detected at runtime. A smaller explicit `--window` is rejected for paired
inputs, because truncation could remove the variant. Legacy CSV mode defaults
to 1,000 bases.

By default, the backbone and a binary classification head are fine-tuned for up
to 20 epochs using a 10% stratified validation split from the supplied training split.
The lowest validation-loss checkpoint is then frozen to extract mean-pooled
features for the random forest. Test data is used only for final evaluation.
Use `BACKBONE_MODE=frozen` to reproduce the previous frozen-backbone workflow
with the larger pretrained model instead.

The default input is the saved GLRB DatasetDict at
`$HOME/datasets/datasets_by_task/variant_effect_prediction/glrb/variant_effect_pathogenic_clinvar`.
It is loaded with [`datasets.load_from_disk`](https://huggingface.co/docs/datasets/package_reference/loading_methods#datasets.load_from_disk).
The `train` and `test` splits remain separate. Each variant supplies
`ref_forward_sequence`, `alt_forward_sequence`, and `label` (0 or 1).
Both alleles use the same Hyena backbone. The classifier and random forest use
`[reference_embedding, alternate_embedding, alternate_embedding - reference_embedding]`,
which gives 768 features with Small. Each pair stays together during splitting.
Chromosome/position remain metadata and are not prediction features.
`positions.csv` is not required by this training entry point.

Legacy CSV inputs are still supported. Both input CSVs must contain `sequence` and `label` columns. Sequences must be
nonempty A/C/G/T/N strings, and each CSV must contain both labels 0 and 1.
No token directory or genome directory is used.

Prepare a Python environment on the training machine with a CUDA-compatible
PyTorch/torchvision pair and the remaining dependencies:

```bash
python -m pip install pandas scikit-learn matplotlib einops 'transformers<5' omegaconf 'huggingface_hub<1' 'datasets>=4.8,<5' 'dill>=0.4.1,<0.4.2'
```

Submit from the project root, `hyena-dna`, or `hyena-dna/scripts` (adjust the
script path accordingly):

```bash
DATASET_DIR="$HOME/datasets/datasets_by_task/variant_effect_prediction/glrb/variant_effect_pathogenic_clinvar" \
HYENA_PYTHON=/absolute/path/venv/bin/python \
sbatch hyena-dna/scripts/train_hyena_rf.sh
```

The launcher retains the existing CUDA partition/account settings. It defaults
to batch size 8; override `BATCH_SIZE`, `EPOCHS`, `BACKBONE_MODE`, `HYENA_DIR`, or
`CHECKPOINT_DIR` as needed. Batch size counts variant pairs (two sequences each). It downloads missing official pretrained files to
`hyena-dna/pretrained_models` and uses a fresh job-specific output directory
under `rf_checkpoints/raw_small_*`.

For a direct run without Slurm:

```bash
cd hyena-dna
python train_hyena_rf.py \
  --dataset_dir "$HOME/datasets/datasets_by_task/variant_effect_prediction/glrb/variant_effect_pathogenic_clinvar" \
  --pretrained_model_name hyenadna-small-32k-seqlen --download_pretrained \
  --backbone_mode finetune --batch_size 8 --epochs 20 \
  --lr 5e-5 --device cuda --checkpoint_dir ./rf_checkpoints/raw_small_run1
```

Outputs include `hyena_finetuned.pt`, `finetuning_history.json`, the fitted
random forest, metrics/configuration in `rf_metadata.json`, and evaluation
plots. Frozen mode skips the fine-tuning checkpoint/history. Existing trained
checkpoints are protected from accidental overwrite; choose a fresh output
directory for another run. To evaluate an existing run, use `--load_model` with
the same model, window, backbone mode, dataset path, and checkpoint directory.
Evaluation writes `rf_evaluation_metadata.json` without replacing the training
metadata. To use CSV mode with the launcher, set both `TRAIN_CSV` and `TEST_CSV`;
this overrides the default saved-dataset input.

## Class imbalance and evaluation

Raw HyenaDNA fine-tuning and supervised cluster-tokenized HyenaDNA training
both use weighted cross-entropy: `weight[c] = N_train / (2 * count_train[c])`.
Weights are computed only from the training subset; the minority class receives
more weight. Their random forests use `class_weight='balanced'`, including
hyperparameter tuning. Frozen-backbone mode only trains the weighted forest.
The k-means pipeline uses the same weighting for pathogenicity fine-tuning and
its forest; genome next-nucleotide pretraining has a separate, unweighted objective.

Raw and cluster-tokenized RF runs print and save `auroc` and `auprc` for train,
validation, and test when training, and for test when using `--load_model`
(raw evaluation also reports validation). The existing `auc` key remains an
AUROC alias. Training writes `rf_metadata.json`; evaluation-only runs write
`rf_evaluation_metadata.json`. Existing results are not retroactively updated.
Both pipelines retain test ROC and precision-recall plots. Supervised epoch
histories include `val_auroc` and `val_auprc` in `finetuning_history.json`.

Tokenized GLRB evaluation writes both metrics for its neural head and forest
on validation/test in `evaluation_metrics.json`, with `roc_auc` retained as an
alias for `auroc`. Its supervised history is `clinvar_history.json`. Each run
also saves ClinVar test plots in its checkpoint directory:
`clinvar_confusion_matrix.png`, `clinvar_auroc_roc_curve.png`, and
`clinvar_auprc_precision_recall_curve.png`. The ROC, PR, and confusion plots
compare the neural head with the random forest.

All these binary ranking metrics use probability of **label 1** (the expected
pathogenic label), without class/sample weighting or evaluation resampling.
`auprc` is average precision (AP), rather than trapezoidal PR area. Single-class
splits receive JSON `null` for both ranking metrics. Raw checkpoint selection uses validation loss; tokenized ClinVar selection uses
validation AUPRC. RF grid search still selects by AUROC.

## Comparing raw and genome-pretrained tokenized runs

The raw launcher uses an official pretrained HyenaDNA checkpoint. The
`train_tokenized_hyena_rf.sh` launcher now pretrains all three representations
(base-only, VQ-VAE, K-means) across the human reference genome before ClinVar
fine-tuning. See [GENOME_PRETRAINING.md](GENOME_PRETRAINING.md) for genome
reconstruction, the matched job array, settings, splits and outputs.

Existing `*_glrb_4040905/6/7` runs used masked prediction on ClinVar reference
windows and retain their original results. New genome runs use
`pretrain_best.pt` and causal next-nucleotide metrics; the two protocols should
be reported separately. The raw official-pretrained baseline also differs in
pretraining source, budget and implementation from these three controlled runs.
