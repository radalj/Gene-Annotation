# HyenaDNA benchmark comparisons

## Contribution sweep snapshot, 11 December 2026

The table gives mean test average precision across three seeds. Human Regulatory uses macro average precision. The full-profile comparisons are available for the three sequence sweeps below, while the feature rankings for Ensembl and Human Regulatory are still partial.

| Dataset | Evaluations saved | DNA only | Full K-means | Full VQ-VAE |
| --- | ---: | ---: | ---: | ---: |
| Cohn | 294 / 294 | 79.51% | 85.24% | 84.99% |
| Ensembl | 223 / 294 | 88.97% | 87.07% | 88.98% |
| Human Regulatory | 70 / 384 | 95.65% | 94.38% | 96.13% |

The saved evaluations and Slurm job records are in the [Cohn](cadd-protocol-runs/cohn_complete_20261202_GT9ldR/subset_scores.csv), [Ensembl](cadd-protocol-runs/ensembl_complete_20261202_Kgh4uS/subset_scores.csv), and [Human Regulatory](cadd-protocol-runs/regulatory_complete_20261202_kYFOVu/subset_scores.csv) run folders. Cohn shows a gain with both tokenizers. Ensembl's full VQ-VAE profile is close to the DNA baseline, and its K-means profile trails the baseline. Human Regulatory's full VQ-VAE profile is 0.48 percentage points above its DNA baseline.

The December SCREEN and ClinVar studies use a fixed stratified training and validation sample and retain their original test sets. The [SCREEN study](cadd-protocol-runs/screen_december_20261209_GzTEwC/jobs.tsv) has 36 planned test evaluations across both tokenizers and three seeds. The [ClinVar study](clinvar-runs/clinvar_december_20261209_WYTue9/jobs.tsv) has 42, following the same design. Both learning-rate pilots finished, and both test sweeps were queued at this snapshot. The SCREEN sweep was resubmitted after fixing an overflow in packed token IDs.

## Complete contribution sweeps submitted on 2 December 2026

Protocol version 3 includes every family removal, every individual-column removal and family-conditioned add-back, family-only arms and all family pairs. Each distinct subset gets fresh K-means and VQ-VAE codebooks and downstream fine-tuning across three paired model seeds. The complete comparison list is fixed before fitting.

| Dataset | Job | Planned test evaluations | Remote run directory under `Gene-Annotation/` |
| --- | ---: | ---: | --- |
| Cohn | 4330291 | 294 | `cadd-protocol-runs/cohn_complete_20261202_GT9ldR` |
| Ensembl | 4330292 | 294 | `cadd-protocol-runs/ensembl_complete_20261202_Kgh4uS` |
| Human Regulatory | 4330293 | 384 | `cadd-protocol-runs/regulatory_complete_20261202_kYFOVu` |
| SCREEN | 4330294 | 294 | `cadd-protocol-runs/screen_complete_20261202_h9gTV4` |
| ClinVar | 4330295 | 444 | `clinvar-runs/complete_columns_20261202_fjD6JF` |

The revised training uses all eligible training and validation examples, effective batches of 128, warm-up, a lower backbone learning rate, validation-driven decay and stopping, and an 8–30 epoch budget. Ten regression tests passed in the HPC environment, including complete comparison coverage, interrupted-training recovery and genomic array alignment. Convergence remains to be assessed from the new runs. See the [protocol](CADD_TOKEN_EXPERIMENT_PROTOCOL.md) for settings and output files.

## CADD subset results checked on 1 December 2026

These results describe the earlier completed subset experiments. AP means average precision, with macro averaging for Human Regulatory. Scores are means over three model seeds.

| Dataset | Test evaluations saved | DNA-only AP | K-means full-profile AP | VQ-VAE full-profile AP |
| --- | ---: | ---: | ---: | ---: |
| Cohn, earlier sweep | 183 / 183 | 78.89% | 85.47% | 85.47% |
| Ensembl, new protocol | 90 / 90 | 85.36% | 86.72% | 86.69% |
| Human Regulatory, new protocol | 90 / 90 | 90.91% | 89.40% | 90.73% |
| ClinVar, new early-fusion protocol | 93 / 93 | 13.28% | 19.68% | 14.23% |

Sources are the subset scores for [Cohn](cohn-codebooks/subset_sweep_20261130_QKEybN/subset_scores.csv), [Ensembl](cadd-protocol-runs/ensembl_20261130_6riABp/subset_scores.csv), [Human Regulatory](cadd-protocol-runs/regulatory_20261130_almupF/subset_scores.csv), and [ClinVar](clinvar-runs/early_fusion_20261130_WGBajb/subset_scores.csv).

### Training scope

The earlier Cohn sweep used the original training split, 100 epochs and learning rate 6e-4. The new Ensembl, Human Regulatory and ClinVar runs used 16,384 training examples, 8,192 validation examples and three epochs. These smaller budgets were implementation choices for the exploratory sweep and do not establish converged full-data performance. Test sizes were 6,948 for Cohn, 30,970 for Ensembl, 57,713 for Human Regulatory and 143,761 for ClinVar.

All planned test comparisons and the completed runs' summary artifacts are present. Slurm's accounting database was unavailable, so terminal scheduler exit codes could not be verified. Ensembl and Human Regulatory retain a stale training_progress.json phase of test; their sweep_progress.json and bootstrap artifacts show that evaluation finished.

### Interpretation

- Ensembl shows the clearest controlled improvement. Full K-means beats DNA-only by 1.35 AP percentage points and shuffled K-means by 1.68 points. VQ-VAE gains are 1.33 and 1.52 points respectively. Both methods improve across all three seeds. Removing phyloP costs 1.03 points for K-means and 0.36 for VQ-VAE. K-means add-backs identify priPhyloP and ZooPriPhyloP as candidates for confirmation, adding 0.64 and 0.53 points relative to the family-removed recipe.
- Cohn shows about 6.58 AP points of improvement with either tokenizer in the earlier sweep. phyloP has the largest family-removal effect for both methods. This run lacks the new shuffled-token and coverage controls and uses a different training budget.
- Human Regulatory shows no overall full-profile benefit. K-means loses 1.51 AP points relative to DNA-only, and VQ-VAE loses 0.17. Shuffled tokens score above their corresponding full profiles. Several family removals improve K-means results. Every full-profile and DNA-only model selected epoch three, and validation performance was generally still rising at that final epoch.
- ClinVar has severe seed instability. Full K-means test AP is 33.60%, 12.24% and 13.19%. Its mean paired gain is 6.40 points with a seed standard deviation of 12.04 points. The positive test prevalence is 11.95%. Several models predict almost exclusively one class at threshold 0.5. Mean K-means accuracy of 88.11% is close to the 88.05% majority-class baseline. Column rankings are too unstable for biological interpretation.
- Block-bootstrap intervals quantify test-sample uncertainty conditional on the three fitted models. They do not capture all training-seed or tokenizer uncertainty. The positive ClinVar interval cannot resolve poor repeatability across seeds.
- These annotation families can contain indirect biological information relevant to the labels. Family removals and column add-backs measure predictive contributions in this pipeline. A causal explanation requires additional evidence and independent evaluation.

### Repairs and next experiments

The new Cohn run 4328299 failed because an older mapping manifest omitted the benchmark field. SCREEN run 4328302 failed because chromosome names such as 9 differed from the FASTA name chr9. Both failed during input preparation. The code now handles these formats and includes regression tests. Replacement jobs are Cohn 4328914 at cadd-protocol-runs/cohn_20261201_KGW7gc and SCREEN 4328915 at cadd-protocol-runs/screen_20261201_8MrKRK.

First establish repeatable ClinVar training with validation-only convergence experiments for DNA-only and full-token models. Check learning curves and class-wise predictions, increase the training sample and duration progressively, and give each representation the same tuning budget. Resume ClinVar feature rankings after the models train consistently. Human Regulatory also needs longer matched training before drawing a conclusion about feature usefulness.

For Ensembl, confirm the full-profile gain and phyloP effect with fresh tokenizer seeds and more training data. Evaluate locked finalists on a new genomic holdout. Complete the repaired Cohn and SCREEN runs to fill the missing controls and datasets. Existing test sets have already informed this discussion, so new rankings on those tests remain exploratory.

---


Updated 27 November 2026 from the saved benchmark evaluations. Published accuracy refers to the DNA-only HyenaDNA model in [Table 4.1](https://papers.neurips.cc/paper_files/paper/2023/file/86ab6927ee4ae9bde4247793c46797c7-Paper-Conference.pdf#page=7).

## Accuracy by dataset

| Dataset / classifier | Test examples | DNA only | DNA + K-means | DNA + VQ-VAE | Published HyenaDNA |
| --- | ---: | ---: | ---: | ---: | ---: |
| ClinVar SNVs / neural head | 143,761 | 90.04% | **94.38%** | 93.67% | — |
| ClinVar SNVs / random forest | 143,761 | 89.17% | **94.28%** | 93.52% | — |
| SCREEN cCREs | 97,951 | 37.81% | 42.54% | **44.76%** | — |
| Cohn enhancers | 6,948 | 71.89% | **78.57%** | 77.75% | 74.2% |
| Ensembl enhancers | 30,970 | 82.77% | — | — | 89.2% |
| Human Regulatory | 57,713 | **93.38%** | 91.72% | 92.67% | 93.8% |

Bold marks the highest accuracy where all three input methods have results. Ensembl's 82.77% comes from the earlier run that selected its checkpoint on internal validation. The December Ensembl token comparison appears in the contribution sweep table above. The paper gives no matching result for ClinVar or SCREEN.

## Saved metrics by method

AUROC, AUPRC, F1, precision and recall use the positive class for binary tasks and macro averages for SCREEN and Human Regulatory. Multiclass AUROC uses one-vs-rest. AUPRC means average precision (AP). Loss is recorded on its original scale. A dash means the evaluation did not report loss.

| Dataset / classifier | Input | Accuracy | AUROC | AUPRC | F1 | Balanced accuracy | Precision | Recall | Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ClinVar SNVs / neural head | [DNA only](hyena-dna/rf_tokenized_checkpoints/base_only_glrb_4255049/evaluation_metrics.json) | 90.04% | 79.45% | 50.45% | 38.06% | 62.19% | 74.13% | 25.60% | — |
| ClinVar SNVs / neural head | [DNA + K-means](hyena-dna/rf_tokenized_checkpoints/kmeans_glrb_4043548/evaluation_metrics.json) | 94.38% | 95.12% | 82.99% | 72.29% | 80.10% | 88.02% | 61.33% | — |
| ClinVar SNVs / neural head | [DNA + VQ-VAE](hyena-dna/rf_tokenized_checkpoints/vqvae_glrb_4043550/evaluation_metrics.json) | 93.67% | 94.04% | 79.51% | 69.36% | 79.10% | 82.24% | 59.97% | — |
| ClinVar SNVs / random forest | [DNA only](hyena-dna/rf_tokenized_checkpoints/base_only_glrb_4255049/evaluation_metrics.json) | 89.17% | 81.60% | 50.57% | 48.10% | 68.78% | 56.27% | 41.99% | — |
| ClinVar SNVs / random forest | [DNA + K-means](hyena-dna/rf_tokenized_checkpoints/kmeans_glrb_4043548/evaluation_metrics.json) | 94.28% | 94.87% | 82.59% | 74.50% | 83.73% | 79.78% | 69.87% | — |
| ClinVar SNVs / random forest | [DNA + VQ-VAE](hyena-dna/rf_tokenized_checkpoints/vqvae_glrb_4043550/evaluation_metrics.json) | 93.52% | 93.38% | 78.66% | 70.38% | 80.96% | 77.50% | 64.46% | — |
| SCREEN cCREs | [DNA only](hyena-dna/screen_checkpoints/base_only/run_4255376_0/screen_results.json) | 37.81% | 73.24% | 28.30% | 26.81% | 33.41% | 25.98% | 33.41% | 1.5789 |
| SCREEN cCREs | [DNA + K-means](hyena-dna/screen_checkpoints/kmeans/run_4256767_single/screen_results.json) | 42.54% | 76.33% | 31.94% | 30.32% | 36.21% | 29.55% | 36.21% | 1.5408 |
| SCREEN cCREs | [DNA + VQ-VAE](hyena-dna/screen_checkpoints/vqvae/run_4256768_single/screen_results.json) | 44.76% | 76.27% | 32.07% | 30.56% | 37.22% | 28.59% | 37.22% | 1.4822 |
| Cohn enhancers | [DNA only](cohn-codebooks/run_25col_yRsEvV/hyena/base_only/test_results.json) | 71.89% | 79.83% | 79.14% | 72.39% | 71.89% | 71.13% | 73.69% | 0.5469 |
| Cohn enhancers | [DNA + K-means](cohn-codebooks/run_15col_vmFx9q/hyena/kmeans/3e-4/test_results.json) | 78.57% | 86.62% | 85.91% | 78.60% | 78.57% | 78.48% | 78.73% | 0.4573 |
| Cohn enhancers | [DNA + VQ-VAE](cohn-codebooks/run_15col_vmFx9q/hyena/vqvae/6e-4/test_results.json) | 77.75% | 86.22% | 85.39% | 77.47% | 77.75% | 78.45% | 76.51% | 0.4730 |
| Ensembl enhancers | [DNA only](ensembl-runs/run_0ijcMS/schedule_sweep/base_1e-4/test_results.json) | 82.77% | 90.79% | 90.63% | 82.57% | 82.77% | 83.54% | 81.63% | 0.3894 |
| Human Regulatory | [DNA only](regulatory-runs/run_SKYqEq/test_results.json) | 93.38% | 99.02% | 98.24% | 93.53% | 93.43% | 93.68% | 93.43% | 0.1645 |
| Human Regulatory | [DNA + K-means](regulatory-runs/run_SKYqEq/annotations_19col_g41HFX/hyena/kmeans/test_results.json) | 91.72% | 98.60% | 97.47% | 91.84% | 91.70% | 92.06% | 91.70% | 0.2026 |
| Human Regulatory | [DNA + VQ-VAE](regulatory-runs/run_SKYqEq/annotations_19col_g41HFX/hyena/vqvae/test_results.json) | 92.67% | 98.88% | 97.98% | 92.83% | 92.72% | 92.97% | 92.72% | 0.1798 |

## DNA-only sweeps using the authors' code

All 12 configurations finished for each dataset. The code used the official test data to select the checkpoint, and the sweep used the same data to select a configuration. The rows below report the saved scores from evaluating those checkpoints. Treat them as test-monitored results.

| Dataset | Configuration | Accuracy | AUROC | AUPRC | F1 | Published accuracy | Gap to paper |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohn enhancers | [Public default (`upstream_default`)](paper-reproduction/run_20261122_upstream/cohn/upstream_default/result.json) | 72.28% | 80.67% | 79.72% | 70.56% | 74.2% | -1.92 pp |
| Cohn enhancers | [Selected (`reverse_complement`)](paper-reproduction/run_20261122_upstream/cohn/reverse_complement/result.json) | 73.22% | 81.27% | 80.62% | 73.48% | 74.2% | -0.98 pp |
| Ensembl enhancers | [Public default (`upstream_default`)](paper-reproduction/run_20261122_upstream/ensembl/upstream_default/result.json) | 89.66% | 94.68% | 93.59% | 89.72% | 89.2% | +0.46 pp |
| Ensembl enhancers | [Selected (`wd0`)](paper-reproduction/run_20261122_upstream/ensembl/wd0/result.json) | 90.11% | 94.61% | 92.48% | 90.37% | 89.2% | +0.91 pp |

The selected Cohn run enabled reverse-complement augmentation. The selected Ensembl run used zero weight decay. Both used a peak learning rate of `6e-4`, batch size 128 and 100 epochs. The winners were selected by monitored accuracy. [All Cohn settings](paper-reproduction/run_20261122_upstream/cohn/summary.json) · [All Ensembl settings](paper-reproduction/run_20261122_upstream/ensembl/summary.json)

## Per-class AUPRC

### SCREEN cCREs

| Class | Test examples | DNA only | DNA + K-means | DNA + VQ-VAE |
| --- | ---: | ---: | ---: | ---: |
| PLS | 1,792 | 43.51% | 53.26% | 53.33% |
| pELS | 9,711 | 29.26% | 40.33% | 39.21% |
| dELS | 64,486 | 76.38% | 80.15% | 80.41% |
| CA-CTCF | 4,892 | 11.34% | 12.97% | 13.17% |
| CA-H3K4me3 | 3,072 | 8.48% | 9.18% | 9.75% |
| CA-TF | 911 | 2.47% | 2.52% | 2.57% |
| CA | 9,616 | 18.93% | 22.57% | 22.21% |
| TF | 3,471 | 36.03% | 34.55% | 35.92% |

### Human Regulatory

| Class | Test examples | DNA only | DNA + K-means | DNA + VQ-VAE |
| --- | ---: | ---: | ---: | ---: |
| Enhancer | 21,378 | 97.78% | 96.86% | 97.55% |
| Open chromatin | 17,476 | 99.49% | 99.14% | 99.34% |
| Promoter | 18,859 | 97.44% | 96.41% | 97.06% |

## Evaluation notes

- **ClinVar and SCREEN:** Treat the token comparisons as exploratory. The [legacy split audit](output/audit/legacy_cadd_audit.json) found that preprocessing was not aligned with the downstream holdouts. ClinVar also uses a broad legacy feature set.

- **Cohn and Human Regulatory:** The token comparisons use the corrected 15- and 19-feature profiles and a separate validation split. Each chosen setting has one seed. The tables report observed differences between methods.

- **Ensembl:** The earlier run flagged 11,784 test sequences with an exact or reverse-complement training match. Accuracy on the remaining 19,186 examples was 82.34%. The 90.11% figure uses the full official test split for checkpoint and configuration selection.
