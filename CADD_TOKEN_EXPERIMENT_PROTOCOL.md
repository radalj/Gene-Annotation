# CADD token contribution protocol

## Research questions

1. Do tokens built from CADD annotations that do not directly define the task labels improve a DNA-only Hyena model?
2. Which annotation families account for the gain, and which individual columns add predictive information once related columns are considered?
3. Does the answer depend on whether we use K-means or VQ-VAE to build the tokens?

An annotation is eligible based on its source and relationship to the task label. Correlation with the label is neither a reason to exclude an otherwise eligible feature nor evidence that its effect is biological.

## 1. Lock the data and feature profiles

- Record the dataset release, genome build, annotation source versions, label mapping, starting Hyena checkpoint, example IDs, split hashes, and feature list for each task.
- Apply the same exclusions across tasks for GC, CpG, sequence-frequency windows such as Freq/Rare/Sngl, and composite CADD or pathogenicity scores. Exclude direct label sources, derived copies of the labels, and annotations built from the same underlying assay or database records where they encode the target. Use coordinates, Ref and Alt for matching and audit; do not feed them to the CADD feature encoders as numeric features.
- Audit each remaining column against its task. Record its source, biological meaning, eligibility decision, reason, and family. Group related columns before training. For example, put different window sizes of the same statistic together and group conservation scores by how they were computed. Use training-only correlation checks to flag redundancy. Keep distinct task-specific profiles under the same exclusion rules.
- Use genomic holdouts for the main comparison. Keep overlapping windows, records at the same variant site, and exact or reverse-complement duplicates from crossing splits. Record any public checkpoint exposure that can be established. Report official benchmark scores separately where the official split permits overlap. Treat a previously inspected test split as exploratory for new feature rankings.
- Freeze each task's examples and annotation coverage mask before comparing arms. Use the same matching, missing-value policy and conflict rules in every arm. Report coverage by split and class. Fit imputation, scaling, and codebooks on training positions only. Apply those fitted objects unchanged to validation and test.

## 2. Build the tokens and train matched models

1. For each feature subset and method, fit four fresh codebooks, one each for genomic reference A, C, G and T. Use 256 codes per base. Use the same eligible training loci and sampled fitting positions for both methods and for all subsets within a task. Record the tokenizer seed and save the fitted objects.
2. Generate tokens as the pair (reference base, local code ID). Map each pair to a distinct embedding row. For example, A17 and G17 get different rows. Reserve zero for missing annotations. Keep the codebook fixed from token generation through model evaluation.
3. Use the same DNA checkpoint within each task. For the main comparison, add a zero-initialized CADD embedding to the DNA embedding before Hyena and fine-tune Hyena, the CADD embeddings and a task-specific classifier together. For sequence tasks, add the embeddings at matched positions. For the ClinVar site-level source, add the same reference-site token at the center of both the reference and alternate windows and keep both DNA sequences as inputs.
4. Within each task, match sequence windows, batches, optimization schedule, training budget, classifier, and model seeds across arms. Choose the common downstream settings using the DNA-only validation run and lock them before the subset sweep. Use three paired model seeds for the main results. Keep the tokenizer seed fixed for the sweep and repeat shortlisted families with fresh tokenizer seeds before claiming that their ranking is robust. Select checkpoints by validation average precision. Use macro one-vs-rest average precision for multiclass tasks.

## 3. Run controls before interpreting token gains

| Arm | Input and comparison |
| --- | --- |
| DNA only | Use the shared architecture with the annotation input set to zero. This is the main baseline. |
| Coverage only | Add a learnable embedding for whether CADD exists at a position. This checks whether annotation availability alone helps. |
| Full K-means and full VQ-VAE | Train and evaluate both methods on all eligible columns for the task. |
| Shuffled K-means and shuffled VQ-VAE | Shuffle full-profile IDs among unique covered loci with the same split, chromosome and reference base. Reuse each shuffled assignment wherever that locus appears, including both ClinVar windows. Preserve the exact coverage mask and token counts in each stratum, and record how many IDs changed. Retrain the downstream model. This tests whether assigning a particular token to the correct position matters. |

Report full-profile gains against DNA only and each relevant control. If real tokens and shuffled tokens perform similarly, report that result before interpreting any feature ranking.

## 4. Measure contribution in both directions

Run the same subset design separately for K-means and VQ-VAE. Refit the tokenizer and retrain the downstream model for every subset. Local cluster IDs may change meaning across subsets.

| Comparison | What it measures |
| --- | --- |
| Full profile vs. full minus one family | How much predictive performance changes when the family is removed and the other families can compensate. |
| Full profile vs. full minus one column | The column's contribution when its relatives remain available. A small effect can reflect redundancy. |
| One family only vs. coverage only | How much predictive information that family supplies on its own, beyond annotation availability. |
| Full minus a family plus one member vs. full minus that family | How much a single column adds back without its close relatives. Run this for every eligible column. |
| Full minus two families vs. their individual removals | Whether the two families carry redundant or complementary information. Evaluate every pair of the predefined families. |

Rank families first and columns second. Keep removal and add-back effects separate. A family can perform well alone and still have a small removal effect when another family carries the same signal. For a predeclared pair, report the interaction as `full − without A − without B + without A and B`.

## 5. Evaluate and save the results

- Lock every family removal, individual removal, individual add-back, family-only arm and family pair before training. Evaluate all of them on the same test examples and IDs. Validation selects the shared learning rate and each fit's checkpoint; it does not prune the feature comparisons.
- Report test average precision, AUROC, accuracy, balanced accuracy and F1. For binary tasks record the positive label, including pathogenic or likely pathogenic for ClinVar. For multiclass tasks report macro metrics and per-class average precision.
- Report absolute scores and paired differences in percentage points. Show results for each model seed and the aggregate effect. For uncertainty over test samples, bootstrap the same genomic blocks in both arms of a comparison. Record which comparisons were primary and which were exploratory.
- Save the split and feature audit, subset plan, seeds, codebook manifests, coverage, configuration, checkpoints, per-example predictions, scores, and paired effects. Save training loss, validation loss, actual learning rates, predicted class fractions and class-wise recall. Flag nearly single-class predictions, ranking at or below prevalence, and exhausted training budgets before interpreting the contribution estimates.
- Make each dataset sweep resumable so completed subsets can be reused with identical inputs and settings. Save model, optimizer, scheduler, random state and row offset during fitting. Request a checkpoint before the Slurm time limit and requeue the same job for its next allocation.
- Interpret the results as contributions to the predictor on the tested dataset. The ablations can identify redundant or complementary signals. They do not establish why a feature has a biological effect.

## Dataset rollout

| Dataset | Input for the matched study | Work before running |
| --- | --- | --- |
| Cohn | Enhancer windows with per-position tokens | Reuse the corrected 15-column profile as the starting audit and the existing end-to-end runner. Establish a held-out assessment for new rankings. |
| Ensembl | Enhancer windows with per-position tokens | Reuse the repaired reference mapping. Rebuild the main holdout around genomic overlap and exact or reverse-complement duplicates. Keep official-split reporting separate. |
| Human Regulatory | Regulatory windows with per-position tokens | Start from the corrected 19-column profile. Recheck that each source is independent of the task's label definitions. |
| SCREEN | cCRE windows with per-position tokens | Respect the chromosome holdout, refit codebooks on training chromosomes, and adapt the runner to use the same DNA starting checkpoint across all three main arms. |
| ClinVar | Paired reference and alternate SNV windows with a reference-site CADD token | Use the genomic-block split and audit upstream preprocessing. Add the matched early-fusion runner. Keep the existing frozen-Hyena late-fusion results as a separate comparison. |

Check feature provenance, split integrity, coordinate joins, token IDs, coverage, and paired prediction alignment before interpreting the full-profile and subset sweeps. Evaluate the DNA-only, coverage, full-profile and shuffled-token controls first within each dataset. Use one resumable workflow per dataset rather than submitting a separate job for every subset.

## Sequence sweep launcher

The [Tosun launcher](hyena-dna/scripts/submit_sequence_cadd_sweeps.sh) submits one job each for Cohn, Ensembl, Human Regulatory, and SCREEN. Pass dataset names such as `cohn ensembl` to submit a subset. The runner checks each dataset's existing coordinate mapping and starting checkpoint, then rebuilds the CADD inputs and codebooks.

Protocol version 3 uses all eligible training and validation examples and three paired model seeds. Test windows have priority when filtering genomic overlaps and exact or reverse-complement matches; validation windows then take priority over training. This changes the training population from the earlier capped sweeps. Ensembl uses the 15 conservation and constraint columns shared with Cohn and SCREEN. Human Regulatory uses those columns plus four miRNA annotations. The suite keeps an identical position coverage mask across feature subsets within a dataset.

The [sequence runner](Gene-Annotation/sequence_cadd_sweep.py) saves retained example IDs, split filtering counts, coverage by class, and the complete fixed test plan. Arrays are memory mapped so the full retained data can be used without copying each split into RAM. New contribution estimates on the existing benchmark test sets remain exploratory.

## Shared training settings for protocol version 3

These are settings for the matched contribution study, not a claim to reproduce the original paper's optimization procedure. They replace the earlier three-epoch capped sweeps.

- Fit the DNA-only pilot at learning rates `3e-5` and `1e-4`, each with the three paired seeds. Choose the rate with the highest mean validation average precision and use it for every arm in that dataset. Reuse the selected pilot fits as the DNA-only baseline.
- Apply the selected rate to the new classifier and CADD embeddings. Use one tenth of that rate for the pretrained backbone. Fine-tune the backbone in every arm.
- Use microbatches of eight, accumulating to an effective batch of 128. Normalize class-weighted cross-entropy over the whole effective batch. Clip the gradient norm at 1.0 and warm up over 500 optimizer updates.
- Train for at least eight epochs, with a maximum of 30. After warm-up, halve the learning rate after three validation checks without an improvement greater than `1e-4`. Stop after six such checks once the minimum epoch count has been reached. Select the checkpoint with the highest validation average precision. The budget and stopping rule are shared; the resulting number of epochs may differ between arms.
- A fit reaching 30 epochs receives a `training_budget_exhausted` flag. Saved diagnostics allow later review of underfitting, instability and class collapse; the new settings do not guarantee convergence.
- Fit K-means and VQ-VAE separately for every distinct feature subset, using a fixed training-only sample of up to 125,000 sites for each reference base. Tokenizer seed is 42, there are 256 codes per reference base, and the VQ-VAE fit uses five epochs. Reuse those codebooks across the three downstream seeds. Reuse the full-profile codebooks for the shuffled assignment control.

The launchers request one GPU per dataset for four days per allocation. An unfinished fit saves its progress and the job requests another allocation under the same job ID. The full sweeps contain hundreds of downstream fits per dataset and can require multiple allocations. `training_progress.json` identifies the active fit; its `live_progress.json` and `history.json` record updates and epochs. `training_quality.json` collects completed-fit warnings. `subset_scores.csv`, `subset_effects.csv` and `family_interactions.csv` are refreshed as results become available.
