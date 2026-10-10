# Motif prediction evaluation

`evaluate_motif_predictions.py` tests whether annotated models improve
nucleotide prediction preferentially at known transcription factor motif
patterns. New genome runs use `pretrain_best.pt` and score next-nucleotide
predictions at every known position with preceding context (position zero is
excluded). No masking is used for these causal checkpoints.

Legacy runs use `mlm_best.pt` with fixed masks and remain supported. Mixing
causal and masked checkpoints in one comparison is rejected. The masking
protocol described below applies only to legacy masked-LM runs. Both protocols
use the language checkpoint before ClinVar fine-tuning.

## Inputs and running

Run in the training environment on the machine containing each run's
`pretrain_best.pt` (or legacy `mlm_best.pt`), `data/test_tokens.npy`, and `data/manifest.json`. The copies of
the run directories currently in this workspace contain reports and manifests,
but lack the weights and token arrays required for inference. No training or
token preparation is performed by this evaluator.

Choose motifs before inspecting test results. For human sequences, use relevant
human TF profiles or a prespecified vertebrate collection from
[JASPAR downloads](https://jaspar.elixir.no/downloads/). Download the **single
batch file in JASPAR format**, with labeled A/C/G/T count rows. For example:

```bash
mkdir -p motifs
curl --fail --location \
  https://jaspar.elixir.no/download/data/2026/CORE/JASPAR2026_CORE_vertebrates_non-redundant_pfms_jaspar.txt \
  --output motifs/vertebrates.jaspar

python evaluate_motif_predictions.py \
  --run base_only=rf_tokenized_checkpoints/base_only_glrb_4040905 \
  --run vqvae=rf_tokenized_checkpoints/vqvae_glrb_4040906 \
  --run kmeans=rf_tokenized_checkpoints/kmeans_glrb_4040907 \
  --baseline base_only \
  --motifs motifs/vertebrates.jaspar \
  --dataset_dir /path/to/variant_effect_pathogenic_clinvar \
  --output_dir motif_evaluation \
  --device cuda --batch_size 4
```

Use the original GLRB DatasetDict for `--dataset_dir`. It is checked against the
reference sequences, and overlapping genomic windows are grouped into bootstrap
units. Without this argument, the script uses a window bootstrap and explicitly
reports that overlapping windows may make the confidence intervals optimistic.
Genomic blocks address overlap dependence; they do not measure variation across
training seeds or all possible longer range genomic dependence.

For Slurm, use `scripts/eval_motif_predictions.sh`; set `MOTIFS_FILE` and
`DATASET_DIR` when submitting. The script uses the existing GPU training venv.
For a quick run, append `--max_windows 8 --bootstrap 0` and use a separate output
directory. Final comparisons should use all test rows. No new dependencies are
needed beyond the training environment.

## What is measured

The evaluator decodes the reference DNA from the tokens and checks that every
run has identical sequences and source row identities. It scans the original
reference sequences on both strands using the supplied motifs. Each PFM count
receives a pseudocount of 0.5, then columns are normalized to probabilities.
Scores use log2 odds against a uniform background and the
[JASPAR relative score definition](https://jaspar.elixir.no/faq/):
`(score - minimum_possible_score) / (maximum_possible_score - minimum_possible_score)`.
The default cutoff is 0.85. This is a score cutoff, **not a p-value or FDR**.
Ambiguous bases cannot produce motif hits. Test cutoff sensitivity with
prespecified values such as 0.80, 0.85, and 0.90, each in a fresh output directory.

It uses the training evaluation's deterministic random masks: default rate 15%,
seed 200042 (= training seed 42 + 200000), and a separate generator per row.
The complete base/annotation token is hidden at every scored position. All
models receive exactly the same mask positions. Predictions are scored only at
hidden positions; visible motif letters do not contribute to the scores.
With the original test data, seed, mask rate, and weights, `overall` accuracy and
macro F1 should reproduce the earlier masked evaluation within numerical error.

Groups in `motif_metrics.csv` and `motif_metrics.json` are:

| Group | Meaning |
| --- | --- |
| `overall` | All scored masked positions |
| `motif` | Scored positions inside any motif hit |
| `core` | Scored motif columns with information content at least 1 bit |
| `background` | Scored positions outside every supplied motif hit |
| `matched_motif` | Motif positions retained by the background matching procedure |
| `matched_background` | Matched positions outside all supplied motifs |
| `motif:ID` | Scored positions inside hits of an individual motif |

Information content is `sum_b p(b) * log2(p(b)/0.25)` at each motif column.
All union metrics count a position once despite overlapping hits. Individual
motif groups may share positions. Hit counts include both strands; palindromic
hits can appear on both strands. These counts are descriptive and are not the
number of independent observations.

Every group reports the number of scored positions (`n`), accuracy, macro F1,
mean negative log likelihood (`nll`, natural logarithms; lower is better), and
mean probability assigned to the actual reference base (`true_probability`,
higher is better). Empty groups receive null scores. NLL and true probability
capture confidence changes that top-choice accuracy misses.

Matched controls are chosen among scored background positions in the same
window with the same actual DNA letter and the same local GC quintile, computed
over a centered 51-base neighborhood. Sampling uses no replacement. The method
retains equal motif/control counts within each stratum, dropping unmatched
positions. Check the retained counts: a very large motif collection can cover
most of the sequence and leave few controls. A targeted, prespecified panel is
often easier to interpret than a broad collection. Matching addresses base
composition and coarse local GC; other sequence properties can still differ.

## Reading the comparison

`comparisons_to_baseline` compares each model to base-only. Positive `gain`
always indicates improvement, including NLL, whose subtraction is reversed.
For accuracy, gains are fractions: multiply by 100 for percentage points.

The main motif specificity measure is:

```text
motif_specific_gain =
    (candidate score - base_only score) at matched motif positions
  - (candidate score - base_only score) at matched background positions
```

The signs reverse for NLL. A positive value means the improvement is larger at
motif positions than matched background positions. The JSON reports paired
bootstrap 95% intervals and the number of valid bootstrap replicates. The same
resampled windows or genomic blocks are used for both models and both position
groups. Few bootstrap units or few retained positions cannot support precise
inference. Per-motif rows are descriptive; no multiple testing corrected
significance claims are made.

`window_stats_0.npz`, etc. preserve per-window sufficient statistics for audit
and reanalysis; indices follow `protocol.run`. Each group has 18 columns: the
flattened 4x4 true-by-predicted confusion matrix in A/C/G/T order, summed NLL,
and summed true-base probability. `source_rows` maps rows to the original split.
The report records arguments and a SHA256 hash of the motif file.

If the comparison supports it, a suitable statement is:

> Despite a modest increase in overall masked nucleotide accuracy, the annotated
> model showed larger improvements at predicted TF motif occurrences than at
> background positions matched by base identity and local GC content, consistent
> with improved recovery of motif-associated sequence patterns.

Report actual effects, confidence intervals, and the prespecified motif set.
This experiment measures conditional reconstruction when some motif letters are
visible. It does not establish de novo motif generation, experimentally bound
sites, or a causal mechanism of motif understanding. Unmasked neighboring
annotation tokens may contain sequence information about hidden positions; the
comparison measures performance of the full input representations. Independent
datasets, repeated training seeds, and masking whole motif spans would strengthen
a broader biological claim.
