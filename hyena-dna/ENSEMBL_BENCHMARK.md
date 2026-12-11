# Human Enhancers Ensembl

The published HyenaDNA sequence-only target is **89.2% accuracy**. This
runner starts from the same public tiny checkpoint used for Cohn and
right-pads sequences to the longest sequence in the split. Mean pooling
excludes padding. Keep this padding policy in the run record when comparing
with the paper. [HyenaDNA, Table 4.1](https://arxiv.org/html/2306.15794#S4.SS2)

The benchmark uses FANTOM5 enhancer positives and length-matched genomic
negatives. The annotation experiment starts with five sitewise PhyloP
columns. It excludes regulatory labels, activity tracks, and flanking
window summaries. Treat any gain as annotation-assisted and audit feature
coverage and overlap before drawing biological conclusions.
[Benchmark dataset paper](https://link.springer.com/article/10.1186/s12863-023-01123-8)

## Sequence-only runs on Tosun

Sync the changed code files to their matching locations on Tosun. Run the
following from the HPC repository root. The download script pins the
benchmark data, GRCh38 interval lists, and pretrained checkpoint.

```bash
cd "$HOME/Gene-Annotation"
export HYENA_DIR="$PWD/hyena-dna"
export ENHANCER_REPO="$PWD"
export ENSEMBL_DATA_DIR="$HOME/datasets/hyenadna-ensembl"
export COHN_DATA_DIR="$ENSEMBL_DATA_DIR"
bash hyena-dna/scripts/prepare_ensembl_benchmark.sh "$ENSEMBL_DATA_DIR"
run="$PWD/ensembl-runs/first"
mkdir -p "$run/logs"
gpu=(--exclude=cn04,cn05,cn06,cn11,gpu01)
runner="$HYENA_DIR/scripts/run_cohn_hyena.sh"
sbatch "${gpu[@]}" "$runner" train --benchmark ensembl --smoke --batch-size 8 --run-dir "$run/smoke"
```

After the smoke job succeeds, submit the two baselines with the same seed and
validation split. This validation split groups exact duplicates and reverse
complements from the published training set.

```bash
for lr in 6e-4 3e-4; do
    sbatch "${gpu[@]}" "$runner" train --benchmark ensembl --lr "$lr" \
        --run-dir "$run/base_$lr"
done
```

Compare peak validation accuracy in each `history.json`. Set `best_lr` to the
validation-selected rate before scoring the held-out test set.

```bash
sbatch "${gpu[@]}" "$runner" evaluate --benchmark ensembl --run-dir "$run/base_$best_lr"
```

## Fit fresh annotation codebooks

The mapping step checks the actual reference sequence and strand for every
benchmark row. The published benchmark masks the two GRCh38 chromosome Y
pseudoautosomal regions with `N`. The mapper applies the same mask to the
reference window before comparison. Extraction leaves those sites without
CADD tokens. This resolves the 66 training and 10 test rows found in the
mapping audit without changing the published DNA examples. Other mismatches
still stop mapping. [GRCh38 PAR coordinates](https://ncbi.nlm.nih.gov/grc/human#PAR)

Extraction keeps one annotation row per position. Validation and test positions are excluded
from scaler and codebook fitting, including positions shared with a training
window. Frozen codebooks then encode the available loci in all splits.

The repaired run on Tosun is `ensembl-runs/par_masked_20261127_z1ZSpk`.
Jobs 4307815–4307820 cover mapping, extraction, codebook fitting and token
generation. Array 4307821 trains and evaluates DNA-only, DNA + K-means and
DNA + VQ-VAE with seeds 2222–2224, batch size 128, 100 epochs and the
previously selected peak rate `1e-4`. Checkpoints are selected on internal
validation. Each task saves predictions and scores for the full official
test split and reports metrics excluding exact or reverse-complement
matches to the published training split.

```bash
stage="$HYENA_DIR/scripts/run_ensembl_codebooks.sh"
cpu=(--account=adelab --partition=genomics --qos=adelab --cpus-per-task=8 --mem=48G --time=12:00:00)
vq=(--account=cuda --partition=cuda --qos=cuda --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=24:00:00 "${gpu[@]}")
submit() {
    local id
    id=$(sbatch --parsable --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" "$@") || return
    printf '%s\n' "${id%%;*}"
}
map=$(submit "${cpu[@]}" --job-name=ensembl_map "$stage" map "$run")
extract=$(submit "${cpu[@]}" --job-name=ensembl_extract --dependency="afterok:$map" --kill-on-invalid-dep=yes "$stage" extract "$run")
km=$(submit "${cpu[@]}" --job-name=ensembl_kmeans --dependency="afterok:$extract" --kill-on-invalid-dep=yes "$stage" train "$run" kmeans)
vqtrain=$(submit "${vq[@]}" --job-name=ensembl_vqvae --dependency="afterok:$extract" --kill-on-invalid-dep=yes "$stage" train "$run" vqvae)
km_tokens=$(submit "${cpu[@]}" --job-name=ensembl_km_tokens --dependency="afterok:$km" --kill-on-invalid-dep=yes "$stage" generate "$run" kmeans)
vq_tokens=$(submit "${vq[@]}" --job-name=ensembl_vq_tokens --dependency="afterok:$vqtrain" --kill-on-invalid-dep=yes "$stage" generate "$run" vqvae)
printf 'Token jobs: %s %s\n' "$km_tokens" "$vq_tokens"
```

## Compare DNA and annotations

Once both token manifests exist, train the combined predictors and the
controls at the validation-selected baseline rate. The annotation-only
control masks the supplied DNA characters and retains sequence length and
base-conditioned code IDs. Those IDs can still carry reference-base
information, so interpret this as a token-only control. The runner reports
token coverage by class.

```bash
for method in kmeans vqvae; do
    for seed in 2222 2223 2224; do
        for input in combined token_only; do
            mode=()
            if [[ "$input" == token_only ]]; then mode=(--annotation-only); fi
            sbatch "${gpu[@]}" "$runner" train --benchmark ensembl --annotation "$method" \
                --codebook-run "$run" --seed "$seed" --lr "$best_lr" "${mode[@]}" \
                --run-dir "$run/${method}_${input}_$seed"
        done
    done
done
for seed in 2223 2224; do
    sbatch "${gpu[@]}" "$runner" train --benchmark ensembl --seed "$seed" \
        --lr "$best_lr" --run-dir "$run/base_${best_lr}_$seed"
done
```

Run `evaluate --benchmark ensembl --run-dir <classifier-run-directory>` via
the same Slurm runner for each completed, selected run. Compare test accuracy
on the same examples and report the mean and spread across seeds. The token
files are for enhancer classification.
