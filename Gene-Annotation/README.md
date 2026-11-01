# Gene Annotation: CADD features and token pipeline

This guide describes the **current CADD Parquet workflow**. The project also contains older TSV, cleaned-data, and genome-reconstruction scripts; those are listed near the end and are not prerequisites for this workflow.

## Pipeline at a glance

```mermaid
flowchart LR
    A[Existing CADD Parquet chunks] --> B[data_pca_runner.py]
    B --> C[CADD PCA chunks]
    C --> D[minibatch_Kmeans.py: A/C/G/T models]
    C --> E[VQ-VAE.py: A/C/G/T models]
    C --> F[predict_minibatch_kmeans_chunks.py]
    D --> F
    C --> G[predict_vqvae.py]
    E --> G
    F --> H[K-means token Parquet files]
    G --> I[VQ-VAE token Parquet files]
    H --> J[validate_tokens.py]
```

The input to this repository's current workflow is an **already prepared** directory of CADD Parquet chunks. No current launcher creates `$HOME/datasets/cadd` from raw CADD downloads.

## Requirements and data contract

- Run the `scripts/*.sh` launchers on a cluster with SLURM and the `module` command. Their `#SBATCH` account, partition, memory, and time settings are site-specific.
- The Python environment needs `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `joblib`, `matplotlib`, `umap-learn`, and `torch`. VQ-VAE training and token generation are configured for a GPU. No pinned requirements file is present.
- `$HOME/datasets/cadd` must contain `*.parquet` files. The numerical fields selected by `config.py` must be consistent across chunks. `#Chrom` and `Pos` are retained as metadata when available.
- `Ref` must be present for the four nucleotide-specific models and token generators. It may contain A/C/G/T letters or the encoded values `0=A`, `1=C`, `2=G`, `3=T`. Other categorical columns may be absent; their evaluation is skipped when unavailable.
- PCA output chunks contain `PC1`, `PC2`, ... plus retained metadata and available categorical columns. Training and token generation must use the **same** PCA dataset and feature order.

`config.py` has task-specific feature lists. `CLINVAR_NUMERICAL_COLS` and
`CLINVAR_CATEGORICAL_COLS` preserve the existing pathogenicity workflow;
`CLINVAR_CADD_COLUMN_REFERENCE` is a historical reference, not the complete
Parquet schema. `SCREEN_NUMERICAL_COLS` contains 15 conservation and background
selection features present in the three CADD Parquet headers supplied for
the SCREEN cCRE class task. It excludes CADD chromatin, accessibility, TF
binding, TSS-distance, and composite score fields that could reveal SCREEN
classes. SCREEN readers request the 15 configured columns plus `Ref` directly
from each Parquet file, and fail if any required column is absent. Other numeric
columns are never auto-selected for SCREEN.

`GC` and `CpG` are excluded because their centered windows include future bases
during causal language model pretraining. The remaining annotations still need
review against the prediction target and annotation-token placement.

### SCREEN workflow without PCA

SCREEN training uses the original `$HOME/datasets/cadd/*.parquet` files and all
15 selected features, without PCA. Both trainers standardize using statistics
fitted only on their training chunks. VQ-VAE saves its scaler in each checkpoint;
the predictor restores it for inference. K-means saves and restores its per-base
scalers. Scaling retains all 15 feature names and dimensions.

After syncing the updated code to the cluster, submit directly from `scripts/`:

```bash
cd "$HOME/Gene-Annotation/Gene-Annotation/scripts"
export FEATURE_PROFILE=screen
sbatch kmeans_runner.sh
sbatch vq_vae_runner.sh
```

After the corresponding training job succeeds and all four codebooks exist:

```bash
export FEATURE_PROFILE=screen
sbatch generate_tokens_kmeans.sh
sbatch generate_tokens_vqvae.sh
```

There is no `data_compressor.sh` step for SCREEN. Use `CADD_DATA_DIR` to override
the source directory for all four jobs. SCREEN codebooks are saved under
`models/Kmeans/screen/` and `models/VQVAE/screen/`; token outputs are under
`tokens/Kmeans/screen/` and `tokens/VQVAE/screen/`. Token generation checks the
saved profile and feature order against `config.py`; changing the list requires
retraining codebooks. `CADD_MODEL_PREFIX` overrides the input-directory basename
used to find saved model filenames when inference uses a different directory.
Training histories, evaluation metrics, and plots also use `screen/` subfolders.
Keep any custom `KMEANS_MODEL_DIR`, `VQVAE_MODEL_DIR`, `KMEANS_TOKEN_DIR`, and
`VQVAE_TOKEN_DIR` overrides separate from existing ClinVar output directories.

The default `FEATURE_PROFILE=clinvar` continues to use the existing PCA workflow
described below. Direct Python training and prediction accept
`--feature-profile screen`; this setting rejects `--pca`.

The current codebook split shuffles Parquet chunks with seed 42, using 70% for
training and 15% for validation. It does not enforce a chromosome split or align
with downstream SCREEN splits. A held-out chromosome evaluation still requires
matching those splits before fitting scalers and codebooks.

## Run the ClinVar PCA workflow

Submit from the `scripts` directory because the training launchers use paths relative to the SLURM submission directory. The VQ-VAE token launcher also supports submission from the repository root:

```bash
cd "$HOME/Gene-Annotation/Gene-Annotation/scripts"
sbatch data_compressor.sh
```

Wait for PCA to finish successfully and check `cadd_pca<job-id>.out` and `.err` in the submission directory. Then submit the independent model-training jobs. They can run concurrently if the cluster has capacity:

```bash
sbatch kmeans_runner.sh
sbatch vq_vae_runner.sh
```

After the **four corresponding model files** exist, generate each token stream:

```bash
sbatch generate_tokens_kmeans.sh
sbatch generate_tokens_vqvae.sh
```

If VQ-VAE training is already complete, run `sbatch scripts/generate_tokens_vqvae.sh` from the repository root. It uses the four saved checkpoints without training again. The predictor uses the feature names and order saved in each checkpoint, and rejects missing features, incompatible dimensions, or mismatched nucleotide/feature-mode metadata.

The VQ-VAE token launcher requires GPU inference (`--device cuda`) and logs after every completed chunk. At startup it creates or reuses `$HOME/vqvae-gpu` (override with `VQVAE_VENV`), installs CUDA-enabled PyTorch 2.7.1 from the CUDA 11.8 wheel index if the environment lacks GPU libraries or V100 support, and installs missing NumPy/Pandas/PyArrow dependencies. The first installation requires network access from the compute node and disk space; later jobs reuse the environment. User-site packages are disabled to prevent CPU-only PyTorch from shadowing the GPU installation. A GPU kernel check must pass before inference starts. Loading a CUDA module alone does not provide CUDA-enabled PyTorch. Direct Python runs default to `--device auto`; `--device cpu` selects CPU explicitly.

After K-means token generation finishes, summarize its `(Ref, cluster_id)` pairs:

```bash
sbatch validate_tokens.sh
```

Check each job's SLURM `.out` and `.err` files and exit status before starting its dependent stage. A successful submission only means SLURM accepted the job. `validate_tokens.py` reads token files; it does not compare token rows to source rows. Both token writers preserve one output row per input row, in the same order.

### Stages, files, and outputs

| Stage | Launcher → Python file | Default input | Main output |
| --- | --- | --- | --- |
| PCA | `scripts/data_compressor.sh` → `data_pca_runner.py` | `$HOME/datasets/cadd/*.parquet` | `$HOME/datasets/cadd_pca/*_pca.parquet`, `pca_model.pkl`, `pca_summary.json` |
| K-means training | `scripts/kmeans_runner.sh` → `minibatch_Kmeans.py` | `$HOME/datasets/cadd_pca` | `models/Kmeans/cadd_pca_{A,T,G,C}_pathogenic_downstream_kmeans_256clusters_chunked_optimized_<timestamp>.pkl` and matching metadata JSON |
| VQ-VAE training | `scripts/vq_vae_runner.sh` → `VQ-VAE.py` | `$HOME/datasets/cadd_pca` | `models/VQVAE/cadd_pca_{A,T,G,C}_pathogenic_downstream_vqvae_256emb_64dim_chunked.pt` and matching metadata JSON; `training_history_vqvae/<base>/` |
| K-means tokens | `scripts/generate_tokens_kmeans.sh` → `predict_minibatch_kmeans_chunks.py` | PCA chunks + four K-means models | `tokens/Kmeans/*.parquet` |
| VQ-VAE tokens | `scripts/generate_tokens_vqvae.sh` → `predict_vqvae.py` | PCA chunks + four VQ-VAE models | `vqvae_tokens/*.parquet` |
| K-means token usage | `scripts/validate_tokens.sh` → `validate_tokens.py` | `tokens/Kmeans/*.parquet` | `evaluation_results/kmeans/cluster_usage_analysis.csv` and `cluster_usage_distribution.png` |

`config.py` defines feature and categorical column lists; `evaluate.py` supplies training evaluation helpers. They are imported by the training code and should remain beside it.

### What each training run reads

- PCA fits a scaler and PCA on a sample of 10 source files, then transforms all source chunks. Sampled files are read again during transformation.
- K-means trains all four nucleotide models in one job. It reads training chunks once to fit four scalers and again to fit four K-means models. Test evaluation makes a separate pass over test chunks.
- With `--no-autotune`, VQ-VAE trains all four models while reading each **training** chunk once. It routes rows by `Ref` into a separate batch buffer for each model; almost all optimizer updates use the configured batch size of 512, with a possible short final batch for each base. Test evaluation reads test chunks separately. `--epochs-per-chunk 1` processes each training chunk once for training.
- Each token generator subsequently reads the PCA chunks again for inference. “One training pass” does not mean one read for the whole pipeline.

## Token format

For the four-model runs, each output Parquet row contains `chromosome`, `Pos`, `Ref`, and `cluster_id`. `Ref` is normalized to A, T, G, or C. `cluster_id` is **1 through 256 within that base's model**. For example, `(A, 1)` and `(T, 1)` are different tokens. There are up to 1,024 possible `(Ref, cluster_id)` pairs, but only 256 numeric cluster IDs. Some pairs may be unused in a particular dataset.

K-means and VQ-VAE produce separate token streams: the same pair in the two streams does not imply the same learned cluster. Token files made before this schema change used different numbering; regenerate them before running the current validator.

## Paths and options

| Environment variable | Used by | Default |
| --- | --- | --- |
| `FEATURE_PROFILE` | Both training jobs and both token generators | `clinvar`; set `screen` for 15 features without PCA |
| `CADD_DATA_DIR` | Both training jobs and both token generators | SCREEN: `$HOME/datasets/cadd`; ClinVar: `$HOME/datasets/cadd_pca` |
| `CADD_PCA_DIR` | Both training jobs and both token generators | `$HOME/datasets/cadd_pca` |
| `GENE_ANNOTATION_DIR` | Both token generators and K-means validation | K-means: `$HOME/Gene-Annotation/Gene-Annotation`; VQ-VAE: project resolved from submission directory |
| `KMEANS_MODEL_DIR` | K-means token generation | `<project>/models/Kmeans` |
| `KMEANS_TOKEN_DIR` | K-means token generation and validation | `<project>/tokens/Kmeans` |
| `VQVAE_MODEL_DIR` | VQ-VAE token generation | `<project>/models/VQVAE` |
| `VQVAE_TOKEN_DIR` | VQ-VAE token generation | `<project>/vqvae_tokens` |

Export overrides **before** calling `sbatch`, for example:

```bash
export CADD_PCA_DIR="$HOME/datasets/cadd_pca"
export KMEANS_TOKEN_DIR="$HOME/datasets/cadd_kmeans_tokens"
sbatch generate_tokens_kmeans.sh
sbatch validate_tokens.sh
```

`scripts/data_compressor.sh` uses `CADD_INPUT_DIR` and `CADD_PCA_OUTPUT_DIR` to override paths for the ClinVar PCA workflow. The Python programs expose more options with `--help`. `predict_minibatch_kmeans_chunks.py --model-prefix` selects models trained from a directory with a different basename. The K-means predictor selects the latest matching timestamped model for each base. Both token launchers derive model filenames from the input-directory basename, or `CADD_MODEL_PREFIX` when supplied.

## Other project files

The following files support **older or separate workflows** and are not needed to run the current CADD PCA pipeline:

| Workflow | Files |
| --- | --- |
| TSV cleaning and sample training | `data_cleaner.py`, `data_cleaner_chunked.py`, `scripts/data_cleaner.sh`, `scripts/feature_engineering_kmeans.sh`, `scripts/vq_vae_runner_cpu.sh` |
| Earlier normalized/full-data workflow | `stats_calculator.py`, `normalize_data.py`, `fix_cols.py`, `scripts/normalize_data.sh` |
| Earlier model diagnostics | `inspect_chunks.py`, `model_check.py`, `scripts/check_chunks.sh`, `scripts/check_model.sh` |
| Other analyses | `feature_engineered_kmeans.py`, `visualize.py`, `reconstruct_hg38_fasta.py`, `scripts/reconstruct_fasta.sh` |

`scripts/missing.sh` still expects the older `full_data_pca` paths and filename pattern, so it is **not a validator for the current CADD PCA tokens**. `scripts/data_cleaner_chunked.sh` passes options that `data_cleaner_chunked.py` does not accept. The older `scripts/check_*.sh` launchers point to cleaned-data models. Historical `stats/`, `training_history/`, `evaluation_results/`, and `visualizations/` files are output records, not inputs to the stages above.
