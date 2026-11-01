"""Summarize nucleotide-specific K-means token usage by (Ref, cluster_id)."""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from feature_profiles import profile_output_path


BASES = "ATGC"
CLUSTERS_PER_BASE = 256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "token_dir", nargs="?", type=Path,
        default=Path(__file__).resolve().parent / "tokens" / "VQVAE",
        help="Directory containing VQ-VAE token Parquet files",
    )
    parser.add_argument('--feature-profile', choices=('clinvar', 'screen'), default='clinvar')
    args = parser.parse_args()
    files = sorted(args.token_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No token Parquet files found in {args.token_dir}")

    pair_counts = Counter()
    total_rows = 0
    for index, path in enumerate(files, 1):
        df = pd.read_parquet(path, columns=["Ref", "cluster_id"])
        refs = df["Ref"].astype(str).str.strip().str.upper()
        ids = pd.to_numeric(df["cluster_id"], errors="coerce")
        invalid = (~refs.isin(list(BASES))) | ids.isna() | (ids < 1) | (ids > CLUSTERS_PER_BASE) | (ids % 1 != 0)
        if invalid.any():
            raise ValueError(f"{path.name} contains {int(invalid.sum())} invalid (Ref, cluster_id) rows")
        pair_counts.update(zip(refs, ids.astype(int)))
        total_rows += len(df)
        if index % 10 == 0:
            print(f"Processed {index}/{len(files)} files")

    print(f"Files: {len(files):,}; rows: {total_rows:,}")
    print(f"Distinct (Ref, cluster_id) pairs: {len(pair_counts):,} / {len(BASES) * CLUSTERS_PER_BASE:,}")
    for base in BASES:
        counts = [pair_counts[(base, cluster_id)] for cluster_id in range(1, CLUSTERS_PER_BASE + 1)]
        print(f"{base}: {sum(counts):,} rows; {sum(count > 0 for count in counts)} / {CLUSTERS_PER_BASE} clusters used")

    out_dir = profile_output_path(
        Path(__file__).resolve().parent / "evaluation_results" / "vqvae", args.feature_profile
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    usage = pd.DataFrame(
        (base, cluster_id, pair_counts[(base, cluster_id)])
        for base in BASES
        for cluster_id in range(1, CLUSTERS_PER_BASE + 1)
    )
    usage.columns = ["Ref", "cluster_id", "count"]
    usage["percentage"] = usage["count"] / total_rows * 100 if total_rows else 0.0
    csv_path = out_dir / "cluster_usage_analysis.csv"
    usage.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    for ax, base in zip(axes, BASES):
        base_usage = usage[usage["Ref"] == base]
        ax.bar(base_usage["cluster_id"], base_usage["count"], width=1)
        ax.set_ylabel(base)
    axes[-1].set_xlabel("Cluster ID within nucleotide model (1–256)")
    fig.suptitle("VQ-VAE token usage by reference nucleotide")
    fig.tight_layout()
    plot_path = out_dir / "cluster_usage_distribution.png"
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"Saved {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
