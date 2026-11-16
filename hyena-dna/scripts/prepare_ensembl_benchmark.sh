#!/usr/bin/env bash
set -euo pipefail
data_dir="${1:-$HOME/datasets/hyenadna-ensembl}"
dataset_rev=a18130715dffb47f1025116e7e410871cdd5e645
coordinate_rev=605d8539830e16c85abe7826990958303ffc5e1c
dataset_url="https://huggingface.co/datasets/katarinagresova/Genomic_Benchmarks_human_enhancers_ensembl/resolve/$dataset_rev/data"
coord_url="https://raw.githubusercontent.com/ML-Bioinfo-CEITEC/genomic_benchmarks/$coordinate_rev/datasets/human_enhancers_ensembl"
model_url="https://huggingface.co/LongSafari/hyenadna-tiny-1k-seqlen-hf/resolve/e8c1effa8673814e257e627d2e1eda9ea5a373f6/model.safetensors"
mkdir -p "$data_dir/coordinates"

download() (
    dest=$2
    [[ ! -s "$dest" ]] || exit 0
    tmp=$(mktemp "$dest.XXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    curl --fail --location --silent --show-error --retry 2 --max-time 180 -o "$tmp" "$1"
    mv -- "$tmp" "$dest"
)
download "$dataset_url/train-00000-of-00001-cb81734ed6488aa3.parquet" "$data_dir/train.parquet"
download "$dataset_url/test-00000-of-00001-21964d4fd7a45ed3.parquet" "$data_dir/test.parquet"
download "$model_url" "$data_dir/model.safetensors"
for split in train test; do
    for label in negative positive; do
        download "$coord_url/$split/$label.csv.gz" "$data_dir/coordinates/${split}_${label}.csv.gz"
    done
done
cd "$data_dir"
printf '%s\n' '5ce2146c21e9c4baa6bddc4998fd3d029903ae84a563bf80218644082194a12d  model.safetensors' | sha256sum -c
sha256sum train.parquet test.parquet model.safetensors coordinates/*.csv.gz
