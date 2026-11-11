#!/usr/bin/env bash
# Run on the login node so training jobs can use local inputs.
set -euo pipefail

data_dir="${1:-${COHN_DATA_DIR:-$HOME/datasets/hyenadna-cohn}}"
dataset_url='https://huggingface.co/datasets/katarinagresova/Genomic_Benchmarks_human_enhancers_cohn/resolve/49ef8d0d80087ece7441096afcef0123b0781ce0/data'
model_url='https://huggingface.co/LongSafari/hyenadna-tiny-1k-seqlen-hf/resolve/e8c1effa8673814e257e627d2e1eda9ea5a373f6'
mkdir -p -- "$data_dir"

download() (
    url=$1
    dest="$data_dir/$2"
    if [[ -s "$dest" ]]; then
        printf 'Already present: %s\n' "$dest"
        exit 0
    fi
    temp_file=$(mktemp "$dest.XXXXXX")
    trap 'rm -f -- "$temp_file"' EXIT
    curl --fail --location --silent --show-error --retry 2 \
        --connect-timeout 15 --max-time 120 --output "$temp_file" "$url"
    mv -- "$temp_file" "$dest"
)

download "$dataset_url/train-00000-of-00001-308a8a054210be5f.parquet" train.parquet
download "$dataset_url/test-00000-of-00001-b9d4d53093c06044.parquet" test.parquet
download "$model_url/model.safetensors" model.safetensors
(
    cd "$data_dir"
    sha256sum --check <<'HASHES'
cb77822867ab7a607c84e2d0ffa04c71b5b3f9667035b8547ef7a548fe75df36  train.parquet
0f1c92ae2047c4352b03374ab1945059f81b0c26c2c7e5888fda3e4dae90d002  test.parquet
5ce2146c21e9c4baa6bddc4998fd3d029903ae84a563bf80218644082194a12d  model.safetensors
HASHES
)
printf 'Cohn benchmark inputs: %s\n' "$data_dir"
