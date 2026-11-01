#!/usr/bin/env bash
#SBATCH --job-name=omim_download
#SBATCH --account=adelab
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --time=01:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=omim_download_%j.out
#SBATCH --error=omim_download_%j.err

# Download OMIM's gene/phenotype reference tables beside the ClinVar data.
# These are source files; they do not form a ClinVar-style labeled SNV dataset.
# Requires an OMIM downloads/API key in OMIM_API_KEY.
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/datasets/omim_$(date -u +%Y%m%d)}"
OMIM_API_KEY="${OMIM_API_KEY:-}"

if [[ -z "$OMIM_API_KEY" ]]; then
    echo 'Set OMIM_API_KEY to the key issued through OMIM Downloads before submitting.' >&2
    exit 1
fi
command -v curl >/dev/null || { echo 'curl is required' >&2; exit 1; }
command -v sha256sum >/dev/null || { echo 'sha256sum is required' >&2; exit 1; }

if [[ -e "$OUTPUT_ROOT" && -n "$(find "$OUTPUT_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Output directory is not empty: $OUTPUT_ROOT" >&2
    echo 'Set OUTPUT_ROOT to a new directory; existing files are protected.' >&2
    exit 1
fi
mkdir -p "$OUTPUT_ROOT"

download_keyed() {
    local name="$1"
    local partial="$OUTPUT_ROOT/$name.partial"
    # Read the authenticated URL through curl's stdin config so the key is not
    # included in curl's command-line arguments or printed to the Slurm log.
    curl --config - --fail --show-error --silent --location \
        --retry 5 --retry-delay 10 --output "$partial" <<CURL_CONFIG
url = "https://data.omim.org/downloads/${OMIM_API_KEY}/${name}"
CURL_CONFIG
    [[ -s "$partial" ]] || { echo "Downloaded file is empty: $name" >&2; exit 1; }
    mv "$partial" "$OUTPUT_ROOT/$name"
}

download_public() {
    local name="$1"
    local url="$2"
    local partial="$OUTPUT_ROOT/$name.partial"
    curl --fail --show-error --silent --location \
        --retry 5 --retry-delay 10 --output "$partial" "$url"
    [[ -s "$partial" ]] || { echo "Downloaded file is empty: $name" >&2; exit 1; }
    mv "$partial" "$OUTPUT_ROOT/$name"
}

download_keyed genemap2.txt
download_keyed morbidmap.txt
download_keyed mimTitles.txt
download_public mim2gene.txt \
    'https://www.omim.org/static/omim/data/mim2gene.txt'

date -u '+%Y-%m-%dT%H:%M:%SZ' > "$OUTPUT_ROOT/retrieved_utc.txt"
(cd "$OUTPUT_ROOT" && sha256sum genemap2.txt morbidmap.txt mimTitles.txt mim2gene.txt > SHA256SUMS)
printf 'OMIM source files downloaded to %s\n' "$OUTPUT_ROOT"
