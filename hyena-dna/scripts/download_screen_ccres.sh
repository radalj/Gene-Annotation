#!/usr/bin/env bash
#SBATCH --job-name=screen_ccres
#SBATCH --account=adelab
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=screen_ccres_%j.out
#SBATCH --error=screen_ccres_%j.err

# Download the human GRCh38 ENCODE SCREEN Registry V4 cCRE classes.
# Submit with: sbatch download_screen_ccres.sh [output_directory]

set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  printf 'Usage: sbatch %s [output_directory]\n' "$0"
  printf 'Default: $HOME/datasets/screen_ccre_grch38_registry_v4\n'
  exit 0
fi
if (( $# > 1 )); then
  printf 'Expected at most one output directory.\n' >&2
  exit 2
fi

for command in curl awk wc sha256sum mktemp cat mv; do
  if ! command -v "$command" >/dev/null 2>&1; then
    printf 'Missing required command: %s\n' "$command" >&2
    exit 1
  fi
done

output_dir=${1:-"$HOME/datasets/screen_ccre_grch38_registry_v4"}
mkdir -p -- "$output_dir"
base_url=https://downloads.wenglab.org/Registry-V4
classes=(PLS ELS CA-CTCF CA-H3K4me3 CA-TF CA TF)
expected_counts=(47532 1718669 126034 79246 26102 245985 105286)
files=()
tmp_file=

cleanup() {
  if [[ -n $tmp_file && -e $tmp_file ]]; then
    rm -f -- "$tmp_file"
  fi
}
trap cleanup EXIT

validate_bed() {
  local path=$1 class=$2 expected=$3 actual
  actual=$(wc -l < "$path")
  if [[ $actual -ne $expected ]]; then
    printf 'Wrong row count for %s: got %s, expected %s\n' "$path" "$actual" "$expected" >&2
    return 1
  fi
  awk -F '\t' -v class="$class" '
    NF < 6 || $2 !~ /^[0-9]+$/ || $3 !~ /^[0-9]+$/ || $2 >= $3 ||
    (class == "ELS" ? ($6 != "pELS" && $6 != "dELS") : $6 != class) {
      printf "Invalid BED row %d in %s: %s\n", NR, FILENAME, $0 > "/dev/stderr"
      exit 1
    }
  ' "$path"
}

for i in "${!classes[@]}"; do
  class=${classes[$i]}
  expected=${expected_counts[$i]}
  name="GRCh38-cCREs.${class}.bed"
  url="$base_url/$name"
  path="$output_dir/$name"
  if [[ -e $path ]]; then
    printf 'Checking existing %s\n' "$path"
    validate_bed "$path" "$class" "$expected"
  else
    printf 'Downloading %s\n' "$url"
    tmp_file=$(mktemp "$output_dir/.${name}.part.XXXXXX")
    curl --fail --location --retry 5 --retry-all-errors --retry-delay 5 \
      --connect-timeout 30 --progress-bar --output "$tmp_file" "$url"
    validate_bed "$tmp_file" "$class" "$expected"
    mv -- "$tmp_file" "$path"
    tmp_file=
  fi
  files+=("$path")
done

combined="$output_dir/GRCh38-cCREs.all.bed"
tmp_file=$(mktemp "$output_dir/.GRCh38-cCREs.all.bed.part.XXXXXX")
cat -- "${files[@]}" > "$tmp_file"
expected_total=2348854
actual_total=$(wc -l < "$tmp_file")
if [[ $actual_total -ne $expected_total ]]; then
  printf 'Combined file has %s rows, expected %s\n' "$actual_total" "$expected_total" >&2
  exit 1
fi
mv -- "$tmp_file" "$combined"
tmp_file=

manifest="$output_dir/download_manifest.tsv"
tmp_file=$(mktemp "$output_dir/.download_manifest.tsv.part.XXXXXX")
printf 'file\trows\tsha256\tsource_url\n' > "$tmp_file"
for i in "${!classes[@]}"; do
  name="GRCh38-cCREs.${classes[$i]}.bed"
  digest=$(sha256sum "$output_dir/$name")
  printf '%s\t%s\t%s\t%s/%s\n' "$name" "${expected_counts[$i]}" \
    "${digest%% *}" "$base_url" "$name" >> "$tmp_file"
done
digest=$(sha256sum "$combined")
printf 'GRCh38-cCREs.all.bed\t%s\t%s\tderived from seven class files\n' \
  "$expected_total" "${digest%% *}" >> "$tmp_file"
mv -- "$tmp_file" "$manifest"
tmp_file=

printf 'Saved %s GRCh38 cCREs to %s\n' "$expected_total" "$combined"
printf 'Source hashes and URLs: %s\n' "$manifest"
