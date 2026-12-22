#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

output_directory="${OUTPUT_DIR:-/projects/prjs2027/final_thesis_outputs/thesis_extension}"
mkdir -p "$output_directory"
output_directory="$(cd "$output_directory" && pwd)"
if [[ -z "${OUTPUT_DIR:-}" ]]; then
    output_directory="$(mktemp -d "$output_directory/$(date +%Y%m%d-%H%M%S)-XXXXXX")"
fi

sbatch --output="$output_directory/slurm-%x-%j.out" \
    scripts/run_paper_mig.sh \
    --output-dir "$output_directory" "$@"
printf 'Output directory: %s\n' "$output_directory"
