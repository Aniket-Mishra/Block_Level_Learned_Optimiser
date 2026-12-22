#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -n "${OUTPUT_DIR:-}" ]]; then
    mkdir -p "$OUTPUT_DIR"
    output_directory="$(cd "$OUTPUT_DIR" && pwd)"
else
    mkdir -p output_logs
    output_directory="$(mktemp -d "$PWD/output_logs/$(date +%Y%m%d-%H%M%S)-XXXXXX")"
fi

sbatch --output="$output_directory/slurm-%x-%j.out" \
    scripts/run_paper_mig.sh \
    --steps 300 --log-interval 100 --output-dir "$output_directory" "$@"
printf 'Output directory: %s\n' "$output_directory"
