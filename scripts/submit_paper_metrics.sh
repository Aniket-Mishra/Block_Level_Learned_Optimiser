#!/bin/bash
set -euo pipefail

output_directory="${OUTPUT_DIR:-$HOME/outputs/1_initial_tests}"
mkdir -p "$output_directory"

sbatch --output="$output_directory/slurm-%x-%j.out" \
    scripts/run_paper_mig.sh \
    --log-interval 100 --output-dir "$output_directory" "$@"
