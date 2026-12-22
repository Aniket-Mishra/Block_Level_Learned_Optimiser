#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_executable="${PAPER_PYTHON:-.venv/bin/python}"
output_root="$("$python_executable" -c '
from experiments.exp_runner_1_1_config import DEFAULT_OUTPUT_DIR
print(DEFAULT_OUTPUT_DIR)
')"
output_directory="$output_root/$(date +%d%m%y_%H%M%S)"
mkdir -p "$output_root"
mkdir "$output_directory"

sbatch --output="$output_directory/slurm-%x-%j.out" \
    scripts/run_paper_mig.sh \
    "$@" --output-dir "$output_directory"
printf 'Output directory: %s\n' "$output_directory"
