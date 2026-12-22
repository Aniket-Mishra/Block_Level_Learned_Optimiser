#!/bin/bash
#SBATCH --job-name=paper-mig
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

repository_directory="${REPOSITORY_DIRECTORY:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$repository_directory"

python_executable="${PAPER_PYTHON:-.venv/bin/python}"
if ! command -v "$python_executable" >/dev/null 2>&1; then
    echo "Missing Python environment. Create .venv or set PAPER_PYTHON." >&2
    exit 1
fi

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    set -- "$@" --run-index "$SLURM_ARRAY_TASK_ID"
fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_executable" -u experiments/run_paper.py \
    --seeds 0 --max-tasks 3 --require-cuda "$@"
