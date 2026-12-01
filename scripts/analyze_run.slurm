#!/usr/bin/env bash
#SBATCH --job-name=cs-analysis
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/context-swap-analysis-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/context-swap-analysis-%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --partition=cs3
#SBATCH --qos=cs

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
EXPERIMENT_ROOT="/home/gpasion0/nobackup/archive/context-swap"
RUN_NAME="${1:?Usage: sbatch analyze_run.slurm RUN_NAME [VARIANT ...]}"
shift
VARIANTS=("$@")
if (( ${#VARIANTS[@]} == 0 )); then
    VARIANTS=(baseline vit-baseline simclr ijepa same-hospital cross-hospital hospital-diverse morphology-matched)
fi

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi

RUN_DIR="${EXPERIMENT_ROOT}/runs/${RUN_NAME}"
if [[ ! -d "${RUN_DIR}" ]]; then
    echo "Run directory does not exist: ${RUN_DIR}" >&2
    exit 1
fi

cd "${PROJECT_ROOT}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

python -m context_swap.analyze \
    --run-dir "${RUN_DIR}" \
    --variants "${VARIANTS[@]}" \
    --bootstrap-replicates 500
