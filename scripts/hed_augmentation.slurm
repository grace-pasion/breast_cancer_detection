#!/usr/bin/env bash
#SBATCH --job-name=cs-hed-augmentation
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/hed-augmentation-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/hed-augmentation-%j.err
#SBATCH --time=1-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --partition=cs2
#SBATCH --qos=cs

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
EXPERIMENT_ROOT="/home/gpasion0/nobackup/archive/context-swap"
DATA_ROOT="${EXPERIMENT_ROOT}/data"
RUN_NAME="${1:?Usage: sbatch hed_augmentation.slurm RUN_NAME SEED}"
SEED="${2:?Usage: sbatch hed_augmentation.slurm RUN_NAME SEED}"

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a non-negative integer: ${SEED}" >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script with sbatch; it requires an allocated GPU." >&2
    exit 2
fi
if [[ ! -f "${EXPERIMENT_ROOT}/runs/${RUN_NAME}/fold_metadata.json" ]]; then
    echo "Pilot fold metadata is missing for ${RUN_NAME}." >&2
    exit 1
fi

cd "${PROJECT_ROOT}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PIP_NO_INDEX=1
export UV_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "Job ID: ${SLURM_JOB_ID}"
echo "Run name: ${RUN_NAME}"
echo "Seed: ${SEED}"
nvidia-smi
python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise RuntimeError("No CUDA GPU is available inside this Slurm allocation.")
print(f"CUDA preflight: {torch.cuda.get_device_name(0)}")
PY

python -m context_swap.hed_augmentation \
    --data-dir "${DATA_ROOT}" \
    --run-dir "${EXPERIMENT_ROOT}/runs/${RUN_NAME}" \
    --seed "${SEED}"

echo "SUCCESS: H&E augmentation experiment finished."
