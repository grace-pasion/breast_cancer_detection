#!/usr/bin/env bash
#SBATCH --job-name=cs-generalization-fold
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/generalization-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/generalization-%j.err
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
DATASET_DIR="${DATA_ROOT}/camelyon17_v1.0"
RUN_NAME="${1:?Usage: sbatch generalization_fold.slurm RUN_NAME VALIDATION_HOSPITAL TEST_HOSPITAL SEED [VARIANT ...]}"
VALIDATION_HOSPITAL="${2:?Usage: sbatch generalization_fold.slurm RUN_NAME VALIDATION_HOSPITAL TEST_HOSPITAL SEED [VARIANT ...]}"
TEST_HOSPITAL="${3:?Usage: sbatch generalization_fold.slurm RUN_NAME VALIDATION_HOSPITAL TEST_HOSPITAL SEED [VARIANT ...]}"
SEED="${4:-43}"
shift 4
VARIANTS=("$@")
if (( ${#VARIANTS[@]} == 0 )); then
    VARIANTS=(baseline cross-hospital)
fi

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi
if [[ ! "${VALIDATION_HOSPITAL}" =~ ^[0-9]+$ || ! "${TEST_HOSPITAL}" =~ ^[0-9]+$ || ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "Hospital IDs and seed must be non-negative integers." >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script with sbatch; it requires an allocated GPU." >&2
    exit 2
fi
if [[ -e "${EXPERIMENT_ROOT}/runs/${RUN_NAME}" ]]; then
    echo "Run already exists; refusing to overwrite: ${RUN_NAME}" >&2
    exit 1
fi
if [[ ! -f "${DATASET_DIR}/RELEASE_v1.0.txt" ]]; then
    echo "Camelyon17 is not prepared at ${DATASET_DIR}; run scripts/prepare_dataset_cpu.sh first." >&2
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
echo "Validation/test hospitals: ${VALIDATION_HOSPITAL}/${TEST_HOSPITAL}"
echo "Seed: ${SEED}"
nvidia-smi
python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise RuntimeError("No CUDA GPU is available inside this Slurm allocation.")
print(f"CUDA preflight: {torch.cuda.get_device_name(0)}")
PY

python -m context_swap.generalization \
    --data-dir "${DATA_ROOT}" \
    --run-dir "${EXPERIMENT_ROOT}/runs/${RUN_NAME}" \
    --validation-hospital "${VALIDATION_HOSPITAL}" \
    --test-hospital "${TEST_HOSPITAL}" \
    --seed "${SEED}" \
    --variants "${VARIANTS[@]}"

echo "SUCCESS: hospital fold ${VALIDATION_HOSPITAL}/${TEST_HOSPITAL} completed."
