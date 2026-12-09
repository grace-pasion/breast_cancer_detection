#!/usr/bin/env bash
#SBATCH --job-name=balanced-head
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/hospital-balanced-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/hospital-balanced-%j.err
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
RUN_NAME="${1:?Usage: sbatch scripts/hospital_balanced_classifier.slurm RUN_NAME}"

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this script with sbatch; it requires an allocated GPU." >&2
    exit 2
fi

RUN_DIR="${EXPERIMENT_ROOT}/runs/${RUN_NAME}"
SOURCE_RUN="${EXPERIMENT_ROOT}/runs/context-swap-resub-b200-20261122-5h"
CHECKPOINT="${SOURCE_RUN}/cross-hospital/cross-hospital-simclr.pt"
if [[ -e "${RUN_DIR}" ]]; then
    echo "Output already exists for ${RUN_NAME}; choose a new run name." >&2
    exit 1
fi
if [[ ! -f "${DATA_ROOT}/camelyon17_v1.0/RELEASE_v1.0.txt" ]]; then
    echo "Camelyon17 is not prepared at ${DATA_ROOT}." >&2
    exit 1
fi
if [[ ! -f "${SOURCE_RUN}/results.json" || ! -f "${CHECKPOINT}" ]]; then
    echo "The completed official source run or cross-hospital checkpoint is missing." >&2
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
echo "Seed: 42"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); torch.cuda.synchronize()'

python -m context_swap \
    --data-dir "${DATA_ROOT}" \
    --output-dir "${RUN_DIR}" \
    --variants cross-hospital \
    --classifier-epochs 20 \
    --batch-size 128 \
    --learning-rate 3e-4 \
    --seed 42 \
    --sensitivity-samples 512 \
    --sensitivity-contexts 5 \
    --num-workers 4 \
    --device cuda \
    --no-download \
    --resume-hospital-balanced-classifier-checkpoint "${CHECKPOINT}" \
    --hospital-balanced-source-run-dir "${SOURCE_RUN}"

test -f "${RUN_DIR}/results.json"
test -f "${RUN_DIR}/cross-hospital-balanced/cross-hospital-balanced-classifier.pt"
echo "SUCCESS: hospital-balanced classifier training and evaluation finished."
