#!/usr/bin/env bash
#SBATCH --job-name=rep-add
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/rep-add-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/rep-add-%j.err
#SBATCH --time=1-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --partition=cs3
#SBATCH --qos=cs

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
EXPERIMENT_ROOT="/home/gpasion0/nobackup/archive/context-swap"
DATA_ROOT="${EXPERIMENT_ROOT}/data"
RUN_NAME="${1:?Usage: sbatch scripts/run_hospital_addition.slurm RUN_NAME}"

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi

RUN_DIR="${EXPERIMENT_ROOT}/runs/${RUN_NAME}"
DATASET_DIR="${DATA_ROOT}/camelyon17_v1.0"
SOURCE_RUN="${EXPERIMENT_ROOT}/runs/context-swap-resub-b200-20261122-5h"
if [[ -e "${RUN_DIR}" ]]; then
    echo "Output already exists for ${RUN_NAME}; choose a new run name." >&2
    exit 1
fi
if [[ ! -f "${DATASET_DIR}/RELEASE_v1.0.txt" ]]; then
    echo "Camelyon17 is not prepared at ${DATASET_DIR}." >&2
    exit 1
fi
for CHECKPOINT in \
    "${SOURCE_RUN}/simclr/simclr-simclr.pt" \
    "${SOURCE_RUN}/cross-hospital/cross-hospital-simclr.pt"; do
    if [[ ! -f "${CHECKPOINT}" ]]; then
        echo "Missing pretrained checkpoint: ${CHECKPOINT}" >&2
        exit 1
    fi
done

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
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); torch.ones(1, device="cuda"); torch.cuda.synchronize()'

python -m context_swap \
    --data-dir "${DATA_ROOT}" \
    --output-dir "${RUN_DIR}/simclr" \
    --variants simclr \
    --classifier-epochs 20 \
    --batch-size 128 \
    --learning-rate 3e-4 \
    --seed 42 \
    --sensitivity-samples 512 \
    --sensitivity-contexts 5 \
    --num-workers 4 \
    --device cuda \
    --no-download \
    --resume-hospital-addition-checkpoint \
    "${SOURCE_RUN}/simclr/simclr-simclr.pt"

python -m context_swap \
    --data-dir "${DATA_ROOT}" \
    --output-dir "${RUN_DIR}/cross-hospital" \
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
    --resume-hospital-addition-checkpoint \
    "${SOURCE_RUN}/cross-hospital/cross-hospital-simclr.pt"

echo "SUCCESS: additive hospital-direction experiment finished."
