#!/usr/bin/env bash
#SBATCH --job-name=context-swap
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/context-swap-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/context-swap-%j.err
#SBATCH --time=3-00:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=m13l
#SBATCH --qos=gpu

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
EXPERIMENT_ROOT="/home/gpasion0/nobackup/archive/context-swap"
DATA_ROOT="${EXPERIMENT_ROOT}/data"
RUN_NAME="${1:?Usage: sbatch train_variant.slurm RUN_NAME VARIANT}"
VARIANT="${2:?Usage: sbatch train_variant.slurm RUN_NAME VARIANT}"
SEED="${3:-42}"

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a non-negative integer: ${SEED}" >&2
    exit 2
fi
case "${VARIANT}" in
    baseline|simclr|same-hospital|cross-hospital|hospital-diverse|morphology-matched) ;;
    *)
        echo "Unsupported variant: ${VARIANT}" >&2
        exit 2
        ;;
esac
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script with sbatch; it requires an allocated GPU." >&2
    exit 2
fi

DATASET_DIR="${DATA_ROOT}/camelyon17_v1.0"
RUN_DIR="${EXPERIMENT_ROOT}/runs/${RUN_NAME}"
OUTPUT_DIR="${RUN_DIR}/${VARIANT}"
if [[ ! -f "${DATASET_DIR}/RELEASE_v1.0.txt" ]]; then
    echo "Camelyon17 is not prepared at ${DATASET_DIR}; run scripts/prepare_dataset_cpu.sh first." >&2
    exit 1
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    echo "Output already exists for ${RUN_NAME}/${VARIANT}; choose a new run name." >&2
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
echo "Variant: ${VARIANT}"
echo "Run name: ${RUN_NAME}"
echo "Seed: ${SEED}"
echo "Python: $(command -v python)"
python --version
python -m context_swap \
    --data-dir "${DATA_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --prepare-data-only \
    --no-download
nvidia-smi
python - <<'PY'
import torch

from context_swap.losses import nt_xent_loss
from context_swap.models import SimCLRModel

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise RuntimeError("No CUDA GPU is available inside this Slurm allocation.")
model = SimCLRModel().to("cuda")
first = torch.rand(2, 3, 96, 96, device="cuda")
second = torch.rand(2, 3, 96, 96, device="cuda")
loss = nt_xent_loss(model(first), model(second))
loss.backward()
torch.optim.AdamW(model.parameters(), lr=3e-4).step()
torch.cuda.synchronize()
if not torch.isfinite(loss).item():
    raise RuntimeError("CUDA preflight produced a non-finite SimCLR loss.")
print(f"CUDA training-step preflight: {torch.cuda.get_device_name(0)}, loss={loss.item():.4f}")
PY

python -m context_swap \
    --data-dir "${DATA_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --variants "${VARIANT}" \
    --device cuda \
    --seed "${SEED}" \
    --no-download

if [[ "${VARIANT}" == "morphology-matched" ]]; then
    python -m context_swap.aggregate --run-dir "${RUN_DIR}"
fi

echo "SUCCESS: ${VARIANT} finished."
