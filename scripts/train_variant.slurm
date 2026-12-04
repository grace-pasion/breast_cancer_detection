#!/usr/bin/env bash
#SBATCH --job-name=context-swap
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/context-swap-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/context-swap-%j.err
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
RUN_NAME="${1:?Usage: sbatch train_variant.slurm RUN_NAME VARIANT [SEED] [IJEPA_CHECKPOINT]}"
VARIANT="${2:?Usage: sbatch train_variant.slurm RUN_NAME VARIANT [SEED] [IJEPA_CHECKPOINT]}"
SEED="${3:-42}"
RESUME_IJEPA_CHECKPOINT="${4:-}"

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a non-negative integer: ${SEED}" >&2
    exit 2
fi
case "${VARIANT}" in
    baseline|vit-baseline|simclr|ijepa|same-hospital|cross-hospital|hospital-diverse|morphology-matched) ;;
    *)
        echo "Unsupported variant: ${VARIANT}" >&2
        exit 2
        ;;
esac
if [[ -n "${RESUME_IJEPA_CHECKPOINT}" && "${VARIANT}" != "ijepa" ]]; then
    echo "An I-JEPA checkpoint can only be resumed for the ijepa variant." >&2
    exit 2
fi
if [[ -n "${RESUME_IJEPA_CHECKPOINT}" && ! -f "${RESUME_IJEPA_CHECKPOINT}" ]]; then
    echo "I-JEPA checkpoint does not exist: ${RESUME_IJEPA_CHECKPOINT}" >&2
    exit 1
fi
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
python - "${VARIANT}" <<'PY'
import sys

import torch

from context_swap.losses import nt_xent_loss
from torch import nn

from context_swap.models import BinaryClassifier, IJEPAEncoder, IJEPAModel, SimCLRModel

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise RuntimeError("No CUDA GPU is available inside this Slurm allocation.")
variant = sys.argv[1]
if variant == "ijepa":
    model = IJEPAModel().to("cuda")
    images = torch.rand(2, 3, 224, 224, device="cuda")
    loss = model(images)
elif variant == "vit-baseline":
    model = BinaryClassifier(IJEPAEncoder()).to("cuda")
    images = torch.rand(2, 3, 224, 224, device="cuda")
    labels = torch.tensor([0.0, 1.0], device="cuda")
    loss = nn.BCEWithLogitsLoss()(model(images), labels)
else:
    model = SimCLRModel().to("cuda")
    first = torch.rand(2, 3, 96, 96, device="cuda")
    second = torch.rand(2, 3, 96, 96, device="cuda")
    loss = nt_xent_loss(model(first), model(second))
loss.backward()
torch.optim.AdamW(model.parameters(), lr=3e-4).step()
if variant == "ijepa":
    model.update_target_encoder(momentum=0.996)
torch.cuda.synchronize()
if not torch.isfinite(loss).item():
    raise RuntimeError(f"CUDA preflight produced a non-finite {variant} loss.")
print(f"CUDA training-step preflight ({variant}): {torch.cuda.get_device_name(0)}, loss={loss.item():.4f}")
PY

RESUME_ARGS=()
if [[ -n "${RESUME_IJEPA_CHECKPOINT}" ]]; then
    RESUME_ARGS+=(--resume-ijepa-checkpoint "${RESUME_IJEPA_CHECKPOINT}")
fi
python -m context_swap \
    --data-dir "${DATA_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --variants "${VARIANT}" \
    --device cuda \
    --seed "${SEED}" \
    --no-download \
    "${RESUME_ARGS[@]}"

if [[ "${VARIANT}" == "morphology-matched" ]]; then
    python -m context_swap.aggregate --run-dir "${RUN_DIR}"
fi

echo "SUCCESS: ${VARIANT} finished."
