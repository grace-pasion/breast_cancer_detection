#!/usr/bin/env bash
#SBATCH --job-name=cs-intervention-audit
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/intervention-audit-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/intervention-audit-%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=cs2
#SBATCH --qos=cs

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
EXPERIMENT_ROOT="/home/gpasion0/nobackup/archive/context-swap"
DATA_ROOT="${EXPERIMENT_ROOT}/data"
BASE_RUN_NAME="${1:-context-swap-resub-b200-20261122-5h}"
AUDIT_NAME="${2:-intervention-audit-official-seed42-20261206}"
SAMPLE_COUNT="${3:-512}"
SEED="${4:-42}"
RUN_DIR="${EXPERIMENT_ROOT}/runs/${BASE_RUN_NAME}"
OUTPUT_DIR="${RUN_DIR}/${AUDIT_NAME}"

if [[ ! "${BASE_RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ || ! "${AUDIT_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Run names may contain only letters, numbers, dots, underscores, and hyphens." >&2
    exit 2
fi
if [[ ! "${SAMPLE_COUNT}" =~ ^[0-9]+$ || ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "Sample count and seed must be non-negative integers." >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script with sbatch; it requires an allocated GPU." >&2
    exit 2
fi
if [[ ! -f "${DATA_ROOT}/camelyon17_v1.0/RELEASE_v1.0.txt" ]]; then
    echo "Camelyon17 is not prepared at ${DATA_ROOT}." >&2
    exit 1
fi
if [[ ! -d "${RUN_DIR}" ]]; then
    echo "Completed model run does not exist: ${RUN_DIR}" >&2
    exit 1
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    echo "Audit output already exists; refusing to overwrite: ${OUTPUT_DIR}" >&2
    exit 1
fi
for checkpoint in \
    "${RUN_DIR}/simclr/simclr-frozen-classifier.pt" \
    "${RUN_DIR}/simclr/simclr-hospital-projected-classifier.pt" \
    "${RUN_DIR}/cross-hospital/cross-hospital-frozen-classifier.pt" \
    "${RUN_DIR}/cross-hospital/cross-hospital-hospital-projected-classifier.pt"; do
    if [[ ! -f "${checkpoint}" ]]; then
        echo "Required classifier checkpoint is missing: ${checkpoint}" >&2
        exit 1
    fi
done

cd "${PROJECT_ROOT}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PIP_NO_INDEX=1
export UV_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "Job ID: ${SLURM_JOB_ID}"
echo "Base run: ${BASE_RUN_NAME}"
echo "Output: ${OUTPUT_DIR}"
echo "Sample count: ${SAMPLE_COUNT}"
echo "Analysis seed: ${SEED}"
nvidia-smi
python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise RuntimeError("No CUDA GPU is available inside this Slurm allocation.")
print(f"CUDA preflight: {torch.cuda.get_device_name(0)}")
PY

python -m context_swap.intervention_audit \
    --data-dir "${DATA_ROOT}" \
    --run-dir "${RUN_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --sample-count "${SAMPLE_COUNT}" \
    --bootstrap-replicates 500 \
    --device cuda \
    --seed "${SEED}"

echo "SUCCESS: intervention audit saved to ${OUTPUT_DIR}"
