#!/usr/bin/env bash
#SBATCH --job-name=cs-cue-reliance
#SBATCH --output=/home/gpasion0/nobackup/archive/context-swap/logs/cue-reliance-%j.out
#SBATCH --error=/home/gpasion0/nobackup/archive/context-swap/logs/cue-reliance-%j.err
#SBATCH --time=00:45:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=cs2
#SBATCH --qos=cs

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
EXPERIMENT_ROOT="/home/gpasion0/nobackup/archive/context-swap"
DATA_ROOT="${EXPERIMENT_ROOT}/data"
SOURCE_RUN_NAME="${1:?Usage: sbatch cue_reliance.slurm SOURCE_RUN_NAME OUTPUT_RUN_NAME [SAMPLE_COUNT]}"
OUTPUT_RUN_NAME="${2:?Usage: sbatch cue_reliance.slurm SOURCE_RUN_NAME OUTPUT_RUN_NAME [SAMPLE_COUNT]}"
SAMPLE_COUNT="${3:-512}"
SOURCE_RUN_DIR="${EXPERIMENT_ROOT}/runs/${SOURCE_RUN_NAME}"
OUTPUT_DIR="${EXPERIMENT_ROOT}/runs/${OUTPUT_RUN_NAME}"

if [[ ! "${SOURCE_RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || \
   [[ ! "${OUTPUT_RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Run names may contain only letters, numbers, dots, underscores, and hyphens." >&2
    exit 2
fi
if [[ ! "${SAMPLE_COUNT}" =~ ^[0-9]+$ ]]; then
    echo "Sample count must be a non-negative integer (0 means full validation split)." >&2
    exit 2
fi
if (( $# > 3 )); then
    echo "Usage: sbatch cue_reliance.slurm SOURCE_RUN_NAME OUTPUT_RUN_NAME [SAMPLE_COUNT]" >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script with sbatch; it requires an allocated GPU." >&2
    exit 2
fi
if [[ ! -d "${SOURCE_RUN_DIR}" ]]; then
    echo "Source run does not exist: ${SOURCE_RUN_DIR}" >&2
    exit 1
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    echo "Cue-reliance output already exists; refusing to overwrite: ${OUTPUT_DIR}" >&2
    exit 1
fi
if [[ ! -f "${DATA_ROOT}/camelyon17_v1.0/RELEASE_v1.0.txt" ]]; then
    echo "Camelyon17 is not prepared at ${DATA_ROOT}; prepare it before submitting." >&2
    exit 1
fi
for checkpoint in \
    "${SOURCE_RUN_DIR}/simclr/simclr-frozen-classifier.pt" \
    "${SOURCE_RUN_DIR}/simclr/simclr-hospital-projected-classifier.pt" \
    "${SOURCE_RUN_DIR}/cross-hospital/cross-hospital-frozen-classifier.pt" \
    "${SOURCE_RUN_DIR}/cross-hospital/cross-hospital-hospital-projected-classifier.pt"; do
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
echo "Source run: ${SOURCE_RUN_NAME}"
echo "Output run: ${OUTPUT_RUN_NAME}"
echo "Validation sample count: ${SAMPLE_COUNT}"
nvidia-smi
python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise RuntimeError("No CUDA GPU is available inside this Slurm allocation.")
print(f"CUDA preflight: {torch.cuda.get_device_name(0)}")
PY

python -m context_swap.cue_reliance \
    --data-dir "${DATA_ROOT}" \
    --run-dir "${SOURCE_RUN_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --sample-count "${SAMPLE_COUNT}" \
    --batch-size 64 \
    --bootstrap-replicates 500 \
    --device cuda \
    --seed 42

echo "SUCCESS: cue-reliance analysis saved to ${OUTPUT_DIR}"
