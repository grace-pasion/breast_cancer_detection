#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
RUN_NAME="${1:?Usage: bash scripts/submit_hed_augmentation.sh RUN_NAME PILOT_ANALYSIS_JOB_ID [SEED]}"
PILOT_ANALYSIS_JOB_ID="${2:?Usage: bash scripts/submit_hed_augmentation.sh RUN_NAME PILOT_ANALYSIS_JOB_ID [SEED]}"
SEED="${3:-43}"

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi
if [[ ! "${PILOT_ANALYSIS_JOB_ID}" =~ ^[0-9]+$ || ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "The analysis job ID and seed must be non-negative integers." >&2
    exit 2
fi

train_id="$(sbatch --parsable --partition=cs2 --qos=cs \
    --dependency="afterok:${PILOT_ANALYSIS_JOB_ID}" \
    "${PROJECT_ROOT}/scripts/hed_augmentation.slurm" "${RUN_NAME}" "${SEED}")"
train_id="${train_id%%;*}"
analysis_id="$(sbatch --parsable --partition=cs2 --qos=cs \
    --dependency="afterok:${train_id}" \
    "${PROJECT_ROOT}/scripts/analyze_hed_augmentation.slurm" "${RUN_NAME}")"
analysis_id="${analysis_id%%;*}"

printf 'H&E augmentation: %s\n' "${train_id}"
printf 'Updated analysis: %s\n' "${analysis_id}"
