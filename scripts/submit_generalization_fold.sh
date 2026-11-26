#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
RUN_NAME="${1:?Usage: bash scripts/submit_generalization_fold.sh RUN_NAME VALIDATION_HOSPITAL TEST_HOSPITAL [SEED]}"
VALIDATION_HOSPITAL="${2:?Usage: bash scripts/submit_generalization_fold.sh RUN_NAME VALIDATION_HOSPITAL TEST_HOSPITAL [SEED]}"
TEST_HOSPITAL="${3:?Usage: bash scripts/submit_generalization_fold.sh RUN_NAME VALIDATION_HOSPITAL TEST_HOSPITAL [SEED]}"
SEED="${4:-43}"
RUN_DIR="/home/gpasion0/nobackup/archive/context-swap/runs/${RUN_NAME}"

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi
if [[ -e "${RUN_DIR}" ]]; then
    echo "Run already exists; refusing to overwrite: ${RUN_DIR}" >&2
    exit 1
fi

mkdir -p /home/gpasion0/nobackup/archive/context-swap/logs
train_id="$(sbatch --parsable --partition=cs2 --qos=cs \
    "${PROJECT_ROOT}/scripts/generalization_fold.slurm" \
    "${RUN_NAME}" "${VALIDATION_HOSPITAL}" "${TEST_HOSPITAL}" "${SEED}")"
train_id="${train_id%%;*}"
analysis_id="$(sbatch --parsable --partition=cs2 --qos=cs \
    --dependency="afterok:${train_id}" \
    "${PROJECT_ROOT}/scripts/analyze_run.slurm" \
    "${RUN_NAME}" baseline cross-hospital)"
analysis_id="${analysis_id%%;*}"

printf 'Generalization fold: %s\n' "${train_id}"
printf 'Dependent analysis: %s\n' "${analysis_id}"
printf 'Run name: %s\n' "${RUN_NAME}"
