#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
EXPERIMENT_ROOT="/home/gpasion0/nobackup/archive/context-swap"
RUN_NAME="${1:-context-swap-$(date +%Y%m%d-%H%M%S)}"
SEED="${2:-42}"
VARIANTS=(baseline vit-baseline simclr ijepa same-hospital cross-hospital hospital-diverse morphology-matched)
DATASET_DIR="${EXPERIMENT_ROOT}/data/camelyon17_v1.0"
RUN_DIR="${EXPERIMENT_ROOT}/runs/${RUN_NAME}"

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid run name: ${RUN_NAME}" >&2
    exit 2
fi
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a non-negative integer: ${SEED}" >&2
    exit 2
fi
if [[ ! -f "${DATASET_DIR}/RELEASE_v1.0.txt" ]]; then
    echo "Dataset is not prepared; run scripts/prepare_dataset_cpu.sh first." >&2
    exit 1
fi
if [[ -e "${RUN_DIR}" ]]; then
    echo "Run already exists: ${RUN_DIR}" >&2
    echo "Choose a new run name; existing results will not be overwritten." >&2
    exit 1
fi

mkdir -p "${EXPERIMENT_ROOT}/logs"

submitted_jobs=()
cancel_on_failure() {
    exit_code=$?
    if (( exit_code != 0 && ${#submitted_jobs[@]} > 0 )); then
        echo "Submission failed; canceling submitted jobs: ${submitted_jobs[*]}" >&2
        scancel "${submitted_jobs[@]}" || true
    fi
}
trap cancel_on_failure EXIT

previous_job=""
for variant in "${VARIANTS[@]}"; do
    submit_args=(
        --parsable
        --job-name="cs-${variant}"
    )
    if [[ -n "${previous_job}" ]]; then
        submit_args+=(--dependency="afterok:${previous_job}")
    fi
    submit_args+=("${PROJECT_ROOT}/scripts/train_variant.slurm" "${RUN_NAME}" "${variant}" "${SEED}")

    job_id="$(sbatch "${submit_args[@]}")"
    job_id="${job_id%%;*}"
    if [[ ! "${job_id}" =~ ^[0-9]+$ ]]; then
        echo "Could not parse Slurm job ID: ${job_id}" >&2
        exit 1
    fi
    submitted_jobs+=("${job_id}")
    printf '%s: %s\n' "${variant}" "${job_id}"
    previous_job="${job_id}"
done

analysis_args=(
    --parsable
    --job-name=cs-analysis
    --dependency="afterok:${previous_job}"
    "${PROJECT_ROOT}/scripts/analyze_run.slurm"
    "${RUN_NAME}"
    "${VARIANTS[@]}"
)
if ! analysis_submission="$(sbatch "${analysis_args[@]}")"; then
    echo "Could not submit the analysis job; training jobs remain submitted." >&2
    echo "After training completes, submit scripts/analyze_run.slurm manually." >&2
    trap - EXIT
    exit 1
fi
analysis_job_id="${analysis_submission%%;*}"
if [[ ! "${analysis_job_id}" =~ ^[0-9]+$ ]]; then
    echo "Could not parse analysis job ID: ${analysis_submission}" >&2
    echo "Training jobs remain submitted; submit scripts/analyze_run.slurm manually later." >&2
    trap - EXIT
    exit 1
fi
submitted_jobs+=("${analysis_job_id}")
printf 'analysis: %s\n' "${analysis_job_id}"

trap - EXIT
printf 'Run name: %s\n' "${RUN_NAME}"
printf 'Seed: %s\n' "${SEED}"
printf 'Submitted dependency chain: %s\n' "${submitted_jobs[*]}"
