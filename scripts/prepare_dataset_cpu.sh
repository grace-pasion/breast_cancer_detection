#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="/home/gpasion0/breast-cancer"
EXPERIMENT_ROOT="/home/gpasion0/nobackup/archive/context-swap"
DATA_ROOT="${EXPERIMENT_ROOT}/data"
DATASET_DIR="${DATA_ROOT}/camelyon17_v1.0"
SOURCE_ARCHIVE="${PROJECT_ROOT}/data/camelyon17_v1.0/archive.tar.gz"
DATASET_ARCHIVE="${DATASET_DIR}/archive.tar.gz"
RELEASE_MARKER="${DATASET_DIR}/RELEASE_v1.0.txt"

export CUDA_VISIBLE_DEVICES=""
export SSL_CERT_FILE="/etc/pki/tls/certs/ca-bundle.crt"

mkdir -p "${DATASET_DIR}"

if [[ ! -f "${RELEASE_MARKER}" ]]; then
    if [[ ! -f "${DATASET_ARCHIVE}" && -f "${SOURCE_ARCHIVE}" ]]; then
        cp --reflink=auto --preserve=timestamps "${SOURCE_ARCHIVE}" "${DATASET_ARCHIVE}"
    fi

    if [[ -f "${DATASET_ARCHIVE}" ]]; then
        tar --use-compress-program=pigz --overwrite \
            -xf "${DATASET_ARCHIVE}" -C "${DATASET_DIR}"
    else
        "${PROJECT_ROOT}/.venv/bin/context-swap" \
            --data-dir "${DATA_ROOT}" \
            --output-dir "${EXPERIMENT_ROOT}/outputs" \
            --prepare-data-only
        exit 0
    fi
fi

if [[ ! -f "${RELEASE_MARKER}" ]]; then
    echo "WILDS did not create ${RELEASE_MARKER}; dataset extraction is incomplete." >&2
    exit 1
fi

"${PROJECT_ROOT}/.venv/bin/context-swap" \
    --data-dir "${DATA_ROOT}" \
    --output-dir "${EXPERIMENT_ROOT}/outputs" \
    --prepare-data-only \
    --no-download
