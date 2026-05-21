#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Extract classification heads from HuggingFace V-JEPA2 models.
# Runs at deploy time to prepare head checkpoints for multi-head serving.
#
# Usage:
#   ./scripts/prepare_heads.sh [output_dir]
#
# The HF_HOME environment variable controls the HuggingFace cache location.
set -euo pipefail

OUTPUT_DIR="${1:-/heads}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

extract_head() {
    local model_id="$1"
    local name="$2"
    local head_dir="${OUTPUT_DIR}/${name}"

    if [ -f "${head_dir}/head.pt" ]; then
        echo "Head '${name}' already exists at ${head_dir}/head.pt — skipping"
        return 0
    fi

    echo "Extracting head '${name}' from ${model_id}..."
    python3 "${SCRIPT_DIR}/split_vjepa_head.py" \
        "${model_id}" \
        --output "${head_dir}" \
        --name "${name}"
    echo "Head '${name}' ready at ${head_dir}/"
}

mkdir -p "${OUTPUT_DIR}"

# Diving48: 48-class diving action recognition
extract_head "facebook/vjepa2-vitl-fpc32-256-diving48" "diving48"

echo "All heads prepared in ${OUTPUT_DIR}/"
