#!/bin/bash
set -euo pipefail

# vLLM-Omni JEPA - Build RHEL 10 bootc AMI with NVIDIA drivers
#
# Prerequisites:
#   - podman login registry.redhat.io
#   - AWS S3 bucket for AMI upload
#   - AWS vmimport IAM role (see README.md)

# Configuration
AWS_BUCKET="${AWS_BUCKET:-vllm-jepa-bootc-images}"
AWS_REGION="${AWS_REGION:-us-east-2}"
REGISTRY="${REGISTRY:-quay.io/fzdarsky}"
IMAGE_NAME="${IMAGE_NAME:-rhel10-nv-bootc}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Building RHEL 10 bootc container ==="

# Build bootc container
podman build -f "${SCRIPT_DIR}/Containerfile.rhel10" -t ${REGISTRY}/${IMAGE_NAME}:latest "${SCRIPT_DIR}"
podman push ${REGISTRY}/${IMAGE_NAME}:latest

# Build AMI
# Use ext4 instead of XFS to avoid LSN corruption issues during AMI import
echo "=== Building AMI with bootc-image-builder ==="
sudo podman run --rm --privileged \
    --security-opt label=type:unconfined_t \
    -v /var/lib/containers/storage:/var/lib/containers/storage \
    -v ~/.aws/credentials:/root/.aws/credentials:ro \
    -v "${SCRIPT_DIR}/config.toml:/config.toml:ro" \
    -v "${SCRIPT_DIR}/output:/output" \
    quay.io/centos-bootc/bootc-image-builder:latest \
    --type ami \
    --rootfs ext4 \
    --local \
    --aws-ami-name "${IMAGE_NAME}-$(date +%Y%m%d)" \
    --aws-bucket "${AWS_BUCKET}" \
    --aws-region "${AWS_REGION}" \
    ${REGISTRY}/${IMAGE_NAME}:latest

echo "=== AMI build complete ==="
echo "Check AWS Console for AMI ID, or use:"
echo "  aws ec2 describe-images --owners self --filters 'Name=name,Values=${IMAGE_NAME}-*' --query 'Images[*].[ImageId,Name,CreationDate]' --output table"
