#!/bin/bash
# Build script for vLLM-Omni + VisionIOProcessor container images
#
# Usage:
#   ./build.sh cpu              # Build CPU image (local, multi-arch)
#   ./build.sh cuda             # Build CUDA image (requires amd64)
#   ./build.sh all              # Build both
#   ./build.sh test-cpu         # Build and test CPU image
#   ./build.sh test-cuda        # Build and test CUDA image (on lab-05)
#   PUSH=true ./build.sh all    # Build and push to registry
#
# Environment:
#   REGISTRY:    Container registry (default: quay.io/fzdarsky)
#   TAG:         Image tag (default: latest)
#   PUSH:        Push to registry after build (default: false)
#   REMOTE_HOST: SSH host for remote CUDA builds (default: lab-05)

set -e

REGISTRY=${REGISTRY:-quay.io/fzdarsky}
TAG=${TAG:-latest}
PUSH=${PUSH:-false}
REMOTE_HOST=${REMOTE_HOST:-lab-05}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Detect local architecture
ARCH=$(uname -m)
log_info "Local architecture: $ARCH"

build_cpu() {
    log_info "Building CPU image: ${REGISTRY}/vllm-omni-jepa-cpu:${TAG}"

    cd "$SCRIPT_DIR"

    # Build for current architecture
    podman build \
        -f Containerfile.cpu \
        -t ${REGISTRY}/vllm-omni-jepa-cpu:${TAG} \
        .

    log_info "CPU image built successfully"
}

build_cuda() {
    log_info "Building CUDA image: ${REGISTRY}/vllm-omni-jepa-cuda:${TAG}"

    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        log_warn "CUDA image requires x86_64 architecture"
        log_info "Building on remote host: ${REMOTE_HOST}"

        # Sync project to remote host
        rsync -avz --exclude='.venv' --exclude='.git' --exclude='venv' \
            --exclude='facebook-vjepa2' --exclude='notes' \
            "$SCRIPT_DIR/" "${REMOTE_HOST}:~/vllm-jepa-research/"

        # Build on remote host
        ssh "${REMOTE_HOST}" "cd ~/vllm-jepa-research && \
            podman build -f Containerfile.cuda \
            -t ${REGISTRY}/vllm-omni-jepa-cuda:${TAG} ."

        log_info "CUDA image built on ${REMOTE_HOST}"
    else
        cd "$SCRIPT_DIR"
        podman build \
            -f Containerfile.cuda \
            -t ${REGISTRY}/vllm-omni-jepa-cuda:${TAG} \
            .

        log_info "CUDA image built successfully"
    fi
}

test_cpu() {
    log_info "Testing CPU image..."

    # Test vLLM import
    log_info "Testing vLLM import..."
    podman run --rm ${REGISTRY}/vllm-omni-jepa-cpu:${TAG} \
        python -c "import vllm; print(f'vLLM version: {vllm.__version__}')"

    # Test vLLM-Omni imports
    log_info "Testing vLLM-Omni imports..."
    podman run --rm ${REGISTRY}/vllm-omni-jepa-cpu:${TAG} \
        python -c "
from vllm_omni.io_processor import GST_AVAILABLE, PatchProfile
print(f'GStreamer available: {GST_AVAILABLE}')
print(f'PatchProfile: {PatchProfile.vjepa()}')
print('vllm_omni.io_processor OK')
"

    # Test GStreamer (x86_64 only)
    log_info "Testing GStreamer..."
    podman run --rm ${REGISTRY}/vllm-omni-jepa-cpu:${TAG} \
        python -c "
try:
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    Gst.init(None)
    print(f'GStreamer version: {Gst.version_string()}')
    print('GStreamer OK')
except (ImportError, ValueError) as e:
    print(f'GStreamer not available: {e}')
    print('Using fallback mode (expected on aarch64)')
"

    log_info "CPU image tests passed"
}

test_cuda() {
    log_info "Testing CUDA image..."

    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        log_info "Running tests on remote host: ${REMOTE_HOST}"

        ssh "${REMOTE_HOST}" "
            # Test vLLM-Omni imports
            echo 'Testing vLLM-Omni imports...'
            podman run --rm ${REGISTRY}/vllm-omni-jepa-cuda:${TAG} \
                python -c \"
from vllm_omni.io_processor import GST_AVAILABLE, PatchProfile
print(f'GStreamer available: {GST_AVAILABLE}')
print(f'PatchProfile: {PatchProfile.vjepa()}')
print('vllm_omni.io_processor OK')
\"

            # Test GStreamer
            echo 'Testing GStreamer...'
            podman run --rm ${REGISTRY}/vllm-omni-jepa-cuda:${TAG} \
                python -c \"
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst
Gst.init(None)
print(f'GStreamer version: {Gst.version_string()}')
print('GStreamer OK')
\"

            # Test CUDA
            echo 'Testing CUDA...'
            podman run --rm --device nvidia.com/gpu=all \
                ${REGISTRY}/vllm-omni-jepa-cuda:${TAG} \
                python -c \"
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device: {torch.cuda.get_device_name(0)}')
\"
        "

        log_info "CUDA image tests passed on ${REMOTE_HOST}"
    else
        # Test locally with GPU
        podman run --rm --device nvidia.com/gpu=all \
            ${REGISTRY}/vllm-omni-jepa-cuda:${TAG} \
            python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device: {torch.cuda.get_device_name(0)}')
from vllm_omni.io_processor import GST_AVAILABLE, PatchProfile
print(f'GStreamer available: {GST_AVAILABLE}')
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst
Gst.init(None)
print(f'GStreamer version: {Gst.version_string()}')
"

        log_info "CUDA image tests passed"
    fi
}

push_images() {
    log_info "Pushing images to ${REGISTRY}..."

    if [[ -f ~/.docker/config.json ]] || podman login --get-login ${REGISTRY%%/*} &>/dev/null; then
        podman push ${REGISTRY}/vllm-omni-jepa-cpu:${TAG}

        if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
            # Push CUDA image from remote host
            ssh "${REMOTE_HOST}" "podman push ${REGISTRY}/vllm-omni-jepa-cuda:${TAG}"
        else
            podman push ${REGISTRY}/vllm-omni-jepa-cuda:${TAG}
        fi

        log_info "Images pushed successfully"
    else
        log_error "Not logged in to registry. Run: podman login ${REGISTRY%%/*}"
        exit 1
    fi
}

# Main
case "${1:-}" in
    cpu)
        build_cpu
        ;;
    cuda)
        build_cuda
        ;;
    all)
        build_cpu
        build_cuda
        ;;
    test-cpu)
        build_cpu
        test_cpu
        ;;
    test-cuda)
        build_cuda
        test_cuda
        ;;
    test)
        build_cpu
        test_cpu
        build_cuda
        test_cuda
        ;;
    push)
        if [[ "$PUSH" == "true" ]]; then
            push_images
        else
            log_error "Set PUSH=true to push images"
            exit 1
        fi
        ;;
    *)
        echo "Usage: $0 {cpu|cuda|all|test-cpu|test-cuda|test|push}"
        echo ""
        echo "Commands:"
        echo "  cpu        Build CPU image (local)"
        echo "  cuda       Build CUDA image (remote on lab-05 if arm64)"
        echo "  all        Build both images"
        echo "  test-cpu   Build and test CPU image"
        echo "  test-cuda  Build and test CUDA image"
        echo "  test       Build and test both images"
        echo "  push       Push images to registry (requires PUSH=true)"
        echo ""
        echo "Environment:"
        echo "  REGISTRY=$REGISTRY"
        echo "  TAG=$TAG"
        echo "  PUSH=$PUSH"
        echo "  REMOTE_HOST=$REMOTE_HOST"
        exit 1
        ;;
esac

# Push if requested
if [[ "$PUSH" == "true" ]] && [[ "${1:-}" != "push" ]]; then
    push_images
fi

log_info "Done!"
