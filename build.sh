#!/bin/bash
# Build script for vLLM-Omni JEPA container images
#
# Usage:
#   ./build.sh cuda             # Build vLLM-Omni CUDA image (both archs)
#   ./build.sh cuda-manifest    # Build CUDA + push + manifest
#   ./build.sh ui               # Build web UI nginx image (both archs)
#   ./build.sh ui-manifest      # Build UI + push + manifest
#   ./build.sh all              # Build all images with manifests
#   ./build.sh test-cuda        # Build and test CUDA image
#   ./build.sh test-ui          # Build and test UI image
#   PUSH=true ./build.sh all    # Build and push to registry
#
# Environment:
#   REGISTRY:    Container registry (default: quay.io/fzdarsky)
#   TAG:         Image tag (default: latest)
#   PUSH:        Push to registry after build (default: false)
#   REMOTE_AMD64_HOST: SSH host for amd64 builds (default: lab-05)
#   REMOTE_ARM64_HOST: SSH host for arm64 CUDA builds (default: spark-2)
#
# Note: For long-running remote builds, protect your session:
#   nohup ./build.sh cuda > build.log 2>&1 &
#   tail -f build.log

set -e

REGISTRY=${REGISTRY:-quay.io/fzdarsky}
TAG=${TAG:-latest}
PUSH=${PUSH:-false}
REMOTE_AMD64_HOST=${REMOTE_AMD64_HOST:-lab-05}
REMOTE_ARM64_HOST=${REMOTE_ARM64_HOST:-spark-2}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

ARCH=$(uname -m)
log_info "Local architecture: $ARCH"

# --- Helpers ---

rsync_to_remote() {
    local host="$1" dest="$2"
    rsync -avz --exclude='.venv' --exclude='.git' --exclude='venv' \
        --exclude='facebook-vjepa2' --exclude='notes' \
        "$SCRIPT_DIR/" "${host}:${dest}"
}

get_vllm_omni_version() {
    cd "$SCRIPT_DIR/vllm-omni" && python3 -c \
        "from setuptools_scm import get_version; print(get_version())" 2>/dev/null || echo "0.20.0.dev0"
}

# --- vLLM-Omni CUDA ---

build_cuda() {
    log_info "Building CUDA image: ${REGISTRY}/vllm-omni-jepa-cuda:${TAG}"

    local vllm_omni_version
    vllm_omni_version=$(get_vllm_omni_version)
    log_info "vllm-omni version: ${vllm_omni_version}"

    local image_base="${REGISTRY}/vllm-omni-jepa-cuda"

    # Build on amd64 host
    log_info "Building ${image_base}:amd64-${TAG} on ${REMOTE_AMD64_HOST}..."
    rsync_to_remote "${REMOTE_AMD64_HOST}" "~/vllm-jepa-research"

    local remote_log_amd64="/tmp/build-cuda-amd64-${TAG}.log"
    log_info "AMD64 log: ssh ${REMOTE_AMD64_HOST} tail -f ${remote_log_amd64}"

    ssh "${REMOTE_AMD64_HOST}" "cd ~/vllm-jepa-research/vllm-omni && \
        nohup podman build -f docker/Dockerfile.cuda \
        --build-arg SETUPTOOLS_SCM_PRETEND_VERSION=${vllm_omni_version} \
        -t ${image_base}:amd64-${TAG} . \
        > ${remote_log_amd64} 2>&1 &

        build_pid=\$!
        echo \"Build started (PID: \$build_pid), waiting...\"
        wait \$build_pid
        exit_code=\$?

        if [ \$exit_code -eq 0 ]; then
            echo 'AMD64 build complete'
        else
            echo 'AMD64 build failed'
            tail -50 ${remote_log_amd64}
        fi
        exit \$exit_code"

    # Build on arm64 host
    log_info "Building ${image_base}:arm64-${TAG} on ${REMOTE_ARM64_HOST}..."
    rsync_to_remote "${REMOTE_ARM64_HOST}" "~/vllm-jepa-research"

    local remote_log_arm64="/tmp/build-cuda-arm64-${TAG}.log"
    log_info "ARM64 log: ssh ${REMOTE_ARM64_HOST} tail -f ${remote_log_arm64}"

    ssh "${REMOTE_ARM64_HOST}" "cd ~/vllm-jepa-research/vllm-omni && \
        nohup sudo podman build -f docker/Dockerfile.cuda \
        --build-arg SETUPTOOLS_SCM_PRETEND_VERSION=${vllm_omni_version} \
        -t ${image_base}:arm64-${TAG} . \
        > ${remote_log_arm64} 2>&1 &

        build_pid=\$!
        echo \"Build started (PID: \$build_pid), waiting...\"
        wait \$build_pid
        exit_code=\$?

        if [ \$exit_code -eq 0 ]; then
            echo 'ARM64 build complete'
        else
            echo 'ARM64 build failed'
            tail -50 ${remote_log_arm64}
        fi
        exit \$exit_code"

    log_info "CUDA images built on both architectures"
}

build_cuda_manifest() {
    log_info "Creating multi-arch manifest for CUDA image..."

    local image_base="${REGISTRY}/vllm-omni-jepa-cuda"

    log_info "Pushing AMD64 image from ${REMOTE_AMD64_HOST}..."
    ssh "${REMOTE_AMD64_HOST}" "podman push ${image_base}:amd64-${TAG}"

    log_info "Pushing ARM64 image from ${REMOTE_ARM64_HOST}..."
    ssh "${REMOTE_ARM64_HOST}" "sudo podman push --authfile /run/containers/0/auth.json ${image_base}:arm64-${TAG}"

    log_info "Creating manifest ${image_base}:${TAG}..."
    podman manifest rm "${image_base}:${TAG}" 2>/dev/null || true
    podman manifest create "${image_base}:${TAG}"
    podman manifest add "${image_base}:${TAG}" "docker://${image_base}:arm64-${TAG}"
    podman manifest add "${image_base}:${TAG}" "docker://${image_base}:amd64-${TAG}"

    log_info "Pushing manifest..."
    podman manifest push --all "${image_base}:${TAG}" "docker://${image_base}:${TAG}"

    log_info "Multi-arch CUDA manifest created: ${image_base}:${TAG}"
}

# --- Web UI ---

build_ui() {
    log_info "Building UI image: ${REGISTRY}/vllm-omni-jepa-ui:${TAG}"

    local image_base="${REGISTRY}/vllm-omni-jepa-ui"

    local local_arch_tag
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        local_arch_tag="arm64-${TAG}"
    else
        local_arch_tag="amd64-${TAG}"
    fi

    log_info "Building ${image_base}:${local_arch_tag} (local)..."
    cd "$SCRIPT_DIR/ui"
    podman build -f Containerfile -t "${image_base}:${local_arch_tag}" .

    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        log_info "Building ${image_base}:amd64-${TAG} on ${REMOTE_AMD64_HOST}..."
        rsync -avz --exclude='.venv' --exclude='.git' \
            "$SCRIPT_DIR/ui/" "${REMOTE_AMD64_HOST}:~/vllm-jepa-research/ui/"
        ssh "${REMOTE_AMD64_HOST}" "cd ~/vllm-jepa-research/ui && \
            podman build -f Containerfile -t ${image_base}:amd64-${TAG} ."
    else
        log_info "Building ${image_base}:arm64-${TAG} on ${REMOTE_ARM64_HOST}..."
        rsync -avz --exclude='.venv' --exclude='.git' \
            "$SCRIPT_DIR/ui/" "${REMOTE_ARM64_HOST}:~/vllm-jepa-research/ui/"
        ssh "${REMOTE_ARM64_HOST}" "cd ~/vllm-jepa-research/ui && \
            sudo podman build -f Containerfile -t ${image_base}:arm64-${TAG} ."
    fi

    log_info "UI images built on both architectures"
}

build_ui_manifest() {
    log_info "Creating multi-arch manifest for UI image..."

    local image_base="${REGISTRY}/vllm-omni-jepa-ui"

    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        podman push "${image_base}:arm64-${TAG}"
        ssh "${REMOTE_AMD64_HOST}" "podman push ${image_base}:amd64-${TAG}"
    else
        podman push "${image_base}:amd64-${TAG}"
        ssh "${REMOTE_ARM64_HOST}" "sudo podman push --authfile /run/containers/0/auth.json ${image_base}:arm64-${TAG}"
    fi

    log_info "Creating manifest ${image_base}:${TAG}..."
    podman manifest rm "${image_base}:${TAG}" 2>/dev/null || true
    podman manifest create "${image_base}:${TAG}"
    podman manifest add "${image_base}:${TAG}" "docker://${image_base}:arm64-${TAG}"
    podman manifest add "${image_base}:${TAG}" "docker://${image_base}:amd64-${TAG}"

    log_info "Pushing manifest..."
    podman manifest push --all "${image_base}:${TAG}" "docker://${image_base}:${TAG}"

    log_info "Multi-arch UI manifest created: ${image_base}:${TAG}"
}

test_ui() {
    log_info "Testing UI image..."

    local container_name="ui-test-$$"
    local test_port=18080

    podman rm -f "$container_name" 2>/dev/null || true

    log_info "Starting nginx with test config (no backend required)..."

    local test_conf
    test_conf=$(mktemp)
    cat > "$test_conf" << 'NGINX_CONF'
worker_processes auto;
error_log /var/log/nginx/error.log;
pid /run/nginx.pid;
events { worker_connections 1024; }
http {
    include /etc/nginx/mime.types;
    default_type application/octet-stream;
    server {
        listen 8080;
        location / {
            root /opt/app-root/src;
            index index.html;
        }
    }
}
NGINX_CONF

    local test_image
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        test_image="${REGISTRY}/vllm-omni-jepa-ui:arm64-${TAG}"
    else
        test_image="${REGISTRY}/vllm-omni-jepa-ui:amd64-${TAG}"
    fi

    podman run -d --name "$container_name" -p "${test_port}:8080" \
        -v "$test_conf:/etc/nginx/nginx.conf:ro" \
        "$test_image"

    sleep 3

    log_info "Testing index.html..."
    if curl -sf "http://localhost:${test_port}/" | grep -q "V-JEPA"; then
        log_info "index.html OK"
    else
        log_error "index.html not served correctly"
        podman logs "$container_name" 2>&1 | tail -10
        podman rm -f "$container_name"
        rm -f "$test_conf"
        exit 1
    fi

    log_info "Testing static assets..."
    curl -sf "http://localhost:${test_port}/style.css" | grep -q "body" || {
        log_error "style.css not served"
        podman rm -f "$container_name"
        rm -f "$test_conf"
        exit 1
    }
    curl -sf "http://localhost:${test_port}/app.js" | grep -q "function app" || {
        log_error "app.js not served"
        podman rm -f "$container_name"
        rm -f "$test_conf"
        exit 1
    }
    log_info "Static assets OK"

    podman rm -f "$container_name"
    rm -f "$test_conf"

    log_info "UI image tests passed"
}

test_cuda() {
    log_info "Testing CUDA image..."

    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        log_info "Running tests on remote host: ${REMOTE_AMD64_HOST}"

        ssh "${REMOTE_AMD64_HOST}" "
            echo 'Testing vLLM-Omni imports...'
            podman run --rm ${REGISTRY}/vllm-omni-jepa-cuda:${TAG} \
                python -c \"
from vllm_omni.io_processor import GST_AVAILABLE, PatchProfile
print(f'GStreamer available: {GST_AVAILABLE}')
print(f'PatchProfile: {PatchProfile.vjepa()}')
print('vllm_omni.io_processor OK')
\"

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

        log_info "CUDA image tests passed on ${REMOTE_AMD64_HOST}"
    else
        podman run --rm --device nvidia.com/gpu=all \
            "${REGISTRY}/vllm-omni-jepa-cuda:${TAG}" \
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

# --- Main ---

case "${1:-}" in
    cuda)
        build_cuda
        ;;
    cuda-manifest)
        build_cuda
        build_cuda_manifest
        ;;
    ui)
        build_ui
        ;;
    ui-manifest)
        build_ui
        build_ui_manifest
        ;;
    all)
        build_cuda
        build_cuda_manifest
        build_ui
        build_ui_manifest
        ;;
    test-cuda)
        build_cuda
        test_cuda
        ;;
    test-ui)
        build_ui
        test_ui
        ;;
    *)
        echo "Usage: $0 {cuda|cuda-manifest|ui|ui-manifest|all|test-*}"
        echo ""
        echo "Commands:"
        echo "  cuda             Build vLLM-Omni CUDA on both archs"
        echo "  cuda-manifest    Build CUDA + push + create manifest"
        echo "  ui               Build UI on both archs"
        echo "  ui-manifest      Build UI + push + create manifest"
        echo "  all              Build all images with manifests"
        echo "  test-cuda        Build and test CUDA image"
        echo "  test-ui          Build and test UI image"
        echo ""
        echo "Environment:"
        echo "  REGISTRY=$REGISTRY"
        echo "  TAG=$TAG"
        echo "  PUSH=$PUSH"
        echo "  REMOTE_AMD64_HOST=$REMOTE_AMD64_HOST"
        echo "  REMOTE_ARM64_HOST=$REMOTE_ARM64_HOST"
        exit 1
        ;;
esac

log_info "Done!"
