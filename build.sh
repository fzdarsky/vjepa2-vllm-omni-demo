#!/bin/bash
# Build script for vLLM-Omni + VisionIOProcessor container images
#
# Usage:
#   ./build.sh cpu              # Build CPU image (local arch only)
#   ./build.sh cpu-manifest     # Build CPU for both archs + create manifest
#   ./build.sh cuda             # Build CUDA image (requires amd64)
#   ./build.sh ui               # Build web UI nginx image
#   ./build.sh all              # Build all images (cpu, cuda, ui)
#   ./build.sh test-cpu         # Build and test CPU image
#   ./build.sh test-cuda        # Build and test CUDA image (on lab-05)
#   ./build.sh test-ui          # Build and test UI image
#   PUSH=true ./build.sh all    # Build and push to registry
#
# Environment:
#   REGISTRY:    Container registry (default: quay.io/fzdarsky)
#   TAG:         Image tag (default: latest)
#   PUSH:        Push to registry after build (default: false)
#   REMOTE_HOST: SSH host for remote CUDA builds (default: lab-05)
#
# Note: For long-running remote builds, protect your session:
#   nohup ./build.sh cuda > build.log 2>&1 &
#   tail -f build.log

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
    local image_base="${REGISTRY}/vllm-omni-jepa-cpu"

    # Determine local arch tag
    local local_arch_tag
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        local_arch_tag="arm64-${TAG}"
    else
        local_arch_tag="amd64-${TAG}"
    fi

    # Build local architecture
    log_info "Building ${image_base}:${local_arch_tag} (local)..."
    podman build \
        -f vllm-omni/docker/Dockerfile.cpu \
        -t "${image_base}:${local_arch_tag}" \
        vllm-omni/

    # Build remote architecture if on arm64
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        # Get version from local git repo for remote build (since .git is excluded)
        local vllm_omni_version
        vllm_omni_version=$(cd "$SCRIPT_DIR/vllm-omni" && python3 -c "from setuptools_scm import get_version; print(get_version())" 2>/dev/null || echo "0.20.0.dev0")
        log_info "vllm-omni version: ${vllm_omni_version}"

        log_info "Syncing project to remote host for amd64 build..."
        rsync -avz --exclude='.venv' --exclude='.git' --exclude='venv' \
            --exclude='facebook-vjepa2' --exclude='notes' \
            "$SCRIPT_DIR/" "${REMOTE_HOST}:~/vllm-jepa-research/"

        local remote_log="/tmp/build-cpu-amd64-${TAG}.log"
        log_info "Building ${image_base}:amd64-${TAG} on ${REMOTE_HOST}..."
        log_info "Remote log: ${REMOTE_HOST}:${remote_log}"
        log_info "Tail with: ssh ${REMOTE_HOST} tail -f ${remote_log}"

        # Run build in background with nohup, wait for completion
        # Pass SETUPTOOLS_SCM_PRETEND_VERSION since .git is excluded from rsync
        ssh "${REMOTE_HOST}" "cd ~/vllm-jepa-research/vllm-omni && \
            export SETUPTOOLS_SCM_PRETEND_VERSION=${vllm_omni_version} && \
            nohup podman build -f docker/Dockerfile.cpu \
            --build-arg SETUPTOOLS_SCM_PRETEND_VERSION=${vllm_omni_version} \
            -t ${image_base}:amd64-${TAG} . \
            > ${remote_log} 2>&1 &

            # Wait for build to complete
            build_pid=\$!
            echo \"Build started (PID: \$build_pid), waiting...\"
            wait \$build_pid
            exit_code=\$?

            if [ \$exit_code -eq 0 ]; then
                echo 'Build complete'
            else
                echo 'Build failed'
                tail -50 ${remote_log}
            fi
            exit \$exit_code"
    fi

    log_info "CPU image built successfully"
}

build_cpu_manifest() {
    log_info "Creating multi-arch manifest for CPU image..."

    local image_base="${REGISTRY}/vllm-omni-jepa-cpu"

    # Pull remote amd64 image if we're on arm64
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        log_info "Pulling amd64 image from ${REMOTE_HOST}..."
        # Save on remote, transfer, load locally
        ssh "${REMOTE_HOST}" "podman save ${image_base}:amd64-${TAG}" | \
            podman load
    fi

    # Create manifest list
    log_info "Creating manifest ${image_base}:${TAG}..."
    podman manifest create "${image_base}:${TAG}" \
        "${image_base}:arm64-${TAG}" \
        "${image_base}:amd64-${TAG}" 2>/dev/null || \
    podman manifest create --amend "${image_base}:${TAG}" \
        "${image_base}:arm64-${TAG}" \
        "${image_base}:amd64-${TAG}"

    log_info "Multi-arch manifest created: ${image_base}:${TAG}"
}

build_ui() {
    log_info "Building UI image: ${REGISTRY}/vllm-omni-ui:${TAG}"

    cd "$SCRIPT_DIR/ui"

    podman build \
        -f Containerfile \
        -t "${REGISTRY}/vllm-omni-ui:${TAG}" \
        .

    log_info "UI image built successfully"
}

test_ui() {
    log_info "Testing UI image..."

    # Test that nginx starts and serves static files
    local container_name="ui-test-$$"
    local test_port=18080  # Use high port to avoid conflicts

    # Cleanup any previous test container
    podman rm -f "$container_name" 2>/dev/null || true

    # nginx will fail due to missing upstream, so use test config
    log_info "Starting nginx with test config (no backend required)..."

    # Create a minimal test config without upstream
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

    podman run -d --name "$container_name" -p "${test_port}:8080" \
        -v "$test_conf:/etc/nginx/nginx.conf:ro" \
        "${REGISTRY}/vllm-omni-ui:${TAG}"

    sleep 3

    # Test index.html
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

    # Test static assets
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

    # Cleanup
    podman rm -f "$container_name"
    rm -f "$test_conf"

    log_info "UI image tests passed"
}

build_cuda() {
    log_info "Building CUDA image: ${REGISTRY}/vllm-omni-jepa-cuda:${TAG}"

    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        log_warn "CUDA image requires x86_64 architecture"
        log_info "Building on remote host: ${REMOTE_HOST}"

        # Get version from local git repo for remote build (since .git is excluded)
        local vllm_omni_version
        vllm_omni_version=$(cd "$SCRIPT_DIR/vllm-omni" && python3 -c "from setuptools_scm import get_version; print(get_version())" 2>/dev/null || echo "0.20.0.dev0")
        log_info "vllm-omni version: ${vllm_omni_version}"

        # Sync project to remote host
        rsync -avz --exclude='.venv' --exclude='.git' --exclude='venv' \
            --exclude='facebook-vjepa2' --exclude='notes' \
            "$SCRIPT_DIR/" "${REMOTE_HOST}:~/vllm-jepa-research/"

        local remote_log="/tmp/build-cuda-${TAG}.log"
        log_info "Remote log: ${REMOTE_HOST}:${remote_log}"
        log_info "Tail with: ssh ${REMOTE_HOST} tail -f ${remote_log}"

        # Run build in background with nohup, wait for completion
        # Pass SETUPTOOLS_SCM_PRETEND_VERSION since .git is excluded from rsync
        ssh "${REMOTE_HOST}" "cd ~/vllm-jepa-research/vllm-omni && \
            nohup podman build -f docker/Dockerfile.cuda \
            --build-arg SETUPTOOLS_SCM_PRETEND_VERSION=${vllm_omni_version} \
            -t ${REGISTRY}/vllm-omni-jepa-cuda:${TAG} . \
            > ${remote_log} 2>&1 &

            # Wait for build to complete
            build_pid=\$!
            echo \"Build started (PID: \$build_pid), waiting...\"
            wait \$build_pid
            exit_code=\$?

            if [ \$exit_code -eq 0 ]; then
                echo 'Build complete'
            else
                echo 'Build failed'
                tail -50 ${remote_log}
            fi
            exit \$exit_code"

        log_info "CUDA image built on ${REMOTE_HOST}"
    else
        cd "$SCRIPT_DIR/vllm-omni"
        podman build \
            -f docker/Dockerfile.cuda \
            -t "${REGISTRY}/vllm-omni-jepa-cuda:${TAG}" \
            .

        log_info "CUDA image built successfully"
    fi
}

test_cpu() {
    log_info "Testing CPU image..."

    # Determine which image tag to test based on architecture
    local test_image
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        test_image="${REGISTRY}/vllm-omni-jepa-cpu:arm64-${TAG}"
    else
        test_image="${REGISTRY}/vllm-omni-jepa-cpu:amd64-${TAG}"
    fi

    # Test vLLM import (use entrypoint override to avoid vllm-omni API compatibility issues)
    log_info "Testing vLLM import..."
    podman run --rm --entrypoint /bin/bash "$test_image" \
        -c 'python -c "import vllm; print(f\"vLLM version: {vllm.__version__}\")"'

    # Test PyTorch
    log_info "Testing PyTorch..."
    podman run --rm --entrypoint /bin/bash "$test_image" \
        -c 'python -c "import torch; print(f\"PyTorch version: {torch.__version__}\"); print(f\"CUDA available: {torch.cuda.is_available()}\")"'

    # Test transformers
    log_info "Testing transformers..."
    podman run --rm --entrypoint /bin/bash "$test_image" \
        -c 'python -c "import transformers; print(f\"transformers version: {transformers.__version__}\")"'

    # Test PyAV (video fallback)
    log_info "Testing PyAV..."
    podman run --rm --entrypoint /bin/bash "$test_image" \
        -c 'python -c "import av; print(f\"PyAV version: {av.__version__}\"); print(\"PyAV OK\")"'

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

    if [[ -f ~/.docker/config.json ]] || podman login --get-login "${REGISTRY%%/*}" &>/dev/null; then
        local cpu_base="${REGISTRY}/vllm-omni-jepa-cpu"

        # Push CPU arch-specific images
        if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
            podman push "${cpu_base}:arm64-${TAG}"
            ssh "${REMOTE_HOST}" "podman push ${cpu_base}:amd64-${TAG}"
        else
            podman push "${cpu_base}:amd64-${TAG}"
        fi

        # Push CPU manifest (multi-arch)
        podman manifest push --all "${cpu_base}:${TAG}" "docker://${cpu_base}:${TAG}"

        # Push UI image
        podman push "${REGISTRY}/vllm-omni-ui:${TAG}"

        # Push CUDA image
        if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
            ssh "${REMOTE_HOST}" "podman push ${REGISTRY}/vllm-omni-jepa-cuda:${TAG}"
        else
            podman push "${REGISTRY}/vllm-omni-jepa-cuda:${TAG}"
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
    cpu-manifest)
        build_cpu
        build_cpu_manifest
        ;;
    cuda)
        build_cuda
        ;;
    ui)
        build_ui
        ;;
    all)
        build_cpu
        build_cpu_manifest
        build_cuda
        build_ui
        ;;
    test-cpu)
        build_cpu
        test_cpu
        ;;
    test-cuda)
        build_cuda
        test_cuda
        ;;
    test-ui)
        build_ui
        test_ui
        ;;
    test)
        build_cpu
        test_cpu
        build_cuda
        test_cuda
        build_ui
        test_ui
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
        echo "Usage: $0 {cpu|cuda|ui|all|test-cpu|test-cuda|test-ui|test|push}"
        echo ""
        echo "Commands:"
        echo "  cpu        Build CPU image (local)"
        echo "  cuda       Build CUDA image (remote on lab-05 if arm64)"
        echo "  ui         Build web UI nginx image"
        echo "  all        Build all images (cpu, cuda, ui)"
        echo "  test-cpu   Build and test CPU image"
        echo "  test-cuda  Build and test CUDA image"
        echo "  test-ui    Build and test UI image"
        echo "  test       Build and test all images"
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
