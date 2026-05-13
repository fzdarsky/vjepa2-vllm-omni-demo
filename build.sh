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
            "$SCRIPT_DIR/" "${REMOTE_AMD64_HOST}:~/vllm-jepa-research/"

        local remote_log="/tmp/build-cpu-amd64-${TAG}.log"
        log_info "Building ${image_base}:amd64-${TAG} on ${REMOTE_AMD64_HOST}..."
        log_info "Remote log: ${REMOTE_AMD64_HOST}:${remote_log}"
        log_info "Tail with: ssh ${REMOTE_AMD64_HOST} tail -f ${remote_log}"

        # Run build in background with nohup, wait for completion
        # Pass SETUPTOOLS_SCM_PRETEND_VERSION since .git is excluded from rsync
        ssh "${REMOTE_AMD64_HOST}" "cd ~/vllm-jepa-research/vllm-omni && \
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
        log_info "Pulling amd64 image from ${REMOTE_AMD64_HOST}..."
        # Save on remote, transfer, load locally
        ssh "${REMOTE_AMD64_HOST}" "podman save ${image_base}:amd64-${TAG}" | \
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
    log_info "Building UI image: ${REGISTRY}/vllm-omni-jepa-ui:${TAG}"

    local image_base="${REGISTRY}/vllm-omni-jepa-ui"

    # Determine local arch tag
    local local_arch_tag
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        local_arch_tag="arm64-${TAG}"
    else
        local_arch_tag="amd64-${TAG}"
    fi

    # Build local architecture
    log_info "Building ${image_base}:${local_arch_tag} (local)..."
    cd "$SCRIPT_DIR/ui"
    podman build \
        -f Containerfile \
        -t "${image_base}:${local_arch_tag}" \
        .

    # Build remote architecture
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        log_info "Building ${image_base}:amd64-${TAG} on ${REMOTE_AMD64_HOST}..."
        rsync -avz --exclude='.venv' --exclude='.git' --exclude='venv' \
            "$SCRIPT_DIR/ui/" "${REMOTE_AMD64_HOST}:~/vllm-jepa-research/ui/"

        ssh "${REMOTE_AMD64_HOST}" "cd ~/vllm-jepa-research/ui && \
            podman build -f Containerfile -t ${image_base}:amd64-${TAG} ."
    else
        log_info "Building ${image_base}:arm64-${TAG} on ${REMOTE_ARM64_HOST}..."
        rsync -avz --exclude='.venv' --exclude='.git' --exclude='venv' \
            "$SCRIPT_DIR/ui/" "${REMOTE_ARM64_HOST}:~/vllm-jepa-research/ui/"

        ssh "${REMOTE_ARM64_HOST}" "cd ~/vllm-jepa-research/ui && \
            sudo podman build -f Containerfile -t ${image_base}:arm64-${TAG} ."
    fi

    log_info "UI images built on both architectures"
}

build_ui_manifest() {
    log_info "Creating multi-arch manifest for UI image..."

    local image_base="${REGISTRY}/vllm-omni-jepa-ui"

    # Push arch-specific images
    if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
        podman push "${image_base}:arm64-${TAG}"
        ssh "${REMOTE_AMD64_HOST}" "podman push ${image_base}:amd64-${TAG}"
    else
        podman push "${image_base}:amd64-${TAG}"
        ssh "${REMOTE_ARM64_HOST}" "sudo podman push --authfile /run/containers/0/auth.json ${image_base}:arm64-${TAG}"
    fi

    # Create manifest locally
    log_info "Creating manifest ${image_base}:${TAG}..."
    podman manifest rm "${image_base}:${TAG}" 2>/dev/null || true
    podman manifest create "${image_base}:${TAG}"
    podman manifest add "${image_base}:${TAG}" "docker://${image_base}:arm64-${TAG}"
    podman manifest add "${image_base}:${TAG}" "docker://${image_base}:amd64-${TAG}"

    # Push manifest
    log_info "Pushing manifest..."
    podman manifest push --all "${image_base}:${TAG}" "docker://${image_base}:${TAG}"

    log_info "Multi-arch UI manifest created: ${image_base}:${TAG}"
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

    # Determine which image tag to test based on architecture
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

    # Get version from local git repo for remote build (since .git is excluded)
    local vllm_omni_version
    vllm_omni_version=$(cd "$SCRIPT_DIR/vllm-omni" && python3 -c "from setuptools_scm import get_version; print(get_version())" 2>/dev/null || echo "0.20.0.dev0")
    log_info "vllm-omni version: ${vllm_omni_version}"

    local image_base="${REGISTRY}/vllm-omni-jepa-cuda"

    # Build on amd64 host
    log_info "Building ${image_base}:amd64-${TAG} on ${REMOTE_AMD64_HOST}..."
    rsync -avz --exclude='.venv' --exclude='.git' --exclude='venv' \
        --exclude='facebook-vjepa2' --exclude='notes' \
        "$SCRIPT_DIR/" "${REMOTE_AMD64_HOST}:~/vllm-jepa-research/"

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
    rsync -avz --exclude='.venv' --exclude='.git' --exclude='venv' \
        --exclude='facebook-vjepa2' --exclude='notes' \
        "$SCRIPT_DIR/" "${REMOTE_ARM64_HOST}:~/vllm-jepa-research/"

    local remote_log_arm64="/tmp/build-cuda-arm64-${TAG}.log"
    log_info "ARM64 log: ssh ${REMOTE_ARM64_HOST} tail -f ${remote_log_arm64}"

    # Note: spark-2 requires sudo for podman with GPU access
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

    # Push arch-specific images from remote hosts
    log_info "Pushing AMD64 image from ${REMOTE_AMD64_HOST}..."
    ssh "${REMOTE_AMD64_HOST}" "podman push ${image_base}:amd64-${TAG}"

    log_info "Pushing ARM64 image from ${REMOTE_ARM64_HOST}..."
    ssh "${REMOTE_ARM64_HOST}" "sudo podman push --authfile /run/containers/0/auth.json ${image_base}:arm64-${TAG}"

    # Create manifest locally
    log_info "Creating manifest ${image_base}:${TAG}..."
    podman manifest rm "${image_base}:${TAG}" 2>/dev/null || true
    podman manifest create "${image_base}:${TAG}"
    podman manifest add "${image_base}:${TAG}" "docker://${image_base}:arm64-${TAG}"
    podman manifest add "${image_base}:${TAG}" "docker://${image_base}:amd64-${TAG}"

    # Push manifest
    log_info "Pushing manifest..."
    podman manifest push --all "${image_base}:${TAG}" "docker://${image_base}:${TAG}"

    log_info "Multi-arch CUDA manifest created: ${image_base}:${TAG}"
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
        log_info "Running tests on remote host: ${REMOTE_AMD64_HOST}"

        ssh "${REMOTE_AMD64_HOST}" "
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

        log_info "CUDA image tests passed on ${REMOTE_AMD64_HOST}"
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
    log_warn "Note: Prefer using *-manifest commands which build+push+manifest in one step"

    if [[ -f ~/.docker/config.json ]] || podman login --get-login "${REGISTRY%%/*}" &>/dev/null; then
        # Push CPU manifest
        build_cpu_manifest

        # Push CUDA manifest
        build_cuda_manifest

        # Push UI manifest
        build_ui_manifest

        log_info "All images pushed successfully"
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
        build_cpu
        build_cpu_manifest
        build_cuda
        build_cuda_manifest
        build_ui
        build_ui_manifest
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
        echo "Usage: $0 {cpu|cpu-manifest|cuda|cuda-manifest|ui|ui-manifest|all|test-*|push}"
        echo ""
        echo "Commands:"
        echo "  cpu            Build CPU image (local arch)"
        echo "  cpu-manifest   Build CPU for both archs + create manifest"
        echo "  cuda           Build CUDA on both archs (amd64: lab-05, arm64: spark-2)"
        echo "  cuda-manifest  Build CUDA + push + create manifest"
        echo "  ui             Build UI on both archs"
        echo "  ui-manifest    Build UI + push + create manifest"
        echo "  all            Build all images with manifests"
        echo "  test-cpu       Build and test CPU image"
        echo "  test-cuda      Build and test CUDA image"
        echo "  test-ui        Build and test UI image"
        echo "  test           Build and test all images"
        echo "  push           Push images to registry (requires PUSH=true)"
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

# Push if requested
if [[ "$PUSH" == "true" ]] && [[ "${1:-}" != "push" ]]; then
    push_images
fi

log_info "Done!"
