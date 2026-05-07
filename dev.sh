#!/bin/bash
# vLLM-Omni Development Helper
#
# Uses canonical Dockerfiles from vllm-omni/docker/ with DEV_MODE=true
# to create images with dependencies pre-installed but vllm-omni bind-mounted.
#
# Usage:
#   ./dev.sh build [cpu|cuda]   - Build dev image (dependencies only)
#   ./dev.sh shell [cpu|cuda]   - Start interactive shell with vllm-omni mounted
#   ./dev.sh serve [cpu|cuda]   - Start server with vllm-omni mounted
#   ./dev.sh test [cpu|cuda]    - Run tests inside container

set -euo pipefail

REGISTRY="${REGISTRY:-localhost}"
VERSION="0.20.0"

usage() {
    cat <<EOF
vLLM-Omni Development Helper

Usage: $0 <command> [variant]

Commands:
    build [cpu|cuda]    Build dev image (uses canonical Dockerfile with DEV_MODE)
    shell [cpu|cuda]    Start interactive shell
    serve [cpu|cuda]    Start vLLM-Omni server
    test [cpu|cuda]     Run tests

Variants:
    cpu     CPU-only (works on arm64/amd64)
    cuda    CUDA (requires x86_64 + NVIDIA GPU)

Examples:
    # Build CPU dev image locally
    ./dev.sh build cpu

    # Start shell for development
    ./dev.sh shell cpu

    # Inside container (auto-run on shell/serve):
    pip install -e /app/vllm-omni
    python -c "from vllm_omni import __version__; print(__version__)"

Environment:
    REGISTRY    Container registry (default: localhost)
    LAB05       If set, build/run on lab-05 via SSH
EOF
    exit 1
}

get_variant() {
    local variant="${1:-cpu}"
    case "$variant" in
        cpu|cuda) echo "$variant" ;;
        *) echo "Error: variant must be 'cpu' or 'cuda'" >&2; exit 1 ;;
    esac
}

get_image_name() {
    local variant="$1"
    echo "${REGISTRY}/vllm-omni-dev-${variant}:${VERSION}"
}

cmd_build() {
    local variant
    variant=$(get_variant "${1:-cpu}")
    local image
    image=$(get_image_name "$variant")

    echo "Building $image (DEV_MODE=true)..."

    local dockerfile="vllm-omni/docker/Dockerfile.${variant}"
    if [[ ! -f "$dockerfile" ]]; then
        echo "Error: $dockerfile not found"
        echo "Make sure vllm-omni submodule is checked out"
        exit 1
    fi

    if [[ -n "${LAB05:-}" ]] && [[ "$variant" == "cuda" ]]; then
        # Build CUDA on lab-05 (remote x86_64)
        echo "Building on lab-05 (remote)..."
        rsync -avz --exclude '.git' --exclude '.venv' --exclude '__pycache__' \
            . fzdarsky@lab-05:~/vllm-jepa-research/
        ssh fzdarsky@lab-05 "cd ~/vllm-jepa-research/vllm-omni && \
            podman build -f docker/Dockerfile.${variant} \
                --build-arg DEV_MODE=true \
                -t ${image} ."
    else
        # Build locally from vllm-omni directory
        podman build -f "docker/Dockerfile.${variant}" \
            --build-arg DEV_MODE=true \
            -t "$image" \
            vllm-omni/
    fi

    echo "Built: $image"
}

cmd_shell() {
    local variant
    variant=$(get_variant "${1:-cpu}")
    local image
    image=$(get_image_name "$variant")

    local gpu_args=""
    if [[ "$variant" == "cuda" ]]; then
        gpu_args="--device nvidia.com/gpu=all"
    fi

    echo "Starting development shell..."
    echo "vllm-omni is bind-mounted at /app/vllm-omni"
    echo "Running: pip install -e /app/vllm-omni"

    # shellcheck disable=SC2086
    podman run -it --rm \
        -v "$(pwd)/vllm-omni:/app/vllm-omni:z" \
        -v "$(pwd)/scripts:/app/scripts:z" \
        -p 8080:8080 \
        $gpu_args \
        "$image" \
        bash -c "pip install -e /app/vllm-omni && exec bash"
}

cmd_serve() {
    local variant
    variant=$(get_variant "${1:-cpu}")
    local image
    image=$(get_image_name "$variant")

    local gpu_args=""
    local device_env=""
    if [[ "$variant" == "cuda" ]]; then
        gpu_args="--device nvidia.com/gpu=all"
    else
        device_env="-e VLLM_TARGET_DEVICE=cpu"
    fi

    echo "Starting vLLM-Omni server..."

    # shellcheck disable=SC2086
    podman run -it --rm \
        -v "$(pwd)/vllm-omni:/app/vllm-omni:z" \
        -p 8080:8080 \
        $gpu_args \
        $device_env \
        "$image" \
        bash -c "pip install -e /app/vllm-omni && vllm serve facebook/vjepa2-vitl-fpc16-256-ssv2 --omni --port 8080 --trust-remote-code --enforce-eager"
}

cmd_test() {
    local variant
    variant=$(get_variant "${1:-cpu}")
    local image
    image=$(get_image_name "$variant")

    echo "Running tests..."

    podman run -it --rm \
        -v "$(pwd)/vllm-omni:/app/vllm-omni:z" \
        -v "$(pwd)/tests:/app/tests:z" \
        "$image" \
        bash -c "pip install -e /app/vllm-omni && cd /app && pytest tests/ -v"
}

# Main
[[ $# -lt 1 ]] && usage

case "$1" in
    build)  cmd_build "${2:-cpu}" ;;
    shell)  cmd_shell "${2:-cpu}" ;;
    serve)  cmd_serve "${2:-cpu}" ;;
    test)   cmd_test "${2:-cpu}" ;;
    *)      usage ;;
esac
