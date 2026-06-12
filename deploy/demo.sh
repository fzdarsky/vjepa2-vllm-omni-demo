#!/bin/bash
set -euo pipefail

# Demo Operations — deploy and manage services on any Linux host
# Works on EC2, DGX Spark, or any Fedora/RHEL box with podman + CUDA.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REGISTRY="${REGISTRY:-quay.io/fzdarsky}"
COMPOSE_FILE="${COMPOSE_FILE:-compose.yaml}"
export MODEL="${MODEL:-facebook/vjepa2-vitl-fpc16-256-ssv2}"

# EC2 connection (used by setup/run/stop/status when targeting a remote host)
AWS_REGION="${AWS_REGION:-eu-central-1}"
KEY_NAME="${KEY_NAME:-aws-dev}"
INSTANCE_TAG="${INSTANCE_TAG:-vllm-omni-jepa}"
REMOTE_DIR="/home/ec2-user/demo"

usage() {
    cat <<EOF
Usage: $0 <command> [options]

Commands:
    setup       Rsync deploy dir to host, generate certs, pull images, compose up
    run         Start services (podman-compose up)
    stop        Stop services (podman-compose down)
    status      Show running containers and endpoints
    logs        Tail service logs
    redeploy    Pull new images and restart

Options:
    --local     Run locally instead of on EC2 instance (default: EC2)
    --profile   Compose profiles (default: cuda + observability)

Environment variables:
    MODEL          V-JEPA2 model to serve (default: facebook/vjepa2-vitl-fpc16-256-ssv2)
    REGISTRY       Container registry (default: quay.io/fzdarsky)
    AWS_REGION     AWS region for EC2 lookup (default: eu-central-1)
    KEY_NAME       SSH key pair name (default: aws-dev)
    INSTANCE_TAG   Name tag to find EC2 instance (default: vllm-omni-jepa)
    PODMAN_SUDO    Set to "sudo" when GPU requires root (e.g. DGX Spark)

Examples:
    # Deploy to EC2 instance with default model (ViT-L)
    ./demo.sh setup

    # Deploy with ViT-G model
    MODEL=facebook/vjepa2-vitg-fpc16-256-ssv2 ./demo.sh setup

    # Run locally on a GPU host
    ./demo.sh setup --local

    # Run locally with sudo (e.g. DGX Spark)
    PODMAN_SUDO=sudo ./demo.sh setup --local

    # Redeploy with new images
    ./demo.sh redeploy
EOF
    exit 1
}

# --- EC2 helpers ---

get_instance_id() {
    aws ec2 describe-instances \
        --region "$AWS_REGION" \
        --filters "Name=tag:Name,Values=$INSTANCE_TAG" "Name=instance-state-name,Values=running" \
        --query "Reservations[0].Instances[0].InstanceId" \
        --output text 2>/dev/null | grep -v "^None$" || true
}

get_ec2_ip() {
    local instance_id
    instance_id=$(get_instance_id)
    [[ -z "$instance_id" ]] && { echo "No running $INSTANCE_TAG instance found" >&2; exit 1; }
    aws ec2 describe-instances \
        --region "$AWS_REGION" \
        --instance-ids "$instance_id" \
        --query "Reservations[0].Instances[0].PublicIpAddress" \
        --output text 2>/dev/null | grep -v "^None$" || { echo "No public IP" >&2; exit 1; }
}

get_acceleration() {
    local instance_id
    instance_id=$(get_instance_id)
    aws ec2 describe-tags \
        --region "$AWS_REGION" \
        --filters "Name=resource-id,Values=$instance_id" "Name=key,Values=Acceleration" \
        --query "Tags[0].Value" \
        --output text 2>/dev/null | grep -v "^None$" || echo "cuda"
}

ssh_cmd() {
    local ip="$1"; shift
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=10 \
        -i ~/.ssh/"${KEY_NAME}".pem ec2-user@"$ip" "$@"
}

# --- Local helpers ---

# Use sudo for podman when GPU requires it (e.g. DGX Spark)
PODMAN_SUDO="${PODMAN_SUDO:-}"

pcmd() {
    if [[ "$PODMAN_SUDO" == "sudo" ]]; then
        sudo MODEL="$MODEL" "$@"
    else
        "$@"
    fi
}

detect_local_accel() {
    if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
        echo "cuda"
    elif [[ -n "$PODMAN_SUDO" ]] && $PODMAN_SUDO nvidia-smi &>/dev/null; then
        echo "cuda"
    else
        echo "vllm-omni requires a CUDA GPU" >&2
        exit 1
    fi
}

generate_cert() {
    local cert_dir="$1"
    local cn="${2:-localhost}"

    mkdir -p "$cert_dir"
    if [[ -f "$cert_dir/server.crt" ]]; then
        echo "Certificate already exists"
        return
    fi

    local san="DNS:localhost"
    # If cn looks like an IP, add IP SAN
    if [[ "$cn" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        san="IP:$cn"
    fi

    openssl req -x509 -newkey rsa:4096 \
        -keyout "$cert_dir/server.key" -out "$cert_dir/server.crt" \
        -days 365 -nodes \
        -subj "/CN=$cn/O=vLLM-Omni-JEPA/C=US" \
        -addext "subjectAltName=$san" 2>/dev/null
    chmod 644 "$cert_dir/server.key"
    echo "Certificate generated for $cn"
}

# --- Commands ---

cmd_setup_remote() {
    local ip accel
    ip=$(get_ec2_ip)
    accel=$(get_acceleration)

    echo "Setting up demo on $ip ($accel, model: $MODEL)..."

    # Wait for SSH
    echo "Waiting for SSH..."
    for i in {1..30}; do
        ssh_cmd "$ip" "true" 2>/dev/null && break
        sleep 5
    done

    # Rsync deploy directory
    echo "Syncing deploy files..."
    rsync -avz --delete \
        -e "ssh -o StrictHostKeyChecking=no -i ~/.ssh/${KEY_NAME}.pem" \
        --exclude='certs/' \
        --exclude='.git' \
        "$SCRIPT_DIR/" "ec2-user@${ip}:${REMOTE_DIR}/"

    # Generate TLS certificate
    echo "Generating TLS certificate..."
    ssh_cmd "$ip" "
        cd ${REMOTE_DIR}
        if [[ ! -f certs/server.crt ]]; then
            mkdir -p certs
            openssl req -x509 -newkey rsa:4096 \
                -keyout certs/server.key -out certs/server.crt \
                -days 365 -nodes \
                -subj '/CN=${ip}/O=vLLM-Omni-JEPA/C=US' \
                -addext 'subjectAltName=IP:${ip}' 2>/dev/null
            chmod 644 certs/server.key
            echo 'Certificate generated'
        else
            echo 'Certificate already exists'
        fi
    "

    # Pull images and start services
    echo "Pulling images and starting services..."
    ssh_cmd "$ip" "
        set -e
        cd ${REMOTE_DIR}

        # Stop existing services
        sudo podman-compose -f ${COMPOSE_FILE} down 2>/dev/null || true

        # Pull images with CPU pinning to keep SSH responsive
        echo 'Pulling images...'
        sudo taskset -c 0,1,2 podman pull ${REGISTRY}/vllm-omni-jepa-${accel}:latest
        sudo taskset -c 0,1,2 podman pull ${REGISTRY}/vllm-omni-jepa-ui:latest

        # Start services
        echo 'Starting services...'
        sudo MODEL='${MODEL}' podman-compose -f ${COMPOSE_FILE} --profile ${accel} --profile observability up -d

        echo 'Services started'
        sudo podman ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
    "

    # Wait for health
    echo "Waiting for server health..."
    for i in {1..60}; do
        if curl -sfk --connect-timeout 5 "https://$ip:8443/health" 2>/dev/null; then
            echo "Server is healthy!"
            break
        fi
        [[ $i -eq 60 ]] && echo "Warning: health check timed out"
        sleep 5
    done

    cat <<EOF

=== Demo Deployed ===
Web UI:    https://$ip
API:       https://$ip:8443
Jaeger:    http://$ip:16686
Grafana:   http://$ip:3000

Note: Self-signed certificate — browser will show security warning.
EOF
}

cmd_setup_local() {
    local accel
    accel=$(detect_local_accel)

    echo "Setting up demo locally ($accel)..."

    # Generate certificate — use host IP when available for remote browser access
    local cert_cn="localhost"
    local local_ip
    local_ip=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
    [[ -n "$local_ip" ]] && cert_cn="$local_ip"
    generate_cert "$SCRIPT_DIR/certs" "$cert_cn"

    # Pull images
    echo "Pulling images..."
    pcmd podman pull "${REGISTRY}/vllm-omni-jepa-${accel}:latest"
    pcmd podman pull "${REGISTRY}/vllm-omni-jepa-ui:latest"

    # Pull observability images
    for img in docker.io/otel/opentelemetry-collector-contrib:latest \
               docker.io/jaegertracing/jaeger:latest \
               docker.io/prom/prometheus:latest \
               docker.io/grafana/grafana:latest \
               quay.io/fzdarsky/moq-relay:latest; do
        pcmd podman pull "$img"
    done

    # Start services
    cd "$SCRIPT_DIR"
    pcmd podman-compose -f "$COMPOSE_FILE" --profile "$accel" --profile observability up -d

    echo ""
    echo "=== Demo Deployed ==="
    local host="${local_ip:-localhost}"
    echo "Web UI:    https://$host"
    echo "API:       https://$host:8443"
    echo "Jaeger:    http://$host:16686"
    echo "Grafana:   http://$host:3000"
    echo ""
    echo "Note: Self-signed certificate — browser will show security warning."
}

cmd_run() {
    local accel="$1"
    if [[ "$LOCAL" == "true" ]]; then
        cd "$SCRIPT_DIR"
        pcmd podman-compose -f "$COMPOSE_FILE" --profile "$accel" --profile observability up -d
    else
        local ip
        ip=$(get_ec2_ip)
        accel=$(get_acceleration)
        ssh_cmd "$ip" "cd ${REMOTE_DIR} && sudo MODEL='${MODEL}' podman-compose -f ${COMPOSE_FILE} --profile ${accel} --profile observability up -d"
    fi
}

cmd_stop() {
    if [[ "$LOCAL" == "true" ]]; then
        cd "$SCRIPT_DIR"
        pcmd podman-compose -f "$COMPOSE_FILE" down
    else
        local ip
        ip=$(get_ec2_ip)
        ssh_cmd "$ip" "cd ${REMOTE_DIR} && sudo podman-compose -f ${COMPOSE_FILE} down"
    fi
}

cmd_status() {
    if [[ "$LOCAL" == "true" ]]; then
        pcmd podman ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
    else
        local ip
        ip=$(get_ec2_ip)
        echo "Host: $ip"
        ssh_cmd "$ip" "sudo podman ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'"

        echo ""
        echo "URLs:"
        echo "  Web UI:    https://$ip"
        echo "  API:       https://$ip:8443"
        echo "  Jaeger:    http://$ip:16686"
        echo "  Grafana:   http://$ip:3000"
    fi
}

cmd_logs() {
    local service="${2:-}"
    if [[ "$LOCAL" == "true" ]]; then
        cd "$SCRIPT_DIR"
        pcmd podman-compose -f "$COMPOSE_FILE" logs -f "$service"
    else
        local ip
        ip=$(get_ec2_ip)
        ssh_cmd "$ip" "cd ${REMOTE_DIR} && sudo podman-compose -f ${COMPOSE_FILE} logs -f $service"
    fi
}

cmd_redeploy() {
    if [[ "$LOCAL" == "true" ]]; then
        local accel
        accel=$(detect_local_accel)
        cd "$SCRIPT_DIR"
        pcmd podman-compose -f "$COMPOSE_FILE" down
        pcmd podman pull "${REGISTRY}/vllm-omni-jepa-${accel}:latest"
        pcmd podman-compose -f "$COMPOSE_FILE" --profile "$accel" --profile observability up -d
    else
        local ip accel
        ip=$(get_ec2_ip)
        accel=$(get_acceleration)

        # Rsync updated files first
        rsync -avz --delete \
            -e "ssh -o StrictHostKeyChecking=no -i ~/.ssh/${KEY_NAME}.pem" \
            --exclude='certs/' \
            --exclude='.git' \
            "$SCRIPT_DIR/" "ec2-user@${ip}:${REMOTE_DIR}/"

        ssh_cmd "$ip" "
            set -e
            cd ${REMOTE_DIR}
            sudo podman-compose -f ${COMPOSE_FILE} down
            sudo podman pull ${REGISTRY}/vllm-omni-jepa-${accel}:latest
            sudo MODEL='${MODEL}' podman-compose -f ${COMPOSE_FILE} --profile ${accel} --profile observability up -d
            sudo podman ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
        "
    fi
}

# --- Main ---

LOCAL="false"
PROFILE=""

# Parse options
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --local)  LOCAL="true"; shift ;;
        --profile) PROFILE="$2"; shift 2 ;;
        *)        args+=("$1"); shift ;;
    esac
done
set -- "${args[@]+"${args[@]}"}"

[[ $# -lt 1 ]] && usage

case "$1" in
    setup)
        if [[ "$LOCAL" == "true" ]]; then
            cmd_setup_local
        else
            cmd_setup_remote
        fi
        ;;
    run)      cmd_run "${PROFILE:-$(detect_local_accel)}" ;;
    stop)     cmd_stop ;;
    status)   cmd_status ;;
    logs)     cmd_logs "$@" ;;
    redeploy) cmd_redeploy ;;
    *)        usage ;;
esac
