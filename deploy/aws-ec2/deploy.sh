#!/bin/bash
set -euo pipefail

# vLLM-Omni JEPA EC2 Deployment Script
# Deploys the inference server using pre-built RHEL 10 bootc AMI
# Supports both GPU (CUDA) and CPU inference modes

# Configuration (override with environment variables)
AWS_REGION="${AWS_REGION:-eu-central-1}"
AWS_AZ="${AWS_AZ:-}"  # Empty = let AWS choose, or specify e.g. "eu-central-1a"

# AMI IDs per region (RHEL 10 bootc with NVIDIA drivers + rsync)
# Function to get AMI for region (avoids bash associative array portability issues)
get_default_ami() {
    case "$1" in
        us-east-2)     echo "ami-0da7fe69fa0ca9400" ;;  # built 2026-05-07 (with rsync)
        eu-central-1)  echo "ami-0ec2a957ebb377359" ;;  # copied 2026-05-08
        eu-west-1)     echo "ami-0929741f451904ed8" ;;  # copied 2026-05-08
        *)             echo "" ;;
    esac
}
AMI_ID="${AMI_ID:-$(get_default_ami "$AWS_REGION")}"

INSTANCE_TYPE="${INSTANCE_TYPE:-g6.xlarge}"
KEY_NAME="${KEY_NAME:-aws-dev}"
SECURITY_GROUP_NAME="${SECURITY_GROUP_NAME:-vllm-omni-jepa}"

# Acceleration: "auto" (detect from instance type), "cuda", or "cpu"
ACCELERATION="${ACCELERATION:-auto}"

# Spot instances: "true" or "false" (default: true for cost savings)
USE_SPOT="${USE_SPOT:-true}"
SPOT_MAX_PRICE="${SPOT_MAX_PRICE:-}"  # Empty = on-demand price cap

# Container images
REGISTRY="${REGISTRY:-quay.io/fzdarsky}"
REPO_URL="${REPO_URL:-https://github.com/fzdarsky/vllm-jepa-research.git}"

usage() {
    cat <<EOF
Usage: $0 <command>

Commands:
    launch    Launch and deploy (cloud-init pulls images + starts services)
    setup     Check deployment status (services auto-start via cloud-init)
    redeploy  Pull new image and restart container (without VM reprovisioning)
    status    Show instance status and URLs
    ssh       SSH into the instance
    stop      Stop the instance (preserves data)
    start     Start a stopped instance
    destroy   Terminate the instance

Environment variables:
    AWS_REGION      AWS region (default: eu-central-1)
    AWS_AZ          Availability zone (default: auto, e.g. eu-central-1a)
    AMI_ID          Custom bootc AMI ID (uses region default if available)
    INSTANCE_TYPE   EC2 instance type (default: g6.xlarge)
    KEY_NAME        SSH key pair name (default: aws-dev)
    ACCELERATION    "auto", "cuda", or "cpu" (default: auto)
                    - auto: use CUDA on GPU instances, CPU otherwise
                    - cuda: force CUDA (requires GPU instance)
                    - cpu: force CPU (for A/B testing on GPU instances)
    USE_SPOT        "true" or "false" (default: true for cost savings)
    SPOT_MAX_PRICE  Max hourly price (default: on-demand price cap)
    REGISTRY        Container registry (default: quay.io/fzdarsky)

Examples:
    # Launch spot instance in eu-central-1 (default)
    AMI_ID=ami-xxx ./deploy.sh launch

    # Launch on-demand instance (no spot)
    AMI_ID=ami-xxx USE_SPOT=false ./deploy.sh launch

    # Launch in us-east-2 region
    AMI_ID=ami-xxx AWS_REGION=us-east-2 ./deploy.sh launch

    # Launch CPU-only instance
    AMI_ID=ami-xxx INSTANCE_TYPE=m5.xlarge ./deploy.sh launch

    # Launch GPU instance but use CPU inference (A/B testing)
    AMI_ID=ami-xxx ACCELERATION=cpu ./deploy.sh launch
EOF
    exit 1
}

# Check if instance type has GPU
is_gpu_instance() {
    local type="$1"
    local family="${type%%.*}"
    [[ "$family" =~ ^(g4dn|g5|g6|p3|p4d|p4de|p5)$ ]]
}

# Determine effective acceleration mode
get_acceleration() {
    local instance_type="$1"
    local requested="$2"

    if [[ "$requested" == "auto" ]]; then
        if is_gpu_instance "$instance_type"; then
            echo "cuda"
        else
            echo "cpu"
        fi
    else
        echo "$requested"
    fi
}

get_instance_id() {
    aws ec2 describe-instances \
        --region "$AWS_REGION" \
        --filters "Name=tag:Name,Values=vllm-omni-jepa" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
        --query "Reservations[0].Instances[0].InstanceId" \
        --output text 2>/dev/null | grep -v "^None$" || true
}

get_instance_info() {
    aws ec2 describe-instances \
        --region "$AWS_REGION" \
        --instance-ids "$1" \
        --query "Reservations[0].Instances[0].{State:State.Name,PublicIp:PublicIpAddress,InstanceType:InstanceType}" \
        --output json
}

ensure_security_group() {
    local sg_id
    sg_id=$(aws ec2 describe-security-groups \
        --region "$AWS_REGION" \
        --filters "Name=group-name,Values=$SECURITY_GROUP_NAME" \
        --query "SecurityGroups[0].GroupId" \
        --output text 2>/dev/null | grep -v "^None$" || true)

    if [[ -z "$sg_id" ]]; then
        echo "Creating security group: $SECURITY_GROUP_NAME" >&2
        sg_id=$(aws ec2 create-security-group \
            --region "$AWS_REGION" \
            --group-name "$SECURITY_GROUP_NAME" \
            --description "vLLM-Omni JEPA access" \
            --query "GroupId" \
            --output text)

        # SSH, API (HTTP+HTTPS), Grafana, Prometheus, Jaeger
        for port in 22 8080 8443 3000 9090 16686; do
            aws ec2 authorize-security-group-ingress \
                --region "$AWS_REGION" \
                --group-id "$sg_id" \
                --protocol tcp \
                --port "$port" \
                --cidr 0.0.0.0/0 >/dev/null
        done
        echo "Security group created: $sg_id" >&2
    fi
    echo "$sg_id"
}

generate_user_data() {
    local accel="$1"
    local server_image="${REGISTRY}/vllm-omni-jepa-${accel}:latest"

    # User-data runs as root - use rootful podman for GPU access
    cat <<USERDATA
#!/bin/bash
set -euxo pipefail
exec > >(tee -a /var/log/vllm-omni-jepa-deploy.log) 2>&1

echo "=== vLLM-Omni JEPA Deployment ==="
echo "Acceleration: ${accel}"
date

# Create app directory
APP_DIR=/home/ec2-user/vllm-jepa
mkdir -p \$APP_DIR/configs
chown -R ec2-user:ec2-user \$APP_DIR

USERDATA

    # GPU verification for CUDA mode
    if [[ "$accel" == "cuda" ]]; then
        cat <<'USERDATA'
# Verify NVIDIA drivers loaded
echo "Checking NVIDIA drivers..."
nvidia-smi

# Wait for CDI spec (generated by nvidia-cdi-generate.service)
echo "Waiting for CDI spec..."
for i in {1..30}; do
    if [[ -f /etc/cdi/nvidia.yaml ]]; then
        echo "CDI spec ready"
        break
    fi
    sleep 2
done
USERDATA
    fi

    cat <<USERDATA

# Pull container images
# Note: otel-collector skipped - Jaeger has built-in OTLP receiver
echo "Pulling container images..."
podman pull ${server_image}
podman pull docker.io/prom/prometheus:latest
podman pull docker.io/jaegertracing/all-in-one:latest
podman pull docker.io/grafana/grafana:latest

# Create OTel collector config
cat > \$APP_DIR/configs/otel-collector.yaml <<'OTELCONFIG'
receivers:
  otlp:
    protocols:
      grpc:
        endpoint: 0.0.0.0:4317
      http:
        endpoint: 0.0.0.0:4318

exporters:
  otlp/jaeger:
    endpoint: localhost:4317
    tls:
      insecure: true
  prometheus:
    endpoint: 0.0.0.0:8888

service:
  pipelines:
    traces:
      receivers: [otlp]
      exporters: [otlp/jaeger]
    metrics:
      receivers: [otlp]
      exporters: [prometheus]
OTELCONFIG

# Create Prometheus config
cat > \$APP_DIR/configs/prometheus.yaml <<'PROMCONFIG'
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'otel-collector'
    static_configs:
      - targets: ['otel-collector:8888']
  - job_name: 'vllm'
    static_configs:
      - targets: ['vllm-omni-jepa:8080']
PROMCONFIG

# Create pod for networking
podman pod create --name vllm-jepa \\
    -p 8080:8080 \\
    -p 3000:3000 \\
    -p 9090:9090 \\
    -p 16686:16686 \\
    -p 4317:4317

# Start observability services
# Note: Jaeger all-in-one has built-in OTLP receiver on 4317
# We skip otel-collector to avoid port conflict in pod networking
echo "Starting observability services..."
podman run -d --pod vllm-jepa --name jaeger \\
    -e COLLECTOR_OTLP_ENABLED=true \\
    docker.io/jaegertracing/all-in-one:latest

podman run -d --pod vllm-jepa --name prometheus \\
    -v \$APP_DIR/configs/prometheus.yaml:/etc/prometheus/prometheus.yml:ro,Z \\
    docker.io/prom/prometheus:latest

podman run -d --pod vllm-jepa --name grafana \\
    -e GF_SECURITY_ADMIN_PASSWORD=admin \\
    -e GF_AUTH_ANONYMOUS_ENABLED=true \\
    -e GF_AUTH_ANONYMOUS_ORG_ROLE=Admin \\
    docker.io/grafana/grafana:latest

# Start inference server
echo "Starting vLLM-Omni JEPA server..."
USERDATA

    # GPU vs CPU server startup
    if [[ "$accel" == "cuda" ]]; then
        cat <<USERDATA
podman run -d --pod vllm-jepa --name vllm-omni-jepa \\
    --device nvidia.com/gpu=all \\
    -e CUDA_VISIBLE_DEVICES=0 \\
    -e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4317 \\
    -e OTEL_SERVICE_NAME=vllm-omni-jepa \\
    ${server_image} \\
    vllm serve facebook/vjepa2-vitl-fpc16-256-ssv2 \\
    --omni --host 0.0.0.0 --port 8080 \\
    --trust-remote-code --enforce-eager --skip-tokenizer-init \\
    --otlp-traces-endpoint http://localhost:4317
USERDATA
    else
        cat <<USERDATA
podman run -d --pod vllm-jepa --name vllm-omni-jepa \\
    -e VLLM_TARGET_DEVICE=cpu \\
    -e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4317 \\
    -e OTEL_SERVICE_NAME=vllm-omni-jepa \\
    ${server_image} \\
    vllm serve facebook/vjepa2-vitl-fpc16-256-ssv2 \\
    --omni --host 0.0.0.0 --port 8080 \\
    --trust-remote-code --enforce-eager --skip-tokenizer-init \\
    --otlp-traces-endpoint http://localhost:4317
USERDATA
    fi

    cat <<'USERDATA'

# Wait for server health
echo "Waiting for server to be ready..."
for i in {1..60}; do
    if curl -sf http://localhost:8080/health >/dev/null 2>&1; then
        echo "Server is ready!"
        break
    fi
    echo "Waiting... ($i/60)"
    sleep 5
done

echo "=== Deployment Complete ==="
podman pod ps
podman ps
USERDATA
}

cmd_launch() {
    if [[ -z "$AMI_ID" ]]; then
        echo "Error: AMI_ID must be set"
        echo "Build a bootc AMI first: cd ../bootc && ./build-ami.sh"
        exit 1
    fi

    local existing
    existing=$(get_instance_id)
    if [[ -n "$existing" ]]; then
        echo "Instance already exists: $existing"
        echo "Use '$0 destroy' first, or '$0 start' if stopped"
        exit 1
    fi

    local accel
    accel=$(get_acceleration "$INSTANCE_TYPE" "$ACCELERATION")

    # Validate CUDA on GPU instance
    if [[ "$accel" == "cuda" ]] && ! is_gpu_instance "$INSTANCE_TYPE"; then
        echo "Error: ACCELERATION=cuda requires a GPU instance type"
        echo "GPU types: g4dn.*, g5.*, g6.*, p3.*, p4d.*, p5.*"
        exit 1
    fi

    echo "Configuration:"
    echo "  Region:        $AWS_REGION"
    echo "  AZ:            ${AWS_AZ:-auto}"
    echo "  Instance type: $INSTANCE_TYPE"
    echo "  Spot:          $USE_SPOT"
    echo "  Acceleration:  $accel"
    echo "  AMI:           $AMI_ID"
    echo "  Registry:      $REGISTRY"
    echo ""

    local sg_id
    sg_id=$(ensure_security_group)

    echo "Launching instance..."
    local instance_id
    local run_args=(
        --region "$AWS_REGION"
        --image-id "$AMI_ID"
        --instance-type "$INSTANCE_TYPE"
        --key-name "$KEY_NAME"
        --security-group-ids "$sg_id"
        --user-data "$(generate_user_data "$accel")"
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=vllm-omni-jepa},{Key=Acceleration,Value=$accel}]"
        --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":100,\"VolumeType\":\"gp3\"}}]"
        --query "Instances[0].InstanceId"
        --output text
    )

    # Add availability zone if specified
    if [[ -n "$AWS_AZ" ]]; then
        run_args+=(--placement "AvailabilityZone=$AWS_AZ")
        echo "Using availability zone: $AWS_AZ"
    fi

    # Add spot instance configuration if enabled
    if [[ "$USE_SPOT" == "true" ]]; then
        local spot_opts="SpotInstanceType=persistent,InstanceInterruptionBehavior=stop"
        if [[ -n "$SPOT_MAX_PRICE" ]]; then
            spot_opts="${spot_opts},MaxPrice=${SPOT_MAX_PRICE}"
        fi
        run_args+=(--instance-market-options "MarketType=spot,SpotOptions={${spot_opts}}")
        echo "Using spot instance (persistent, stop on interrupt)..."
    fi

    instance_id=$(aws ec2 run-instances "${run_args[@]}")

    echo "Instance launched: $instance_id"

    # Tag the spot request (if using spot) so we can find it during cleanup
    if [[ "$USE_SPOT" == "true" ]]; then
        local spot_request_id
        spot_request_id=$(aws ec2 describe-spot-instance-requests \
            --region "$AWS_REGION" \
            --filters "Name=instance-id,Values=$instance_id" \
            --query "SpotInstanceRequests[0].SpotInstanceRequestId" \
            --output text 2>/dev/null | grep -v "^None$" || true)
        if [[ -n "$spot_request_id" ]]; then
            aws ec2 create-tags \
                --region "$AWS_REGION" \
                --resources "$spot_request_id" \
                --tags "Key=Name,Value=vllm-omni-jepa" >/dev/null 2>&1 || true
            echo "Tagged spot request: $spot_request_id"
        fi
    fi

    echo "Waiting for public IP..."

    local public_ip=""
    for i in {1..30}; do
        public_ip=$(aws ec2 describe-instances \
            --region "$AWS_REGION" \
            --instance-ids "$instance_id" \
            --query "Reservations[0].Instances[0].PublicIpAddress" \
            --output text 2>/dev/null | grep -v "^None$" || true)
        [[ -n "$public_ip" ]] && break
        sleep 2
    done

    cat <<EOF

=== Instance Launched ===
Instance ID:  $instance_id
Public IP:    $public_ip
Acceleration: $accel

Cloud-init is pulling container images (~2-3 min).
Monitor: ssh -i ~/.ssh/${KEY_NAME}.pem ec2-user@$public_ip 'sudo tail -f /var/log/vllm-omni-jepa-deploy.log'

Once ready, run:
  $0 setup

This will rsync configs and start services.
EOF
}

cmd_status() {
    local instance_id
    instance_id=$(get_instance_id)
    if [[ -z "$instance_id" ]]; then
        echo "No vllm-omni-jepa instance found"
        exit 0
    fi

    local info
    info=$(get_instance_info "$instance_id")
    local state public_ip instance_type
    state=$(echo "$info" | jq -r '.State')
    public_ip=$(echo "$info" | jq -r '.PublicIp // "N/A"')
    instance_type=$(echo "$info" | jq -r '.InstanceType')

    # Get acceleration tag
    local accel
    accel=$(aws ec2 describe-tags \
        --region "$AWS_REGION" \
        --filters "Name=resource-id,Values=$instance_id" "Name=key,Values=Acceleration" \
        --query "Tags[0].Value" \
        --output text 2>/dev/null | grep -v "^None$" || echo "unknown")

    echo "Instance:     $instance_id"
    echo "State:        $state"
    echo "Type:         $instance_type"
    echo "Acceleration: $accel"
    echo "IP:           $public_ip"

    if [[ "$state" == "running" && "$public_ip" != "N/A" ]]; then
        cat <<EOF

URLs:
  Inference: http://$public_ip:8080
  Grafana:   http://$public_ip:3000
  Jaeger:    http://$public_ip:16686
EOF
    fi
}

cmd_ssh() {
    local instance_id
    instance_id=$(get_instance_id)
    [[ -z "$instance_id" ]] && { echo "No instance found"; exit 1; }

    local public_ip
    public_ip=$(aws ec2 describe-instances \
        --region "$AWS_REGION" \
        --instance-ids "$instance_id" \
        --query "Reservations[0].Instances[0].PublicIpAddress" \
        --output text)

    [[ "$public_ip" == "None" ]] && { echo "Instance not running"; exit 1; }

    exec ssh -i ~/.ssh/${KEY_NAME}.pem ec2-user@"$public_ip"
}

cmd_stop() {
    local instance_id
    instance_id=$(get_instance_id)
    [[ -z "$instance_id" ]] && { echo "No instance found"; exit 1; }

    echo "Stopping $instance_id..."
    aws ec2 stop-instances --region "$AWS_REGION" --instance-ids "$instance_id" >/dev/null
    echo "Instance stopping"
}

cmd_start() {
    local instance_id
    instance_id=$(get_instance_id)
    [[ -z "$instance_id" ]] && { echo "No instance found"; exit 1; }

    echo "Starting $instance_id..."
    aws ec2 start-instances --region "$AWS_REGION" --instance-ids "$instance_id" >/dev/null
    echo "Instance starting. Run '$0 status' to get new IP."
}

cancel_spot_requests() {
    # Cancel any spot instance requests associated with our instances or still pending
    # This prevents orphaned spot requests from launching new instances after destroy

    local instance_id="${1:-}"
    local spot_request_ids=""

    if [[ -n "$instance_id" ]]; then
        # Find spot request for this specific instance
        spot_request_ids=$(aws ec2 describe-spot-instance-requests \
            --region "$AWS_REGION" \
            --filters "Name=instance-id,Values=$instance_id" \
            --query "SpotInstanceRequests[*].SpotInstanceRequestId" \
            --output text 2>/dev/null || true)
    fi

    # Also find any open/active spot requests (not yet fulfilled or pending)
    # These could be lingering from failed launches
    local pending_requests
    pending_requests=$(aws ec2 describe-spot-instance-requests \
        --region "$AWS_REGION" \
        --filters "Name=state,Values=open,active" \
        --query "SpotInstanceRequests[?Tags[?Key=='Name' && Value=='vllm-omni-jepa']].SpotInstanceRequestId" \
        --output text 2>/dev/null || true)

    # Combine both lists (dedup via sort -u)
    spot_request_ids=$(echo "$spot_request_ids $pending_requests" | tr ' ' '\n' | grep -v '^$' | sort -u | tr '\n' ' ')

    if [[ -n "${spot_request_ids// /}" ]]; then
        echo "Cancelling spot instance requests: $spot_request_ids"
        aws ec2 cancel-spot-instance-requests \
            --region "$AWS_REGION" \
            --spot-instance-request-ids $spot_request_ids >/dev/null 2>&1 || true
        echo "Spot requests cancelled"
    fi
}

cmd_destroy() {
    local instance_id
    instance_id=$(get_instance_id)

    # Always try to cancel spot requests, even if no instance found
    # (handles case where spot request exists but instance was terminated separately)
    echo "Checking for spot instance requests..."
    cancel_spot_requests "${instance_id:-}"

    if [[ -z "$instance_id" ]]; then
        echo "No instance found"
        exit 0
    fi

    echo "Terminating $instance_id..."
    aws ec2 terminate-instances --region "$AWS_REGION" --instance-ids "$instance_id" >/dev/null
    echo "Instance terminated"
}

cmd_redeploy() {
    local instance_id public_ip accel
    instance_id=$(get_instance_id)
    [[ -z "$instance_id" ]] && { echo "No instance found. Run '$0 launch' first."; exit 1; }

    public_ip=$(aws ec2 describe-instances \
        --region "$AWS_REGION" \
        --instance-ids "$instance_id" \
        --query "Reservations[0].Instances[0].PublicIpAddress" \
        --output text)
    [[ "$public_ip" == "None" ]] && { echo "Instance not running"; exit 1; }

    accel=$(aws ec2 describe-tags \
        --region "$AWS_REGION" \
        --filters "Name=resource-id,Values=$instance_id" "Name=key,Values=Acceleration" \
        --query "Tags[0].Value" \
        --output text 2>/dev/null | grep -v "^None$" || echo "cuda")

    local server_image="${REGISTRY}/vllm-omni-jepa-${accel}:latest"
    local ssh_opts="-o StrictHostKeyChecking=no -o ConnectTimeout=10 -i ~/.ssh/${KEY_NAME}.pem"
    local ssh_target="ec2-user@${public_ip}"

    echo "Redeploying vLLM-Omni JEPA on $instance_id ($public_ip, $accel)..."

    # Stop and remove old container
    echo "Stopping existing container..."
    ssh $ssh_opts $ssh_target "sudo podman stop vllm-omni-jepa 2>/dev/null || true"
    ssh $ssh_opts $ssh_target "sudo podman rm vllm-omni-jepa 2>/dev/null || true"

    # Pull new image
    echo "Pulling new image: $server_image"
    ssh $ssh_opts $ssh_target "sudo podman pull $server_image"

    # Start new container with same config
    # Note: Jaeger all-in-one has built-in OTLP receiver on 4317, so we send traces directly
    echo "Starting new container..."
    if [[ "$accel" == "cuda" ]]; then
        ssh $ssh_opts $ssh_target "sudo podman run -d --pod vllm-jepa --name vllm-omni-jepa \
            --device nvidia.com/gpu=all \
            -e CUDA_VISIBLE_DEVICES=0 \
            -e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4317 \
            -e OTEL_SERVICE_NAME=vllm-omni-jepa \
            $server_image \
            vllm serve facebook/vjepa2-vitl-fpc16-256-ssv2 \
            --omni --host 0.0.0.0 --port 8080 \
            --trust-remote-code --enforce-eager --skip-tokenizer-init \
            --otlp-traces-endpoint http://localhost:4317"
    else
        ssh $ssh_opts $ssh_target "sudo podman run -d --pod vllm-jepa --name vllm-omni-jepa \
            -e VLLM_TARGET_DEVICE=cpu \
            -e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4317 \
            -e OTEL_SERVICE_NAME=vllm-omni-jepa \
            $server_image \
            vllm serve facebook/vjepa2-vitl-fpc16-256-ssv2 \
            --omni --host 0.0.0.0 --port 8080 \
            --trust-remote-code --enforce-eager --skip-tokenizer-init \
            --otlp-traces-endpoint http://localhost:4317"
    fi

    # Wait for health
    echo "Waiting for server to be ready..."
    for i in {1..30}; do
        if ssh $ssh_opts $ssh_target "curl -sf http://localhost:8080/health" 2>/dev/null; then
            echo "Server is healthy!"
            break
        fi
        echo "Waiting... ($i/30)"
        sleep 5
    done

    echo ""
    echo "Redeploy complete. URLs:"
    echo "  Inference: http://$public_ip:8080"
    echo "  Jaeger:    http://$public_ip:16686"
}

cmd_setup() {
    local instance_id public_ip accel
    instance_id=$(get_instance_id)
    [[ -z "$instance_id" ]] && { echo "No instance found. Run '$0 launch' first."; exit 1; }

    public_ip=$(aws ec2 describe-instances \
        --region "$AWS_REGION" \
        --instance-ids "$instance_id" \
        --query "Reservations[0].Instances[0].PublicIpAddress" \
        --output text)
    [[ "$public_ip" == "None" ]] && { echo "Instance not running"; exit 1; }

    accel=$(aws ec2 describe-tags \
        --region "$AWS_REGION" \
        --filters "Name=resource-id,Values=$instance_id" "Name=key,Values=Acceleration" \
        --query "Tags[0].Value" \
        --output text 2>/dev/null | grep -v "^None$" || echo "cpu")

    local ssh_opts="-o StrictHostKeyChecking=no -o ConnectTimeout=10 -i ~/.ssh/${KEY_NAME}.pem"
    local ssh_target="ec2-user@${public_ip}"

    echo "Checking instance $instance_id ($public_ip, $accel)..."

    # Wait for SSH
    echo "Waiting for SSH..."
    for i in {1..30}; do
        if ssh $ssh_opts $ssh_target "true" 2>/dev/null; then
            echo "SSH ready"
            break
        fi
        sleep 5
    done

    # Check if services are already running (deployed via cloud-init)
    echo "Checking service status..."
    if ssh $ssh_opts $ssh_target "sudo podman pod exists vllm-jepa" 2>/dev/null; then
        echo "Services already deployed via cloud-init"
        ssh $ssh_opts $ssh_target "sudo podman ps"
    else
        echo "Services not yet started. Check cloud-init log:"
        echo "  ssh -i ~/.ssh/${KEY_NAME}.pem ec2-user@$public_ip 'sudo tail -f /var/log/vllm-omni-jepa-deploy.log'"
    fi

    # Check server health
    echo "Checking server health..."
    if ssh $ssh_opts $ssh_target "curl -sf http://localhost:8080/health" 2>/dev/null; then
        echo "Server is healthy!"
    else
        echo "Server not yet ready. Monitor deployment:"
        echo "  ssh -i ~/.ssh/${KEY_NAME}.pem ec2-user@$public_ip 'sudo tail -f /var/log/vllm-omni-jepa-deploy.log'"
    fi

    cat <<EOF

=== Instance Info ===
Instance:   $instance_id
IP:         $public_ip
Accel:      $accel

URLs:
  Inference: http://$public_ip:8080
  Grafana:   http://$public_ip:3000
  Jaeger:    http://$public_ip:16686

Monitor deployment:
  ./deploy.sh ssh
  sudo tail -f /var/log/vllm-omni-jepa-deploy.log
EOF
}

# Main
[[ $# -lt 1 ]] && usage

case "$1" in
    launch)   cmd_launch ;;
    setup)    cmd_setup ;;
    redeploy) cmd_redeploy ;;
    status)   cmd_status ;;
    ssh)      cmd_ssh ;;
    stop)     cmd_stop ;;
    start)    cmd_start ;;
    destroy)  cmd_destroy ;;
    *)        usage ;;
esac
