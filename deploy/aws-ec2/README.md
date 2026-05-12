# vLLM-Omni JEPA AWS EC2 Deployment

Deploy the vLLM-Omni JEPA inference server to AWS EC2 with full observability stack.

## Prerequisites

- AWS CLI configured with appropriate credentials
- An existing EC2 key pair (default: `aws-dev`)
- `jq` installed for parsing JSON output
- Custom bootc AMI with NVIDIA drivers and podman-compose (see `../bootc/README.md`)

## Quick Start

```bash
cd deploy/aws-ec2

# GPU deployment (default: g6.xlarge with L4 GPU)
./deploy.sh launch

# Wait for cloud-init to complete, then deploy with compose
./deploy.sh compose

# Check status
./deploy.sh status

# SSH into instance
./deploy.sh ssh

# Tear down
./deploy.sh destroy
```

## Commands

| Command | Description |
|---------|-------------|
| `launch` | Launch a new instance (cloud-init pulls images) |
| `compose` | Deploy services with podman-compose |
| `status` | Show instance status and URLs |
| `ssh` | SSH into the instance |
| `stop` | Stop the instance (preserves data) |
| `start` | Start a stopped instance |
| `destroy` | Terminate the instance |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AWS_REGION` | `us-east-2` | AWS region |
| `AMI_ID` | (required) | Custom bootc AMI ID |
| `INSTANCE_TYPE` | `g6.xlarge` | EC2 instance type |
| `KEY_NAME` | `aws-dev` | SSH key pair name |
| `ACCELERATION` | `auto` | `auto`/`cpu`/`cuda` |
| `REGISTRY` | `quay.io/fzdarsky` | Container registry |

## Acceleration Modes

| Mode | Description |
|------|-------------|
| `auto` | Use CUDA on GPU instances, CPU otherwise |
| `cuda` | Force CUDA (fails on non-GPU instance) |
| `cpu` | Force CPU (useful for A/B testing on GPU instances) |

GPU instance families: g4dn, g5, g6, p3, p4d, p4de, p5

## Endpoints

After deployment (~3 minutes with custom AMI):

| Service | Port | URL |
|---------|------|-----|
| Web UI | 443 | `https://<public-ip>` |
| vLLM-Omni API | 8443 | `https://<public-ip>:8443` |
| Grafana | 3000 | `http://<public-ip>:3000` |
| Jaeger | 16686 | `http://<public-ip>:16686` |
| Prometheus | 9090 | `http://<public-ip>:9090` |

**Note:** Self-signed certificate - browser will show security warning.

## GPU Instance Options

| Instance | GPU | VRAM | vCPU | RAM | Cost/hr | Notes |
|----------|-----|------|------|-----|---------|-------|
| g4dn.xlarge | T4 (Turing) | 16GB | 4 | 16GB | ~$0.53 | Budget option |
| g6.xlarge | L4 (Ada) | 24GB | 4 | 16GB | ~$0.80 | Recommended |
| g6.4xlarge | L4 (Ada) | 24GB | 16 | 64GB | ~$1.32 | For parallel benchmarks |

## Custom AMI

The deployment requires a custom RHEL 10 bootc AMI with pre-installed NVIDIA drivers.

```bash
# Build the AMI (see ../bootc/README.md for prerequisites)
cd ../bootc
./build-ami.sh

# Deploy with your AMI
cd ../aws-ec2
AMI_ID=ami-0123456789abcdef0 ./deploy.sh launch
```

Benefits:
- **Fast boot** (~3 min vs ~15 min with runtime driver install)
- **No kernel mismatches** after stop/start cycles
- **Reliable** - no network dependencies for driver installation

## Monitoring Deployment

```bash
# Watch deployment progress
./deploy.sh ssh
sudo tail -f /var/log/vllm-omni-jepa-deploy.log

# Check container status (use sudo - containers run rootful for SELinux volume labeling)
sudo podman ps

# Check GPU status
nvidia-smi
```

## Architecture

The deployment includes:

1. **Web UI** - nginx reverse proxy serving the frontend (HTTPS on 443)
2. **vLLM-Omni JEPA Server** - V-JEPA inference with GStreamer video processing (HTTPS on 8443)
3. **OpenTelemetry Collector** - Telemetry collection and routing
4. **Prometheus** - Metrics storage
5. **Jaeger** - Distributed tracing
6. **Grafana** - Metrics visualization

All services run as Podman containers orchestrated via `podman-compose`.

## Compose Profiles

| Profile | Services |
|---------|----------|
| `cuda` | vllm-omni-jepa-cuda, ui |
| `cpu` | vllm-omni-jepa-cpu, ui |
| `observability` | otel-collector, jaeger, prometheus, grafana |

**Usage:**

```bash
# GPU with observability (use sudo for SELinux volume labeling)
sudo podman-compose --profile cuda --profile observability up -d

# CPU with observability
sudo podman-compose --profile cpu --profile observability up -d
```

## Troubleshooting

### Server not ready after 5 minutes

Check the deployment log:
```bash
./deploy.sh ssh
sudo cat /var/log/vllm-omni-jepa-deploy.log
```

### GPU not detected

Verify NVIDIA drivers loaded:
```bash
nvidia-smi
```

Check CDI configuration:
```bash
cat /etc/cdi/nvidia.yaml
```

### Container issues

Check container logs:
```bash
podman logs vllm-omni-jepa-cuda-1
# or for CPU mode:
podman logs vllm-omni-jepa-cpu-1
```
