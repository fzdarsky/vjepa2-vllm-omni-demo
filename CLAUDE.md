# JEPA Integration into vLLM-Omni

Research project exploring V-JEPA 2 integration with vLLM-Omni's multi-stage pipeline.

## Project Structure

- `docs/` — Committed documentation (cross-repo-analysis.md)
- `docs/diagrams/` — D2 architecture diagrams (see README.md for inventory)
- `notes/` — Working notes (gitignored)
- `vllm/`, `vllm-omni/`, `vjepa2-demo/` — Child repos (gitignored, cloned separately)
- `facebook-vjepa2/` — Facebook's V-JEPA2 reference implementation (gitignored, for analysis)
- `research` — Symlink to external research repo (gitignored)

## Key Decisions (Q1-Q5)

- Inference serving first (not world model workflows)
- Evolve upstream via IOProcessor pattern (IBM/Prithvi precedent)
- Within-session state for PoC (async_chunk + FrameBuffer)
- Frozen weights for PoC (vLLM weight-update APIs in future)
- Multi-stage with action stub (encoder → predictor, zeros initially)

## Design Philosophy

**Redesign for vLLM-Omni, not port vjepa2-demo.** Optimize for low-latency and architectural fit.

## Architecture

Hybrid: Stage Graph (orchestration) + Vision IOProcessor (preprocessing)

- Vision IOProcessor: Decode (NVDEC/VA-API/FFmpeg) → FrameBuffer → Patchify & Normalize
- Stage 0: Encoder (ViT-L + Flash Attention)
- Stage 1: Predictor (action input stub, latent prediction, pooling)
- Connector: SharedMemoryConnector (<10ms handoff)

**Critical:** Zero-copy GPU memory handoff — use CUDA Interop/DMA-BUF, no PCIe round-trips.

## Success Metric

L_comp < 120ms on g6.xlarge (baseline: 188ms from vjepa2-demo)

## Development Environment

**Setup:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Running tests:**

```bash
pytest tests/ -v
```

**Note:** `pytest.ini` is pre-configured with `asyncio_mode = auto`.

## Build Environment

**Dockerfiles:** Canonical Dockerfiles live in `vllm-omni/docker/`:

- `Dockerfile.cuda` — CUDA image (vLLM 0.20.0 base + GStreamer, OTel)
- `Dockerfile.cpu` — CPU image (vLLM CPU 0.20.0 base + GStreamer, OTel, multi-arch amd64/arm64)

Both support `--build-arg DEV_MODE=true` for development (skips vllm-omni install).

**Important:** vLLM-Omni requires GPU — it doesn't support CPU-only inference. The CPU Dockerfile builds but won't run inference (platform detection fails). Use CUDA image for actual inference.

**Local (MacBook Pro M4 Pro, arm64):**
- Podman Desktop installed
- Orchestrates remote builds via rsync + SSH

**Remote build hosts:**

- **lab-05** (RHEL10 amd64) — For amd64 image builds, no GPU
- **spark-2** (Fedora 43 arm64) — For arm64 CUDA builds, has NVIDIA GB10 GPU (requires VPN)

Remote builds create logs at `/tmp/build-*.log` for tailing.

**GPU inference:** Requires a machine with NVIDIA GPU (e.g., AWS g6.xlarge with L4, or spark-2)

**Container registries:**

- `docker.io/vllm/vllm-openai` — vLLM base image
- `quay.io/fzdarsky` — Built images (multi-arch manifests)

**Production builds (build.sh):**

```bash
./build.sh cpu              # Build CPU for local arch
./build.sh cpu-manifest     # Build CPU for both archs + manifest
./build.sh cuda             # Build CUDA on both archs (lab-05 + spark-2)
./build.sh cuda-manifest    # Build CUDA + push + manifest
./build.sh ui               # Build UI on both archs
./build.sh ui-manifest      # Build UI + push + manifest
./build.sh all              # Build all images with manifests
```

**Development workflow (dev.sh):**

```bash
./dev.sh build cpu          # Build dev image (deps only, DEV_MODE=true)
./dev.sh shell cpu          # Shell with vllm-omni bind-mounted
./dev.sh serve cuda         # Start server with bind-mount
./dev.sh test cpu           # Run tests
```

**Long-running operations:**
- Remote builds log to `/tmp/build-{cpu,cuda}-{tag}.log`
- Tail with: `ssh lab-05 tail -f /tmp/build-cuda-latest.log`
- For background: `nohup ./build.sh cuda > build.log 2>&1 &`

## Running the Server

**Container (recommended):**

```bash
# Default model (ViT-L)
podman run -p 8080:8080 vllm-omni-jepa-cuda

# Different model
podman run -p 8080:8080 vllm-omni-jepa-cuda \
    vllm serve facebook/vjepa2-vitg-fpc16-256-ssv2 --omni --host 0.0.0.0 --port 8080 --trust-remote-code --enforce-eager

# With tracing
podman run -p 8080:8080 \
    -e OTLP_TRACES_ENDPOINT=http://jaeger:4317 \
    vllm-omni-jepa-cuda
```

**Local development:**

```bash
vllm serve facebook/vjepa2-vitl-fpc16-256-ssv2 --omni --port 8080 --trust-remote-code --enforce-eager
```

## World Model API

Session-based API at `/v1/world/*`. Model is fixed at server startup.

**Full workflow:**

```bash
# 1. Upload video file (returns URI for session creation)
curl -X POST http://localhost:8080/v1/world/upload \
  -F "file=@/path/to/video.mp4"
# Response: {"video_id": "vid_xxx", "uri": "file:///tmp/storage/vid_xxx.mp4", ...}

# 2. Create session with uploaded video
curl -X POST http://localhost:8080/v1/world/session \
  -H "Content-Type: application/json" \
  -d '{
    "source": {"type": "file", "uri": "file:///tmp/storage/vid_xxx.mp4"},
    "config": {"num_frames": 16, "stride": 8}
  }'
# Response: {"session_id": "sess_xxx", "status": "created", ...}

# 3. Stream predictions (SSE)
curl -N http://localhost:8080/v1/world/session/{session_id}/predictions \
  -H "Accept: text/event-stream"

# 4. Check session status
curl http://localhost:8080/v1/world/session/{session_id}

# 5. List all sessions
curl http://localhost:8080/v1/world/sessions

# 6. Stop/delete session
curl -X DELETE http://localhost:8080/v1/world/session/{session_id}
```

**OpenAPI docs:** Available at `http://<host>:8080/docs`

## Tracing

Uses OpenTelemetry with standard span names for latency measurement:

- `input_receive`, `input_decode`, `input_preprocess`
- `jepa_encode`, `jepa_predict`, `jepa_pool`
- `output_postprocess`

Enable via `--otlp-traces-endpoint` or `OTLP_TRACES_ENDPOINT` env var.

## EC2 Deployment

Deployment scripts live in `deploy/aws-ec2/`. Uses a pre-built RHEL 10 bootc AMI with NVIDIA drivers and podman-compose.

```bash
cd deploy/aws-ec2

# Launch GPU instance (g6.xlarge with L4)
./deploy.sh launch

# Deploy services with podman-compose (after instance is ready)
./deploy.sh compose

# Check status and get URLs
./deploy.sh status

# SSH into instance
./deploy.sh ssh

# Tear down
./deploy.sh destroy
```

**Manual compose deployment (on instance):**

```bash
cd /home/ec2-user/vllm-jepa
# Use sudo for rootful podman - required for SELinux volume labeling (:z mounts)
sudo podman-compose --profile cuda --profile observability up -d
```

**Endpoints after deployment:**

| Service | Port | URL |
|---------|------|-----|
| Web UI | 443 | `https://<public-ip>` |
| vLLM-Omni API | 8443 | `https://<public-ip>:8443` |
| Jaeger | 16686 | `http://<public-ip>:16686` |
| Grafana | 3000 | `http://<public-ip>:3000` |
| Prometheus | 9091 | `http://<public-ip>:9091` |

**Note:** Self-signed certificate - browser will show security warning.

**SSH troubleshooting:** If SSH times out, use EC2 Instance Connect:
```bash
ssh-keygen -y -f ~/.ssh/aws-dev.pem | aws ec2-instance-connect send-ssh-public-key \
  --region eu-central-1 --instance-id <instance-id> \
  --instance-os-user ec2-user --ssh-public-key file:///dev/stdin
ssh -i ~/.ssh/aws-dev.pem ec2-user@<public-ip>
```

See `deploy/aws-ec2/README.md` for full documentation.

## Key References

- `PLAN.md` — Full scope document with roadmap
- `docs/diagrams/README.md` — **Read before editing diagrams** (D2 build commands, visual language)
- `docs/cross-repo-analysis.md` — Interface inventory
- `vjepa2-demo/benchmark/results/` — Baseline measurements
- `deploy/aws-ec2/README.md` — EC2 deployment documentation
