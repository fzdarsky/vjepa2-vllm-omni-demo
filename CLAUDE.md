# V-JEPA2 on vLLM-Omni Demo

Demo repo for running V-JEPA2 video understanding models on vLLM-Omni, with a web UI, observability stack, and EC2 deployment.

## Project Structure

- `deploy/` — Service deployment (demo.sh, compose.yaml, configs/, test_data/)
- `deploy/aws-ec2/` — AWS-specific tools (ec2.sh for VM lifecycle)
- `deploy/bootc/` — bootc AMI build for RHEL 10 + NVIDIA
- `docs/diagrams/` — D2 architecture diagrams (see README.md for inventory)
- `scripts/` — Demo utilities (head preparation, model splitting)
- `ui/` — Web UI (served via nginx reverse proxy)
- `vllm-omni/` — Fork of vllm-omni with JEPA support (gitignored, cloned separately)
- `vjepa2-demo/` — Standalone V-JEPA2 demo (gitignored, cloned separately)

## Related Repos

|Repo|Purpose|
|---|---|
|[fzdarsky/vllm-omni](https://github.com/fzdarsky/vllm-omni)|Fork with `vjepa-world-model-support` branch|
|[fzdarsky/vjepa2-demo](https://github.com/fzdarsky/vjepa2-demo)|Standalone V-JEPA2 demo (custom server)|

## Build Environment

**Dockerfiles:** Canonical Dockerfiles live in `vllm-omni/docker/`:

- `Dockerfile.cuda` — CUDA image (vLLM base + GStreamer, OTel)

Supports `--build-arg DEV_MODE=true` for development. CPU is not supported by vLLM-Omni.

**Local (MacBook Pro M4 Pro, arm64):**
- Podman Desktop installed
- Orchestrates remote builds via rsync + SSH

**Remote build hosts:**

- **lab-05** (RHEL10 amd64) — For amd64 image builds, no GPU
- **spark-2** (Fedora 43 arm64) — For arm64 CUDA builds, has NVIDIA GB10 GPU (requires VPN)

**Container registries:**

- `docker.io/vllm/vllm-openai` — vLLM base image
- `quay.io/fzdarsky` — Built images (multi-arch manifests)

**Production builds (build.sh):**

```bash
./build.sh cuda             # Build CUDA on both archs
./build.sh cuda-manifest    # Build CUDA + push + manifest
./build.sh ui               # Build UI on both archs
./build.sh ui-manifest      # Build UI + push + manifest
./build.sh all              # Build all images with manifests
```

## EC2 Deployment

Two scripts:

- **deploy/demo.sh** — Service deployment (setup, run, stop, status, redeploy)
- **deploy/aws-ec2/ec2.sh** — AWS VM lifecycle (launch, stop, start, destroy, ssh, status)

```bash
cd deploy

# Launch GPU instance (g6.xlarge with L4)
./aws-ec2/ec2.sh launch

# Deploy services (rsync configs, generate certs, pull images, compose up)
./demo.sh setup

# Deploy with ViT-G model instead of default ViT-L
MODEL=facebook/vjepa2-vitg-fpc16-256-ssv2 ./demo.sh setup

# Check status
./aws-ec2/ec2.sh status
./demo.sh status

# SSH into instance
./aws-ec2/ec2.sh ssh

# Tear down
./aws-ec2/ec2.sh destroy
```

**Endpoints after deployment:**

|Service|Port|URL|
|---|---|---|
|Web UI|443|`https://<public-ip>`|
|vLLM-Omni API|8443|`https://<public-ip>:8443`|
|Jaeger|16686|`http://<public-ip>:16686`|
|Grafana|3000|`http://<public-ip>:3000`|

**Note:** Self-signed certificate — browser will show security warning.

## World Model API

Session-based API at `/v1/world/*`. Model is fixed at server startup.

```bash
# 1. Upload video file
curl -X POST https://localhost:8443/v1/world/upload -F "file=@/path/to/video.mp4"

# 2. Create session with uploaded video
curl -X POST https://localhost:8443/v1/world/session \
  -H "Content-Type: application/json" \
  -d '{"source": {"type": "file", "uri": "file:///tmp/storage/vid_xxx.mp4"}, "config": {"num_frames": 16, "stride": 8}}'

# 3. Stream predictions (SSE)
curl -N https://localhost:8443/v1/world/session/{session_id}/predictions -H "Accept: text/event-stream"

# 4. Delete session
curl -X DELETE https://localhost:8443/v1/world/session/{session_id}
```

**OpenAPI docs:** Available at `https://<host>:8443/docs`

## Tracing

Uses OpenTelemetry with standard span names: `input_receive`, `input_decode`, `input_preprocess`, `jepa_encode`, `jepa_predict`, `jepa_pool`, `output_postprocess`.

## Key References

- `docs/diagrams/README.md` — **Read before editing diagrams** (D2 build commands, visual language)
- `deploy/aws-ec2/README.md` — EC2 deployment documentation
