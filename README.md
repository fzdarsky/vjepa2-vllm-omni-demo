# V-JEPA2 on vLLM-Omni Demo

Run [V-JEPA2](https://github.com/facebookresearch/jepa) video understanding models on [vLLM-Omni](https://github.com/vllm-project/vllm-omni) with a web UI and full observability stack (Jaeger, Prometheus, Grafana).

## Quick Start (Pre-built Images)

```bash
cd deploy

# Launch a GPU instance (g6.xlarge with L4, spot pricing)
./aws-ec2/ec2.sh launch

# Deploy all services (rsync, certs, image pull, compose up)
./demo.sh setup

# Use ViT-G instead of default ViT-L
MODEL=facebook/vjepa2-vitg-fpc16-256-ssv2 ./demo.sh setup
```

After deployment:

| Service | URL |
|---|---|
| Web UI | `https://<ip>` |
| World Model API | `https://<ip>:8443` |
| Jaeger (tracing) | `http://<ip>:16686` |
| Grafana (metrics) | `http://<ip>:3000` |

## Architecture

This demo wraps [fzdarsky/vllm-omni](https://github.com/fzdarsky/vllm-omni) (branch `vjepa-world-model-support`) which adds V-JEPA2 support to vLLM-Omni:

- **VisionIOProcessor** — GStreamer-based video decode with subprocess isolation
- **FeedForwardEngine** — Single-pass inference engine for non-autoregressive models
- **World Model API** — Session-based `/v1/world/*` endpoints for video inference
- **OpenTelemetry** — Standardized span tracing (`jepa_encode`, `jepa_predict`, `jepa_pool`)

See [docs/diagrams/](docs/diagrams/) for architecture diagrams.

## API Usage

```bash
# Upload a video
curl -X POST https://localhost:8443/v1/world/upload -F "file=@video.mp4" -k

# Create inference session
curl -X POST https://localhost:8443/v1/world/session \
  -H "Content-Type: application/json" \
  -d '{"source": {"type": "file", "uri": "file:///tmp/storage/vid_xxx.mp4"}}' -k

# Stream predictions (SSE)
curl -N https://localhost:8443/v1/world/session/{session_id}/predictions \
  -H "Accept: text/event-stream" -k
```

OpenAPI docs: `https://<host>:8443/docs`

## Build from Source

Requires the [vllm-omni fork](https://github.com/fzdarsky/vllm-omni) cloned alongside:

```bash
git clone https://github.com/fzdarsky/vllm-omni.git
cd vllm-omni && git checkout vjepa-world-model-support && cd ..

# Build container images
./build.sh cuda           # CUDA inference image
./build.sh ui             # Web UI image
./build.sh all            # All images with multi-arch manifests
```

## Deploy Scripts

Two scripts:

- **`deploy/demo.sh`** — Services: `setup`, `run`, `stop`, `status`, `redeploy`, `logs`
- **`deploy/aws-ec2/ec2.sh`** — VM lifecycle: `launch`, `stop`, `start`, `destroy`, `ssh`, `status`

`demo.sh` also works on any Linux host with podman and CUDA:

```bash
cd deploy
./demo.sh setup --local
```

## Related Repos

- [fzdarsky/vllm-omni](https://github.com/fzdarsky/vllm-omni) — vLLM-Omni fork with V-JEPA2 support
- [fzdarsky/vjepa2-demo](https://github.com/fzdarsky/vjepa2-demo) — Standalone V-JEPA2 demo (custom server, no vLLM)

## License

Apache-2.0
