#!/bin/bash
# docker-entrypoint.sh - vLLM-Omni container entrypoint
#
# Handles optional OpenTelemetry tracing configuration via environment variables.
# All arguments are passed to `vllm` command.
#
# Environment variables:
#   VLLM_TARGET_DEVICE      - Device type: "cuda" or "cpu" (default: auto-detect)
#   OTLP_TRACES_ENDPOINT    - If set, enables tracing to this endpoint
#   COLLECT_DETAILED_TRACES - Optional: "model", "worker", or "all"
#
# Usage:
#   # Default (uses CMD from Containerfile):
#   podman run image
#
#   # Custom model:
#   podman run image serve facebook/vjepa2-vitg-fpc16-256-ssv2 --omni --port 8080
#
#   # With tracing:
#   podman run -e OTLP_TRACES_ENDPOINT=http://jaeger:4317 image

set -e

# Build tracing arguments from environment
TRACING_ARGS=""
if [ -n "$OTLP_TRACES_ENDPOINT" ]; then
    TRACING_ARGS="--otlp-traces-endpoint $OTLP_TRACES_ENDPOINT"
    if [ -n "$COLLECT_DETAILED_TRACES" ]; then
        TRACING_ARGS="$TRACING_ARGS --collect-detailed-traces $COLLECT_DETAILED_TRACES"
    fi
fi

# If no arguments provided, this script is being run with CMD defaults
# In that case, just exec vllm with the CMD args
if [ $# -eq 0 ]; then
    echo "Error: No arguments provided. Use 'serve <model> --omni' or similar."
    exit 1
fi

# Insert tracing args after 'serve' command if present
# CPU mode requires a wrapper to force CPU platform detection
if [ "$VLLM_TARGET_DEVICE" = "cpu" ]; then
    if [ "$1" = "serve" ] && [ -n "$TRACING_ARGS" ]; then
        shift  # Remove 'serve'
        exec python3 /usr/local/bin/vllm-cpu-wrapper.py serve "$@" $TRACING_ARGS
    else
        exec python3 /usr/local/bin/vllm-cpu-wrapper.py "$@"
    fi
else
    if [ "$1" = "serve" ] && [ -n "$TRACING_ARGS" ]; then
        shift  # Remove 'serve'
        exec vllm serve "$@" $TRACING_ARGS
    else
        exec vllm "$@"
    fi
fi
