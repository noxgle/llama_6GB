#!/usr/bin/env bash
# start-router.sh — start (or resume) llama-server in router mode.
#
# This is the DEFAULT mode: one router process, models loaded on demand via
# the "model" field of /v1/chat/completions (or POST /models/load).
# Single-model docker-compose remains available as a fallback.
#
# Env overrides:
#   LLAMA_IMAGE            image (default: stable-b12167-v1; qwen4 needs b13186)
#   LLAMA_DIR              install dir (default: parent of this script's dir)
#   LLAMA_PORT             host/container port (default: 8089)
#   LLAMA_ROUTER_CONTAINER container name (default: llama-router)
#   LLAMA_MODELS_MAX       presets resident at once (default: 1 on 6 GB)
#   LLAMA_MODELS_DIR       host models dir mounted at /models (default: $LLAMA_DIR/models)
#   LLAMA_PRESET           preset file (default: $LLAMA_DIR/configs/router.ini)

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$DIR}"
IMAGE="${LLAMA_IMAGE:-ghcr.io/noxgle/llama-server:stable-b12167-v1}"
PORT="${LLAMA_PORT:-8089}"
NAME="${LLAMA_ROUTER_CONTAINER:-llama-router}"
MODELS_MAX="${LLAMA_MODELS_MAX:-1}"
MODELS_DIR="${LLAMA_MODELS_DIR:-$LLAMA_DIR/models}"
PRESET="${LLAMA_PRESET:-$LLAMA_DIR/configs/router.ini}"

[[ -f "$PRESET" ]] || { echo "ERROR: router config missing: $PRESET" >&2; exit 1; }

if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "router: $NAME already running"
    exit 0
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "router: starting existing container $NAME"
    docker start "$NAME" >/dev/null
else
    # Port 8089 can only have one owner: the single-model compose fallback
    # must step aside when router mode is selected.
    if docker ps -a --format '{{.Names}}' | grep -qx 'llama-llama-server-1'; then
        echo "router: removing fallback compose container llama-llama-server-1"
        docker rm -f llama-llama-server-1 >/dev/null
    fi
    echo "router: creating $NAME from $IMAGE"
    docker run -d --name "$NAME" --restart unless-stopped \
        --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -e GGML_CUDA_GRAPH_OPT=1 \
        -p "$PORT:$PORT" \
        -v "$MODELS_DIR:/models:ro" \
        -v "$PRESET:/router.ini:ro" \
        "$IMAGE" \
        --models-preset /router.ini \
        --models-max "$MODELS_MAX" --models-memory-margin 512 \
        --host 0.0.0.0 --port "$PORT" --alias router --jinja --threads-http 2 --fit off \
        --metrics \
        >/dev/null
fi

for _ in $(seq 1 60); do
    if curl -sf "http://localhost:$PORT/health" 2>/dev/null | grep -q '"ok"'; then
        echo "router: healthy on port $PORT"
        exit 0
    fi
    sleep 2
done

echo "ERROR: router did not become healthy — check: docker logs $NAME" >&2
exit 1
