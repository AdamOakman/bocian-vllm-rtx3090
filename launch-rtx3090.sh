#!/usr/bin/env bash
# Uruchamia localhost-pl/Bocian-35B-A3B (S 1.01, NVFP4 W4A4) na pojedynczej RTX 3090 (24 GB)
# z MTP=1 (skwantyzowane NVFP4), domyślnym reasoning_effort=low i NVFP4 KV cache.
#
# Zmierzone na RTX 3090 (24 GB, z pulpitem Windows ~1.5 GiB w WSL2, Bocian S 1.01 + MTP NVFP4 + embed INT8):
#   VISION=0 (domyślny): 416K ctx (440,996 tok KV pool, 3.5 GB KV), ~144–173 tok/s, ~23.5 GiB VRAM
#   VISION=1 (image:4):  288K ctx (310,998 tok KV pool, 2.6 GB KV), ~118–157 tok/s, ~23.4 GiB VRAM
#
# Użycie:
#   ./launch-rtx3090.sh                        # VISION=0, 416K ctx, MTP=1, reasoning=low, :8017
#   VISION=1 ./launch-rtx3090.sh               # włączona wizja (image:4), 288K ctx
#   MAX_LEN=262144 KV_MEM=2500000000 ./launch-rtx3090.sh  # własny rozmiar kontekstu i bufora KV
#   REASONING_EFFORT=high ./launch-rtx3090.sh  # zmiana poziomu myślenia (low|high|xhigh|off)
#   MODEL_DIR=/inna/sciezka ./launch-rtx3090.sh
#   PORT=8018 ./launch-rtx3090.sh              # inny port
#   ATTACH=0 ./launch-rtx3090.sh               # uruchomienie w tle bez podpinania logów
#   WARMUP=0 PREWARM=0 ./launch-rtx3090.sh     # pominięcie prewarmu i rozgrzewki JIT
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${MODEL_DIR:-$REPO_DIR/model}"
IMAGE="${IMAGE:-bocian-vllm:latest}"
GPU="${GPU:-0}"
PORT="${PORT:-8017}"
SERVED_NAME="${SERVED_NAME:-bocian}"
VISION="${VISION:-0}"
MAX_IMAGES="${MAX_IMAGES:-4}"
KV_DTYPE="${KV_DTYPE:-nvfp4}"
NVFP4_ACT_SAT="${NVFP4_ACT_SAT:-clamp}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"   # low | high | xhigh | off
CONTAINER_NAME="${CONTAINER_NAME:-bocian-rtx3090}"
CACHE_VOL="${CACHE_VOL:-bocian-cache}"
PREWARM="${PREWARM:-1}"
WARMUP="${WARMUP:-1}"
ATTACH="${ATTACH:-1}"

if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "Błąd: nie znaleziono modelu w $MODEL_DIR (brak config.json)." >&2
  echo "Uruchom najpierw ./setup.sh lub podaj MODEL_DIR=/sciezka/do/Bocian-35B-A3B" >&2
  exit 1
fi

# Na WSL2 expandable_segments:True powoduje błąd sterownika VMM ("CUDA driver error: device not ready")
if [ -z "${PYTORCH_CUDA_ALLOC_CONF:-}" ]; then
  if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null || [ -n "${WSL_DISTRO_NAME:-}" ]; then
    ALLOC_CONF="expandable_segments:False"
  else
    ALLOC_CONF="expandable_segments:True"
  fi
else
  ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF"
fi

if [ "$VISION" = "1" ]; then
  MAX_LEN="${MAX_LEN:-${CTX:-294912}}"
  KV_MEM="${KV_MEM:-2600000000}"
  VISION_ARGS=(--limit-mm-per-prompt "{\"image\":$MAX_IMAGES,\"video\":0}")
else
  MAX_LEN="${MAX_LEN:-${CTX:-425984}}"
  KV_MEM="${KV_MEM:-3500000000}"
  VISION_ARGS=(
    --hf-overrides '{"language_model_only": true}'
    --limit-mm-per-prompt '{"image":0,"video":0}'
  )
fi

if [ "$REASONING_EFFORT" = "off" ]; then
  THINK_ARGS=(--default-chat-template-kwargs '{"enable_thinking":false}')
else
  THINK_ARGS=(--default-chat-template-kwargs "{\"reasoning_effort\":\"$REASONING_EFFORT\"}")
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

if [ "$PREWARM" = "1" ]; then
  t0=$(date +%s)
  echo "Pre-warming shardów wag do Linux page cache..."
  cat "$MODEL_DIR"/model-0000*-of-00005.safetensors > /dev/null
  t1=$(date +%s)
  echo "Pre-warm zakończony w $((t1 - t0))s."
fi

docker run -d --restart unless-stopped --name "$CONTAINER_NAME" --gpus all --ipc=host -p "$PORT":8000 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e CUDA_VISIBLE_DEVICES="$GPU" \
  -e VLLM_NVFP4_ACT_SAT="$NVFP4_ACT_SAT" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  -e PYTORCH_CUDA_ALLOC_CONF="$ALLOC_CONF" \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -v "$CACHE_VOL":/cache \
  -v "$MODEL_DIR":/model:ro \
  "$IMAGE" /model \
  --served-model-name "$SERVED_NAME" --trust-remote-code \
  --engram-config.disk_offload true \
  --kv-cache-dtype "$KV_DTYPE" \
  --kv-cache-memory "$KV_MEM" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs 2 --max-num-batched-tokens 2048 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  "${VISION_ARGS[@]}" \
  "${THINK_ARGS[@]}" >/dev/null

echo "Uruchomiono $CONTAINER_NAME (GPU=$GPU, VISION=$VISION, reasoning=$REASONING_EFFORT, KV=$KV_DTYPE, max_len=$MAX_LEN) na :$PORT"

if [ "$WARMUP" = "1" ]; then
  (
    while true; do
      if ! docker ps -q -f "name=^${CONTAINER_NAME}$" | grep -q .; then
        exit 0
      fi
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done

    echo ">>> [warmup] Serwer gotowy — rozgrzewka kerneli Triton..."
    URL="http://127.0.0.1:$PORT/v1/chat/completions"
    curl -sf "$URL" -H "Content-Type: application/json" \
      -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Odpowiedz jednym słowem: OK\"}],\"max_tokens\":32,\"temperature\":0}" >/dev/null || true
    echo ">>> [warmup] GOTOWE — Bocian działa pod http://127.0.0.1:$PORT/v1 (model: $SERVED_NAME) <<<"
  ) &
fi

if [ "$ATTACH" = "1" ]; then
  echo "Podpinam logi na żywo (Ctrl+C odłącza podgląd bez zatrzymywania $CONTAINER_NAME)..."
  exec docker logs -f "$CONTAINER_NAME"
fi
