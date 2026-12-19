#!/usr/bin/env bash
# Buduje spatchowany obraz bocian-vllm:latest, pobiera wagi localhost-pl/Bocian-35B-A3B (~42 GB),
# kwantyzuje ekspertów MTP (BF16 -> NVFP4, -1.16 GiB VRAM) oraz embed_tokens (BF16 -> INT8, -0.50 GiB VRAM).
#
# Użycie:
#   ./setup.sh                              # pełne przygotowanie (build + download + kwantyzacja MTP & embed)
#   MODEL_DIR=/sciezka/do/wag ./setup.sh    # użycie/pobranie wag w wybranym katalogu
#   SKIP_DOWNLOAD=1 ./setup.sh              # pomija pobieranie (tylko build + kwantyzacje)
#   SKIP_MTP_QUANT=1 ./setup.sh             # pomija kwantyzację MTP
#   SKIP_EMBED_QUANT=1 ./setup.sh           # pomija kwantyzację embed_tokens
#   HF_TOKEN=hf_xxx ./setup.sh              # opcjonalny token HF dla szybszego pobierania
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${IMAGE:-bocian-vllm:latest}"
MODEL_ID="${MODEL_ID:-localhost-pl/Bocian-35B-A3B}"
MODEL_DIR="${MODEL_DIR:-$REPO_DIR/model}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
SKIP_MTP_QUANT="${SKIP_MTP_QUANT:-0}"
SKIP_EMBED_QUANT="${SKIP_EMBED_QUANT:-0}"

echo "==> [1/4] Budowanie obrazu Docker: $IMAGE"
docker build -t "$IMAGE" "$REPO_DIR/vllm-patch"

if [ "$SKIP_DOWNLOAD" = "1" ]; then
  echo "==> [2/4] Pomijam pobieranie wag (SKIP_DOWNLOAD=1)."
else
  echo "==> [2/4] Pobieranie wag $MODEL_ID do $MODEL_DIR (~42 GB)..."
  mkdir -p "$MODEL_DIR" "${HOME}/.cache/huggingface"

  HF_ENV=()
  if [ -n "${HF_TOKEN:-}" ]; then
    HF_ENV=(-e "HF_TOKEN=$HF_TOKEN")
  fi

  docker run --rm \
    "${HF_ENV[@]+"${HF_ENV[@]}"}" \
    -v "$MODEL_DIR":/out \
    -v "${HOME}/.cache/huggingface":/root/.cache/huggingface \
    --entrypoint python3 "$IMAGE" -c \
    "from huggingface_hub import snapshot_download; snapshot_download('$MODEL_ID', local_dir='/out')"
fi

if [ "$SKIP_MTP_QUANT" = "1" ]; then
  echo "==> [3/4] Pomijam kwantyzację MTP (SKIP_MTP_QUANT=1)."
else
  echo "==> [3/4] Kwantyzacja ekspertów MTP (BF16 -> NVFP4, ~14s, oszczędza ~1.16 GiB VRAM)..."
  docker run --rm --gpus all \
    -v "$MODEL_DIR":/model \
    -v "$REPO_DIR/quantize_mtp_nvfp4.py":/tmp/quantize_mtp_nvfp4.py:ro \
    --entrypoint python3 "$IMAGE" /tmp/quantize_mtp_nvfp4.py /model
fi

if [ "$SKIP_EMBED_QUANT" = "1" ]; then
  echo "==> [4/4] Pomijam kwantyzację embed_tokens (SKIP_EMBED_QUANT=1)."
else
  echo "==> [4/4] Kwantyzacja embed_tokens (BF16 -> INT8, ~14s, oszczędza ~0.50 GiB VRAM)..."
  docker run --rm --gpus all \
    -v "$MODEL_DIR":/model \
    -v "$REPO_DIR/quantize_embed_int8.py":/tmp/quantize_embed_int8.py:ro \
    --entrypoint python3 "$IMAGE" /tmp/quantize_embed_int8.py /model
fi

# Przywróć uprawnienia użytkownika (Docker domyślnie tworzy pliki jako root)
if [ -d "$MODEL_DIR" ]; then
  docker run --rm \
    -v "$MODEL_DIR":/out \
    --entrypoint chown "$IMAGE" -R "$(id -u):$(id -g)" /out
fi

echo ""
echo "Gotowe! Uruchom serwer poleceniem:"
echo "  ./launch-rtx3090.sh          # tekst-only, 240K ctx"
echo "  VISION=1 ./launch-rtx3090.sh # z wizją (image:4), 160K ctx"
