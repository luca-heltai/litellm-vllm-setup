#!/usr/bin/env bash

set -euo pipefail

VLLM_ROOT="${VLLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
HF_CACHE="${HF_HOME:-${VLLM_ROOT}/hf_cache}"

if [[ $# -ge 1 && -n "$1" ]]; then
    MODE="copy"
    MODELS_DIR="$1"
else
    MODE="link"
    MODELS_DIR="${VLLM_ROOT}/models"
fi

mkdir -p "$MODELS_DIR"

echo "Scanning HuggingFace cache:"
echo "  $HF_CACHE"
echo "Destination:"
echo "  $MODELS_DIR"
echo "Mode: $MODE"
echo

find "$HF_CACHE" -maxdepth 1 -type d -name "models--*" | while read -r MODEL_DIR; do

    BASENAME=$(basename "$MODEL_DIR")

    # models--ORG--MODELNAME  -> MODELNAME
    MODEL_NAME=$(echo "$BASENAME" | sed 's/^models--[^-]*--//')

    SNAPSHOT_DIR=$(find "$MODEL_DIR/snapshots" \
        -mindepth 1 -maxdepth 1 -type d | sort | tail -n1)

    if [[ -z "${SNAPSHOT_DIR:-}" ]]; then
        echo "[SKIP] No snapshot found for $BASENAME"
        continue
    fi

    DEST="$MODELS_DIR/$MODEL_NAME"

    if [[ -f "$DEST/config.json" ]]; then
        echo "[SKIP] Already exists: $MODEL_NAME"
        continue
    fi

    echo "[$MODE] $MODEL_NAME"
    echo "       source: $SNAPSHOT_DIR"
    echo "       dest  : $DEST"

    mkdir -p "$DEST"

    if [[ "$MODE" == "copy" ]]; then
        rsync -aL --info=progress2 \
            "$SNAPSHOT_DIR"/ \
            "$DEST"/
    else
        cp -al "$SNAPSHOT_DIR"/. "$DEST"/
    fi

    echo "[OK]"
    echo
done

echo "Done."
