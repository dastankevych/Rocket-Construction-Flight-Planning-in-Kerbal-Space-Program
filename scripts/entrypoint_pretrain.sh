#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${CONFIG_PATH:-configs/stage1_pretrain.yaml}"
TRAIN_BIN="${TRAIN_BIN:-artifacts/datasets/pretrain/pretrain_train.bin}"
VAL_BIN="${VAL_BIN:-artifacts/datasets/pretrain/pretrain_val.bin}"
TOKENIZER_PATH="${TOKENIZER_PATH:-artifacts/tokenizers/ksp_tokenizer_8k.json}"

if [[ -n "${REBUILD_DATASET_MODE:-}" ]]; then
    echo "[entrypoint] Rebuilding Stage 1 dataset in mode=${REBUILD_DATASET_MODE}..."
    python -m src.data.pretrain_dataset --mode "${REBUILD_DATASET_MODE}" --config "${CONFIG_PATH}" --no-tokenize
    if [[ "${REBUILD_TOKENIZER:-0}" == "1" || ! -f "${TOKENIZER_PATH}" ]]; then
        echo "[entrypoint] Training 8K BPE tokenizer..."
        python -m src.model.tokenizer --config "${CONFIG_PATH}"
    fi
    python -m src.data.pretrain_dataset --tokenize-only --config "${CONFIG_PATH}"
fi

if [[ ! -f "${TOKENIZER_PATH}" ]]; then
    echo "[entrypoint] ERROR: Missing tokenizer at ${TOKENIZER_PATH}" >&2
    exit 1
fi

if [[ ! -f "${TRAIN_BIN}" || ! -f "${VAL_BIN}" ]]; then
    echo "[entrypoint] ERROR: Missing pre-tokenized dataset bins (${TRAIN_BIN}, ${VAL_BIN})." >&2
    echo "[entrypoint] Either mount artifacts/ or set REBUILD_DATASET_MODE=medium|full." >&2
    exit 1
fi

NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
echo "[entrypoint] Detected GPUs: ${NUM_GPUS}, config: ${CONFIG_PATH}"

if [[ "${NUM_GPUS}" -gt 1 ]]; then
    exec torchrun --standalone --nproc_per_node="${NUM_GPUS}" -m src.train.pretrain --config "${CONFIG_PATH}" "$@"
else
    exec python -m src.train.pretrain --config "${CONFIG_PATH}" "$@"
fi
