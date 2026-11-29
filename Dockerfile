FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HF_HUB_ENABLE_HF_TRANSFER=0

WORKDIR /app

# Install runtime dependencies without replacing the base CUDA PyTorch wheel.
COPY pyproject.toml README.md /app/
RUN pip install --no-cache-dir \
    "numpy>=1.26.0" \
    "transformers>=4.44.0" \
    "tokenizers>=0.19.0" \
    "datasets>=2.20.0" \
    "trl>=0.11.0" \
    "accelerate>=0.34.0" \
    "pyyaml>=6.0" \
    "tqdm>=4.66.0" \
    "huggingface-hub>=0.24.0" \
    "pyarrow>=16.0.0"

COPY src /app/src
COPY configs /app/configs
COPY scripts /app/scripts

# Embed trained 8K tokenizer and compact uint16 pre-tokenized shards for offline datacenter runs.
COPY artifacts/tokenizers/ksp_tokenizer_8k.json /app/artifacts/tokenizers/ksp_tokenizer_8k.json
COPY artifacts/datasets/pretrain/pretrain_train.bin /app/artifacts/datasets/pretrain/pretrain_train.bin
COPY artifacts/datasets/pretrain/pretrain_val.bin /app/artifacts/datasets/pretrain/pretrain_val.bin
COPY artifacts/datasets/pretrain/dataset_stats.json /app/artifacts/datasets/pretrain/dataset_stats.json
COPY artifacts/datasets/pretrain/ksp_terms.txt /app/artifacts/datasets/pretrain/ksp_terms.txt

RUN pip install --no-cache-dir --no-deps -e . && \
    chmod +x /app/scripts/entrypoint_pretrain.sh && \
    mkdir -p /app/artifacts/checkpoints

ENTRYPOINT ["/app/scripts/entrypoint_pretrain.sh"]
