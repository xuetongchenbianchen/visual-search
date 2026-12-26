#!/usr/bin/env bash
# Run inside an allocated machine. This script never submits a cluster job.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.cache/minio3/qwen35-env/bin:$PATH"
export HF_HOME="$PWD/.cache/minio3/qwen35/hf"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
config=sft_configs/qwen3.5-4b.yaml
case "${1:---check}" in
    --check)
        if (( $# )); then shift; fi
        exec .cache/minio3/qwen35-env/bin/python scripts/check_qwen35_coldstart.py "$@"
        ;;
    --train)
        shift
        .cache/minio3/qwen35-env/bin/python - <<'PY'
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Full SFT requires a BF16 GPU. Use --check for offline CPU validation.")
PY
        export FORCE_TORCHRUN=1
        export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
        export TORCH_NCCL_AVOID_RECORD_STREAMS=1
        exec torchrun --nnodes "${NNODES:-1}" --node_rank "${NODE_RANK:-0}" \
            --nproc_per_node "${NPROC_PER_NODE:-gpu}" \
            --master_addr "${MASTER_ADDR:-127.0.0.1}" --master_port "${MASTER_PORT:-29500}" \
            scripts/train_qwen35_coldstart.py "$config" "$@"
        ;;
    *)
        echo "Usage: $0 [--check [--backward] | --train [key=value ...]]" >&2
        exit 2
        ;;
esac
