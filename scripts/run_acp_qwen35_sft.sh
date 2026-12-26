#!/usr/bin/env bash
# Submit the 8-GPU Coldstart recipe on one host or eight one-GPU hosts.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$root"
case "${2:-}" in
    8x1) nodes=8; gpus=1 ;;
    1x8) nodes=1; gpus=8 ;;
    *) echo "Usage: $0 {--dry-run|--submit} {8x1|1x8}" >&2; exit 2 ;;
esac

if [[ "$1" == --worker ]]; then
    run="$(dirname "$root")"
    host="$(hostname)"
    rank=0
    if (( nodes > 1 )); then
        # ACP PYTORCH_DDP names its eight pods master-0 and worker-0..6.
        if [[ "$host" == *-master-0 ]]; then
            rank=0
        elif [[ "$host" =~ -worker-([0-9]+)$ ]]; then
            rank=$((BASH_REMATCH[1]+1))
        else
            rank="${RANK:?Cannot identify the ACP node rank}"
        fi
    fi
    [[ "$rank" =~ ^[0-7]$ ]] && ((rank < nodes)) || exit 2
    log_dir="$run"
    if ((rank)); then log_dir="$run/nodes/rank-$rank"; fi
    mkdir -p "$log_dir"
    exec > >(tee -a "$log_dir/run.log") 2>&1
    trap 'code=$?; echo "$code" > "$log_dir/exit-code.tmp"; mv "$log_dir/exit-code.tmp" "$log_dir/exit-code"' EXIT
    echo "Started $(date -u --iso-8601=seconds) on $host, node $rank of $nodes, GPUs per node $gpus"
    unset PYTHONPATH PYTHONHOME VIRTUAL_ENV RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK RDZV_ID
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export NNODES="$nodes" NODE_RANK="$rank" NPROC_PER_NODE="$gpus"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    export PATH="$root/.cache/minio3/qwen35-env/bin:$PATH"
    export MASTER_PORT="${MASTER_PORT:-29500}"
    if (( nodes == 1 )); then
        export MASTER_ADDR=127.0.0.1
    elif [[ -z "${MASTER_ADDR:-}" || "$MASTER_ADDR" == 127.* || "$MASTER_ADDR" == localhost ]]; then
        if (( rank == 0 )); then
            python -c 'import socket; print(socket.gethostbyname(socket.gethostname()))' > "$run/master.tmp"
            mv "$run/master.tmp" "$run/master.addr"
        fi
        until [[ -s "$run/master.addr" ]]; do
            if (( SECONDS > 900 )); then echo 'Timed out waiting for master'; exit 1; fi
            sleep 2
        done
        MASTER_ADDR="$(cat "$run/master.addr")"
        export MASTER_ADDR
    fi
    export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost,::1,$MASTER_ADDR"
    export no_proxy="$NO_PROXY"
    work="$(mktemp -d /tmp/q35sft-XXXXXXXX)"
    export TRITON_CACHE_DIR="$work/triton" TORCH_EXTENSIONS_DIR="$work/torch-extensions"
    export TORCHINDUCTOR_CACHE_DIR="$work/torchinductor" CUDA_CACHE_PATH="$work/cuda-cache"
    if [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]]; then
        export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
        export PATH="$CUDA_HOME/bin:$PATH"
        nvcc --version | tail -2
    fi
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
    python - <<'PY'
import json, os, torch, yaml
from pathlib import Path

cfg = yaml.safe_load(Path("sft_configs/qwen3.5-4b.yaml").read_text())
count = torch.cuda.device_count()
world = count * int(os.environ["NNODES"])
assert count == int(os.environ["NPROC_PER_NODE"]) and torch.cuda.is_bf16_supported()
assert world == 8 and world * cfg["gradient_accumulation_steps"] * cfg["per_device_train_batch_size"] == 32
assert Path(cfg["model_name_or_path"], "config.json").is_file()
assert Path(cfg["tokenized_path"], "train", "state.json").is_file()
assert json.loads(Path(cfg["dataset_dir"], "manifest.json").read_text())["trajectories"] == 7267
print("Coldstart 7267, selective logits, output", Path(cfg["output_dir"]).resolve())
PY
    bash scripts/run_qwen35_coldstart_sft.sh --train
    exit 0
fi

[[ "$1" == --submit || "$1" == --dry-run ]] || exit 2
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
sco="${MINIO3_SCO_BIN:-$HOME/.sco/bin/sco}"
workspace="${MINIO3_SCO_WORKSPACE:-p10-intelligent-adaptation-and-optimization-for-domestic-ai}"
cluster="${MINIO3_SCO_CLUSTER:-share-cluster}"
job="qwen35-4b-coldstart-$2-$(date -u +%m%d-%H%M%S)"
run="$root/logs/qwen35-coldstart/$job"
echo "$run"
mkdir -p "$root/logs/qwen35-coldstart" "$root/saves/qwen3.5-4b/full"
mkdir "$run"
mkdir -p "$run/source"/{scripts,sft_configs}
cp scripts/{run_acp_qwen35_sft.sh,run_qwen35_coldstart_sft.sh,train_qwen35_coldstart.py,check_qwen35_coldstart.py} "$run/source/scripts/"
cp sft_configs/{qwen3.5-4b.yaml,ds_z3_offload.json} "$run/source/sft_configs/"
cp requirements-qwen35-sft.txt "$run/source/"
ln -s "$root/.cache" "$run/source/.cache"
ln -s "$root/saves" "$run/source/saves"
dest="saves/qwen3.5-4b/full/$job"
[[ ! -e "$dest" ]]
sed -i "s|^output_dir: .*|output_dir: $dest|" "$run/source/sft_configs/qwen3.5-4b.yaml"
selection="$(python3 scripts/select_acp_cluster.py --sco "$sco" --workspace "$workspace" --cluster "$cluster" \
    --gpus "$gpus" --jobs "$nodes" --min-vcpus "$((8*gpus))" --min-memory-gib "$((128*gpus))" \
    --quota reserved --output "$run/capacity")"
IFS=$'\t' read -r cluster spec wait_for_quota <<< "$selection"
echo "$cluster $nodes x $spec, wait for quota $wait_for_quota"
args=(acp jobs create --workspace-name "$workspace" --aec2-name "$cluster" --job-name "$job"
    --container-image-url "${MINIO3_SCO_IMAGE:-registry.cn-sh-01.sensecore.cn/ccr-zhicheng-07/visaul-search:vllm-20261201145652}"
    --training-framework pytorch --worker-spec "$spec" --worker-nodes "$nodes" --quota-type reserved --priority NORMAL
    --storage-mount "${MINIO3_SCO_STORAGE_MOUNT:-01995892-d478-76d8-aec7-13fd8284477e:/mnt/afs}" --az cn-sh-01g
    --vpc-id "${MINIO3_SCO_VPC_ID:-0198a254-1d71-7211-9a41-d5783abfe9aa}"
    --command "bash $run/source/scripts/run_acp_qwen35_sft.sh --worker $2" --wait)
prepare=(python3 scripts/submit_acp_job.py --output "$run" --sco "$sco" --storage-volume-name afs-share-01g)
"${prepare[@]}" -- "${args[@]}"
[[ "$1" == --submit ]] || exit 0
"${prepare[@]}" --submit -- "${args[@]}" 2>&1 | tee "$run/submission.log"
id="$(sed -n 's/^job \([^ ]*\) submitted successfully.*/\1/p' "$run/submission.log")"
[[ -n "$id" ]]
echo "$id" > "$run/job-id.txt"
echo "$run" > "logs/qwen35-coldstart/latest-acp-training-$2.txt"
