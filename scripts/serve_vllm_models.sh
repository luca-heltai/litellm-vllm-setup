#!/usr/bin/env bash
set -euo pipefail

# Never propagate a login/cron CUDA mask into Slurm. Slurm must generate the
# mask for the GPUs allocated to each job.
unset CUDA_VISIBLE_DEVICES

VLLM_ROOT="${VLLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG="${VLLM_CONFIG:-${VLLM_ROOT}/models_to_serve.conf}"
SLURM_SCRIPT="${VLLM_ROOT}/slurm/run_vllm_model.sbatch"
LOCK_FILE="${VLLM_ROOT}/.serve.lock"

MAX_ACTIVE=16
MIN_CPUS_PER_TASK=2
MAX_CPUS_PER_TASK=8
CPUS_PER_GPU=2
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"

# Cron can overlap with itself.  Slurm submission is not an atomic operation,
# so serialize the whole scheduling pass.
exec 9>"$LOCK_FILE"
flock -n 9 || {
    echo "[SKIP] Another serving pass is already running"
    exit 0
}

active_count() {
    squeue -h -u lheltai -p gpu_idle -o '%j' \
        | awk '/^vllm-/{count++} END {print count+0}'
}

is_running_or_pending() {
    local instance="$1"
    squeue -h -u lheltai -p gpu_idle -o '%j' \
        | awk -v wanted="vllm-${instance}" '$0 == wanted {found=1} END {exit !found}'
}

cpus_for_gpus() {
    local gpus="$1"
    local cpus=$((gpus * CPUS_PER_GPU))

    if [[ "$cpus" -lt "$MIN_CPUS_PER_TASK" ]]; then
        cpus="$MIN_CPUS_PER_TASK"
    fi

    if [[ "$cpus" -gt "$MAX_CPUS_PER_TASK" ]]; then
        cpus="$MAX_CPUS_PER_TASK"
    fi

    echo "$cpus"
}

while read -r priority served model_dir gpus max_len kv_dtype parser port; do
    [[ -z "${priority:-}" ]] && continue
    [[ "$priority" =~ ^# ]] && continue

    instance="${priority}-${served}"
    cpus="$(cpus_for_gpus "$gpus")"

    current=$(active_count)

    if [[ "$current" -ge "$MAX_ACTIVE" ]]; then
        echo "[STOP] Max active vLLM jobs reached: $current"
        break
    fi

    if is_running_or_pending "$instance"; then
        echo "[SKIP] Already running/pending: $instance"
        continue
    fi

    echo "[SUBMIT] instance=$instance served=$served model=$model_dir gpus=$gpus cpus=$cpus max_len=$max_len port=$port image=$VLLM_IMAGE"

    sbatch \
      --gres="gpu:${gpus}" \
      --cpus-per-task="$cpus" \
      --job-name="vllm-${instance}" \
      --chdir="$VLLM_ROOT" \
      --export=ALL,INSTANCE_NAME="$instance",SERVED_NAME="$served",MODEL_NAME="$model_dir",TENSOR_PARALLEL_SIZE="$gpus",MAX_MODEL_LEN="$max_len",KV_CACHE_DTYPE="$kv_dtype",TOOL_CALL_PARSER="$parser",PORT="$port",VLLM_IMAGE="$VLLM_IMAGE" \
      "$SLURM_SCRIPT"

done < "$CONFIG"
