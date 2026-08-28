#!/bin/bash
#SBATCH --partition=gpu_idle
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --signal=B:TERM@30

set -euo pipefail

: "${MODEL_NAME:?MODEL_NAME missing}"
: "${SERVED_NAME:?SERVED_NAME missing}"
: "${INSTANCE_NAME:?INSTANCE_NAME missing}"
: "${TENSOR_PARALLEL_SIZE:?TENSOR_PARALLEL_SIZE missing}"
: "${MAX_MODEL_LEN:?MAX_MODEL_LEN missing}"
: "${KV_CACHE_DTYPE:?KV_CACHE_DTYPE missing}"
: "${TOOL_CALL_PARSER:=hermes}"
: "${SPECULATIVE_CONFIG:=}"
: "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES missing}"

# Qwen3.8 supports MTP; keep three speculative tokens enabled for it, but
# never enable this model-specific option for DeepSeek or unrelated models.
if [[ -z "${SPECULATIVE_CONFIG}" && "${MODEL_NAME}" == Qwen3.8-* ]]; then
    SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":3}'
fi

PORT=${PORT:-8000}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:latest}

SHARED_ROOT="${VLLM_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
LOCAL_ROOT="/bricks/1/.local_runtime/vllm"

LOCAL_MODELS_DIR="${LOCAL_ROOT}/models"
LOCAL_HF_CACHE="${LOCAL_ROOT}/hf_cache"
LOCAL_VLLM_CACHE="${LOCAL_ROOT}/vllm_cache"

MODEL_PATH="/models/${MODEL_NAME}"
# Include the job id so a restarted job cannot collide with a stale container
# left behind by a preempted/requeued job.
CONTAINER_NAME="vllm-${INSTANCE_NAME}-${SLURM_JOB_ID}"

BACKEND_HOST="${SLURMD_NODENAME}"
BACKEND_URL="http://${BACKEND_HOST}:${PORT}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${SHARED_ROOT}/logs"
mkdir -p "${LOCAL_MODELS_DIR}" "${LOCAL_HF_CACHE}" "${LOCAL_VLLM_CACHE}"

cleanup_stale_vllm_containers() {
    local name job_id
    while read -r name; do
        [[ -z "$name" || "$name" == "$CONTAINER_NAME" ]] && continue
        job_id="${name##*-}"
        # Containers from active Slurm jobs are never touched. Containers from
        # the old naming scheme have no job suffix and are stale by definition.
        if [[ "$job_id" =~ ^[0-9]+$ ]] && squeue -h -j "$job_id" 2>/dev/null | grep -q .; then
            continue
        fi
        echo "[CLEANUP] removing stale vLLM container: $name"
        docker rm -f "$name" >/dev/null 2>&1 || true
    done < <(docker ps -a --filter 'name=^vllm-' --format '{{.Names}}')
}

check_allocated_gpus_free() {
    local used total
    while IFS=',' read -r used total; do
        used="${used//[[:space:]]/}"
        total="${total//[[:space:]]/}"
        if [[ "$used" =~ ^[0-9]+$ && "$used" -gt 1024 ]]; then
            echo "[ERROR] Allocated GPU is already occupied: ${used} MiB / ${total} MiB used" >&2
            nvidia-smi >&2 || true
            return 1
        fi
    done < <(nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" \
        --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
}

monitor_allocated_gpus() {
    # Without Slurm cgroups this is only a tripwire: it detects a process
    # using one of our devices, but cannot prevent a later race.
    local allocated_indices allowed_pids gpu pid
    allocated_indices="$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=index \
        --format=csv,noheader,nounits | tr -d '[:space:]' | paste -sd, -)"
    while docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; do
        allowed_pids="$(docker top "${CONTAINER_NAME}" -eo pid 2>/dev/null | awk 'NR > 1 {print $1}' | paste -sd, -)"
        while IFS=',' read -r gpu pid; do
            gpu="${gpu//[[:space:]]/}"
            pid="${pid//[[:space:]]/}"
            [[ ",${allocated_indices}," == *",${gpu},"* ]] || continue
            [[ -z "$pid" || ",$allowed_pids," == *",${pid},"* ]] && continue
            echo "[ERROR] Unexpected GPU process ${pid} on allocated GPU ${gpu}; stopping vLLM" >&2
            docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
            return 1
        done < <(nvidia-smi --query-compute-apps=gpu_index,pid --format=csv,noheader,nounits 2>/dev/null)
        sleep 10
    done
}

cleanup_stale_vllm_containers
check_allocated_gpus_free

echo "========================================"
echo "Starting vLLM"
echo "Job ID       : ${SLURM_JOB_ID}"
echo "Instance     : ${INSTANCE_NAME}"
echo "Node         : ${SLURMD_NODENAME}"
echo "Model        : ${MODEL_NAME}"
echo "Served name  : ${SERVED_NAME}"
echo "TP size      : ${TENSOR_PARALLEL_SIZE}"
echo "CPUs/task    : ${SLURM_CPUS_PER_TASK:-unset}"
echo "Max len      : ${MAX_MODEL_LEN}"
echo "KV dtype     : ${KV_CACHE_DTYPE}"
echo "Parser       : ${TOOL_CALL_PARSER}"
echo "Port         : ${PORT}"
echo "Image        : ${VLLM_IMAGE}"
echo "Backend URL  : ${BACKEND_URL}/v1"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "========================================"

if [[ ! -f "${LOCAL_MODELS_DIR}/${MODEL_NAME}/config.json" ]]; then
    echo "[STAGE] Local model missing. Copying locally..."
    "${SHARED_ROOT}/scripts/link_models.sh" "${LOCAL_MODELS_DIR}"
fi

if [[ ! -f "${LOCAL_MODELS_DIR}/${MODEL_NAME}/config.json" ]]; then
    echo "[ERROR] Model missing: ${LOCAL_MODELS_DIR}/${MODEL_NAME}"
    exit 1
fi

cleanup() {
    set +e

    echo "[CLEANUP] stopping ${CONTAINER_NAME}"

    docker stop -t 5 "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

    echo "[CLEANUP] removed container ${CONTAINER_NAME}"

    [[ -n "${LOGGER_PID:-}" ]] && kill "${LOGGER_PID}" 2>/dev/null || true
    [[ -n "${GPU_MONITOR_PID:-}" ]] && kill "${GPU_MONITOR_PID}" 2>/dev/null || true

}

on_term() {
    echo "[SIGNAL] received termination signal"
    cleanup
    exit 143
}

trap cleanup EXIT
trap on_term TERM INT HUP

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

KV_ARGS=()
if [[ -n "${SPECULATIVE_CONFIG}" ]]; then
    KV_ARGS+=(--speculative-config "${SPECULATIVE_CONFIG}")
fi
if [[ "${KV_CACHE_DTYPE}" != "auto" ]]; then
    KV_ARGS+=(--kv-cache-dtype "${KV_CACHE_DTYPE}")
fi

CONTAINER_ID=$(
docker run \
    -d \
    --rm \
    --name "${CONTAINER_NAME}" \
    --label com.example.vllm=true \
    --label com.example.slurm_job_id="${SLURM_JOB_ID}" \
    --label com.example.instance="${INSTANCE_NAME}" \
    --gpus "\"device=${CUDA_VISIBLE_DEVICES}\"" \
    --ipc=host \
    -p "0.0.0.0:${PORT}:8000" \
    -v "${LOCAL_MODELS_DIR}:/models:ro" \
    -v "${LOCAL_HF_CACHE}:/root/.cache/huggingface" \
    -v "${LOCAL_VLLM_CACHE}:/root/.cache/vllm" \
    -e HF_HOME=/root/.cache/huggingface \
    -e HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface/hub \
    -e TRANSFORMERS_CACHE=/root/.cache/huggingface/transformers \
    -e OMP_NUM_THREADS=1 \
    -e MKL_NUM_THREADS=1 \
    -e OPENBLAS_NUM_THREADS=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
    "${VLLM_IMAGE}" \
    "${MODEL_PATH}" \
    --served-model-name "${SERVED_NAME}" \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
    --gpu-memory-utilization 0.90 \
    --max-num-batched-tokens 8192 \
    --max-model-len "${MAX_MODEL_LEN}" \
    "${KV_ARGS[@]}" \
    --generation-config vllm \
    --chat-template-content-format string \
    --disable-custom-all-reduce \
    --enable-auto-tool-choice \
    --tool-call-parser "${TOOL_CALL_PARSER}"
)

echo "[DOCKER] started ${CONTAINER_NAME} ${CONTAINER_ID}"

DOCKER_LOG_OUT="${SHARED_ROOT}/logs/${CONTAINER_NAME}.docker.out"
DOCKER_LOG_ERR="${SHARED_ROOT}/logs/${CONTAINER_NAME}.docker.err"

docker logs -f "${CONTAINER_NAME}" \
    > >(tee -a "${DOCKER_LOG_OUT}") \
    2> >(tee -a "${DOCKER_LOG_ERR}" >&2) &

LOGGER_PID=$!

monitor_allocated_gpus &
GPU_MONITOR_PID=$!

while docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; do
    sleep 5
done

monitor_rc=0
wait "${GPU_MONITOR_PID}" || monitor_rc=$?
if [[ "$monitor_rc" -ne 0 ]]; then
    echo "[ERROR] GPU monitor detected interference"
    exit 1
fi
