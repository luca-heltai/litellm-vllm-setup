#!/usr/bin/env bash
set -euo pipefail

# Reconcile LiteLLM directly from Slurm. No registry files are used.
VLLM_ROOT="${VLLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG="${VLLM_CONFIG:-${VLLM_ROOT}/models_to_serve.conf}"
SLURM_USER="${VLLM_SLURM_USER:-lheltai}"
SLURM_PARTITION="${VLLM_SLURM_PARTITION:-gpu_idle}"
LITELLM_URL="${LITELLM_URL:-http://localhost:4000}"
LITELLM_URL="${LITELLM_URL%/}"
LITELLM_MASTER_KEY="${LITELLM_MASTER_KEY:-sk-change-this}"
LOCK_FILE="${VLLM_SYNC_LOCK:-${VLLM_ROOT}/.litellm-sync.lock}"

[[ -n "$LITELLM_MASTER_KEY" ]] || { echo "[ERROR] LITELLM_MASTER_KEY is not set" >&2; exit 1; }

exec 9>"$LOCK_FILE"
flock -n 9 || { echo "[SKIP] Another LiteLLM sync is running"; exit 0; }

request() {
    local method="$1" path="$2" payload="${3:-}"
    if [[ -n "$payload" ]]; then
        curl -fsS --max-time 10 -X "$method" "${LITELLM_URL}${path}" \
            -H "Authorization: Bearer ${LITELLM_MASTER_KEY}" \
            -H "Content-Type: application/json" -d "$payload"
    else
        curl -fsS --max-time 10 -X "$method" "${LITELLM_URL}${path}" \
            -H "Authorization: Bearer ${LITELLM_MASTER_KEY}" \
            -H "Content-Type: application/json"
    fi
}

healthy_server() {
    local health_url="$1" models_url="$2" served="$3"
    curl -fsS --connect-timeout 1 --max-time 3 "$health_url" >/dev/null || return 1
    curl -fsS --connect-timeout 1 --max-time 3 "$models_url" \
        | jq -e --arg model "$served" '.data[]? | select(.id == $model)' >/dev/null
}

delete_model() {
    local id="$1"
    request POST /model/delete "$(jq -nc --arg id "$id" '{id:$id}')" >/dev/null \
        && echo "[OK] deleted $id" \
        || echo "[WARN] failed to delete $id" >&2
}

add_model() {
    local id="$1" model="$2" api_base="$3" node="$4" job_id="$5" max_len="$6"
    local payload response
    payload=$(jq -nc \
        --arg id "$id" --arg model "$model" --arg api_base "$api_base" \
        --arg node "$node" --arg job_id "$job_id" --argjson max_tokens "$max_len" '
        {
          model_name: $model,
          litellm_params: {
            model: $model,
            custom_llm_provider: "hosted_vllm",
            api_base: $api_base,
            use_in_pass_through: true,
            api_key: "dummy"
          },
          model_info: {
            id: $id, mode: "chat", backend: "vllm", node: $node,
            job_id: $job_id, api_base: $api_base, max_tokens: $max_tokens,
            input_cost_per_token: 0.0000002,
            output_cost_per_token: 0.000001
          }
        }')
    if response=$(request POST /model/new "$payload" 2>&1); then
        echo "[OK] registered $id: $model -> $api_base"
    else
        echo "[WARN] add failed for $id: $response" >&2
    fi
}

# Live state is derived from Slurm and endpoint health.  The config remains the
# source of model names, ports, and parameters.
declare -A live_model live_url live_node live_job live_max_len configured_id
while read -r priority served model_dir gpus max_len kv_dtype parser port; do
    [[ -z "${priority:-}" || "$priority" =~ ^# ]] && continue
    [[ "$priority" =~ ^[0-9]+$ && "$port" =~ ^[0-9]+$ ]] || continue

    instance="${priority}-${served}"
    configured_id["$instance"]=1
    job_line=$(squeue -h -u "$SLURM_USER" -p "$SLURM_PARTITION" -o '%j|%t|%N|%A' \
        | awk -F'|' -v wanted="vllm-${instance}" '$1 == wanted && $2 == "R" {print $3 "|" $4; exit}') || true
    [[ -n "$job_line" ]] || continue

    node="${job_line%%|*}"
    job_id="${job_line##*|}"
    # Jobs request one node. Expand compressed hostlists defensively.
    node=$(scontrol show hostnames "$node" 2>/dev/null | head -n1 || true)
    [[ -n "$node" ]] || continue

    base="http://${node}:${port}"
    if healthy_server "${base}/health" "${base}/v1/models" "$served"; then
        live_model["$instance"]="$served"
        live_url["$instance"]="${base}/v1"
        live_node["$instance"]="$node"
        live_job["$instance"]="$job_id"
        live_max_len["$instance"]="$max_len"
        echo "[LIVE] $instance on $node:$port"
    else
        echo "[SKIP] unhealthy $instance on $node:$port"
    fi
done < "$CONFIG"

registered=$(request GET /model/info)
mapfile -t registered_ids < <(jq -r '.data[]? | (.model_info.id // .model_name // empty)' <<<"$registered")

# Remove dead instances previously created by this serving setup. Do not touch
# unrelated LiteLLM models.
for id in "${registered_ids[@]}"; do
    [[ -n "$id" ]] || continue
    if [[ -n "${configured_id[$id]+x}" ]] && [[ -z "${live_model[$id]+x}" ]]; then
        delete_model "$id"
    fi
done

for instance in "${!live_model[@]}"; do
    model="${live_model[$instance]}"
    api_base="${live_url[$instance]}"
    current=$(jq -c --arg id "$instance" '.data[]? | select((.model_info.id // .model_name // "") == $id)' <<<"$registered" | head -n1)
    current_api_base=$(jq -r '.litellm_params.api_base // .model_info.api_base // empty' <<<"${current:-{}}" | sed 's:/*$::')
    current_backend=$(jq -r 'if .litellm_params.model then if (.litellm_params.custom_llm_provider // "") != "" then "\(.litellm_params.custom_llm_provider)/\(.litellm_params.model)" else .litellm_params.model end else empty end' <<<"${current:-{}}")

    if [[ -z "$current" ]]; then
        add_model "$instance" "$model" "$api_base" "${live_node[$instance]}" \
            "${live_job[$instance]}" "${live_max_len[$instance]}"
    elif [[ "$current_api_base" != "$api_base" || "$current_backend" != "hosted_vllm/$model" ]]; then
        echo "[UPDATE] $instance"
        delete_model "$instance"
        add_model "$instance" "$model" "$api_base" "${live_node[$instance]}" \
            "${live_job[$instance]}" "${live_max_len[$instance]}"
    else
        echo "[OK] already registered $instance: $model -> $api_base"
    fi
done
