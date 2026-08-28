#!/usr/bin/env bash
set -euo pipefail

# Create a normal LiteLLM user and an accounting-enabled virtual key.
# Usage: ./add_user.sh "Pinco Palla pinco.palla@mail.com"

VLLM_ROOT="${VLLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LITELLM_URL="${LITELLM_URL:-http://localhost:4000}"
LITELLM_URL="${LITELLM_URL%/}"
USERS_FILE="${VLLM_USERS_FILE:-${VLLM_ROOT}/users.md}"
LOCK_FILE="${VLLM_USERS_LOCK:-${VLLM_ROOT}/.users.lock}"

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 \"Nome Cognome email\"" >&2
    exit 2
fi

if [[ -z "${LITELLM_MASTER_KEY:-}" ]]; then
    echo "[ERROR] Set LITELLM_MASTER_KEY to an admin/master key" >&2
    exit 1
fi

input="$1"
email="${input##* }"
name="${input% "$email"}"

if [[ -z "$name" || "$name" == "$input" || ! "$email" =~ ^[^[:space:]@]+@[^[:space:]@]+\.[^[:space:]@]+$ ]]; then
    echo "[ERROR] Expected: \"Nome Cognome email\"" >&2
    exit 2
fi

# Keep the user ID stable across repeated invocations while avoiding spaces or
# personal data in the LiteLLM identifier.
user_id="user_$(printf '%s' "${email,,}" | sha256sum | awk '{print substr($1,1,20)}')"

request() {
    local method="$1" path="$2" payload="${3:-}"
    if [[ -n "$payload" ]]; then
        curl -fsS --max-time 15 -X "$method" "${LITELLM_URL}${path}" \
            -H "Authorization: Bearer ${LITELLM_MASTER_KEY}" \
            -H "Content-Type: application/json" -d "$payload"
    else
        curl -fsS --max-time 15 -X "$method" "${LITELLM_URL}${path}" \
            -H "Authorization: Bearer ${LITELLM_MASTER_KEY}" \
            -H "Content-Type: application/json"
    fi
}

user_payload=$(jq -nc \
    --arg id "$user_id" --arg email "$email" --arg name "$name" '
    {
      user_id: $id,
      user_email: $email,
      user_alias: $name,
      user_role: "internal_user",
      metadata: {display_name: $name}
    }')

# LiteLLM user creation is intentionally idempotent. If the user already
# exists, continue and create a new key associated with the same user.
user_response=""
if user_response=$(request POST /user/new "$user_payload" 2>&1); then
    echo "[OK] LiteLLM user created: $user_id"
else
    if [[ "$user_response" == *"already exists"* || "$user_response" == *"already_exist"* || "$user_response" == *"Duplicate"* ]]; then
        echo "[ERROR] LiteLLM user already exists: $user_id; refusing to create another key" >&2
        echo "        Use the existing key in ${USERS_FILE}, or remove the user first." >&2
        exit 1
    fi
    echo "[ERROR] Could not create LiteLLM user: $user_response" >&2
    exit 1
fi

# Some LiteLLM versions create the first virtual key as part of /user/new.
# Reuse it instead of creating a duplicate key.
key=$(jq -r '.key // .token // empty' <<<"$user_response" 2>/dev/null || true)

key_payload=$(jq -nc \
    --arg id "$user_id" --arg email "$email" --arg name "$name" '
    {
      user_id: $id,
      key_alias: $name,
      metadata: {
        display_name: $name,
        user_email: $email
      }
    }')

if [[ -z "$key" || "$key" == "null" ]]; then
    key_response=$(request POST /key/generate "$key_payload")
    key=$(jq -r '.key // .token // empty' <<<"$key_response")
fi

if [[ -z "$key" || "$key" == "null" ]]; then
    echo "[ERROR] LiteLLM did not return a key: $key_response" >&2
    exit 1
fi

# Serialize the credentials file. It is deliberately outside Git and is
# created with restrictive permissions.
(
    umask 077
    exec 9>"$LOCK_FILE"
    flock 9
    touch "$USERS_FILE"
    chmod 600 "$USERS_FILE"
    printf '%s %s %s\n' "$name" "$email" "$key" >> "$USERS_FILE"
)

printf '\nUser: %s\nEmail: %s\nLiteLLM key: %s\n' "$name" "$email" "$key"
echo "Saved to: $USERS_FILE"
