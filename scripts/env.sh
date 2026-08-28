# Optional environment for this deployment. Set VLLM_ROOT when running from
# a checkout whose location is not inferred automatically.
export VLLM_ROOT="${VLLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HF_HOME="${HF_HOME:-$VLLM_ROOT/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME}"

# Do not set CUDA_VISIBLE_DEVICES here; Slurm must set it per job.
# Set secrets such as HF_TOKEN and LITELLM_MASTER_KEY outside this file.
