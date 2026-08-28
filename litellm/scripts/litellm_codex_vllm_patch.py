from litellm.integrations.custom_logger import CustomLogger


def patch_message_list(messages):
    if not isinstance(messages, list):
        return

    for msg in messages:
        if not isinstance(msg, dict):
            continue

        role = msg.get("role")
        if role in ("developer", "system"):
            msg["role"] = "user"

            content = msg.get("content")
            prefix = f"[{role} instructions]\n"

            if isinstance(content, str):
                msg["content"] = prefix + content


def patch_payload(data):
    if not isinstance(data, dict):
        return data

    patch_message_list(data.get("messages"))
    patch_message_list(data.get("input"))

    # Also patch common LiteLLM nested locations.
    optional_params = data.get("optional_params")
    if isinstance(optional_params, dict):
        patch_message_list(optional_params.get("messages"))
        patch_message_list(optional_params.get("input"))

    kwargs = data.get("kwargs")
    if isinstance(kwargs, dict):
        patch_message_list(kwargs.get("messages"))
        patch_message_list(kwargs.get("input"))

    extra_body = data.setdefault("extra_body", {})
    if isinstance(extra_body, dict):
        extra_body.setdefault("chat_template_kwargs", {})
        extra_body["chat_template_kwargs"]["enable_thinking"] = False

    return data


class CodexVLLMRolePatch(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        return patch_payload(data)

    def log_pre_api_call(self, model, messages, kwargs):
        patch_message_list(messages)
        patch_payload(kwargs)


codex_vllm_role_patch = CodexVLLMRolePatch()