"""Chat Completions parameters shared by BEACON and its baselines."""


def chat_completion_request_kwargs(model, messages, temperature, max_tokens, timeout):
    kwargs = dict(model=model, messages=messages, timeout=timeout)
    is_new_gpt = model.startswith(("gpt-5.6-", "gpt-6-", "gpt-6.1-"))
    is_sonnet5 = model == "claude-sonnet-5" or model.startswith("claude-sonnet-5-")
    if temperature is not None and not (is_new_gpt or is_sonnet5):
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_completion_tokens" if is_new_gpt else "max_tokens"] = max_tokens
    return kwargs
