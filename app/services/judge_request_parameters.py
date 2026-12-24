"""Describe recorded generation controls without guessing provider defaults."""
from copy import deepcopy


# Deliberately exclude model, messages, user metadata, endpoints and credentials.
TOKEN_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
REQUEST_FIELDS = (
    "temperature", "top_p", "top_k", *TOKEN_FIELDS, "reasoning_effort", "reasoning", "thinking",
    "seed", "stop", "stop_sequences", "frequency_penalty", "presence_penalty",
    "repetition_penalty", "logit_bias", "n", "response_format", "stream",
    "stream_options", "logprobs", "top_logprobs",
)


def generation_parameters(parameters: dict | None, *, source: str, complete_request: bool = True) -> dict:
    """Summarize observed fields; absence is known only for a complete request.

    Token aliases remain intact in ``sent``. Multiple aliases are ambiguous:
    retain each value without guessing which the provider would apply.
    CLI configuration is partial: it does not reveal fields added by the CLI.
    """
    complete_request = bool(complete_request and parameters is not None)
    # New optional controls must not change legacy absence summaries or receipt hashes.
    request_fields = REQUEST_FIELDS + (("output_config",) if parameters is not None and "output_config" in parameters else ())
    sent = (None if parameters is None else
            {key: deepcopy(parameters[key]) for key in request_fields if key in parameters})
    fields = {}
    for request_field in request_fields:
        if request_field in TOKEN_FIELDS:
            continue
        status = ("sent" if sent is not None and request_field in sent else
                  "not_sent" if complete_request else "unknown")
        field = {"status": status, "value": deepcopy(sent[request_field]) if status == "sent" else None}
        fields[request_field] = field
    token_fields = {key: deepcopy(sent[key]) for key in TOKEN_FIELDS if sent is not None and key in sent}
    token_summary = {"status": "not_sent" if complete_request else "unknown",
                     "value": None, "request_field": None}
    if len(token_fields) == 1:
        key, value = next(iter(token_fields.items()))
        token_summary.update(status="sent", value=value, request_field=key)
    elif token_fields:
        token_summary.update(status="ambiguous", request_fields=token_fields)
    fields["max_output_tokens"] = token_summary
    return {"source": source, "complete_request": complete_request, "sent": sent, "fields": fields}
