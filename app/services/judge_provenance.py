"""Bind accepted judgments to one retained provider invocation, without trusting aliases."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import warnings

from app.services.model_json_envelope import parse_model_object
from app.services.judge_request_parameters import generation_parameters


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def object_sha256(value) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode())


def atomic_write_bytes(path, raw: bytes, *, exclusive=False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        compressor = os.environ.get("JUDGE_RECORD_COMPRESSION_TOOL")
        if compressor and sys.platform == "darwin" and len(raw) >= 64 * 1024:
            try:
                subprocess.run([compressor, "compress", "--verify", str(temporary)],
                               check=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, timeout=60)
                digest = hashlib.sha256()
                with temporary.open("rb") as stream:
                    for block in iter(lambda: stream.read(2**20), b""):
                        digest.update(block)
                if digest.hexdigest() != sha256(raw):
                    raise ValueError("Compressed record bytes differ")
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
            except (OSError, subprocess.SubprocessError, ValueError):
                with temporary.open("wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                warnings.warn("Evaluation record compression failed; retained complete uncompressed bytes",
                              RuntimeWarning)
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_write_json(path, value, *, exclusive=False) -> None:
    atomic_write_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
                       exclusive=exclusive)


class InvocationResult(dict):
    """A normal JSON object plus an out-of-band reference to the exact call that produced it."""

    def __init__(self, value, invocation_path):
        super().__init__(value)
        self.invocation_path = str(invocation_path)


def _require(condition, message):
    if not condition:
        raise ValueError("judge provenance: " + message)


def _invocation_path(work, relative):
    root = Path(work).resolve() / "invocations"
    _require(isinstance(relative, str), "missing invocation path")
    path = (Path(work) / relative).resolve()
    _require(path.parent == root and path.is_dir(), "invalid invocation path")
    return path


def _read_record(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(value, dict), "record is not an object")
    return value


def anthropic_response_text(provider):
    """Read only native text blocks; thinking stays in the retained wire envelope."""
    _require(isinstance(provider, dict) and provider.get("type") == "message"
             and provider.get("role") == "assistant", "unexpected Anthropic response envelope")
    blocks = provider.get("content")
    _require(isinstance(blocks, list), "Anthropic response content is not a block list")
    texts = []
    for block in blocks:
        _require(isinstance(block, dict) and block.get("type") in {"text", "thinking", "redacted_thinking"},
                 "unexpected Anthropic response content block")
        if block["type"] == "text":
            _require(isinstance(block.get("text"), str), "Anthropic response text is not a string")
            texts.append(block["text"])
    return "".join(texts)


def openai_stream_envelope(raw):
    """Rebuild the single-choice envelope from complete OpenAI SSE events."""
    response_id = model = finish = usage = None
    answer, reasoning, event = [], [], []
    done = False
    for line in raw.split(b"\n"):
        line = line.removesuffix(b"\r")
        if line in (b"data: [DONE]", b"data:[DONE]"):
            # Kimi terminates the sentinel line with LF (or EOF) and sends no empty line.
            _require(not event and not done, "invalid provider stream end")
            done = True
            continue
        if line.startswith(b"data:"):
            event.append(line[5:].removeprefix(b" "))
        if line or not event:
            continue
        data = b"\n".join(event)
        event.clear()
        _require(not done, "unexpected event after stream end")
        chunk = json.loads(data)
        _require(isinstance(chunk, dict) and not chunk.get("error"), "invalid provider stream chunk")
        chunk_id = chunk.get("id")
        if chunk_id is not None:
            _require(isinstance(chunk_id, str) and bool(chunk_id.strip())
                     and response_id in (None, chunk_id), "inconsistent provider stream id")
            response_id = chunk_id
        chunk_model = chunk.get("model")
        if chunk_model is not None:
            _require(isinstance(chunk_model, str) and bool(chunk_model.strip())
                     and model in (None, chunk_model), "inconsistent provider stream model")
            model = chunk_model
        choices = chunk.get("choices")
        _require(isinstance(choices, list) and len(choices) <= 1, "invalid provider stream choices")
        chunk_usage = chunk.get("usage")
        if choices:
            choice = choices[0]
            _require(finish is None and isinstance(choice, dict) and choice.get("index") == 0
                     and isinstance(choice.get("delta"), dict), "invalid provider stream choice")
            delta = choice["delta"]
            for field, target in (("content", answer), ("reasoning_content", reasoning)):
                text = delta.get(field)
                if text is not None:
                    _require(isinstance(text, str), "invalid provider stream text")
                    target.append(text)
            finish = choice.get("finish_reason") or None
            chunk_usage = choices[0].get("usage", chunk_usage)
        if chunk_usage is not None:
            _require(isinstance(chunk_usage, dict), "invalid provider stream usage")
            usage = chunk_usage
    _require(not event and done and model and finish in ("stop", "length"), "incomplete provider stream")
    envelope = {"model": model, "usage": usage, "choices": [{
        "message": {"content": "".join(answer), "reasoning_content": "".join(reasoning)},
        "finish_reason": finish}]}
    if response_id is not None:
        envelope["id"] = response_id
    return envelope


def anthropic_stream_envelope(raw):
    """Rebuild an Anthropic Messages envelope from complete SSE events.

    Preserves text and thinking blocks, stop_reason, model, and merged usage so
    verify_invocation() and anthropic_response_text() treat streamed and non-streamed
    Anthropic responses identically.
    """
    response_id = model = stop_reason = None
    usage: dict = {}
    blocks: dict[int, dict] = {}
    data_lines: list[bytes] = []
    saw_start = saw_stop = False

    def _flush_event():
        nonlocal response_id, model, stop_reason, saw_start, saw_stop
        if not data_lines:
            return
        payload_bytes = b"\n".join(data_lines)
        data_lines.clear()
        if payload_bytes.strip() == b"[DONE]":
            return
        _require(not saw_stop, "unexpected event after Anthropic message_stop")
        event = json.loads(payload_bytes)
        _require(isinstance(event, dict) and event.get("type") != "error" and not event.get("error"),
                 "invalid Anthropic stream event")
        etype = event.get("type")
        if etype == "message_start":
            _require(not saw_start, "duplicate Anthropic message_start")
            msg = event.get("message")
            _require(isinstance(msg, dict), "invalid Anthropic message_start")
            saw_start = True
            msg_id = msg.get("id")
            if msg_id is not None:
                _require(isinstance(msg_id, str) and bool(msg_id.strip()), "invalid stream message id")
                response_id = msg_id
            msg_model = msg.get("model")
            if msg_model is not None:
                _require(isinstance(msg_model, str) and bool(msg_model.strip()), "invalid Anthropic stream model")
                model = msg_model
            if isinstance(msg.get("usage"), dict):
                usage.update(msg["usage"])
        elif etype == "content_block_start":
            idx = event.get("index")
            cb = event.get("content_block")
            _require(isinstance(idx, int) and idx >= 0 and isinstance(cb, dict), "invalid Anthropic content_block_start")
            btype = cb.get("type")
            _require(btype in {"text", "thinking", "redacted_thinking"}, "unexpected Anthropic stream block type")
            if btype == "text":
                blocks[idx] = {"type": "text", "text": str(cb.get("text") or "")}
            elif btype == "thinking":
                blocks[idx] = {"type": "thinking", "thinking": str(cb.get("thinking") or "")}
            else:
                blocks[idx] = dict(cb)
        elif etype == "content_block_delta":
            idx = event.get("index")
            delta = event.get("delta")
            _require(isinstance(idx, int) and idx in blocks and isinstance(delta, dict),
                     "invalid Anthropic content_block_delta")
            dtype = delta.get("type")
            if dtype == "text_delta":
                text = delta.get("text", "")
                _require(isinstance(text, str), "invalid Anthropic stream text delta")
                blocks[idx]["text"] = blocks[idx].get("text", "") + text
            elif dtype == "thinking_delta":
                thinking = delta.get("thinking", "")
                _require(isinstance(thinking, str), "invalid Anthropic stream thinking delta")
                blocks[idx]["thinking"] = blocks[idx].get("thinking", "") + thinking
            elif dtype == "signature_delta" and isinstance(delta.get("signature"), str):
                blocks[idx]["signature"] = blocks[idx].get("signature", "") + delta["signature"]
        elif etype == "message_delta":
            delta = event.get("delta")
            if isinstance(delta, dict) and delta.get("stop_reason") is not None:
                stop_reason = delta["stop_reason"]
            if isinstance(event.get("usage"), dict):
                usage.update(event["usage"])
        elif etype == "message_stop":
            saw_stop = True

    for line in raw.split(b"\n"):
        line = line.removesuffix(b"\r")
        if line.startswith(b"data:"):
            data_lines.append(line[5:].removeprefix(b" "))
        elif not line:
            _flush_event()
    _flush_event()
    _require(saw_start and saw_stop and model and stop_reason is not None, "incomplete Anthropic provider stream")
    ordered = [blocks[i] for i in sorted(blocks)]
    envelope = {
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": ordered,
        "stop_reason": stop_reason,
        "usage": usage or None,
    }
    if response_id is not None:
        envelope["id"] = response_id
    return envelope


def _verify_capacity_check(path, process, payload, request):
    """A capacity receipt proves admission only; its response is never a verdict."""
    from app.services.deepseek_judge import (
        MINIMAX_CONTEXT_TOKENS, MINIMAX_MAX_BODY_BYTES, MINIMAX_MAX_IMAGE_BYTES,
        MINIMAX_MESSAGES_URL, MINIMAX_OUTPUT_RESERVE, supports_minimax_token_capacity,
    )
    import base64
    record = _read_record(path / "capacity-check.json")
    _require(record == process.get("capacity_check"), "capacity record mismatch")
    _require(record.get("schema") == "judge-capacity-check/v1"
             and record.get("purpose") == "capacity_only_not_judgment", "capacity purpose mismatch")
    base_url = record.get("provider_base_url")
    _require(isinstance(base_url, str) and supports_minimax_token_capacity(
        process.get("model"), protocol=process.get("api_protocol"), base_url=base_url),
        "capacity provider/model mismatch")
    _require(sha256(base_url.encode()) == process.get("endpoint_sha256")
             and record.get("endpoint") == MINIMAX_MESSAGES_URL + "/count_tokens"
             and record.get("model") == payload["model"], "capacity endpoint/model mismatch")
    _require(record.get("generation_request_sha256") == sha256(request),
             "capacity generation request mismatch")
    count_request = (path / "capacity-request.json").read_bytes()
    _require(sha256(count_request) == record.get("request_sha256")
             and len(count_request) == record.get("request_bytes"), "capacity request hash/size mismatch")
    _require(json.loads(count_request) == {
        key: payload[key] for key in ("model", "system", "messages", "thinking")},
        "capacity input differs from generation")
    _require(len(request) <= MINIMAX_MAX_BODY_BYTES and all(
        len(base64.b64decode(block["source"]["data"], validate=True)) <= MINIMAX_MAX_IMAGE_BYTES
        for block in payload["messages"][0]["content"]
        if isinstance(block, dict) and block.get("type") == "image"
    ), "capacity transport bytes exceed limits")
    _require(record.get("context_tokens") == MINIMAX_CONTEXT_TOKENS
             and record.get("output_reserve_tokens") == max(MINIMAX_OUTPUT_RESERVE, payload["max_tokens"]),
             "capacity output reserve mismatch")
    _require(record.get("status") in {"passed", "failed"}, "capacity decision missing")
    document = None
    if record.get("response_sha256"):
        raw = (path / "capacity-response-wire.bin").read_bytes()
        _require(sha256(raw) == record["response_sha256"], "capacity response hash mismatch")
        try:
            document = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            pass  # A failed count may retain an invalid provider response.
    if record["status"] == "passed":
        tokens = record.get("input_tokens")
        _require(record.get("http_status") == 200 and isinstance(document, dict)
                 and type(tokens) is int and tokens > 0
                 and type(document.get("input_tokens")) is int and document["input_tokens"] == tokens
                 and document.get("model", payload["model"]) == payload["model"]
                 and tokens + record["output_reserve_tokens"] <= MINIMAX_CONTEXT_TOKENS,
                 "capacity response does not justify admission")
    else:
        _require(process.get("status") != "completed" and not process.get("response_sha256")
                 and not (path / "response-wire.bin").exists(), "capacity failed before generation")


def verify_invocation(path, *, require_completed=True):
    """Reparse the actual wire bytes; separately saved parsed files are never authoritative."""
    path = Path(path)
    process = _read_record(path / "process.json")
    _require(process.get("schema") == "judge-invocation/v1", "unsupported invocation schema")
    _require(process.get("invocation_id") == path.name, "invocation identity mismatch")
    request = (path / "request.json").read_bytes()
    prompt = (path / "prompt.txt").read_bytes()
    _require(sha256(request) == process.get("request_sha256"), "request hash mismatch")
    _require(sha256(prompt) == process.get("prompt_sha256"), "prompt hash mismatch")
    payload = json.loads(request)
    protocol = process.get("api_protocol", "openai")
    _require(protocol in {"openai", "anthropic"}, "unsupported API protocol")
    _require(isinstance(payload, dict), "request is not an object")
    _require(payload.get("model") == process.get("model"), "request model mismatch")
    token_field = "max_tokens"
    if process.get("transport") == "openai-chat-direct":
        from app.services.terra_judge import HARNESSES, output_token_field, request_parameters
        token_field = output_token_field(payload["model"])
        _require(protocol == "openai" and process.get("api_protocol") == protocol and payload["model"] in HARNESSES.values()
                 and type(payload.get(token_field)) is int and payload[token_field] > 0
                 and {k: v for k, v in payload.items() if k not in {"model", "messages"}}
                 == request_parameters(payload[token_field], payload["model"])
                 and "request_parameters" in process, "invalid direct judge request")
    _require(payload.get("temperature") == process.get("temperature") and
             payload.get(token_field) == process.get("max_output_tokens"), "request generation settings mismatch")
    if "request_parameters" in process:
        _require(process["request_parameters"] == generation_parameters(payload, source="api_request"),
                 "request parameter record mismatch")
    effort = ("disabled" if payload.get("thinking") == {"type": "disabled"}
              else (payload.get("output_config") or {}).get("effort", "not_applicable") if protocol == "anthropic"
              else payload.get("reasoning_effort", "not_applicable"))
    _require(effort == process.get("reasoning_effort"), "request reasoning settings mismatch")
    messages = payload.get("messages", [])
    user_index = 0 if protocol == "anthropic" else 1
    _require(isinstance(messages, list) and len(messages) == user_index + 1
             and isinstance(messages[user_index], dict)
             and messages[user_index].get("role") == "user", "unexpected request messages")
    if protocol == "anthropic":
        sys_val = payload.get("system")
        if isinstance(sys_val, str):
            _require(bool(sys_val), "Anthropic request has no system prompt")
        elif isinstance(sys_val, list) and sys_val:
            _require(
                all(
                    isinstance(b, dict)
                    and b.get("type") == "text"
                    and isinstance(b.get("text"), str)
                    and set(b.keys()) <= {"type", "text", "cache_control"}
                    and (b.get("cache_control") is None or b.get("cache_control") == {"type": "ephemeral"})
                    for b in sys_val
                ) and bool("".join(b["text"] for b in sys_val)),
                "Anthropic request has invalid system prompt blocks",
            )
        else:
            _require(False, "Anthropic request has no system prompt")
    content = messages[user_index].get("content", [])
    _require(isinstance(content, list) and bool(content), "request prompt mismatch")
    text_blocks = []
    idx = 0
    while idx < len(content) and isinstance(content[idx], dict) and content[idx].get("type") == "text":
        blk = content[idx]
        _require(
            isinstance(blk.get("text"), str)
            and set(blk.keys()) <= {"type", "text", "cache_control"}
            and (blk.get("cache_control") is None or blk.get("cache_control") == {"type": "ephemeral"}),
            "request prompt mismatch",
        )
        text_blocks.append(blk["text"])
        idx += 1
    _require(bool(text_blocks) and "".join(text_blocks) == prompt.decode(), "request prompt mismatch")
    images = process.get("images", [])
    _require(isinstance(images, list) and len(content) == idx + len(images), "request image count mismatch")
    import base64
    for index, image in enumerate(images):
        part = content[index + idx]
        _require(isinstance(part, dict) and isinstance(image, dict), "invalid request image record")
        if protocol == "anthropic":
            source = part.get("source")
            _require(part.get("type") == "image" and isinstance(source, dict)
                     and source.get("type") == "base64" and source.get("media_type") == image["mime"],
                     "request image MIME mismatch")
            encoded = source.get("data", "")
        else:
            expected_prefix = "data:" + image["mime"] + ";base64,"
            uri = part.get("image_url", {}).get("url", "")
            _require(part.get("type") == "image_url" and uri.startswith(expected_prefix), "request image MIME mismatch")
            encoded = uri[len(expected_prefix):]
        expected_hash = (
            image.get("transport_sha256")
            if (image.get("transport_resized") or image.get("transport_reencoded"))
            else image.get("sha256")
        )
        wire_bytes = base64.b64decode(encoded, validate=True)
        _require(bool(expected_hash) and sha256(wire_bytes) == expected_hash,
                 "request image hash mismatch")
        if image.get("transport_resized") or image.get("transport_reencoded"):
            # Transformed wire images must be decodable images (never arbitrary substituted bytes).
            try:
                import io as _io
                from PIL import Image as _PILImage
                with _PILImage.open(_io.BytesIO(wire_bytes)) as _im:
                    _im.verify()
            except Exception as _img_err:  # noqa: BLE001
                raise ValueError(f"judge provenance: invalid transformed transport image: {_img_err}") from _img_err
    if "capacity_check" in process or (path / "capacity-check.json").exists():
        _verify_capacity_check(path, process, payload, request)
    raw = None
    if process.get("response_sha256"):
        raw = (path / "response-wire.bin").read_bytes()
        _require(sha256(raw) == process["response_sha256"], "wire response hash mismatch")
    result = {"invocation_id": path.name, "process": process, "parsed": None}
    if process.get("status") != "completed":
        _require(not require_completed, "invocation did not complete")
        return result
    _require(raw is not None, "completed invocation has no wire response")
    if payload.get("stream") is True:
        provider = anthropic_stream_envelope(raw) if protocol == "anthropic" else openai_stream_envelope(raw)
    else:
        provider = json.loads(raw)
    _require(isinstance(provider, dict), "provider envelope is not an object")
    _require(provider == _read_record(path / "api-response.json"), "API envelope mismatch")
    _require(provider.get("model") == process.get("actual_model") == process.get("model"), "provider model mismatch")
    _require(provider.get("usage") == process.get("usage"), "provider usage mismatch")
    if protocol == "anthropic":
        _require(provider.get("stop_reason") != "max_tokens", "truncated provider response")
        answer = anthropic_response_text(provider)
    else:
        choices = provider.get("choices")
        _require(isinstance(choices, list) and bool(choices) and isinstance(choices[0], dict),
                 "provider envelope has no choice")
        choice = choices[0]
        _require(isinstance(choice.get("message"), dict), "provider choice has no message")
        _require(choice.get("finish_reason") != "length", "truncated provider response")
        answer = choice["message"]["content"]
    _require(isinstance(answer, str) and bool(answer.strip()), "empty provider answer")
    answer_bytes = answer.encode()
    _require(sha256(answer_bytes) == process.get("answer_sha256"), "provider answer hash mismatch")
    _require(answer_bytes == (path / "raw-response.txt").read_bytes(), "provider answer file mismatch")
    parsed, _ = parse_model_object(answer)
    _require(parsed == _read_record(path / "parsed.json"), "provider/parser mismatch")
    _require(object_sha256(parsed) == process.get("parsed_sha256"), "parsed hash mismatch")
    result["parsed"] = parsed
    validation_path = path / "host-validation.json"
    if validation_path.exists():
        validation = _read_record(validation_path)
        _require(validation.get("invocation_id") == path.name and
                 validation.get("parsed_sha256") == object_sha256(parsed), "host validation identity mismatch")
        _require(type(validation.get("valid")) is bool, "host validation lacks a boolean decision")
        _require(validation.get("normalized_sha256") == object_sha256(validation.get("normalized")),
                 "host normalized hash mismatch")
        if validation["valid"]:
            if "verdicts" in parsed:
                _check_host_normalized(validation, {"verdicts": parsed["verdicts"]})
            elif "verdict" in parsed:
                _check_projection(parsed, {"result": validation.get("normalized")})
        result["host_validation"] = validation
    return result


def _check_projection(parsed, document):
    if "atomic_check" in document:
        _require(parsed == document["atomic_check"], "accepted atomic check differs from provider")
        diagnostic = document.get("diagnostic")
        _require(isinstance(diagnostic, dict), "accepted atomic diagnostic missing")
        for key in ("atom_id", "case_id", "status", "reasoning", "unknown_reason",
                    "temporal_evidence", "failure_evidence", "failure_basis", "missing_feature_evidence"):
            _require(diagnostic.get(key) == parsed.get(key), f"accepted atomic {key} differs from provider")
        refs = [{k: v for k, v in ref.items() if k != "scenario_id"}
                for ref in diagnostic.get("evidence_refs", [])]
        _require(refs == parsed.get("evidence_refs", []), "accepted atomic evidence differs from provider")
        return
    if "verdicts" in document:
        _require(parsed.get("verdicts") == document["verdicts"], "accepted static verdicts differ from provider")
        return
    if "result" in document:
        accepted = document["result"]
        _require(isinstance(accepted, dict), "accepted result is not an object")
        for key in ("verdict", "evidence_snapshots", "reasoning", "coverage", "failure_evidence"):
            expected = parsed.get(key)
            if key == "reasoning":
                expected = expected or ""
            if key == "evidence_snapshots":
                expected = expected or []
            _require(accepted.get(key) == expected, f"accepted {key} differs from provider")
        if "atom_id" in parsed:
            _require(accepted.get("atom_id") == parsed["atom_id"], "accepted atom differs from provider")
        return
    _require(parsed == document, "accepted object differs from provider")


def record_host_validation(work, response, valid, normalized=None, error=None):
    """Persist each host decision, including rejected first responses before repair."""
    relative = getattr(response, "invocation_path", None)
    if relative is None:
        return {"status": "unverified", "valid": bool(valid), "normalized": normalized, "error": str(error) if error else None}
    path = _invocation_path(work, relative)
    verified = verify_invocation(path)
    _require(verified["parsed"] == response, "host response differs from provider parser")
    validation = {"schema": "judge-host-validation/v1", "invocation_id": path.name, "valid": bool(valid),
                  "parsed_sha256": object_sha256(response), "normalized": normalized,
                  "normalized_sha256": object_sha256(normalized), "error": str(error) if error else None}
    atomic_write_json(path / "host-validation.json", validation, exclusive=True)
    return validation


def _check_host_normalized(validation, document):
    _require(validation and validation.get("valid") is True, "accepted result lacks successful host validation")
    normalized = validation.get("normalized")
    if "atomic_check" in document:
        _require(normalized == document.get("diagnostic"), "accepted atomic diagnostic differs from host validation")
    elif "result" in document:
        _require(normalized == document["result"], "accepted result differs from host validation")
    elif "verdicts" in document:
        _require(isinstance(normalized, dict), "static host validation is not an atom map")
        rows = {row["atom_id"]: row for row in document["verdicts"]}
        _require(set(rows) == set(normalized), "host atom set differs from accepted verdicts")
        for atom_id, row in rows.items():
            expected = {key: row.get(key) for key in ("atom_id", "verdict", "evidence_kind", "source_quote")}
            expected.update(reasoning=row.get("reasoning") or "", judgment_completed=True)
            _require(normalized[atom_id] == expected, "accepted static result differs from host validation")


def _check_input_prompt(work, document, invocation):
    initial = (Path(work) / "prompt.txt").read_bytes()
    _require(sha256(initial) == document.get("input_prompt_sha256"), "accepted initial prompt hash mismatch")
    actual = (invocation / "prompt.txt").read_bytes()
    _require(actual == initial or actual.startswith(initial + b"\nPrevious response failed host validation: "),
             "accepted invocation does not use the frozen initial prompt")


def bind_accepted(work, name, response, document):
    """Return a cache document carrying a verifiable receipt, or an explicit diagnostic marker."""
    document = dict(document)
    _require("judge_provenance" not in document, "cannot replace an accepted receipt")
    relative = getattr(response, "invocation_path", None)
    if relative is None:
        return document | {"judge_provenance": {"schema": "accepted-judge/v1", "status": "unverified",
                                               "reason": "model_call returned no provider invocation"}}
    path = _invocation_path(work, relative)
    verified = verify_invocation(path)
    _check_input_prompt(work, document, path)
    _require(verified["process"].get("name") == name, "accepted attempt name mismatch")
    _require(verified["parsed"] == response, "returned object differs from provider parser")
    _check_projection(verified["parsed"], document)
    _check_host_normalized(verified.get("host_validation"), document)
    receipt = {"schema": "accepted-judge/v1", "status": "verified", "invocation": relative,
               "invocation_id": path.name, "accepted_sha256": object_sha256(document),
               "process_sha256": sha256((path / "process.json").read_bytes()),
               "host_validation_sha256": sha256((path / "host-validation.json").read_bytes()),
               "parsed_sha256": object_sha256(verified["parsed"])}
    atomic_write_json(path / "accepted.json", document, exclusive=True)
    return document | {"judge_provenance": receipt}


def verify_accepted(work, document):
    receipt = document.get("judge_provenance") or {}
    _require(receipt.get("schema") == "accepted-judge/v1" and receipt.get("status") == "verified",
             "accepted judgment lacks verified provider provenance")
    path = _invocation_path(work, receipt.get("invocation"))
    _require(path.name == receipt.get("invocation_id"), "accepted invocation identity mismatch")
    _require(sha256((path / "process.json").read_bytes()) == receipt.get("process_sha256"), "accepted process hash mismatch")
    accepted = {key: value for key, value in document.items() if key != "judge_provenance"}
    _require(object_sha256(accepted) == receipt.get("accepted_sha256"), "accepted payload hash mismatch")
    _require(accepted == _read_record(path / "accepted.json"), "accepted invocation payload mismatch")
    _check_input_prompt(work, accepted, path)
    _require(sha256((path / "host-validation.json").read_bytes()) == receipt.get("host_validation_sha256"),
             "accepted host validation hash mismatch")
    verified = verify_invocation(path)
    _check_host_normalized(verified.get("host_validation"), accepted)
    _require(object_sha256(verified["parsed"]) == receipt.get("parsed_sha256"), "accepted parsed hash mismatch")
    _check_projection(verified["parsed"], accepted)
    return verified


def read_first_invocation(work):
    paths = list((Path(work) / "invocations").glob("*/process.json"))
    if not paths:
        return None
    first = min(paths, key=lambda path: (_read_record(path).get("started_at", ""), path.parent.name))
    return verify_invocation(first.parent, require_completed=False)
