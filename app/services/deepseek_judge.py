"""Explicit OpenAI/Anthropic judge calls with retained native provider provenance."""
from __future__ import annotations

import base64
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import partial
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from uuid import uuid4

from app.services.judge_provenance import (InvocationResult, anthropic_response_text, anthropic_stream_envelope,
                                           atomic_write_bytes, atomic_write_json,
                                           object_sha256, openai_stream_envelope)
from app.services.judge_request_parameters import generation_parameters
from app.services.model_json_envelope import parse_model_object
from app.services.scoring import JudgeUnmeasurable, detect_infra_failure
from app.services import terra_judge

TRANSPORT = "deepseek-openai-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com"
MAX_OUTPUT_TOKENS = 8_192  # P0 fix: 4096 caused truncation; 8192 is DeepSeek's documented ceiling
MINIMAX_MODEL = "MiniMax-M3.1-Flash"

# JUDGE_BASE_URL selects the provider. Restrict direct calls to supported models.
EXTERNAL_JUDGE_MODELS = {
    "MiniMax-M3.1-Flash",
    "step-5-preview",
    "k3.1-pro-highspeed",
    "k3.1-pro",
    "kimi-for-coding",          # faster Kimi tier
    "glm-5.4",
    "GLM-5.3-FlashX",
    "GLM-5.3-Flash",
}


def external_api_harness(name: str) -> bool:
    """A `deepseek-api+<model>` harness whose model this code has vetted for direct API use."""
    prefix, _, model = name.partition("+")
    return prefix == "deepseek-api" and model in EXTERNAL_JUDGE_MODELS
MINIMAX_MESSAGES_URL = "https://api.minimax.cn/anthropic/v1/messages"
MINIMAX_CONTEXT_TOKENS = 1_000_000
MINIMAX_OUTPUT_RESERVE = 65_536
MINIMAX_MAX_BODY_BYTES = 64_000_000
MINIMAX_MAX_IMAGE_BYTES = 10_000_000
_OUTPUT_TOKEN_BUDGET: ContextVar[int | None] = ContextVar("judge_output_token_budget", default=None)
_API_EXECUTOR: ContextVar[ThreadPoolExecutor | None] = ContextVar("judge_api_executor", default=None)
_RATE_LIMIT_OBSERVER: ContextVar = ContextVar("judge_rate_limit_observer", default=None)
SYSTEM_PROMPT = ("You are a strict evaluation worker. Return exactly one complete JSON object "
                 "matching the supplied schema. Do not include markdown or explanatory text.")


@contextmanager
def judge_api_executor(max_workers: int, *, on_rate_limit=None):
    """Keep API transports independent of browser cleanup's default executor."""
    loop = asyncio.get_running_loop() if on_rate_limit is not None else None
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="judge-api") as executor:
        token = _API_EXECUTOR.set(executor)
        observer = _RATE_LIMIT_OBSERVER.set(
            (lambda: loop.call_soon_threadsafe(on_rate_limit)) if on_rate_limit is not None else None)
        try:
            yield
        finally:
            _RATE_LIMIT_OBSERVER.reset(observer)
            _API_EXECUTOR.reset(token)


async def run_judge_api(function, *args):
    executor = _API_EXECUTOR.get()
    if executor is None:
        return await asyncio.to_thread(function, *args)
    return await asyncio.get_running_loop().run_in_executor(
        executor, partial(copy_context().run, function, *args))


@contextmanager
def output_token_budget(tokens: int | None):
    """Override this task's budget through asyncio.to_thread; None uses normal configuration."""
    if tokens is not None and (type(tokens) is not int or tokens <= 0):
        raise ValueError("output token budget must be a positive integer")
    token = _OUTPUT_TOKEN_BUDGET.set(tokens)
    try:
        yield
    finally:
        _OUTPUT_TOKEN_BUDGET.reset(token)


def api_protocol() -> str:
    protocol = os.environ.get("JUDGE_API_PROTOCOL", "openai")
    if protocol not in {"openai", "anthropic"}:
        raise ValueError("JUDGE_API_PROTOCOL must be openai or anthropic")
    return protocol


# Cap requests for providers with known output limits.
OUTPUT_TOKEN_CEILINGS = {
    "step-5-preview": 64_000,
    # GLM answers in the same shape; keep the budget but see the thinking reserve below.
    "glm-5.4": 131_072,
    "GLM-5.3-FlashX": 131_072,
    "GLM-5.3-Flash": 131_072,
}

# Reserve a share of the output budget for the reply after reasoning.
THINKING_RESERVE_FRACTION = 0.35


def output_budget_for(model: str, requested: int | None) -> int:
    """Apply the model-specific ceiling to the requested output budget."""
    ceiling = OUTPUT_TOKEN_CEILINGS.get(model)
    if requested is None:
        return ceiling or MAX_OUTPUT_TOKENS
    return min(requested, ceiling) if ceiling else requested


def reasoning_model(model: str) -> bool:
    """Does this model spend output budget on thinking that never reaches the reply?"""
    return model in {"MiniMax-M3.1-Flash", "glm-5.4", "GLM-5.3-FlashX", "GLM-5.3-Flash",
                     "step-5-preview", "k3.1-pro-highspeed", "k3.1-pro", "kimi-for-coding"}


def thinking_reserve(budget: int | None) -> int | None:
    """How much of a reasoning model's output budget to leave for the reply itself."""
    if not budget:
        return None
    return max(1_024, int(budget * THINKING_RESERVE_FRACTION))


# Some providers require a fixed temperature.
FIXED_TEMPERATURE = {
    "kimi-for-coding": 1.0,
    "k3.1-pro-highspeed": 1.0,
    "k3.1-pro": 1.0,
}
MIN_POSITIVE_TEMPERATURE = {
    "MiniMax-M3.1-Flash": 0.01,
}


def judge_temperature(model: str) -> float:
    """The temperature to send: the model's fixed value, else JUDGE_TEMPERATURE, else 0.0."""
    fixed = FIXED_TEMPERATURE.get(model)
    if fixed is not None:
        return fixed
    configured = os.environ.get("JUDGE_TEMPERATURE")
    if configured in (None, ""):
        temp = 0.0
    else:
        try:
            temp = float(configured)
        except ValueError as error:
            raise ValueError(f"JUDGE_TEMPERATURE must be a number, got {configured!r}") from error
    floor = MIN_POSITIVE_TEMPERATURE.get(model)
    if floor is not None and temp <= 0.0:
        return floor
    return temp


_EFFORT_STEPDOWN = {
    "max": "xhigh",
    "xhigh": "high",
    "high": "medium",
    "medium": "low",
}


def stepdown_reasoning_effort(effort: str | None, *, default_when_unset: str | None = None) -> str | None:
    """Return one lower reasoning effort tier for truncation recovery, or None."""
    if not effort or str(effort).strip().lower() == "not_applicable":
        return default_when_unset
    return _EFFORT_STEPDOWN.get(str(effort).strip().lower())


def _external_stream_enabled() -> bool:
    """Opt-in SSE streaming for external judges (keeps long-thinking gateways alive)."""
    return (
        os.environ.get("ARENA_JUDGE_STREAM", "").strip().lower() in {"1", "true", "yes", "on"}
        and os.environ.get("JUDGE_USE_CURL") != "1"
    )


def image_transport_parameters() -> dict[str, object]:
    """Opt-in client-side image transport knobs (never sent in provider HTTP JSON payloads).

    Supports both ``ARENA_JUDGE_IMAGE_JPEG_REENCODE`` (Settings field name) and the shorter
    alias ``ARENA_JUDGE_IMAGE_JPEG`` so CLI/env callers and pydantic Settings stay aligned.
    Returns ``{}`` when all image transport transforms are disabled (preserving default identity).
    """
    from app.config import settings as _cfg

    max_width = int(
        os.environ.get("ARENA_JUDGE_IMAGE_MAX_WIDTH")
        or getattr(_cfg, "judge_image_max_width", 0)
        or 0
    )
    reencode_raw = (
        os.environ.get("ARENA_JUDGE_IMAGE_JPEG_REENCODE")
        or os.environ.get("ARENA_JUDGE_IMAGE_JPEG")
    )
    if reencode_raw is not None:
        reencode = str(reencode_raw).strip().lower() not in {"", "0", "false", "no", "off"}
    else:
        reencode = bool(getattr(_cfg, "judge_image_jpeg_reencode", False))
    jpeg_quality = int(
        os.environ.get("ARENA_JUDGE_IMAGE_JPEG_QUALITY")
        or getattr(_cfg, "judge_image_jpeg_quality", 85)
        or 85
    )
    out: dict[str, object] = {}
    if max_width > 0:
        out["image_max_width"] = max_width
    if reencode:
        out["image_jpeg_reencode"] = True
        out["image_jpeg_quality"] = jpeg_quality
    return out


def generation_request_parameters(model: str, *, effort_override: str | None = None) -> dict:
    """The existing provider controls, shared by request construction and run identity."""
    budget = _OUTPUT_TOKEN_BUDGET.get()
    stream_flag = _external_stream_enabled()
    if api_protocol() == "anthropic":
        if os.environ.get("JUDGE_DISABLE_THINKING") == "1":
            raise ValueError("Anthropic judge requires adaptive thinking; unset JUDGE_DISABLE_THINKING")
        effort = effort_override or os.environ.get("JUDGE_REASONING_EFFORT") or "max"
        if effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Anthropic judge effort must be low, medium, high, xhigh or max")
        requested = budget if budget is not None else int(os.environ.get("JUDGE_MAX_OUTPUT_TOKENS", 32768))
        return {"max_tokens": output_budget_for(model, requested),
                "thinking": {"type": "adaptive"}, "output_config": {"effort": effort},
                "stream": stream_flag}
    requested = budget if budget is not None else int(os.environ.get("JUDGE_MAX_OUTPUT_TOKENS", MAX_OUTPUT_TOKENS))
    parameters = {"temperature": judge_temperature(model),
                  "max_tokens": output_budget_for(model, requested),
                  "response_format": {"type": "json_object"}, "stream": stream_flag}
    if model.startswith("deepseek") or os.environ.get("JUDGE_DISABLE_THINKING") == "1":
        parameters["thinking"] = {"type": "disabled"}
    else:
        effort = effort_override or os.environ.get("JUDGE_REASONING_EFFORT")
        if effort:
            parameters["reasoning_effort"] = effort
    return parameters


def _write(path: Path, value) -> None:
    atomic_write_json(path, value)


def _request_url(base_url: str, protocol: str = "openai") -> str:
    base_url = base_url.rstrip("/")
    if protocol == "anthropic":
        if base_url.endswith("/v1/messages"):
            return base_url
        return base_url + ("/messages" if base_url.endswith("/v1") else "/v1/messages")
    return base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"


def supports_minimax_token_capacity(model: str, *, protocol=None, base_url=None) -> bool:
    """Only the verified CN Anthropic endpoint/model can replace the character gate."""
    protocol = api_protocol() if protocol is None else protocol
    base_url = base_url if base_url is not None else (
        os.environ.get("JUDGE_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    return (protocol == "anthropic" and model == MINIMAX_MODEL
            and _request_url(base_url, protocol) == MINIMAX_MESSAGES_URL)


class _CapacityExceeded(JudgeUnmeasurable):
    def __init__(self, detail):
        super().__init__("capacity", detail)

    @property
    def retryable(self):
        return False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, newurl):
        raise urllib.error.HTTPError(request.full_url, code, "Judge redirects are forbidden",
                                     headers, response)


def _capacity_urlopen(request, timeout):
    return urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout)


class _WireResponse(bytes):
    def __new__(cls, raw, status=200, headers=None, stderr=b"", *,
                diagnostics=None, diagnostics_status=None):
        value = super().__new__(cls, raw)
        value.status = status
        value.headers = headers or {}
        value.stderr = stderr
        value.transport_diagnostics = diagnostics
        value.transport_diagnostics_status = diagnostics_status
        return value


class _TransportFailure(JudgeUnmeasurable):
    def __init__(self, message, raw=b"", stderr=b"", headers=None, *,
                 diagnostics=None, diagnostics_status=None):
        super().__init__("service", message)
        self.raw = raw or b""
        self.stderr = stderr or b""
        self.headers = headers or {}
        self.transport_diagnostics = diagnostics
        self.transport_diagnostics_status = diagnostics_status


def _redact_key(text, api_key):
    if not api_key:
        return text
    if "\\" not in text:
        return text.replace(api_key, "[REDACTED]")
    # The provider envelope (and the JSON answer inside it) can escape even
    # ASCII characters. Match just the known credential, not whole JSON fields.
    parts = []
    for char in api_key:
        unicode_escape = char.encode("utf-16-be").hex()
        units = [unicode_escape[i:i + 4] for i in range(0, len(unicode_escape), 4)]
        forms = ["".join(r"\\+u(?i:" + unit + ")" for unit in units)]
        short = json.dumps(char, ensure_ascii=False)[1:-1]
        if short.startswith("\\") or char == "/":
            forms.append(r"\\+" + re.escape(short[-1]))
        parts.append("(?:" + "|".join([*forms, re.escape(char)]) + ")")
    return re.sub("".join(parts), "[REDACTED]", text)


def _safe_headers(headers, api_key=""):
    # Retain diagnostics without persisting response cookies or authentication material.
    return {str(key).lower(): _redact_key(str(value), api_key) for key, value in (headers or {}).items()
            if str(key).lower() in {"content-type", "date", "retry-after", "request-id", "x-request-id",
                                    "x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset"}}


def _safe_transport_text(text, api_key, url):
    # Only in-memory known values and recognizable URLs, not arbitrary secrets.
    if url:
        text = text.replace(url, "[REDACTED]")
    text = _redact_key(text, api_key)
    return re.sub(r"https?://[^\s<>\"']+", "[REDACTED_URL]", text, flags=re.IGNORECASE)


def _without_api_key(raw, api_key, record, *, anthropic=False):
    """Never persist an echoed bearer token; record the hash of the bytes actually received."""
    raw = bytes(raw)
    if not api_key:
        return raw
    encoding = json.detect_encoding(raw)
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        # Byte-preserving fallback for incomplete or non-JSON error bodies.
        encoding = "latin1"
        text = raw.decode(encoding)
    clean = _redact_key(text, api_key)
    retained = raw if clean == text else clean.encode(encoding)
    # A partial or binary response may not match the inferred JSON encoding.
    retained = retained.replace(api_key.encode(), b"[REDACTED]")
    try:
        document = json.loads(retained)
    except ValueError:
        document = None
    if isinstance(document, dict):
        if anthropic:
            try:
                answer = anthropic_response_text(document)
            except ValueError:
                answer = ""
            fields = [(block, "text") for block in document["content"] if block["type"] == "text"] if answer else []
        else:
            choices = document.get("choices")
            message = (choices[0].get("message") if isinstance(choices, list) and choices
                       and isinstance(choices[0], dict) else None)
            answer = message.get("content") if isinstance(message, dict) else None
            fields = [(message, "content")] if isinstance(answer, str) else []
        # JSON inside the decoded answer can use its own escapes. Anthropic also
        # joins text blocks, so a credential need not occur in any one block.
        if fields and (clean_answer := _redact_key(answer, api_key)) != answer:
            for block, field in fields:
                block[field], clean_answer = clean_answer, ""
            retained = json.dumps(document).encode()
    if retained == raw:
        return raw
    record.update(received_response_sha256=hashlib.sha256(raw).hexdigest(), response_redaction="api_key")
    return retained


def _reported_model(document):
    value = document.get("model")
    return value if isinstance(value, str) and value.strip() else None


def _retry_after_seconds(headers, *, now=None):
    value = _safe_headers(headers).get("retry-after", "").strip()
    try:
        delay = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            delay = (retry_at - (now or datetime.now(timezone.utc))).total_seconds()
        except (ValueError, TypeError, OverflowError):
            delay = 2.0
    return min(60.0, max(0.0, delay)) if math.isfinite(delay) else 2.0


# Client statuses that HTTP defines as transient; any other unmatched 4xx rejects the request itself.
_RETRYABLE_CLIENT_STATUSES = {408, 409, 425}


def _http_failure(status, headers, raw, record, *, api_key="", url=""):
    """Keep generation and capacity errors on the same auth/quota/rate-limit path."""
    detail = raw.decode("utf-8", errors="replace")
    try:
        document = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        document = None
    infra = detect_infra_failure(json.dumps(document, ensure_ascii=False)
                                 if isinstance(document, dict) else detail)
    if status in {401, 402}:
        kind = "auth" if status == 401 else "quota"
    elif infra and infra[0] in {"auth", "quota", "access_denied"}:
        kind = infra[0]
    elif status == 429:
        kind = "rate_limit"
    else:
        kind = infra[0] if infra else "auth" if status == 403 else (
            "request_rejected" if 400 <= status < 500 and status not in _RETRYABLE_CLIENT_STATUSES
            else "service")
    detail = _safe_transport_text(detail, api_key, url)
    failure = JudgeUnmeasurable(kind, f"Judge HTTP {status}: {detail[:4000]}")
    record.update(error_kind=kind, retryable=failure.retryable)
    if kind == "rate_limit":
        record["retry_delay_seconds"] = _retry_after_seconds(headers)
        observer = _RATE_LIMIT_OBSERVER.get()
        if observer is not None:
            observer()
            record["rate_limit_wait_managed_by"] = "shared_dispatch_gate"
    return failure


# Curl times are cumulative checkpoints, not measurements of server processing.
_CURL_METRICS = (
    "time_namelookup", "time_connect", "time_appconnect", "time_pretransfer",
    "time_starttransfer", "time_total", "size_upload", "size_download", "speed_upload",
)


def _curl_diagnostics(stdout, marker):
    opening = b"\n" + marker
    if not (stdout or b"").startswith(opening):
        return None, {}, "missing_footer"
    prefix = opening + b"\n"
    if not stdout.startswith(prefix):
        return None, {}, "malformed_footer"
    status_line, _, metrics = stdout[len(prefix):].partition(b"\n")
    status = (int(status_line) or None
              if len(status_line) == 3 and status_line.isdigit() else None)
    try:
        ending = b"\n" + marker
        if not metrics.endswith(ending):
            raise ValueError("Incomplete curl footer")
        values = json.loads(metrics[:-len(ending)])
        if not isinstance(values, dict) or any(
                type(values.get(key)) not in (int, float)
                or not math.isfinite(values[key]) or values[key] < 0 for key in _CURL_METRICS):
            raise ValueError("Invalid curl metrics")
        return status, {key: values[key] for key in _CURL_METRICS}, "available"
    except (ValueError, UnicodeDecodeError, OverflowError):
        return status, {}, "malformed_footer"


def _retain_transport_diagnostics(record, response):
    diagnostics = getattr(response, "transport_diagnostics", None)
    if diagnostics is not None:
        record["transport_diagnostics"] = diagnostics
        record["transport_diagnostics_status"] = response.transport_diagnostics_status


def _read_openai_stream(response, timeout):
    deadline = time.monotonic() + timeout
    buffer = io.BytesIO()
    while time.monotonic() < deadline:
        line = response.readline()
        if not line:
            break
        buffer.write(line)
        if line.rstrip(b"\r\n") in (b"data: [DONE]", b"data:[DONE]"):
            # Read the rest as sent rather than inventing an SSE separator.
            buffer.write(response.read())
            break
    else:
        raise JudgeUnmeasurable("service", "Judge stream exceeded the time limit")
    return buffer.getvalue()


def _curl_response(url: str, body: bytes, api_key: str, timeout: int):
    marker = ("arena-curl-" + uuid4().hex).encode("ascii")
    write_out = ("\n" + marker.decode() + "\n%{http_code}\n{"
                 + ",".join('"' + key + '":%{' + key + "}" for key in _CURL_METRICS)
                 + "}\n" + marker.decode())
    command = ["curl", "-sS", "--max-time", str(max(1, int(timeout))),
               "--connect-timeout", str(min(30, max(1, int(timeout)))),
               "-X", "POST", url,
               "-H", "Content-Type: application/json", "--data-binary", "@-",
               "-w", write_out]
    if url == MINIMAX_MESSAGES_URL + "/count_tokens":
        command.extend(["-H", "Anthropic-Version: 2023-06-01"])
    with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as authorization, \
            tempfile.NamedTemporaryFile() as response_headers, \
            tempfile.NamedTemporaryFile() as response_body:
        # Keep credentials out of process listings; all temporary files are mode 0600.
        authorization.write(f"Authorization: Bearer {api_key}\n")
        authorization.flush()
        try:
            result = subprocess.run(command + ["-H", "@" + authorization.name,
                                    "--dump-header", response_headers.name,
                                    "--output", response_body.name], input=body,
                                    capture_output=True, timeout=max(1, int(timeout)) + 15)
        except subprocess.TimeoutExpired as error:
            hard_timeout = error
            stdout, stderr, returncode = error.stdout, error.stderr, None
        else:
            hard_timeout = None
            stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
        header_lines = Path(response_headers.name).read_text(errors="replace").splitlines()
        headers = _safe_headers(dict(line.split(":", 1) for line in header_lines if ":" in line))
        raw_response = Path(response_body.name).read_bytes()
    stderr = _safe_transport_text(
        (stderr or b"").decode("utf-8", errors="replace"), api_key, url).encode("utf-8")
    status_code, diagnostics, diagnostics_status = _curl_diagnostics(stdout, marker)
    if returncode is not None:
        diagnostics["returncode"] = returncode
    diagnostic_fields = {"diagnostics": diagnostics, "diagnostics_status": diagnostics_status}
    if hard_timeout is not None:
        raise _TransportFailure(f"Judge hard timeout after {timeout}s", raw_response, stderr,
                                headers, **diagnostic_fields) from None
    if returncode:
        detail = (stderr or b"").decode("utf-8", errors="replace")[:1000]
        raise _TransportFailure(f"Judge curl failed ({returncode}): {detail}",
                                raw_response, stderr, headers, **diagnostic_fields)
    if status_code is None:
        raise _TransportFailure("Judge curl response has no HTTP status", raw_response, stderr,
                                headers, **diagnostic_fields)
    if status_code >= 400:
        error = urllib.error.HTTPError(url, status_code, "judge http error", headers, io.BytesIO(raw_response))
        error.transport_diagnostics = diagnostics
        error.transport_diagnostics_status = diagnostics_status
        error.stderr = stderr
        raise error
    return _WireResponse(raw_response, status_code, headers, stderr, **diagnostic_fields)


def _check_minimax_capacity(invocation, payload, body, base_url, api_key, timeout, use_curl, process):
    """Count complete native input in this invocation, before its single generation."""
    count_payload = {key: payload[key] for key in ("model", "system", "messages", "thinking")}
    count_body = json.dumps(count_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    record = {
        "schema": "judge-capacity-check/v1", "purpose": "capacity_only_not_judgment",
        "model": payload["model"], "provider_base_url": base_url,
        "endpoint": MINIMAX_MESSAGES_URL + "/count_tokens",
        "generation_request_sha256": hashlib.sha256(body).hexdigest(),
        "request_sha256": hashlib.sha256(count_body).hexdigest(), "request_bytes": len(count_body),
        "context_tokens": MINIMAX_CONTEXT_TOKENS,
        "output_reserve_tokens": max(MINIMAX_OUTPUT_RESERVE, payload["max_tokens"]),
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
    }
    process["capacity_check"] = record
    atomic_write_bytes(invocation / "capacity-request.json", count_body)
    _write(invocation / "capacity-check.json", record)
    started = time.monotonic()

    def retain(raw, status=None, headers=None, *, transport=None):
        response = raw if transport is None else transport
        _retain_transport_diagnostics(record, response)
        if getattr(response, "stderr", b""):
            atomic_write_bytes(invocation / "capacity-transport-stderr.txt", response.stderr)
        raw = _without_api_key(raw, api_key, record)
        atomic_write_bytes(invocation / "capacity-response-wire.bin", raw)
        record.update(response_sha256=hashlib.sha256(raw).hexdigest(), http_status=status,
                      response_headers=_safe_headers(headers, api_key))
        return raw

    try:
        try:
            request = urllib.request.Request(record["endpoint"], data=count_body, method="POST", headers={
                "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                "Anthropic-Version": "2023-06-01"})
            if use_curl:
                raw = _curl_response(request.full_url, count_body, api_key, timeout)
                raw = retain(raw, raw.status, raw.headers)
            else:
                with _capacity_urlopen(request, timeout) as response:
                    raw = retain(response.read(), getattr(response, "status", 200),
                                 getattr(response, "headers", {}))
        except urllib.error.HTTPError as error:
            raw = retain(error.read(), error.code, error.headers, transport=error)
            raise _http_failure(error.code, error.headers, raw, record,
                                api_key=api_key, url=record["endpoint"]) from error
        except _TransportFailure as error:
            retain(error.raw, headers=error.headers, transport=error)
            atomic_write_bytes(invocation / "capacity-transport-stderr.txt", error.stderr)
            detail = _safe_transport_text(str(error), api_key, record["endpoint"])
            raise JudgeUnmeasurable("service", f"Capacity transport failed: {detail}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            detail = _safe_transport_text(str(error), api_key, record["endpoint"])
            raise JudgeUnmeasurable("service", f"Capacity transport failed: {detail}") from error
        try:
            document = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as error:
            raise JudgeUnmeasurable("service", "Capacity endpoint returned invalid JSON") from error
        if (record["http_status"] != 200 or not isinstance(document, dict)
                or type(document.get("input_tokens")) is not int or document["input_tokens"] <= 0):
            if isinstance(document, dict) and "error" in document:
                raise _http_failure(record["http_status"], record["response_headers"], raw, record,
                                    api_key=api_key, url=record["endpoint"])
            raise JudgeUnmeasurable("service", "Capacity endpoint returned no positive input token count")
        if "model" in document and _reported_model(document) is None:
            raise JudgeUnmeasurable("service", "Capacity endpoint returned an invalid model ID")
        if document.get("model", payload["model"]) != payload["model"]:
            raise JudgeUnmeasurable("model_mismatch", "Capacity endpoint returned a different model")
        record["input_tokens"] = document["input_tokens"]
        if record["input_tokens"] + record["output_reserve_tokens"] > MINIMAX_CONTEXT_TOKENS:
            raise _CapacityExceeded("Complete input tokens plus output reserve exceed the model context")
        record["status"] = "passed"
    except JudgeUnmeasurable as error:
        record.update(status="failed", error_kind=error.kind, retryable=error.retryable, error=str(error))
        process.update(error_kind=error.kind, retryable=error.retryable)
        raise
    finally:
        if record["status"] == "running":
            record["status"] = "failed"
        record.update(finished_at=datetime.now(timezone.utc).isoformat(),
                      duration_seconds=time.monotonic() - started)
        _write(invocation / "capacity-check.json", record)
        if record.get("retry_delay_seconds", 0) and not record.get("rate_limit_wait_managed_by"):
            time.sleep(record["retry_delay_seconds"])


import threading as _threading

_TRANSPORT_IMAGE_CACHE: dict[tuple[str, int, str], tuple[bytes, str, dict]] = {}
_TRANSPORT_IMAGE_CACHE_LOCK = _threading.Lock()
_TRANSPORT_IMAGE_CACHE_MAX = 128


def _encode_image_for_transport(raw: bytes, path: Path, max_width: int, *,
                                reencode: bool = False, jpeg_quality: int = 85
                                ) -> tuple[bytes, str, dict]:
    """Optionally resize or re-encode frames for judge transport.

    A positive ``max_width`` limits capture width. ``reencode`` enables JPEG
    encoding for PNG input. The original bytes and digest remain canonical.
    The caller records the transmitted format, size and digest separately.
    """
    mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    downscale = bool(max_width and max_width > 0)
    if not downscale and not reencode:
        return raw, mime, {}
    cache_key = (hashlib.sha256(raw).hexdigest(), max_width, mime, reencode, jpeg_quality)
    with _TRANSPORT_IMAGE_CACHE_LOCK:
        cached = _TRANSPORT_IMAGE_CACHE.get(cache_key)
    if cached is not None:
        return cached[0], cached[1], dict(cached[2])
    try:
        from PIL import Image
    except ImportError:
        return raw, mime, {}
    try:
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            if downscale and width > max_width:
                new_height = max(1, int(round(height * (max_width / width))))
                target = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
                resized = {"transport_resized": True, "transport_width": max_width,
                           "transport_height": new_height}
            elif reencode:
                target = img
                resized = {"transport_reencoded": True}
            else:
                # Width is already within max_width and lossy JPEG reencode is OFF: keep original lossless bytes.
                result = (raw, mime, {})
                with _TRANSPORT_IMAGE_CACHE_LOCK:
                    if len(_TRANSPORT_IMAGE_CACHE) >= _TRANSPORT_IMAGE_CACHE_MAX:
                        _TRANSPORT_IMAGE_CACHE.pop(next(iter(_TRANSPORT_IMAGE_CACHE)))
                    _TRANSPORT_IMAGE_CACHE[cache_key] = result
                return result[0], result[1], dict(result[2])
            png_buf = io.BytesIO()
            target.save(png_buf, format="PNG", optimize=True)
            if reencode:
                jpeg_buf = io.BytesIO()
                alpha = target.mode in {"RGBA", "LA", "P"}
                flat = target.convert("RGBA") if alpha else target.convert("RGB")
                if alpha:
                    background = Image.new("RGB", flat.size, (255, 255, 255))
                    background.paste(flat, mask=flat.split()[-1])
                    flat = background
                flat.save(jpeg_buf, format="JPEG", quality=jpeg_quality)
                if len(jpeg_buf.getvalue()) < len(png_buf.getvalue()):
                    wire, wire_mime = jpeg_buf.getvalue(), "image/jpeg"
                else:
                    wire, wire_mime = png_buf.getvalue(), "image/png"
            else:
                # Lossless PNG only when reencode=False (even after downscaling).
                wire, wire_mime = png_buf.getvalue(), "image/png"
            if len(wire) >= len(raw):
                result = (raw, mime, {})
            else:
                result = (wire, wire_mime, {**resized, "transport_bytes": len(wire),
                                            "original_bytes": len(raw)})
            with _TRANSPORT_IMAGE_CACHE_LOCK:
                if len(_TRANSPORT_IMAGE_CACHE) >= _TRANSPORT_IMAGE_CACHE_MAX:
                    _TRANSPORT_IMAGE_CACHE.pop(next(iter(_TRANSPORT_IMAGE_CACHE)))
                _TRANSPORT_IMAGE_CACHE[cache_key] = result
            return result[0], result[1], dict(result[2])
    except Exception:  # noqa: BLE001 - never break a valid image over optional resize
        return raw, mime, {}


def invoke_deepseek_json(work: Path, prompt: str, name: str, model: str, timeout: int,
                         image_paths: list[Path], *, direct: terra_judge.DirectJudge | None = None,
                         effort_override: str | None = None,
                         static_prefix: str | None = None) -> dict:
    work = Path(work)
    if Path(name).name != name:
        raise ValueError("judge invocation name must be a filename")
    api_key = os.environ.get("JUDGE_API_KEY") or (None if direct else os.environ.get("DEEPSEEK_API_KEY"))
    if not api_key:
        raise JudgeUnmeasurable("auth", "JUDGE_API_KEY or DEEPSEEK_API_KEY is required for judgment")
    protocol = "openai" if direct else api_protocol()
    base_url = direct.url if direct else (
        os.environ.get("JUDGE_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    if direct and (model != direct.model or _OUTPUT_TOKEN_BUDGET.get() not in (None, direct.budget)):
        raise ValueError("Direct judge model and output budget are frozen")
    token_capacity = supports_minimax_token_capacity(model, protocol=protocol, base_url=base_url)
    use_curl = not direct and os.environ.get("JUDGE_USE_CURL") == "1"
    full_prompt = (static_prefix + prompt) if static_prefix else prompt
    content = ([{"type": "text", "text": static_prefix}, {"type": "text", "text": prompt}]
               if static_prefix else [{"type": "text", "text": prompt}])
    images = []
    img_transport = image_transport_parameters()
    max_width = int(img_transport.get("image_max_width") or 0)
    reencode = bool(img_transport.get("image_jpeg_reencode", False))
    jpeg_quality = int(img_transport.get("image_jpeg_quality") or 85)
    for index, path in enumerate(image_paths):
        path = Path(path).resolve()
        raw = path.read_bytes()
        if token_capacity and len(raw) > MINIMAX_MAX_IMAGE_BYTES:
            raise _CapacityExceeded("An original image exceeds the 10MB provider transport limit")
        wire, mime, resize_meta = _encode_image_for_transport(
            raw, path, max_width, reencode=reencode, jpeg_quality=jpeg_quality)
        raw_sha = hashlib.sha256(raw).hexdigest()
        wire_sha = hashlib.sha256(wire).hexdigest()
        img_meta = {"index": index, "path": str(path), "name": path.name,
                    "mime": mime, "sha256": raw_sha, **resize_meta}
        if wire_sha != raw_sha:
            img_meta["transport_sha256"] = wire_sha
        images.append(img_meta)
        encoded = base64.b64encode(wire).decode("ascii")
        content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": encoded}}
                       if protocol == "anthropic" else
                       {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + encoded}})
    parameters = (direct.identity["request_parameters"] if direct
                  else generation_request_parameters(model, effort_override=effort_override))
    streaming = bool(parameters.get("stream")) and not use_curl
    prompt_cache_enabled = (
        protocol == "anthropic"
        and os.environ.get("ARENA_JUDGE_PROMPT_CACHE", "").strip().lower() in {"1", "true", "yes", "on"}
    )
    if protocol == "anthropic":
        if prompt_cache_enabled and static_prefix and len(static_prefix) >= 2048:
            system_payload: object = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
            content[0] = {"type": "text", "text": static_prefix, "cache_control": {"type": "ephemeral"}}
        elif prompt_cache_enabled and len(full_prompt) >= 4096:
            system_payload = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
            content[0] = {"type": "text", "text": content[0]["text"], "cache_control": {"type": "ephemeral"}}
        else:
            system_payload = SYSTEM_PROMPT
        payload = {"model": model, "system": system_payload,
                   "messages": [{"role": "user", "content": content}], **parameters}
    else:
        payload = {"model": model,
                   "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
                   **parameters}
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if token_capacity and len(body) > MINIMAX_MAX_BODY_BYTES:
        raise _CapacityExceeded("Complete request exceeds the 64MB provider transport limit")
    invocation_id = uuid4().hex
    invocation = work / "invocations" / invocation_id
    invocation.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    started_monotonic = time.monotonic()
    transport = terra_judge.TRANSPORT if direct else os.environ.get("JUDGE_TRANSPORT") or (
        "anthropic-messages" if protocol == "anthropic" else
        "stepfun-openai-chat" if "stepfun" in base_url else TRANSPORT)
    if use_curl:
        transport += "-hard-timeout"
    process = {"schema": "judge-invocation/v1", "invocation_id": invocation_id, "name": name,
               "invocation": str(invocation.relative_to(work)), "transport": transport, "model": model,
               "endpoint_sha256": hashlib.sha256(base_url.encode()).hexdigest(),
               "reasoning_effort": ("disabled" if payload.get("thinking") == {"type": "disabled"}
                                      else payload["output_config"]["effort"] if protocol == "anthropic"
                                      else payload.get("reasoning_effort", "not_applicable")),
               "temperature": payload.get("temperature"),
               "max_output_tokens": payload[terra_judge.output_token_field(model) if direct else "max_tokens"],
               "request_parameters": generation_parameters(payload, source="api_request"),
               "status": "running", "started_at": started,
               "request_bytes": len(body),
               "request_sha256": hashlib.sha256(body).hexdigest(),
               "prompt_sha256": hashlib.sha256(full_prompt.encode()).hexdigest(), "images": images}
    if img_transport:
        process["image_transport"] = img_transport
    if protocol == "anthropic" or direct:
        process["api_protocol"] = protocol

    def save_json(suffix, value):
        _write(invocation / f"{suffix}.json", value)
        _write(work / f"{name}-{suffix}.json", value)  # Compatibility alias, never used for accepted provenance.

    def save_raw(suffix, raw):
        atomic_write_bytes(invocation / suffix, raw)
        atomic_write_bytes(work / f"{name}-{suffix}", raw)

    def retain_response(raw, status=None, headers=None):
        raw = _without_api_key(raw, api_key, process, anthropic=protocol == "anthropic")
        safe_headers = _safe_headers(headers, api_key)
        if direct and (process.get("response_redaction") or safe_headers != _safe_headers(headers)):
            raise JudgeUnmeasurable("auth", "Provider echoed a credential; response not retained")
        save_raw("response-wire.bin", raw)
        process.update(response_sha256=hashlib.sha256(raw).hexdigest(), http_status=status,
                       response_headers=safe_headers)
        save_json("process", process)
        return raw

    def failed(error, status="failed"):
        if isinstance(error, JudgeUnmeasurable):
            process.update(error_kind=error.kind, retryable=error.retryable)
        process.update(status=status, finished_at=datetime.now(timezone.utc).isoformat(),
                       duration_seconds=time.monotonic() - started_monotonic,
                       error=_safe_transport_text(
                           f"{type(error).__name__}: {error}", api_key, request.full_url))
        save_json("process", process)

    atomic_write_bytes(invocation / "request.json", body)
    atomic_write_bytes(invocation / "prompt.txt", full_prompt.encode())
    save_json("process", process)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if streaming:
        headers["Accept"] = "text/event-stream"
    request = urllib.request.Request(_request_url(base_url, protocol), data=body, headers=headers, method="POST")
    retry_effort: str | None = None
    try:
        document = None
        if token_capacity and len(full_prompt) > 950_000:
            _check_minimax_capacity(invocation, payload, body, base_url, api_key, timeout, use_curl, process)
            save_json("process", process)
        if use_curl:
            wire = _curl_response(request.full_url, body, api_key, timeout)
            _retain_transport_diagnostics(process, wire)
            raw_response = retain_response(wire, getattr(wire, "status", 200), getattr(wire, "headers", {}))
            if getattr(wire, "stderr", b""):
                save_raw("transport-stderr.txt", wire.stderr)
        else:
            opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open
                      if direct else urllib.request.urlopen)
            with opener(request, timeout=timeout) as response:
                response_headers = getattr(response, "headers", {})
                if streaming:
                    try:
                        if _safe_headers(response_headers).get("content-type", "").split(";")[0].strip().lower() != "text/event-stream":
                            raise ValueError("not an SSE response")
                        wire = _read_openai_stream(response, timeout)
                        document = (anthropic_stream_envelope(wire) if protocol == "anthropic"
                                    else openai_stream_envelope(wire))
                    except (ValueError, http.client.HTTPException) as error:
                        # Do not persist incomplete streams: a credential can span multiple deltas.
                        raise JudgeUnmeasurable("service", "Judge 2xx response is not a complete SSE stream") from error
                    if api_key:
                        # Scan the entire reconstructed envelope JSON (covering cross-block text,
                        # thinking, model, usage, error, and any other string fields) plus raw wire.
                        envelope_json = json.dumps(document, ensure_ascii=False)
                        raw_text = wire.decode("utf-8", errors="replace")
                        if (
                            _redact_key(envelope_json, api_key) != envelope_json
                            or _redact_key(raw_text, api_key) != raw_text
                        ):
                            raise JudgeUnmeasurable("auth", "Provider echoed a credential; response not retained")
                else:
                    wire = response.read()
                raw_response = retain_response(wire, getattr(response, "status", 200), response_headers)
        if document is None:
            try:
                document = json.loads(raw_response)
            except (ValueError, UnicodeDecodeError) as error:
                raise JudgeUnmeasurable("service", "Judge 2xx response is not JSON") from error
        save_json("api-response", document)
        if not isinstance(document, dict):
            raise JudgeUnmeasurable("service", "Judge 2xx response is not a JSON object")
        actual_model = _reported_model(document)
        process.update(actual_model=actual_model, usage=document.get("usage"))
        save_json("process", process)
        if document.get("error"):
            # Some gateways return provider errors with HTTP 200; that is not a model mismatch.
            raise _http_failure(process["http_status"], process["response_headers"], raw_response,
                                process, api_key=api_key, url=request.full_url)
        if actual_model is None:
            raise JudgeUnmeasurable("service", "Judge 2xx response has no valid model ID")
        if actual_model != model:
            raise JudgeUnmeasurable("model_mismatch", f"Judge returned model {actual_model!r}, expected {model!r}")
        # A malformed provider envelope is a transport failure, not the model's answer.
        if protocol == "anthropic":
            try:
                answer = anthropic_response_text(document)
            except ValueError as error:
                raise JudgeUnmeasurable("service", f"Judge 2xx envelope is malformed: {error}") from error
            finish_reason = document.get("stop_reason")
        else:
            choices = document.get("choices")
            if not (isinstance(choices, list) and choices and isinstance(choices[0], dict)
                    and isinstance(choices[0].get("message"), dict)):
                raise JudgeUnmeasurable("service", "Judge 2xx envelope has no choice message")
            choice = choices[0]
            answer = choice["message"].get("content")
            finish_reason = choice.get("finish_reason")
        if isinstance(answer, str):
            save_raw("raw-response.txt", answer.encode())
            process["answer_sha256"] = hashlib.sha256(answer.encode()).hexdigest()
        if finish_reason == ("max_tokens" if protocol == "anthropic" else "length"):
            # Reasoning models (e.g. step-5-preview at 64k cap) can burn ~63k tokens on thinking
            # and leave 0 tokens for JSON. For non-direct external API judges, step down reasoning
            # effort by one tier once instead of immediately failing the whole attempt as truncated.
            # Never implicitly step down judgment slots: scene_harness enforces identical
            # judge_identity across independent consensus slots, so mixing efforts aborts the run.
            # Never implicitly step down judgment slots (including lean visual/audit judge calls):
            # independent consensus slots must share identical judge_identity/reasoning_effort.
            is_judgment_call = (
                name == "judgment"
                or name.startswith("judgment-")
                or name.startswith("lean-judge-")
            )
            allow_stepdown = (
                not is_judgment_call
                and direct is None
                and effort_override is None
                and _OUTPUT_TOKEN_BUDGET.get() is None
                and reasoning_model(model)
                and os.environ.get("ARENA_TRUNCATION_EFFORT_STEPDOWN", "true").strip().lower()
                not in {"0", "false", "no", "off"}
            )
            next_effort = (
                stepdown_reasoning_effort(process.get("reasoning_effort"))
                if allow_stepdown else None
            )
            if next_effort is not None:
                trunc_err = JudgeUnmeasurable(
                    "truncated",
                    f"Judge output reached its token limit; retrying with reasoning_effort={next_effort}",
                )
                failed(trunc_err)
                retry_effort = next_effort
            else:
                raise JudgeUnmeasurable("truncated", "Judge output reached its token limit")
        if retry_effort is None:
            if not isinstance(answer, str):
                raise ValueError("DeepSeek response content must be text")
            if not answer.strip():
                raise ValueError(f"Judge returned empty JSON content; finish_reason={finish_reason!r}")
            parsed, envelope = parse_model_object(answer)
            if envelope is not None:
                save_json("parse-envelope", envelope)
            save_json("parsed", parsed)
            process.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat(),
                           duration_seconds=time.monotonic() - started_monotonic,
                           parsed_sha256=object_sha256(parsed))
            save_json("process", process)
            return InvocationResult(parsed, invocation.relative_to(work))
    except urllib.error.HTTPError as error:
        _retain_transport_diagnostics(process, error)
        if getattr(error, "stderr", b""):
            save_raw("transport-stderr.txt", error.stderr)
        try:
            raw = retain_response(error.read(), error.code, error.headers)
        except JudgeUnmeasurable as unsafe:
            failed(unsafe)
            raise unsafe from None
        try:
            document = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            document = None
        if isinstance(document, dict):
            save_json("api-response", document)
            # Error envelopes can still report consumed tokens and the actual model.
            # Preserve only provider fields; absent usage is unknown, never zero.
            if "model" in document:
                process["actual_model"] = _reported_model(document)
            if "usage" in document:
                process["usage"] = document["usage"]
        failure = _http_failure(error.code, error.headers, raw, process,
                                api_key=api_key, url=request.full_url)
        failed(error)
        # Writers own the bounded attempt budget. Retain this as a failed HTTP
        # invocation, then back off before the caller can retry the same slot.
        # duration_seconds ends with finished_at; this separate wait is excluded.
        if process.get("retry_delay_seconds", 0) and not process.get("rate_limit_wait_managed_by"):
            time.sleep(process["retry_delay_seconds"])
        raise failure from error
    except _TransportFailure as error:
        _retain_transport_diagnostics(process, error)
        retain_response(error.raw, headers=error.headers)
        save_raw("transport-stderr.txt", error.stderr)
        failed(error)
        raise
    except (urllib.error.URLError, TimeoutError) as error:
        failed(error)
        detail = _safe_transport_text(str(error), api_key, request.full_url)
        raise JudgeUnmeasurable("service", f"Judge transport failed: {detail}") from error
    except BaseException as error:
        partial = getattr(error, "partial", None)
        if isinstance(partial, bytes):
            try:
                retain_response(partial)
            except JudgeUnmeasurable as unsafe:
                failed(unsafe)
                raise unsafe from None
        failed(error, "cancelled" if not isinstance(error, Exception) else "failed")
        raise
    if retry_effort is not None:
        return invoke_deepseek_json(
            work, prompt, name, model, timeout, image_paths,
            direct=direct, effort_override=retry_effort, static_prefix=static_prefix,
        )
