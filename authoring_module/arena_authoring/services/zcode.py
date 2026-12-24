"""Persistent ZCode Protocol sessions for authoring lanes.

One arena-owned ``zcode app-server`` process multiplexes every lane.  Each
lane keeps one persisted ZCode session across rounds, so ZCode owns the real
conversation history and performs its normal context compaction.  Different
lanes may run concurrently; a per-lane lock keeps the rounds within one
conversation strictly serial.

ZCode Desktop and its bundled headless runtime do not currently share a live
model catalog.  The bridge therefore reads the selected Desktop provider once,
passes its key to the child through a private environment variable, and sends
only an environment reference in the protocol ``runtimeModel`` object.  The
key is never written to an arena log or protocol trace.
"""

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import signal
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from arena_authoring.config import settings
from arena_authoring.services import browser_validation

log = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 0.5
PROTOCOL_TIMEOUT_SECONDS = 60.0
PROTOCOL_LINE_LIMIT_BYTES = 32 * 1024 * 1024
EVENT_LIMIT = 20000
TRACE_TEXT_CAP = 800
RUNTIME_API_KEY_ENV = "ARENA_ZCODE_RUNTIME_API_KEY"
DEFAULT_CONFIG_PATH = Path("~/.zcode/cli/config.json")
RETRYABLE_TURN_REASONS = frozenset({
    "model_network_error",
    "model_rate_limited",
    "model_request_timeout",
    "model_server_error",
    "network_error",
    "provider_overloaded",
    "rate_limited",
    "server_error",
    "timeout",
    # Node/undici provider failures are surfaced verbatim by the ZCode
    # app-server.  Normalize these as transient so Arena can use its one
    # bounded continuation instead of marking the lane permanently failed.
    "und_err_headers_timeout",
    "und_err_body_timeout",
    "stream_idle_timeout",
})
RATE_LIMIT_REASONS = frozenset({
    "model_rate_limited",
    "rate_limited",
    "rate_limit",
    "too_many_requests",
})
DEFAULT_ZCODE_TOOL_TIMEOUT_SECONDS = 900
DEFAULT_ZCODE_TURN_HARD_CAP_SECONDS = 14400
# ``TaskOutput`` waits on an agent-owned background process.  The official
# app-server does not project its eventual completion as a ``tool.updated``
# result, so the generic tool watchdog would mistake a healthy 10-minute wait
# for a stuck call.  The turn inactivity/hard-cap watchdogs still bound it.
WATCHDOG_EXEMPT_TOOL_NAMES = frozenset({"TaskOutput"})

# These are provider retry/status notifications, not assistant output.  They
# can arrive every few seconds during a healthy native retry and must not keep
# an otherwise idle Arena watchdog alive forever.
NON_PROGRESS_EVENT_TYPES = frozenset({
    "model.retry.scheduled",
    "model.retry.delay.resolved",
    "model.network.retry_scheduled",
    "model.request.failed",
    "model.network.failed",
    "model.sdk.stream.failed",
    "model.stream_attempt_cleanup.failed",
    # These are lifecycle/setup markers.  They prove that the app-server
    # started, but not that the turn has reached the model or a real tool.
    "turn.started",
    "mcp.tools.registered",
    "mcp.startup.completed",
})


def _event_starts_model_or_tool_progress(event: dict) -> bool:
    """Return whether a turn has reached a model request or real tool.

    Retry/failure notifications intentionally count as a *startup signal*:
    they prove a model request was attempted, so a temporary 429 storm is not
    mistaken for the pre-model hang that the startup watchdog is meant to
    catch.  They do not count as ordinary watchdog progress via
    ``_event_makes_progress``.
    """
    event_type = str(event.get("type") or "")
    if event_type in {"turn.started", "mcp.tools.registered", "mcp.startup.completed"}:
        return False
    return event_type.startswith("model.") or event_type.startswith("tool.") or event_type == "mcp.tool.call"


def _event_makes_progress(event: dict) -> bool:
    event_type = str(event.get("type") or "")
    # Usage/telemetry writes are best-effort bookkeeping inside the official
    # app-server.  In particular, ``usage.tool.write.failed`` can be emitted
    # repeatedly after its SQLite handle is closed.  It is not assistant or
    # tool activity and must never keep an Arena watchdog alive.
    if event_type.startswith("usage."):
        return False
    if event_type in NON_PROGRESS_EVENT_TYPES:
        return False
    if event_type.startswith("model.retry") or event_type.endswith("retry_scheduled"):
        return False
    return True


class ZcodeError(RuntimeError):
    """One stable arena-facing ZCode configuration or protocol failure."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ZcodeTurn:
    text: str
    reason: str
    session_id: str
    final_seq: int
    trace: tuple[dict, ...]
    token_count: int = 0
    history_round_count: int | None = None
    context_used: int | None = None
    context_window: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    error_status: int | None = None
    provider_retry_after_ms: float | None = None

    @property
    def succeeded(self) -> bool:
        return self.reason == "success"

    @property
    def retryable(self) -> bool:
        reason = self.reason.strip().lower().replace("-", "_")
        code = (self.error_code or "").strip().lower().replace("-", "_")
        if self.rate_limited:
            return True
        return reason in RETRYABLE_TURN_REASONS or code in RETRYABLE_TURN_REASONS

    @property
    def rate_limited(self) -> bool:
        """Recognize provider 429s even when ZCode wraps them generically."""
        reason = self.reason.strip().lower().replace("-", "_")
        code = (self.error_code or "").strip().lower().replace("-", "_")
        if self.error_status == 429 or reason in RATE_LIMIT_REASONS or code in RATE_LIMIT_REASONS:
            return True
        haystack = f"{self.error_code or ''} {self.error_message or ''}"
        return bool(re.search(r"(?<!\d)429(?!\d)|rate[\s_-]*limit|too[\s_-]*many[\s_-]*requests", haystack, re.IGNORECASE))

    @property
    def retry_after_seconds(self) -> float | None:
        if self.provider_retry_after_ms is None or self.provider_retry_after_ms <= 0:
            return None
        return self.provider_retry_after_ms / 1000.0


@dataclass(frozen=True, slots=True)
class _RuntimeConfiguration:
    runtime_model: dict
    api_key: str
    signature: str


def _config_path(environment: dict[str, str]) -> Path:
    configured = environment.get("ARENA_ZCODE_CONFIG") or os.environ.get("ARENA_ZCODE_CONFIG")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_CONFIG_PATH.expanduser().resolve()


def _positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _optional_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _optional_float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _failure_details(payload: dict) -> tuple[str, str, int | None, float | None]:
    """Normalize ZCode/provider error fields without losing raw trace data."""
    error = payload.get("error") if isinstance(payload.get("error"), dict) else {}
    code = str(error.get("code") or payload.get("code") or "failed")
    message = str(error.get("message") or payload.get("message") or "")
    status = _optional_int(
        error.get("status", error.get("statusCode", error.get("httpStatus", payload.get("status"))))
    )
    retry_after_ms = _optional_float(
        error.get(
            "providerRetryAfterMs",
            error.get("retryAfterMs", error.get("retry_after_ms", payload.get("providerRetryAfterMs"))),
        )
    )
    # Some OpenAI-compatible clients expose Retry-After in seconds rather
    # than milliseconds.  Keep the protocol's canonical field in ms.
    if retry_after_ms is None:
        retry_after = _optional_float(error.get("retryAfter", payload.get("retryAfter")))
        if retry_after is not None and retry_after > 0:
            retry_after_ms = retry_after * 1000.0
    return code, message, status, retry_after_ms


def _normalized_failure_reason(code: str, message: str, status: int | None) -> str:
    code_normalized = code.strip().lower().replace("-", "_")
    if status == 429 or code_normalized in RATE_LIMIT_REASONS or re.search(
        r"(?<!\d)429(?!\d)|rate[\s_-]*limit|too[\s_-]*many[\s_-]*requests",
        f"{code} {message}",
        re.IGNORECASE,
    ):
        return "model_rate_limited"
    return code


def _runtime_configuration(
    provider_key: str,
    model_id: str,
    environment: dict[str, str] | None = None,
) -> _RuntimeConfiguration:
    """Build a secret-free runtimeModel plus the child-only API key."""
    source_environment = environment or {}
    provider_key = source_environment.get("ARENA_ZCODE_PROVIDER", provider_key)
    path = _config_path(source_environment)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ZcodeError("zcode_config_missing", f"ZCode provider config not found: {path}") from error
    except (OSError, ValueError) as error:
        raise ZcodeError("zcode_config_invalid", f"Cannot read ZCode provider config: {path}") from error
    providers = payload.get("provider") if isinstance(payload, dict) else None
    provider = providers.get(provider_key) if isinstance(providers, dict) else None
    if not isinstance(provider, dict):
        raise ZcodeError("zcode_provider_missing", f"ZCode provider {provider_key!r} is not configured")
    options = provider.get("options") if isinstance(provider.get("options"), dict) else {}
    models = provider.get("models") if isinstance(provider.get("models"), dict) else {}
    model = models.get(model_id)
    if not isinstance(model, dict):
        raise ZcodeError("zcode_model_missing", f"ZCode provider {provider_key!r} has no model {model_id!r}")
    api_key = (
        source_environment.get("ZCODE_BENCH_API_KEY")
        or source_environment.get("ZCODE_API_KEY")
        or options.get("apiKey")
    )
    if not isinstance(api_key, str) or not api_key:
        raise ZcodeError("authentication_required", f"ZCode provider {provider_key!r} has no API key")
    base_url = options.get("baseURL")
    kind = provider.get("kind")
    if kind not in {"anthropic", "openai", "openai-compatible"} or not isinstance(base_url, str) or not base_url:
        raise ZcodeError("zcode_provider_invalid", f"ZCode provider {provider_key!r} is not headless-compatible")

    limits = model.get("limit") if isinstance(model.get("limit"), dict) else {}
    model_entry: dict[str, object] = {
        "modelId": model_id,
        "label": model.get("name") if isinstance(model.get("name"), str) else model_id,
        "supportsTools": True,
    }
    context_window = _positive_int(limits.get("context"))
    max_output_tokens = _positive_int(limits.get("output"))
    if context_window is not None:
        model_entry["contextWindow"] = context_window
    if max_output_tokens is not None:
        model_entry["maxOutputTokens"] = max_output_tokens

    provider_id = f"arena-zcode-{hashlib.sha256(provider_key.encode('utf-8')).hexdigest()[:12]}"
    model_ref = {"providerId": provider_id, "modelId": model_id}
    protocol_provider: dict[str, object] = {
        "providerId": provider_id,
        "kind": kind,
        "label": provider.get("name") if isinstance(provider.get("name"), str) else provider_key,
        "source": "ephemeral",
        "baseURL": base_url,
        "apiKey": {"source": "env", "name": RUNTIME_API_KEY_ENV},
        "apiKeyRequired": True,
        "models": [model_entry],
    }
    if kind == "anthropic":
        protocol_provider["apiFormat"] = "anthropic-messages"
    elif kind in {"openai", "openai-compatible"}:
        protocol_provider["apiFormat"] = "openai-chat-completions"
    public_fingerprint = json.dumps(
        {"provider": protocol_provider, "model": model_ref},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    revision = hashlib.sha256(public_fingerprint.encode("utf-8")).hexdigest()
    runtime_model = {
        "revision": revision,
        "generatedAt": int(time.time() * 1000),
        "model": model_ref,
        "provider": protocol_provider,
    }
    signature = hashlib.sha256(
        (revision + "\0" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()).encode("utf-8")
    ).hexdigest()
    return _RuntimeConfiguration(runtime_model, api_key, signature)


def validate_configuration(provider_key: str, model_id: str, environment: dict[str, str] | None = None) -> None:
    """Validate Desktop provider material without starting ZCode or exposing its key."""
    _runtime_configuration(provider_key, model_id, environment)


def _resolved_binary(binary: str, environment: dict[str, str]) -> str:
    candidate = Path(binary).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    resolved = shutil.which(binary, path=environment.get("PATH"))
    if resolved is None:
        raise ZcodeError("zcode_binary_missing", f"ZCode CLI {binary!r} was not found")
    return resolved


def _render_browser_executable() -> str:
    """Kept for call sites and tests that predate the shared module."""
    try:
        return browser_validation.render_browser_executable()
    except browser_validation.CheckpointValidationError as error:
        raise ZcodeError(error.code, str(error)) from error


def _workspace(path: Path) -> dict[str, str]:
    resolved = str(path.resolve())
    return {"workspacePath": resolved, "workspaceKey": resolved}


def _clip(value: object, cap: int = TRACE_TEXT_CAP) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = str(value)
    return text if len(text) <= cap else text[:cap] + "…"


def normalize_trace_event(event: dict, *, text_cap: int = TRACE_TEXT_CAP) -> dict | None:
    """Project one raw protocol event into a bounded, durable arena trace row."""
    event_type = event.get("type")
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    base = {
        "seq": event.get("seq"),
        "event": event_type,
        "turn_id": event.get("turnId"),
    }
    if event_type == "tool.updated":
        row = {
            **base,
            "kind": payload.get("kind"),
            "tool_call_id": payload.get("toolCallId"),
            "name": payload.get("toolName"),
        }
        for key in ("input", "result", "error", "stdoutTail", "stderrTail"):
            if key in payload:
                row[key] = _clip(payload[key], text_cap)
        return row
    if event_type in {"turn.started", "turn.completed", "turn.failed"}:
        row = {**base, "input_id": payload.get("inputId")}
        for key in ("resultType", "tokenCount", "toolCallCount", "historyRoundCount", "duration", "usage", "error"):
            if key in payload:
                row[key] = payload[key] if key not in {"usage", "error"} else _clip(payload[key], text_cap)
        return row
    if event_type in {"part.started", "part.upserted"}:
        part = payload.get("part") if isinstance(payload.get("part"), dict) else {}
        if part.get("type") == "timeline" and part.get("timelineType") == "context_compaction":
            return {
                **base,
                "event": "context_compaction",
                "trigger": part.get("trigger"),
                "phase": part.get("phase"),
                "pre_tokens": part.get("preCompactTokenCount"),
                "post_tokens": part.get("postCompactTokenCount"),
                "boundary_id": part.get("boundaryId"),
            }
    if event_type == "checkpoint.created":
        return base
    return None


async def validate_rendered_checkpoint(
    checkpoint_root: Path,
    entry_path: str,
    evidence_directory: Path,
    attempt_id: str,
) -> dict:
    """Validate a ZCode checkpoint, surfacing failures as ``ZcodeError``.

    ``authoring_execution`` catches ``ZcodeError`` around this call, so the
    shared validator's error type is translated rather than leaked.
    """
    try:
        return await browser_validation.validate_rendered_checkpoint(
            checkpoint_root, entry_path, evidence_directory, attempt_id,
        )
    except browser_validation.CheckpointValidationError as error:
        raise ZcodeError(error.code, str(error)) from error


class ZcodeClient:
    """Concurrent request multiplexer for one ZCode Protocol stdio process."""

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        runtime_model: dict,
        redactions: tuple[str, ...],
    ):
        self._process = process
        # ``start_new_session=True`` makes the app-server the leader of an
        # arena-owned process group.  ZCode may spawn MCP servers and tool
        # helpers below it; closing only the direct child is insufficient.
        self._process_group_id = (
            process.pid if os.name != "nt" and isinstance(getattr(process, "pid", None), int) else None
        )
        self._runtime_model = runtime_model
        self._redactions = redactions
        self._pending: dict[str, asyncio.Future] = {}
        self._write_lock = asyncio.Lock()
        self._lane_locks: dict[str, asyncio.Lock] = {}
        self._active_sessions: set[str] = set()
        self._prepared_workspaces: set[str] = set()
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    @classmethod
    async def start(
        cls,
        binary: str,
        runtime: _RuntimeConfiguration,
        environment: dict[str, str],
    ) -> "ZcodeClient":
        child_environment = {
            name: os.environ[name]
            for name in (
                "PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP",
                "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
                "NODE_EXTRA_CA_CERTS", "NODE_USE_ENV_PROXY", "SSL_CERT_FILE",
                # Model-request 429 retry tuning; the app-server reads these at
                # startup, so they must survive the env allowlist.
                "ZCODE_MODEL_RETRY_MAX_RETRIES", "ZCODE_MODEL_RETRY_BASE_DELAY_MS",
                "ZCODE_MODEL_RETRY_BACKOFF_FACTOR", "ZCODE_MODEL_RETRY_MAX_DELAY_MS",
            )
            if name in os.environ
        }
        child_environment.update(environment)
        child_environment[RUNTIME_API_KEY_ENV] = runtime.api_key
        # Match the official ZCode runtime default of ten provider retries;
        # Arena still owns one bounded same-session continuation. Explicit
        # environment variables win, so operators can override this for a
        # controlled canary without changing the bridge.
        child_environment.setdefault("ZCODE_MODEL_RETRY_MAX_RETRIES", "10")
        child_environment.setdefault("ZCODE_MODEL_RETRY_BASE_DELAY_MS", "5000")
        child_environment.setdefault("ZCODE_MODEL_RETRY_BACKOFF_FACTOR", "1")
        child_environment.setdefault("ZCODE_MODEL_RETRY_MAX_DELAY_MS", "5000")
        resolved = _resolved_binary(binary, child_environment)
        try:
            spawn_kwargs = {
                "stdin": asyncio.subprocess.PIPE,
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
                "env": child_environment,
                "limit": PROTOCOL_LINE_LIMIT_BYTES,
            }
            if os.name != "nt":
                spawn_kwargs["start_new_session"] = True
            process = await asyncio.create_subprocess_exec(
                resolved,
                "app-server",
                **spawn_kwargs,
            )
        except OSError as error:
            raise ZcodeError("service_spawn_failed", f"Cannot start ZCode app-server: {error}") from error
        return cls(process, runtime.runtime_model, (runtime.api_key,))

    @property
    def alive(self) -> bool:
        return self._process.returncode is None and not self._reader_task.done()

    async def _read_stdout(self) -> None:
        assert self._process.stdout is not None
        failure: ZcodeError | None = None
        try:
            while True:
                line = await self._process.stdout.readline()
                if not line:
                    failure = ZcodeError("service_unreachable", "ZCode app-server closed stdout")
                    return
                try:
                    message = json.loads(line)
                except (UnicodeDecodeError, ValueError):
                    continue
                request_id = str(message.get("id")) if isinstance(message, dict) and "id" in message else None
                future = self._pending.pop(request_id, None) if request_id is not None else None
                if future is None and request_id is not None and isinstance(message.get("method"), str):
                    await self._answer_host_request(request_id, message["method"])
                    continue
                if future is None or future.done():
                    continue
                error = message.get("error")
                if isinstance(error, dict):
                    code = "session_unavailable" if error.get("code") == -32004 else "zcode_protocol"
                    future.set_exception(ZcodeError(code, str(error.get("message", code))))
                else:
                    future.set_result(message.get("result"))
        except ValueError as error:
            failure = ZcodeError(
                "service_protocol_line_limit",
                f"ZCode app-server emitted an oversized protocol line: {error}",
            )
        finally:
            failure = failure or ZcodeError("service_unreachable", "ZCode app-server reader stopped")
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(failure)
            self._pending.clear()

    async def _answer_host_request(self, request_id: str, method: str) -> None:
        """Answer the small non-interactive host surface required by app-server."""
        if method == "session/requestRuntimePreferences":
            response = {
                "id": request_id,
                "result": {
                    "nativeSearchEnhancementsEnabled": True,
                    "memoryEnabled": False,
                    "askUserQuestionAutoResolutionEnabled": True,
                    "modelContextBudgetStrategy": "preflight-v1",
                },
            }
        elif method == "interaction/requestPermission":
            response = {
                "id": request_id,
                "result": {"decision": "deny", "reason": "batch runner is non-interactive"},
            }
        elif method == "interaction/requestUserInput":
            response = {
                "id": request_id,
                "result": {"action": "cancel", "reason": "batch runner is non-interactive"},
            }
        elif method == "interaction/requestProviderRuntimeHeaders":
            response = {"id": request_id, "result": {"headersApplied": False}}
        else:
            response = {
                "id": request_id,
                "error": {"code": -32601, "message": f"Unsupported host method: {method}"},
            }
        if self._process.stdin is None:
            return
        body = json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        async with self._write_lock:
            self._process.stdin.write(body)
            await self._process.stdin.drain()

    async def _drain_stderr(self) -> None:
        assert self._process.stderr is not None
        with contextlib.suppress(asyncio.CancelledError):
            while True:
                line = await self._process.stderr.readline()
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").rstrip()
                for value in self._redactions:
                    text = text.replace(value, "[redacted]")
                if text:
                    log.debug("zcode app-server: %s", text[:1000])

    async def request(self, method: str, params: dict, *, timeout: float = PROTOCOL_TIMEOUT_SECONDS) -> object:
        if not self.alive or self._process.stdin is None:
            raise ZcodeError("service_unreachable", "ZCode app-server is not running")
        request_id = str(uuid.uuid4())
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        body = json.dumps(
            {"id": request_id, "method": method, "params": params},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8") + b"\n"
        try:
            async with self._write_lock:
                self._process.stdin.write(body)
                await self._process.stdin.drain()
            return await asyncio.wait_for(future, timeout=timeout)
        except TimeoutError as error:
            raise ZcodeError("zcode_protocol_timeout", f"ZCode method {method} timed out") from error
        except (BrokenPipeError, ConnectionError, OSError) as error:
            raise ZcodeError("service_unreachable", f"ZCode method {method} failed: {error}") from error
        finally:
            self._pending.pop(request_id, None)

    async def _prepare_workspace(self, workspace: Path) -> dict[str, str]:
        identity = _workspace(workspace)
        if identity["workspaceKey"] not in self._prepared_workspaces:
            await self.request("workspace/updateInteractionPreferences", {
                "workspace": identity,
                "preferences": {"askUserQuestionAutoResolutionEnabled": True},
            })
            self._prepared_workspaces.add(identity["workspaceKey"])
        return identity

    def _state_path(self, state_directory: Path) -> Path:
        return state_directory.resolve() / "zcode-session.json"

    def _saved_session(self, lane_id: str, workspace: Path, state_directory: Path) -> str | None:
        path = self._state_path(state_directory)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        model_ref = self._runtime_model["model"]
        if (
            state.get("lane_id") != lane_id
            or state.get("workspace") != str(workspace.resolve())
            or state.get("provider_id") != model_ref["providerId"]
            or state.get("model_id") != model_ref["modelId"]
        ):
            return None
        session_id = state.get("session_id")
        return session_id if isinstance(session_id, str) and session_id.startswith("sess_") else None

    def _save_session(self, lane_id: str, session_id: str, workspace: Path, state_directory: Path) -> None:
        state_directory = state_directory.resolve()
        state_directory.mkdir(parents=True, exist_ok=True)
        if state_directory.is_symlink():
            raise ZcodeError("workspace_invalid", "ZCode state directory may not be a symlink")
        path = self._state_path(state_directory)
        model_ref = self._runtime_model["model"]
        state = {
            "version": 1,
            "lane_id": lane_id,
            "session_id": session_id,
            "workspace": str(workspace.resolve()),
            "provider_id": model_ref["providerId"],
            "model_id": model_ref["modelId"],
        }
        temporary = state_directory / f".zcode-session-{os.getpid()}-{uuid.uuid4().hex}.tmp"
        try:
            temporary.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
            os.replace(temporary, path)
        except OSError as error:
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise ZcodeError("workspace_invalid", f"Cannot persist ZCode session state: {error}") from error

    async def ensure_session(
        self,
        lane_id: str,
        workspace: Path,
        state_directory: Path,
    ) -> str:
        identity = await self._prepare_workspace(workspace)
        saved = self._saved_session(lane_id, workspace, state_directory)
        if saved in self._active_sessions:
            return saved
        if saved is not None:
            try:
                await self.request("session/resume", {
                    "sessionId": saved,
                    "workspace": identity,
                    "runtimeModel": self._runtime_model,
                })
                self._active_sessions.add(saved)
                return saved
            except ZcodeError as error:
                if error.code != "session_unavailable":
                    raise
        result = await self.request("session/create", {
            "workspace": identity,
            "mode": "yolo",
            "model": self._runtime_model["model"],
            "runtimeModel": self._runtime_model,
            "persistence": "immediate",
            "titleGenerationEnabled": False,
        })
        session = result.get("session") if isinstance(result, dict) else None
        session_id = session.get("sessionId") if isinstance(session, dict) else None
        if not isinstance(session_id, str) or not session_id.startswith("sess_"):
            raise ZcodeError("service_protocol", "ZCode session/create returned no session id")
        self._save_session(lane_id, session_id, workspace, state_directory)
        self._active_sessions.add(session_id)
        return session_id

    async def _events(self, session_id: str, after_seq: int | None = None) -> list[dict]:
        params: dict[str, object] = {"sessionId": session_id, "limit": EVENT_LIMIT}
        if after_seq is not None and after_seq >= 0:
            params["afterSeq"] = after_seq
        result = await self.request("session/events", params)
        events = result.get("events") if isinstance(result, dict) else None
        if not isinstance(events, list):
            raise ZcodeError("service_protocol", "ZCode session/events returned no event list")
        return [event for event in events if isinstance(event, dict)]

    async def _snapshot(self, session_id: str) -> dict:
        result = await self.request("session/read", {"sessionId": session_id, "messageLimit": 4})
        return result if isinstance(result, dict) else {}

    @staticmethod
    def _matches_turn(event: dict, input_id: str, turn_id: str | None) -> bool:
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        event_input = payload.get("inputId")
        event_turn = event.get("turnId")
        return event_input == input_id or (turn_id is not None and event_turn == turn_id)

    async def run_round(
        self,
        *,
        lane_id: str,
        attempt_id: str,
        workspace: Path,
        state_directory: Path,
        prompt: str,
        inactivity_seconds: float,
        hard_cap_seconds: float = DEFAULT_ZCODE_TURN_HARD_CAP_SECONDS,
        startup_inactivity_seconds: float | None = None,
    ) -> ZcodeTurn:
        lock = self._lane_locks.setdefault(lane_id, asyncio.Lock())
        async with lock:
            session_id = await self.ensure_session(lane_id, workspace, state_directory)
            input_id = f"arena-{attempt_id}"
            existing = await self._events(session_id)
            matching = [event for event in existing if self._matches_turn(event, input_id, None)]
            turn_id = next((str(event.get("turnId")) for event in matching if event.get("turnId")), None)
            if turn_id is not None:
                matching = [event for event in existing if self._matches_turn(event, input_id, turn_id)]
            terminal = next(
                (event for event in reversed(matching) if event.get("type") in {"turn.completed", "turn.failed"}),
                None,
            )
            if matching:
                since_seq = min(int(event.get("seq", 0)) for event in matching) - 1
            else:
                since_seq = max((int(event.get("seq", -1)) for event in existing), default=-1)
            cursor = max((int(event.get("seq", -1)) for event in existing), default=-1)
            trace_rows = [
                row
                for event in existing
                if int(event.get("seq", -1)) > since_seq
                if (row := normalize_trace_event(event)) is not None
            ]
            if terminal is None and not matching:
                await self.request("session/send", {
                    "sessionId": session_id,
                    "inputId": input_id,
                    "content": prompt,
                    "runtimeModel": self._runtime_model,
                })
            started = last_activity = time.monotonic()
            startup_last_activity = started
            startup_progress_seen = any(
                _event_starts_model_or_tool_progress(event) for event in matching
            )
            startup_timeout_seconds = max(
                30.0,
                float(
                    startup_inactivity_seconds
                    if startup_inactivity_seconds is not None
                    else getattr(settings, "zcode_startup_inactivity_seconds", 180)
                ),
            )
            tool_last_activity: dict[str, float] = {}
            tool_timeout_seconds = max(
                30.0,
                float(getattr(settings, "zcode_tool_timeout_seconds", DEFAULT_ZCODE_TOOL_TIMEOUT_SECONDS)),
            )
            cancel_grace_seconds = max(
                0.0,
                float(getattr(settings, "zcode_cancel_grace_seconds", 0.0)),
            )

            async def cancel_with_grace() -> bool:
                """Cancel a turn, retaining a late terminal event when possible.

                ``session/stop`` is asynchronous in the app-server.  A native
                turn can therefore publish ``turn.completed`` just after the
                local watchdog fires.  Drain that short race window before
                closing the persisted session; otherwise a valid result is
                incorrectly reported as wall_timeout/turn_hard_cap.
                """
                nonlocal cursor, terminal, turn_id
                await self.cancel(session_id)
                if cancel_grace_seconds <= 0:
                    await self.force_close_session(session_id)
                    return False
                deadline = time.monotonic() + cancel_grace_seconds
                while time.monotonic() < deadline:
                    try:
                        late_events = await self._events(session_id, cursor)
                    except ZcodeError:
                        late_events = []
                    for event in late_events:
                        cursor = max(cursor, int(event.get("seq", cursor)))
                        if event.get("type") == "turn.started" and turn_id is None:
                            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
                            if payload.get("inputId") in {None, input_id} and event.get("turnId"):
                                turn_id = str(event["turnId"])
                        row = normalize_trace_event(event)
                        if row is not None:
                            trace_rows.append(row)
                        if self._matches_turn(event, input_id, turn_id) and event.get("type") in {
                            "turn.completed", "turn.failed",
                        }:
                            terminal = event
                            return True
                    await asyncio.sleep(min(POLL_INTERVAL_SECONDS, max(0.0, deadline - time.monotonic())))
                await self.force_close_session(session_id)
                return False

            try:
                while terminal is None:
                    events = await self._events(session_id, cursor)
                    event_now = time.monotonic() if events else None
                    if events and any(_event_makes_progress(event) for event in events):
                        last_activity = event_now
                    if events and not startup_progress_seen and any(
                        _event_starts_model_or_tool_progress(event) for event in events
                    ):
                        startup_progress_seen = True
                        startup_last_activity = event_now
                    for event in events:
                        cursor = max(cursor, int(event.get("seq", cursor)))
                        if event.get("type") == "turn.started" and turn_id is None:
                            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
                            if payload.get("inputId") in {None, input_id} and event.get("turnId"):
                                turn_id = str(event["turnId"])
                        row = normalize_trace_event(event)
                        if row is not None:
                            trace_rows.append(row)
                        event_type = event.get("type")
                        tool_name = None
                        if event_type == "tool.updated":
                            event_payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
                            tool_id = event_payload.get("toolCallId")
                            tool_kind = event_payload.get("kind")
                            tool_name = event_payload.get("toolName")
                        elif event_type in {
                            "tool.call.started",
                            "tool.call.completed",
                            "tool.call.failed",
                            "tool.call.error",
                        }:
                            # The official app-server emits these lifecycle rows in
                            # addition to (and for some background tools instead of)
                            # the legacy ``tool.updated`` projection.  Treat both
                            # shapes identically so a completed TaskOutput/Bash call
                            # cannot remain in the watchdog's active-tool set.
                            event_payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
                            context = event.get("context") if isinstance(event.get("context"), dict) else {}
                            tool_id = event.get("toolCallId") or event_payload.get("toolCallId") or context.get("toolCallId")
                            tool_kind = {
                                "tool.call.started": "started",
                                "tool.call.completed": "completed",
                                "tool.call.failed": "failed",
                                "tool.call.error": "error",
                            }[event_type]
                            tool_name = event.get("toolName") or event_payload.get("toolName") or context.get("toolName")
                        else:
                            tool_id = tool_kind = None
                        if (
                            isinstance(tool_id, str)
                            and tool_kind in {"scheduled", "started", "progress"}
                            and tool_name not in WATCHDOG_EXEMPT_TOOL_NAMES
                        ):
                            # Refresh on every progress event.  The previous
                            # ``setdefault`` treated a long but active Bash
                            # call as stuck after exactly one watchdog window.
                            tool_last_activity[tool_id] = event_now if event_now is not None else time.monotonic()
                        elif isinstance(tool_id, str) and tool_kind in {"result", "failed", "error", "completed"}:
                            tool_last_activity.pop(tool_id, None)
                        if self._matches_turn(event, input_id, turn_id) and event.get("type") in {
                            "turn.completed", "turn.failed",
                        }:
                            terminal = event
                        if event.get("type") in {"permission.requested", "userInput.requested"} and self._matches_turn(event, input_id, turn_id):
                            await self.cancel(session_id)
                            await self.force_close_session(session_id)
                            raise ZcodeError("zcode_interaction_required", "ZCode requested interactive input during a batch round")
                    # Reuse the batch timestamp when events were received;
                    # besides avoiding redundant clock reads this keeps the
                    # watchdog deterministic for callers that inject a clock.
                    now = event_now if event_now is not None else time.monotonic()
                    if terminal is not None:
                        break
                    if not startup_progress_seen and now - startup_last_activity > startup_timeout_seconds:
                        if await cancel_with_grace():
                            break
                        raise ZcodeError(
                            "wall_timeout",
                            "ZCode session produced no model/tool event after MCP startup "
                            f"for {startup_timeout_seconds:.0f}s",
                        )
                    expired_tool = next(
                        (
                            tool_id
                            for tool_id, tool_last_seen in tool_last_activity.items()
                            if now - tool_last_seen > tool_timeout_seconds
                        ),
                        None,
                    )
                    if expired_tool is not None:
                        if await cancel_with_grace():
                            break
                        raise ZcodeError(
                            "wall_timeout",
                            f"ZCode tool call {expired_tool} exceeded the {tool_timeout_seconds:.0f}s hard timeout",
                        )
                    if now - last_activity > inactivity_seconds:
                        if await cancel_with_grace():
                            break
                        raise ZcodeError("wall_timeout", f"ZCode session showed no event progress for {inactivity_seconds:.0f}s")
                    if now - started > hard_cap_seconds:
                        if await cancel_with_grace():
                            break
                        raise ZcodeError("turn_hard_cap", f"ZCode turn exceeded the {hard_cap_seconds:.0f}s hard cap")
                    await asyncio.sleep(POLL_INTERVAL_SECONDS)
            except asyncio.CancelledError:
                await self.cancel(session_id)
                await self.force_close_session(session_id)
                raise

            payload = terminal.get("payload") if isinstance(terminal.get("payload"), dict) else {}
            if terminal.get("type") == "turn.completed":
                text = str(payload.get("response") or "")
                reason = str(payload.get("resultType") or "success")
                error_code = error_message = None
                error_status = provider_retry_after_ms = None
            else:
                error_code, error_message, error_status, provider_retry_after_ms = _failure_details(payload)
                text = error_message
                reason = _normalized_failure_reason(error_code, error_message, error_status)
            snapshot = await self._snapshot(session_id)
            projection = snapshot.get("projection") if isinstance(snapshot.get("projection"), dict) else {}
            return ZcodeTurn(
                text=text,
                reason=reason,
                session_id=session_id,
                final_seq=max(cursor, int(terminal.get("seq", cursor))),
                trace=tuple(row for row in trace_rows if int(row.get("seq") or -1) > since_seq),
                token_count=int(payload.get("tokenCount") or 0),
                history_round_count=(
                    int(payload["historyRoundCount"])
                    if isinstance(payload.get("historyRoundCount"), int)
                    else None
                ),
                context_used=(int(projection["contextUsed"]) if isinstance(projection.get("contextUsed"), int) else None),
                context_window=(int(projection["contextWindow"]) if isinstance(projection.get("contextWindow"), int) else None),
                error_code=error_code,
                error_message=error_message,
                error_status=error_status,
                provider_retry_after_ms=provider_retry_after_ms,
            )

    async def cancel(self, session_id: str) -> None:
        with contextlib.suppress(ZcodeError):
            await self.request("session/stop", {"sessionId": session_id})

    async def force_close_session(self, session_id: str) -> None:
        """Abort a detached legacy ``session/send`` and release its runtime.

        The compatibility ``session/stop`` method only sees the legacy
        ``activeAbortController``.  ``session/send`` is fire-and-forget in
        current ZCode builds, so that controller can already be cleared while
        the actual foreground execution is still running.  Closing the
        persisted session invokes ZCode's runtime shutdown path and prevents a
        hard-capped attempt from continuing to consume model/tool resources.
        ``expectedPersistence`` keeps the durable conversation available for a
        later ``session/resume``.
        """
        with contextlib.suppress(ZcodeError, asyncio.TimeoutError):
            await asyncio.wait_for(
                self.request(
                    "session/close",
                    {"sessionId": session_id, "expectedPersistence": "immediate"},
                ),
                timeout=5,
            )
        self._active_sessions.discard(session_id)

    async def close(self) -> None:
        # Stop persisted sessions before killing the transport.  This gives
        # ZCode/MCP a chance to cancel an in-flight tool and is bounded so a
        # broken app-server cannot delay shutdown indefinitely.
        if self._process.returncode is None and self._active_sessions:
            await asyncio.gather(
                *(
                    asyncio.wait_for(self.cancel(session_id), timeout=2)
                    for session_id in tuple(self._active_sessions)
                ),
                return_exceptions=True,
            )
        process_group_id = self._process_group_id
        if process_group_id is not None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process_group_id, sig)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # A sandboxed/externally-owned app-server can reject
                    # process-group signalling.  Cleanup must not turn that
                    # expected condition into ``runner_failed``.
                    if self._process.returncode is None:
                        with contextlib.suppress(ProcessLookupError):
                            self._process.terminate()
                    break
                if sig == signal.SIGTERM:
                    await asyncio.sleep(0.1)
        elif self._process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._process.terminate()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._process.wait(), timeout=10)
        if self._process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._process.kill()
        for task in (self._reader_task, self._stderr_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(self._reader_task, self._stderr_task, return_exceptions=True)


class _ZcodeServiceManager:
    def __init__(self) -> None:
        # A client owns asyncio tasks, futures, and locks, so it cannot be
        # shared between event loops. Parsing runs on the control loop while
        # detached rounds run on the execution loop; keep one client per loop.
        self._clients: dict[asyncio.AbstractEventLoop, tuple[ZcodeClient, tuple[str, str]]] = {}
        self._locks: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}

    def _loop_lock(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Lock]:
        loop = asyncio.get_running_loop()
        lock = self._locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[loop] = lock
        return loop, lock

    async def client(
        self,
        *,
        binary: str,
        provider_key: str,
        model_id: str,
        environment: dict[str, str],
    ) -> ZcodeClient:
        runtime = _runtime_configuration(provider_key, model_id, environment)
        signature = (binary, runtime.signature)
        loop, lock = self._loop_lock()
        async with lock:
            current = self._clients.get(loop)
            if current is not None and current[0].alive and current[1] == signature:
                return current[0]
            previous = current[0] if current is not None else None
            self._clients.pop(loop, None)
            if previous is not None:
                await previous.close()
            client = await ZcodeClient.start(binary, runtime, environment)
            self._clients[loop] = (client, signature)
            return client

    async def restart(self, client: ZcodeClient) -> None:
        loop, lock = self._loop_lock()
        async with lock:
            current = self._clients.get(loop)
            if current is not None and current[0] is client:
                self._clients.pop(loop, None)
            await client.close()

    async def shutdown(self) -> None:
        current_loop = asyncio.get_running_loop()
        entries = list(self._clients.items())
        self._clients.clear()
        self._locks.clear()
        for owner_loop, (client, _signature) in entries:
            if owner_loop is current_loop:
                await client.close()
            elif not owner_loop.is_closed():
                future = asyncio.run_coroutine_threadsafe(client.close(), owner_loop)
                await asyncio.wrap_future(future)


_manager = _ZcodeServiceManager()


async def zcode_client(
    *,
    binary: str,
    provider_key: str,
    model_id: str,
    environment: dict[str, str],
) -> ZcodeClient:
    return await _manager.client(
        binary=binary,
        provider_key=provider_key,
        model_id=model_id,
        environment=environment,
    )


async def restart_zcode_service(client: ZcodeClient) -> None:
    await _manager.restart(client)


async def shutdown_zcode_service() -> None:
    await _manager.shutdown()
