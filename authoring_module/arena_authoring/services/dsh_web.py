"""Arena-owned dsh web service and its RPC client.

The arena drives DeepSeek Harness authoring rounds through the same HTTP
surface the dsh Web UI uses: one long-lived ``dsh web`` process owns every
session, so a lane keeps one conversation across rounds (context accumulation,
agent-side compaction, preset-scoped tool catalogs) exactly as in the UI.

The service is arena-owned: it runs on a dedicated port with a dedicated
``DSH_HOME`` so arena sessions never share a process with an interactive
``dsh web``. Session ids are deterministic per lane, and sessions live in the
service's home directory, so both arena and service restarts resume the same
conversation.
"""

import asyncio
import contextlib
import json
import logging
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import httpx

from arena_authoring.config import settings
from arena_authoring.services import token_usage

log = logging.getLogger(__name__)

READINESS_TIMEOUT_SECONDS = 120.0
POLL_INTERVAL_SECONDS = 1.0
RPC_TIMEOUT_SECONDS = 60.0

# The trace row name that carries one request's real token counts.  token_usage
# mirrors this name (it stays a leaf module and does not import us); a test asserts
# the two stay equal.
USAGE_TRACE_EVENT = "usage"

# How deep to walk an event payload hunting for token counts. Deep enough for
# dsh's current data.stream[].chunk.usage shape, shallow enough that a large
# page of message text cannot turn the scan into real work.
_USAGE_SEARCH_DEPTH = 6


def _extract_token_usage(payload: object, _depth: int = 0) -> dict | None:
    """Return a token-usage record from an arbitrary dsh event payload.

    Deliberately structure-agnostic. dsh reshapes its session events between
    releases and has already moved token counts between at least three places
    (``data.usage``, ``data.chunk.usage``, ``data.stream[].chunk.usage``), so
    keying off a literal event type or a fixed path would mean re-adapting the
    runner after every dsh upgrade. This walks the payload instead and returns
    the first mapping that actually carries token counts, handed over
    untouched; :func:`token_usage.normalize_usage` already understands every
    spelling the known providers use.

    A payload we do not understand yields ``None``, and the caller then falls
    back to the text estimator — the honest outcome rather than a guess.
    """
    if _depth > _USAGE_SEARCH_DEPTH:
        return None
    if isinstance(payload, dict):
        for field, aliases in token_usage.ALIASES.items():
            for alias in aliases:
                value = payload.get(alias)
                if type(value) is int and value >= 0:
                    return {
                        key: item for key, item in payload.items()
                        if type(item) is int and item >= 0
                    }
        for value in payload.values():
            found = _extract_token_usage(value, _depth + 1)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _extract_token_usage(item, _depth + 1)
            if found is not None:
                return found
    return None


def _permissive_yaml(text: str):
    """Parse dsh's ``--dump-config`` YAML, tolerating its ``!!js`` expressions.

    dsh emits a few values as JavaScript source (``disabled: !!js '!ctx.get(...)'``).
    They are irrelevant to what the benchmark records, so they are decoded as
    an opaque string instead of aborting the whole parse.
    """
    import yaml

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_multi_constructor("tag:yaml.org,2002:js", lambda loader, suffix, node: loader.construct_scalar(node))
    _Loader.add_multi_constructor("!!js", lambda loader, suffix, node: loader.construct_scalar(node))
    return yaml.load(text, Loader=_Loader)


def describe_service_config(binary: str = "dsh") -> dict:
    """Capture dsh's *effective* generation config for the benchmark record.

    Read through dsh's documented ``--dump-config`` CLI rather than its session
    events, so this stays correct across dsh releases: the interface is a
    command-line contract, whereas event names and payload shapes are internal
    details that change without notice. The raw dump is kept alongside the
    parsed summary so a future reader can see exactly what dsh reported even if
    a key moves.

    Never raises — a benchmark record is not worth failing a round over.
    """
    resolved = shutil.which(binary) or binary
    env = {
        name: os.environ[name]
        for name in ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "DSH_HOME")
        if name in os.environ
    }
    if "DSH_HOME" not in env:
        env["DSH_HOME"] = str(_manager.home)
    try:
        completed = subprocess.run(
            [resolved, "--profile", "web", "--dump-config"],
            capture_output=True, text=True, timeout=60, env=env, check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "unavailable", "reason": str(error)[:300]}
    raw = completed.stdout or ""
    if completed.returncode != 0 or not raw.strip():
        return {
            "status": "unavailable",
            "reason": (completed.stderr or "empty dump-config output")[:300],
        }
    try:
        entries = _permissive_yaml(raw)
    except Exception as error:  # noqa: BLE001 - a parse miss must not fail a round
        return {"status": "unparsed", "reason": str(error)[:300], "raw_bytes": len(raw)}
    if not isinstance(entries, list):
        return {"status": "unparsed", "reason": "dump-config is not a plugin list", "raw_bytes": len(raw)}

    def entry_with(marker: str) -> dict:
        for item in entries:
            if isinstance(item, dict) and marker in str(item.get("id", "")) or (
                isinstance(item, dict) and marker in str(item.get("name", ""))
            ):
                return item
        return {}

    default_model = entry_with("agent-default-model").get("config") or {}
    llm = entry_with("llm-deepseek").get("config") or {}
    model_id = default_model.get("model")
    declared = {
        item.get("id"): item for item in llm.get("models", []) if isinstance(item, dict)
    }
    return {
        "status": "reported",
        "source": "dsh --profile web --dump-config",
        "default_model": {
            "provider": default_model.get("provider"),
            "model": model_id,
            "reasoning_effort": default_model.get("reasoningEffort"),
        },
        "llm": {
            "base_url_host": _url_host(llm.get("baseURL")),
            "thinking": llm.get("thinking"),
            "reasoning_effort": llm.get("reasoningEffort"),
            "max_tokens": llm.get("maxTokens"),
            "default_context_window": llm.get("defaultContextWindow"),
            "stream_idle_timeout_ms": llm.get("streamIdleTimeoutMs"),
            "api_key_env": llm.get("apiKeyEnv"),
        },
        "selected_model": {
            "id": model_id,
            "name": (declared.get(model_id) or {}).get("name"),
            "context_window": (declared.get(model_id) or {}).get("contextWindow"),
            "input_modalities": (declared.get(model_id) or {}).get("inputModalities"),
        },
        "declared_models": [
            {
                "id": key,
                "name": value.get("name"),
                "context_window": value.get("contextWindow"),
            }
            for key, value in sorted(declared.items())
        ],
    }


def _url_host(value: object) -> str | None:
    """Host of a configured base URL, so the record never stores a full URL."""
    if not isinstance(value, str) or "://" not in value:
        return None
    from urllib.parse import urlsplit

    return urlsplit(value).hostname


class DshWebError(RuntimeError):
    """One dsh web service or RPC failure with a stable arena-facing code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class _TurnResult:
    __slots__ = ("text", "reason")

    def __init__(self, text: str, reason: str):
        self.text = text
        self.reason = reason


class DshWebClient:
    """Typed RPC client for one running dsh web service."""

    def __init__(self, base_url: str, cookie: str, http: httpx.AsyncClient | None = None):
        self._base_url = base_url
        self._cookie = cookie
        # Requests use per-call clients: this object is shared across event
        # loops (adapter refresh on the main loop, attempts on the runner
        # loop) and a pooled AsyncClient is bound to the loop that made it,
        # which raises "Event is bound to a different event loop".
        self._http = http

    async def rpc(self, namespace: str, method: str, args: dict) -> dict:
        endpoint = f"{namespace}/{method}"
        body = {
            "type": "client-request",
            "rpcId": str(uuid.uuid4()),
            "method": endpoint,
            "payload": {"args": args},
        }
        try:
            async with httpx.AsyncClient() as http:
                response = await http.post(
                    f"{self._base_url}/api/{endpoint}",
                    json=body,
                    headers={"cookie": self._cookie},
                    timeout=RPC_TIMEOUT_SECONDS,
                )
        except httpx.HTTPError as error:
            raise DshWebError("service_unreachable", f"{endpoint}: {error}") from error
        if response.status_code == 401:
            raise DshWebError("service_unauthorized", f"{endpoint}: cookie rejected")
        if response.status_code == 404:
            raise DshWebError("method_unavailable", f"{endpoint}: {response.text[:200]}")
        try:
            envelope = response.json()
        except ValueError as error:
            raise DshWebError("service_protocol", f"{endpoint}: non-JSON response") from error
        result = envelope.get("result", {}) if isinstance(envelope, dict) else {}
        if not result.get("ok"):
            failure = result.get("error", {})
            raise DshWebError(
                str(failure.get("code", "rpc_failed")),
                f"{endpoint}: {failure.get('message', response.text[:200])}",
            )
        return result.get("value") or {}

    async def list_presets(self) -> list[str]:
        value = await self.rpc("agentPresets", "list", {})
        return [preset.get("id") for preset in value.get("presets", []) if isinstance(preset, dict)]

    async def model_catalog(self) -> dict:
        return await self.rpc("session", "modelCatalog", {})

    async def ensure_session(self, session_id: str, cwd: str, preset: str) -> str:
        try:
            value = await self.rpc("session", "create", {
                "request": {"sessionId": session_id, "cwd": cwd, "agentPreset": preset},
            })
        except DshWebError as error:
            if error.code == "agent-preset-not-found":
                available = await self._available_presets()
                raise DshWebError(
                    "dsh_preset_unavailable",
                    f"preset {preset!r} not found on the dsh service (available: {available})",
                ) from error
            raise
        resolved = value.get("agentPreset")
        if resolved is not None and resolved != preset:
            raise DshWebError(
                "dsh_preset_mismatch",
                f"dsh service resolved preset {resolved!r} instead of requested {preset!r}",
            )
        return str(value.get("sessionId", session_id))

    async def _available_presets(self) -> list[str]:
        with contextlib.suppress(DshWebError):
            return await self.list_presets()
        return []

    async def select_model(self, session_id: str, provider: str, model: str) -> None:
        await self.rpc("session", "selectModel", {
            "request": {"sessionId": session_id, "provider": provider, "model": model},
        })

    async def prompt(self, session_id: str, text: str, request_id: str) -> None:
        await self.rpc("session", "prompt", {
            "request": {
                "sessionId": session_id,
                "requestId": request_id,
                "mode": "queue",
                "content": [{"type": "text", "text": text}],
            },
        })

    async def cancel(self, session_id: str) -> None:
        with contextlib.suppress(DshWebError):
            await self.rpc("session", "cancel", {"request": {"sessionId": session_id}})

    async def session_row(self, session_id: str) -> dict | None:
        value = await self.rpc("session", "list", {"_request": {}})
        for row in value.get("items", []):
            if row.get("sessionId") == session_id:
                return row
        return None

    async def wait_turn(
        self,
        session_id: str,
        *,
        inactivity_seconds: float,
        retry_count: int = 3,
        quiet_seconds: float = 2.0,
        hard_cap_seconds: float = 4 * 3600,
        on_activity=None,
    ) -> int:
        """Wait until the session settles; return its final event seq.

        ``inactivity_seconds`` mirrors the owned-process heartbeat: the watch
        dog only fires after that long without any durable event progress.
        ``hard_cap_seconds`` bounds the total wait regardless of progress — a
        server-side turn that stays "running" while writing nothing would
        otherwise stall the lane forever. Transient service hiccups are
        retried a few times before giving up so the outer reconnect path can
        take over.
        """
        started = time.monotonic()
        last_seq = -1
        last_progress = started
        transient_failures = 0
        while True:
            try:
                row = await self.session_row(session_id)
            except DshWebError as error:
                if transient_failures < retry_count and error.code in {
                    "service_unreachable", "service_not_running", "service_unauthorized",
                }:
                    transient_failures += 1
                    await asyncio.sleep(2.0 * transient_failures)
                    continue
                raise
            if row is None:
                raise DshWebError("session_lost", f"session {session_id} disappeared from the dsh service")
            seq = int(row.get("projections", {}).get("asOfSeq", -1))
            now = time.monotonic()
            if seq != last_seq:
                if on_activity is not None and seq > last_seq:
                    on_activity(seq)
                last_seq, last_progress = seq, now
            idle = not row.get("running")
            if idle and seq > 0 and now - last_progress >= quiet_seconds:
                return seq
            if now - last_progress > inactivity_seconds:
                raise DshWebError(
                    "wall_timeout",
                    f"session {session_id} showed no event progress for {inactivity_seconds:.0f}s",
                )
            if now - started > hard_cap_seconds:
                raise DshWebError(
                    "turn_hard_cap",
                    f"session {session_id} still running after {hard_cap_seconds:.0f}s hard cap",
                )
            await asyncio.sleep(POLL_INTERVAL_SECONDS)

    async def read_turn(self, session_id: str, through_seq: int, max_messages: int = 12) -> _TurnResult:
        value = await self.rpc("session", "page", {
            "request": {
                "address": {"kind": "session", "sessionId": session_id},
                "throughSeq": through_seq,
                "maxMessages": max_messages,
            },
        })
        text, reason = "", "completed"
        for record in value.get("records", []):
            if record.get("type") != "event":
                continue
            event = record.get("event", {})
            event_type = event.get("type")
            if event_type == "assistant/message":
                content = event.get("data", {}).get("message", {}).get("content", [])
                joined = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                if joined:
                    text = joined
            elif event_type == "turn/end":
                kind = event.get("data", {}).get("reason", {}).get("kind")
                if kind:
                    reason = str(kind)
        return _TurnResult(text, reason)

    async def read_trace(
        self,
        session_id: str,
        through_seq: int,
        since_seq: int,
        max_messages: int = 3000,
        text_cap: int = 800,
    ) -> list[dict]:
        """Pull one attempt's tool-call trace: events in ``(since_seq, through_seq]``.

        The records are the same message-aligned page the Web UI reads; each
        entry keeps the durable seq so rounds reconstruct exactly.
        """
        value = await self.rpc("session", "page", {
            "request": {
                "address": {"kind": "session", "sessionId": session_id},
                "throughSeq": through_seq,
                "maxMessages": max_messages,
            },
        })
        trace: list[dict] = []

        def clip(text: object) -> str:
            value = str(text or "")
            return value if len(value) <= text_cap else value[:text_cap] + "…"

        for record in value.get("records", []):
            if record.get("type") != "event":
                continue
            event = record.get("event", {})
            seq = int(event.get("seq", -1))
            if seq <= since_seq or seq > through_seq:
                continue
            event_type = event.get("type")
            data = event.get("data", {}) if isinstance(event.get("data"), dict) else {}
            if event_type == "tool/call":
                trace.append({
                    "seq": seq,
                    "event": "tool_call",
                    "turn": data.get("turn"),
                    "step": data.get("step"),
                    "name": data.get("name"),
                    "arguments": clip(data.get("arguments")),
                })
            elif event_type == "tool/result":
                parts = []
                for block in data.get("message", {}).get("content", []):
                    if isinstance(block, dict) and block.get("type") == "tool-result":
                        for piece in block.get("content", []):
                            if isinstance(piece, dict) and piece.get("type") == "text":
                                parts.append(piece.get("text", ""))
                trace.append({
                    "seq": seq,
                    "event": "tool_result",
                    "turn": data.get("turn"),
                    "step": data.get("step"),
                    "call_id": data.get("message", {}).get("source", {}).get("callId"),
                    "result": clip("\n".join(parts)),
                })
            elif event_type == "turn/end":
                trace.append({
                    "seq": seq,
                    "event": "turn_end",
                    "reason": data.get("reason", {}).get("kind"),
                })
            # Token usage is discovered by shape, not by event name, so a dsh
            # upgrade that renames or re-homes the usage event keeps working.
            usage = _extract_token_usage(data)
            if usage is not None and event_type not in {"tool/result"}:
                trace.append({
                    "seq": seq,
                    "event": USAGE_TRACE_EVENT,
                    "turn": data.get("turn"),
                    "step": data.get("step"),
                    "usage": usage,
                })
        trace.sort(key=lambda entry: entry["seq"])
        if value.get("hasMore"):
            trace.append({"event": "trace_truncated", "note": "older records beyond one page were not pulled"})
        return trace


class _DshWebServiceManager:
    """Own the arena dsh web process: spawn once, adopt a healthy leftover."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._client: DshWebClient | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stdout_task: asyncio.Task | None = None
        self._stderr_file = None

    @property
    def home(self) -> Path:
        return settings.dsh_web_home.expanduser().resolve()

    def _state_path(self) -> Path:
        return self.home / ".arena-web-state.json"

    async def client(self, *, binary: str = "dsh", spawn: bool = True) -> DshWebClient:
        # Ops guard: when an external manager (e.g. a watchdog) owns the dsh
        # web service, several import processes racing to spawn their own
        # service climb ports and thrash the shared .arena-web-state.json.
        # ARENA_DSH_NO_SPAWN makes every caller adopt-only — they fail fast
        # with service_not_running and retry once the owner revives it.
        spawn = spawn and os.environ.get("ARENA_DSH_NO_SPAWN", "").strip().lower() not in {"1", "true", "yes"}
        async with self._lock:
            if self._client is not None and await self._probe(self._client):
                return self._client
            adopted = await self._adopt_recorded_service()
            if adopted is not None:
                self._client = adopted
                return adopted
            if not spawn:
                raise DshWebError(
                    "service_not_running",
                    "the arena dsh web service is not running (adoption only, spawn disabled)",
                )
            self._client = await self._spawn_service(binary)
            return self._client

    async def shutdown(self) -> None:
        async with self._lock:
            self._client = None
            process, self._process = self._process, None
            task, self._stdout_task = self._stdout_task, None
            handle, self._stderr_file = self._stderr_file, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=10)
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
        if handle is not None:
            with contextlib.suppress(OSError):
                handle.close()

    async def _probe(self, client: DshWebClient) -> bool:
        with contextlib.suppress(DshWebError):
            await client.rpc("agentPresets", "list", {})
            return True
        return False

    async def _adopt_recorded_service(self) -> DshWebClient | None:
        state_path = self._state_path()
        if not state_path.is_file():
            return None
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            port, cookie = int(state["port"]), str(state["cookie"])
        except (OSError, ValueError, KeyError):
            return None
        client = DshWebClient(f"http://127.0.0.1:{port}", cookie, httpx.AsyncClient())
        if await self._probe(client):
            return client
        await client._http.aclose()
        # The record names a service that no longer answers. Leaving it in
        # place makes every later lane re-probe a dead port and then race to
        # spawn, and the ones that lose the port race fail the round with
        # service_unreachable even though a healthy service came up seconds
        # later. Retire the record so the next caller spawns (or adopts the
        # fresh one) deterministically.
        with contextlib.suppress(OSError):
            state_path.replace(state_path.with_name(f".arena-web-state-stale-{uuid.uuid4().hex}.json"))
        return None

    async def _spawn_service(self, binary: str) -> DshWebClient:
        resolved = shutil.which(binary)
        if resolved is None:
            raise DshWebError("dsh_binary_missing", f"dsh binary {binary!r} not found on PATH")
        home = self.home
        home.mkdir(parents=True, exist_ok=True)
        env = {
            name: os.environ[name]
            for name in (
                "PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR",
                "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL",
                "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
                "http_proxy", "https_proxy", "no_proxy",
                "NODE_EXTRA_CA_CERTS", "NODE_USE_ENV_PROXY", "SSL_CERT_FILE",
            )
            if name in os.environ
        }
        env["DSH_HOME"] = str(home)
        last_error = ""
        for attempt in range(8):
            port = settings.dsh_web_port + attempt
            stderr_path = home / "web-stderr.log"
            handle = open(stderr_path, "ab")
            process = await asyncio.create_subprocess_exec(
                resolved, "web", "--port", str(port), "--no-open",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=handle,
                env=env,
                cwd=str(settings.data_dir.resolve()),
                # Own session: the shared web service outlives individual
                # lanes, so it must not sit in the arena process group where a
                # per-round tree reap (owned_process terminates whole groups)
                # could take the service down with it — one dead service takes
                # every in-flight lane to service_unreachable.
                start_new_session=True,
            )
            token = await self._await_token(process, port)
            if token is None:
                last_error = f"dsh web on port {port} never became ready"
                await self._reap(process, handle)
                continue
            client = await self._authenticate(process, handle, port, token)
            if client is None:
                last_error = f"token exchange failed against port {port}"
                await self._reap(process, handle)
                continue
            self._record_state(port, client._cookie)
            return client
        raise DshWebError("service_spawn_failed", f"could not start the arena dsh web service: {last_error}")

    async def _await_token(self, process: asyncio.subprocess.Process, port: int) -> str | None:
        assert process.stdout is not None
        deadline = time.monotonic() + READINESS_TIMEOUT_SECONDS
        prefix = f"dsh web: http://127.0.0.1:{port}/?token="
        self._stderr_file = None
        while time.monotonic() < deadline:
            if process.returncode is not None:
                return None
            try:
                line = await asyncio.wait_for(process.stdout.readline(), timeout=max(0.1, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                continue
            text = line.decode("utf-8", errors="replace").strip()
            if text.startswith(prefix):
                token = text[len(prefix):]
                if token:
                    return token
        return None

    async def _authenticate(
        self,
        process: asyncio.subprocess.Process,
        stderr_handle,
        port: int,
        token: str,
    ) -> DshWebClient | None:
        base_url = f"http://127.0.0.1:{port}"
        http = httpx.AsyncClient()
        try:
            response = await http.get(f"{base_url}/", params={"token": token}, follow_redirects=False)
        except httpx.HTTPError:
            await http.aclose()
            return None
        cookie = response.headers.get("set-cookie", "").split(";", 1)[0]
        if response.status_code not in (200, 303) or "=" not in cookie:
            await http.aclose()
            return None
        # Keep draining stdout so the child never blocks on a full pipe.
        assert process.stdout is not None
        self._process = process
        self._stderr_file = stderr_handle
        self._stdout_task = asyncio.create_task(self._drain_stdout(process.stdout))
        return DshWebClient(base_url, cookie, http)

    async def _drain_stdout(self, stream: asyncio.StreamReader) -> None:
        with contextlib.suppress(asyncio.CancelledError, ValueError):
            while True:
                line = await stream.readline()
                if not line:
                    return

    async def _reap(self, process: asyncio.subprocess.Process, stderr_handle) -> None:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=5)
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
        with contextlib.suppress(OSError):
            stderr_handle.close()

    def _record_state(self, port: int, cookie: str) -> None:
        state_path = self._state_path()
        temporary = self.home / f".arena-web-state-{os.getpid()}.tmp"
        temporary.write_text(json.dumps({"port": port, "cookie": cookie}), encoding="utf-8")
        os.replace(temporary, state_path)


_manager = _DshWebServiceManager()


async def dsh_web_client(*, binary: str = "dsh", spawn: bool = True) -> DshWebClient:
    """Return a healthy client; ``spawn=False`` only adopts an existing service.

    Discovery paths pass ``spawn=False`` so that listing adapters never starts
    a process as a side effect; execution paths let the manager spawn.
    """
    return await _manager.client(binary=binary, spawn=spawn)


async def shutdown_dsh_web_service() -> None:
    """Stop the arena-owned dsh web process during control-service shutdown."""
    await _manager.shutdown()


def lane_session_id(lane_id: str, session_branch_id: str = "") -> str:
    """Deterministic dsh session id: rounds and restarts resume one conversation.

    ``DSH_SESSION_GENERATION`` bumps the session for every lane at once — used
    when a gateway model switch makes old (e.g. vision-carrying) histories
    unreadable by the new model. The prior generation's session stays on disk
    untouched for reference. ``session_branch_id`` further branches the id per
    native-session branch when the caller provides one.
    """
    import os

    generation = os.environ.get("DSH_SESSION_GENERATION", "").strip()
    suffix = f"-gen{generation}" if generation else ""
    # A branch id already contains the lane identity (for example
    # ``lane-1-rebuild-2`` or ``lane-1-<uuid>``).  Appending it to the lane id
    # again produces ``lane-1-lane-1-rebuild-2`` and breaks deterministic
    # session lookup after a rebuild.
    base = session_branch_id or lane_id
    return f"session-arena-{base}{suffix}"
