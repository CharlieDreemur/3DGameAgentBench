"""MiMo Desktop authoring sessions over its localhost desktop-api.

MiMo Desktop is a user-owned GUI application, not an arena-owned child
process: the arena discovers its HTTP endpoint and talks to it, and never
spawns or terminates it.  Port and bearer token are published by the app
into ``desktop-api.json`` under its user-data directory, so the arena never
needs to know where MiMo was installed.

The token is treated exactly like the ZCode provider key: it stays in
memory, is added to every log redaction list, and is never written to a
trace row.

Error codes: ``mimo_desktop_not_running``, ``mimo_endpoint_invalid``,
``mimo_api_unsupported``, ``authentication_required``,
``mimo_service_unreachable``, ``mimo_protocol``, ``mimo_engine_not_ready``
(raised on HTTP 503 — the engine is starting up but not yet ready).
"""

import asyncio
import contextlib
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import httpx


ENDPOINT_FILE = "desktop-api.json"
SUPPORTED_API_VERSION = 1
SESSION_STATE_FILE = "mimo-session.json"
SESSION_STATE_VERSION = 1
# ``mf.FullAccess`` in MiMo maps to {mode:"auto", reply:"always"}.  MiMo can
# briefly report a pending permission before that automatic reply lands, so a
# permission frame is progress rather than proof that operator input is needed.
FULL_ACCESS_PERM = "完全访问权限"
APPLICATION_DIRECTORY_NAME = "Xiaomi MiMo"


class MimoError(RuntimeError):
    """One stable arena-facing MiMo configuration or protocol failure.

    ``trace`` carries the bounded trace rows a failing round had already
    parsed, when there are any.  A failed turn is exactly when they are
    wanted, and the exception is the only thing that reaches the caller.
    """

    def __init__(self, code: str, message: str, trace: tuple[dict, ...] = ()):
        super().__init__(message)
        self.code = code
        self.trace = trace


@dataclass(frozen=True, slots=True)
class MimoEndpoint:
    port: int
    token: str
    pid: int

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def userdata_directory(environment: dict[str, str] | None = None) -> Path:
    source = environment if environment is not None else dict(os.environ)
    configured = source.get("ARENA_MIMO_USERDATA")
    if configured:
        return Path(configured).expanduser()
    if os.name == "nt":
        base = source.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Roaming"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        base = source.get("XDG_CONFIG_HOME")
        root = Path(base) if base else Path.home() / ".config"
    return root / APPLICATION_DIRECTORY_NAME


def _process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        # PROCESS_QUERY_LIMITED_INFORMATION; enough to prove existence
        # without asking for rights an unelevated arena may not hold.
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def discover_endpoint(environment: dict[str, str] | None = None) -> MimoEndpoint:
    """Read the running app's endpoint without exposing its token."""
    path = userdata_directory(environment) / ENDPOINT_FILE
    try:
        if path.is_symlink() or not path.is_file():
            raise MimoError("mimo_desktop_not_running", "MiMo Desktop is not running")
        payload = json.loads(path.read_text(encoding="utf-8"))
    except MimoError:
        raise
    except FileNotFoundError as error:
        raise MimoError("mimo_desktop_not_running", "MiMo Desktop is not running") from error
    except (OSError, ValueError) as error:
        raise MimoError("mimo_endpoint_invalid", f"Cannot read MiMo endpoint: {path}") from error
    if not isinstance(payload, dict):
        raise MimoError("mimo_endpoint_invalid", "MiMo endpoint payload is not an object")
    api = payload.get("api")
    if api != SUPPORTED_API_VERSION:
        raise MimoError("mimo_api_unsupported", f"Unsupported MiMo desktop-api version: {api!r}")
    port = payload.get("port")
    token = payload.get("token")
    pid = payload.get("pid")
    if (
        not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535
        or not isinstance(token, str) or not token
        or not isinstance(pid, int) or isinstance(pid, bool)
    ):
        raise MimoError("mimo_endpoint_invalid", "MiMo endpoint payload is incomplete")
    if not _process_is_alive(pid):
        # A stale file can point at a port another process now owns; never
        # send the bearer token to an unexpected listener.
        raise MimoError("mimo_desktop_not_running", "MiMo Desktop process is gone")
    return MimoEndpoint(port=port, token=token, pid=pid)


HEALTH_TIMEOUT_SECONDS = 10.0
REQUEST_TIMEOUT_SECONDS = 30.0
# httpx raises a bare ``RuntimeError`` with no ``.code`` when a closed client
# is used.  A detached round can still hold the client the manager replaced on
# an endpoint change, and that must reach the caller as this retryable code
# rather than escaping uncoded and being read as "the arena itself is broken".
CLOSED_CLIENT_MESSAGE = "The MiMo client was closed; the desktop endpoint changed"
DEFAULT_SESSION_LIMIT = 200


DEFAULT_MIMO_TURN_HARD_CAP_SECONDS = 14400
BUSY_RETRY_DELAY_SECONDS = 2.0
BUSY_RETRY_LIMIT = 3
RETRYABLE_TURN_REASONS = frozenset({
    "error",
    "mimo_service_unreachable",
    "mimo_engine_not_ready",
    "stream_closed",
    "wall_timeout",
    "turn_hard_cap",
})


@dataclass(frozen=True, slots=True)
class MimoTurn:
    text: str
    reason: str
    session_id: str
    trace: tuple[dict, ...]
    token_count: int = 0
    error_message: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.reason == "success"

    @property
    def retryable(self) -> bool:
        return self.reason in RETRYABLE_TURN_REASONS


def _session_id(entry: object) -> str | None:
    if not isinstance(entry, dict):
        return None
    for key in ("id", "sessionID", "sessionId"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            return value
    return None


class MimoClient:
    """One authenticated conversation with a running MiMo Desktop."""

    def __init__(self, endpoint: MimoEndpoint, http: httpx.AsyncClient):
        self._endpoint = endpoint
        self._http = http
        self._claimed: set[str] = set()
        self._lane_locks: dict[str, asyncio.Lock] = {}

    @property
    def endpoint(self) -> MimoEndpoint:
        return self._endpoint

    @property
    def alive(self) -> bool:
        """False once this client's transport has been closed.

        ``_MimoServiceManager.client`` closes the client it replaces when the
        endpoint changes (a MiMo restart), and a detached round may still be
        holding the old one.  Exposed like ZCode's ``alive`` so callers can
        tell a replaced client from a broken service.
        """
        return not self._http.is_closed

    def _require_alive(self) -> None:
        if not self.alive:
            raise MimoError("mimo_service_unreachable", CLOSED_CLIENT_MESSAGE)

    def redactions(self) -> tuple[str, ...]:
        return (self._endpoint.token,)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._endpoint.token}"}

    def _url(self, path: str) -> str:
        return f"{self._endpoint.base_url}/v{SUPPORTED_API_VERSION}{path}"

    async def _get(self, path: str, *, timeout: float) -> object:
        self._require_alive()
        try:
            response = await self._http.get(
                self._url(path), headers=self._headers(), timeout=timeout,
            )
        except httpx.HTTPError as error:
            # Never interpolate the token; only the path is safe to surface.
            raise MimoError("mimo_service_unreachable", f"MiMo request failed: {path}") from error
        except MimoError:
            # Ordered strictly before the RuntimeError clause below, which it
            # subclasses: a genuine MimoError must keep its own ``.code``.
            raise
        except RuntimeError:
            # The liveness check above loses a race when the manager closes
            # this client mid-request; httpx then raises a bare RuntimeError.
            self._require_alive()
            raise
        if response.status_code in {401, 403}:
            raise MimoError("authentication_required", "MiMo rejected the desktop-api token")
        if response.status_code == 503:
            raise MimoError("mimo_engine_not_ready", "MiMo engine is not ready")
        if response.status_code != 200:
            raise MimoError("mimo_protocol", f"MiMo returned {response.status_code} for {path}")
        try:
            return response.json()
        except ValueError as error:
            raise MimoError("mimo_protocol", f"MiMo returned a non-JSON body for {path}") from error

    async def health(self) -> dict:
        payload = await self._get("/health", timeout=HEALTH_TIMEOUT_SECONDS)
        if not isinstance(payload, dict):
            raise MimoError("mimo_protocol", "MiMo health returned no object")
        if payload.get("engine") == "not-logged-in":
            raise MimoError("authentication_required", "MiMo Desktop is not signed in")
        return payload

    async def _session_records(self, limit: int = DEFAULT_SESSION_LIMIT) -> list[dict]:
        payload = await self._get(f"/sessions?limit={int(limit)}", timeout=REQUEST_TIMEOUT_SECONDS)
        if not isinstance(payload, list):
            raise MimoError("mimo_protocol", "MiMo session listing returned no array")
        return [entry for entry in payload if isinstance(entry, dict) and _session_id(entry) is not None]

    async def list_sessions(self, limit: int = DEFAULT_SESSION_LIMIT) -> list[str]:
        return [value for entry in await self._session_records(limit) if (value := _session_id(entry)) is not None]

    async def close(self) -> None:
        await self._http.aclose()

    def _state_path(self, state_directory: Path) -> Path:
        return state_directory.resolve() / SESSION_STATE_FILE

    def saved_session(
        self,
        lane_id: str,
        workspace: Path,
        state_directory: Path,
        model_id: str,
    ) -> str | None:
        """Return the lane's durable binding when it still matches this lane."""
        path = self._state_path(state_directory)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            not isinstance(state, dict)
            or state.get("version") != SESSION_STATE_VERSION
            or state.get("lane_id") != lane_id
            or state.get("workspace") != str(workspace.resolve())
            or state.get("model_id") != model_id
        ):
            return None
        session_id = state.get("session_id")
        return session_id if isinstance(session_id, str) and session_id else None

    def persisted_session_id(self, state_directory: Path) -> str | None:
        """Return whichever session this lane last claimed, ignoring lane_id.

        A rebuild mints a new conversation-branch id, so the durable binding
        is keyed on the PREVIOUS id.  The exclusion needs "the session this
        lane last used", not "the session matching this branch", or a rebuild
        reclaims the history it exists to escape.
        """
        path = self._state_path(state_directory)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(state, dict) or state.get("version") != SESSION_STATE_VERSION:
            return None
        session_id = state.get("session_id")
        return session_id if isinstance(session_id, str) and session_id else None

    def save_session(
        self,
        lane_id: str,
        session_id: str,
        workspace: Path,
        state_directory: Path,
        model_id: str,
    ) -> None:
        # Check the unresolved path: ``.resolve()`` follows symlinks to their
        # target, so checking ``is_symlink()`` after resolving would always
        # be False and silently follow an attacker- or mistake-planted link.
        if state_directory.is_symlink():
            raise MimoError("workspace_invalid", "MiMo state directory may not be a symlink")
        state_directory = state_directory.resolve()
        state_directory.mkdir(parents=True, exist_ok=True)
        state = {
            "version": SESSION_STATE_VERSION,
            "lane_id": lane_id,
            "session_id": session_id,
            "workspace": str(workspace.resolve()),
            "model_id": model_id,
        }
        temporary = state_directory / f".mimo-session-{os.getpid()}-{uuid.uuid4().hex}.tmp"
        try:
            temporary.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
            os.replace(temporary, self._state_path(state_directory))
        except OSError as error:
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise MimoError("workspace_invalid", f"Cannot persist MiMo session state: {error}") from error

    async def ensure_session(
        self,
        lane_id: str,
        workspace: Path,
        state_directory: Path,
        model_id: str,
        *,
        exclude: frozenset[str] = frozenset(),
    ) -> str:
        """Bind one lane to one MiMo session for the life of the lane.

        Use operator-provided sessions. ``exclude`` supports rebuild: a
        MiMo conversation cannot be cleared through this API, so a rebuild
        must move to a different session rather than reuse dirty history.
        """
        workspace = workspace.resolve()
        records = await self._session_records()
        available = [value for entry in records if (value := _session_id(entry)) is not None]
        matching = {
            value
            for entry in records
            if (value := _session_id(entry)) is not None
            and (entry.get("directory") is None or entry.get("directory") == str(workspace))
        }
        claimable = matching
        saved = self.saved_session(lane_id, workspace, state_directory, model_id)
        if saved is not None and saved not in exclude and saved in claimable:
            self._claimed.add(saved)
            return saved
        candidates = matching
        candidate = next(
            (
                session_id for session_id in available if session_id in candidates
                if session_id not in self._claimed and session_id not in exclude
            ),
            None,
        )
        if candidate is None:
            raise MimoError(
                "mimo_no_free_session",
                "No workspace-bound MiMo session is available and automatic creation failed",
            )
        self.save_session(lane_id, candidate, workspace, state_directory, model_id)
        self._claimed.add(candidate)
        return candidate

    def _directory_query(self, workspace: Path) -> str:
        return f"?dir={quote(str(workspace.resolve()), safe='')}"

    async def _message_history(self, session_id: str, workspace: Path) -> list[dict] | None:
        try:
            payload = await self._get(
                f"/sessions/{quote(session_id, safe='')}/messages{self._directory_query(workspace)}",
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except MimoError:
            return None
        if not isinstance(payload, list):
            return None
        return [entry for entry in payload if isinstance(entry, dict)]

    async def _final_message_text(
        self,
        session_id: str,
        workspace: Path,
        *,
        after_count: int,
    ) -> str | None:
        """Ask the history whether a turn finished after the stream died.

        The event stream carries no cursor (unlike ZCode's ``afterSeq``), so a
        reconnect cannot be exact.  The message history is the only remaining
        way to distinguish "already completed" from "still running".
        """
        payload = await self._message_history(session_id, workspace)
        if payload is None or len(payload) <= after_count:
            return None
        for entry in reversed(payload[after_count:]):
            for key in ("text", "content", "message"):
                value = entry.get(key)
                if isinstance(value, str) and value.strip():
                    return value
        return None

    async def _post_turn(
        self,
        session_id: str,
        *,
        workspace: Path,
        model_id: str,
        prompt: str,
        origin: str,
    ) -> None:
        body = {
            "message": prompt,
            "model": model_id,
            "dir": str(workspace.resolve()),
            "perm": FULL_ACCESS_PERM,
            "origin": origin,
        }
        url = f"{self._url(f'/sessions/{quote(session_id, safe="")}/turns')}"
        for attempt in range(BUSY_RETRY_LIMIT):
            self._require_alive()
            try:
                response = await self._http.post(
                    url, headers=self._headers(), json=body, timeout=REQUEST_TIMEOUT_SECONDS,
                )
            except httpx.HTTPError as error:
                raise MimoError("mimo_service_unreachable", "MiMo turn request failed") from error
            except MimoError:
                raise
            except RuntimeError:
                self._require_alive()
                raise
            if response.status_code in {200, 202}:
                return
            if response.status_code in {401, 403}:
                raise MimoError("authentication_required", "MiMo rejected the desktop-api token")
            if response.status_code == 503:
                raise MimoError("mimo_engine_not_ready", "MiMo engine is not ready")
            if response.status_code == 409:
                if attempt == BUSY_RETRY_LIMIT - 1:
                    raise MimoError(
                        "mimo_session_busy",
                        "The claimed MiMo session already has a turn in flight",
                    )
                await asyncio.sleep(BUSY_RETRY_DELAY_SECONDS * (attempt + 1))
                continue
            raise MimoError("mimo_protocol", f"MiMo turn returned {response.status_code}")

    async def run_round(
        self,
        *,
        lane_id: str,
        attempt_id: str,
        workspace: Path,
        state_directory: Path,
        model_id: str,
        prompt: str,
        inactivity_seconds: float,
        hard_cap_seconds: float = DEFAULT_MIMO_TURN_HARD_CAP_SECONDS,
        exclude_sessions: frozenset[str] = frozenset(),
    ) -> MimoTurn:
        """Drive one round to its terminal SSE frame.

        The stream is subscribed before the turn is posted: ``POST /turns``
        is accepted asynchronously (202) and the completion signal arrives
        only on the stream, so posting first can lose a fast turn's ``idle``.
        """
        self._require_alive()
        lock = self._lane_locks.setdefault(lane_id, asyncio.Lock())
        async with lock:
            session_id = await self.ensure_session(
                lane_id, workspace, state_directory, model_id, exclude=exclude_sessions,
            )
            await self.health()
            history = await self._message_history(session_id, workspace)
            history_count = len(history) if history is not None else None
            trace_rows: list[dict] = []
            texts: list[str] = []
            outcome: str | None = None
            error_message: str | None = None
            terminal_usage: dict[str, int] | None = None
            turn_activity_seen = False
            started = last_activity = time.monotonic()
            events_url = self._url(
                f"/sessions/{quote(session_id, safe='')}/events{self._directory_query(workspace)}"
            )
            posted = False
            try:
                async with self._http.stream(
                    "GET", events_url, headers=self._headers(), timeout=None,
                ) as response:
                    if response.status_code in {401, 403}:
                        raise MimoError("authentication_required", "MiMo rejected the desktop-api token")
                    if response.status_code != 200:
                        raise MimoError("mimo_protocol", f"MiMo event stream returned {response.status_code}")
                    await self._post_turn(
                        session_id,
                        workspace=workspace,
                        model_id=model_id,
                        prompt=prompt,
                        origin=f"arena-{attempt_id}",
                    )
                    posted = True
                    # The 409 backoff above can burn seconds before MiMo has any
                    # work; the inactivity budget measures silence after the turn
                    # is accepted.  ``started`` is deliberately left alone: the
                    # hard cap should cover the whole round, backoff included.
                    last_activity = time.monotonic()
                    buffer = ""
                    chunks = response.aiter_text()
                    while True:
                        # The budgets must bound the *wait* for the next chunk,
                        # not merely be checked after one arrives.  A stalled
                        # MiMo simply stops writing, so an unbounded await here
                        # would park forever and never reach either watchdog.
                        now = time.monotonic()
                        if now - last_activity >= inactivity_seconds:
                            raise MimoError(
                                "wall_timeout",
                                f"MiMo session showed no event progress for {inactivity_seconds:.0f}s",
                            )
                        if now - started >= hard_cap_seconds:
                            raise MimoError(
                                "turn_hard_cap",
                                f"MiMo turn exceeded the {hard_cap_seconds:.0f}s hard cap",
                            )
                        budget = min(
                            inactivity_seconds - (now - last_activity),
                            hard_cap_seconds - (now - started),
                        )
                        try:
                            async with asyncio.timeout(budget):
                                chunk = await anext(chunks)
                        except StopAsyncIteration:
                            break
                        except TimeoutError:
                            # Whichever budget elapsed is re-derived at the top
                            # of the loop, which then raises the right code.
                            continue
                        now = time.monotonic()
                        buffer += chunk
                        frames, buffer = parse_sse_lines(buffer)
                        for frame in frames:
                            event = str(frame.get("event") or "")
                            if (
                                event in TURN_ACTIVITY_EVENTS
                                and _frame_status_type(frame) != "retry"
                            ):
                                turn_activity_seen = True
                            row = normalize_trace_frame(frame)
                            if row is not None:
                                trace_rows.append(row)
                            if frame_makes_progress(frame) and (
                                event != "idle" or turn_activity_seen
                            ):
                                last_activity = now
                            data = frame.get("data")
                            if event == "ui" and isinstance(data, dict):
                                payload = data.get("ui") if isinstance(data.get("ui"), dict) else data
                                text = payload.get("text") if isinstance(payload, dict) else None
                                if isinstance(text, str) and text:
                                    texts.append(text)
                            if event == "permission":
                                continue
                            if event == "error":
                                error_message = _clip(data, 800)
                            terminal = frame_is_terminal(frame)
                            if terminal is not None and not turn_activity_seen:
                                continue
                            if terminal is not None:
                                outcome = terminal
                                # Whether MiMo reports usage at all is unknown;
                                # when it does not, this stays None and the
                                # count stays 0 rather than being invented.
                                terminal_usage = _frame_usage(frame) or terminal_usage
                                break
                        if outcome is not None:
                            break
            except MimoError as error:
                # Carry whatever was parsed before the failure: a failed turn
                # is exactly when its diagnostics are wanted, and the
                # exception is all the caller gets.
                if not error.trace:
                    error.trace = tuple(trace_rows)
                raise
            except httpx.HTTPError as error:
                if not posted:
                    raise MimoError(
                        "mimo_service_unreachable",
                        "MiMo event stream failed",
                        tuple(trace_rows),
                    ) from error
                # Past this point the turn is in flight, so a transport error is
                # only swallowed: a terminal verdict already parsed off the
                # stream must survive it.  Closing the response can itself raise
                # after ``idle`` was read, and discarding ``outcome`` here would
                # turn a finished round into a retryable "stream_closed".  When
                # no verdict was reached, ``outcome`` is still None and the
                # history fallback below runs.
            except RuntimeError:
                # Ordered after the MimoError clause above, which it
                # subclasses.  httpx raises a bare RuntimeError when the
                # manager closed this client mid-round after an endpoint
                # change; that is a recoverable restart, not a broken arena.
                self._require_alive()
                raise

            if outcome is None:
                # The stream ended without a terminal frame.  Consult the
                # history before declaring failure: the turn may have
                # completed in the window the dead stream could not report.
                final_text = (
                    await self._final_message_text(
                        session_id,
                        workspace,
                        after_count=history_count,
                    )
                    if history_count is not None
                    else None
                )
                if final_text is not None and not texts:
                    texts.append(final_text)
                # A recovered answer is a finished turn.  Reporting
                # "stream_closed" here would be retried, posting a
                # continuation into a session that already holds the answer
                # and dropping the recovered text when the turn is reset.
                # The history, not ``texts``, is the witness: partial UI text
                # can be present on a turn that never actually completed.
                outcome = "success" if final_text is not None else "stream_closed"

            if outcome == "success":
                reason = "success"
            elif outcome == "error":
                reason = "error"
            else:
                reason = outcome
            return MimoTurn(
                text="\n".join(texts),
                reason=reason,
                session_id=session_id,
                trace=tuple(trace_rows),
                token_count=usage_token_count(terminal_usage),
                error_message=error_message,
            )


TRACE_TEXT_CAP = 800
# Wire-level discriminators (the SSE ``event`` name, a retry ``status`` type,
# a UI ``kind``) are not free-form payload, but they still come straight off
# provider JSON with no length guarantee. Cap them tightly rather than at
# ``TRACE_TEXT_CAP``.
DISCRIMINATOR_TEXT_CAP = 100
TERMINAL_EVENTS = frozenset({"idle", "error", "closed"})
PROGRESS_EVENTS = frozenset({"busy", "ui", "text-partial", "permission"})
TURN_ACTIVITY_EVENTS = frozenset({"busy", "ui", "text-partial"})
# ``meta`` is the subscribe handshake and ``ping`` is a keepalive comment;
# neither is assistant or tool activity.
NON_PROGRESS_EVENTS = frozenset({"meta", "ping"})


def parse_sse_lines(buffer: str) -> tuple[list[dict], str]:
    """Split a text/event-stream buffer into whole frames plus a remainder.

    The SSE spec allows CRLF as well as LF line endings, so the delimiter is
    normalized before splitting rather than only looking for ``\\n\\n``: a
    CRLF stream would otherwise yield no frames at all, buffer forever, and
    surface as a ``wall_timeout`` against a perfectly healthy MiMo.  Only
    ``\\r\\n`` is folded, never a lone ``\\r``: a chunk can end between the CR
    and the LF, and rewriting that trailing CR would invent a frame boundary
    the stream never sent.  The returned remainder stays normalized, which is
    safe because it is only ever fed back into this function.
    """
    buffer = buffer.replace("\r\n", "\n")
    frames: list[dict] = []
    while "\n\n" in buffer:
        block, buffer = buffer.split("\n\n", 1)
        event = None
        payloads: list[str] = []
        for line in block.split("\n"):
            line = line.rstrip("\r")
            if not line or line.startswith(":"):
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                payloads.append(line[5:].strip())
        if event is None and not payloads:
            continue
        raw = "\n".join(payloads)
        try:
            data = json.loads(raw) if raw else None
        except ValueError:
            data = raw
        frames.append({"event": event or "message", "data": data})
    return frames, buffer


def _frame_status_type(frame: dict) -> str | None:
    data = frame.get("data")
    if not isinstance(data, dict):
        return None
    status = data.get("status")
    if isinstance(status, dict) and isinstance(status.get("type"), str):
        return status["type"]
    return None


def frame_is_terminal(frame: dict) -> str | None:
    """Map one frame to a turn outcome, or None when the turn continues."""
    event = str(frame.get("event") or "")
    if event == "idle":
        return "success"
    if event in {"error", "closed"}:
        return "error"
    return None


def frame_makes_progress(frame: dict) -> bool:
    event = str(frame.get("event") or "")
    if event in NON_PROGRESS_EVENTS:
        return False
    if _frame_status_type(frame) == "retry":
        return False
    return event in PROGRESS_EVENTS or event in TERMINAL_EVENTS


# Provider usage counts, if MiMo ever reports them, must survive as a real
# mapping rather than a clipped JSON string, or the usage exporter cannot read
# them.  Only short keys with non-negative integer values are copied, and only
# a bounded number of them: this is the one place a provider object becomes a
# durable structure instead of text, so it stays as narrow as the trace rows.
USAGE_KEY_LIMIT = 24
USAGE_KEY_CAP = 64


def bounded_usage(value: object) -> dict[str, int] | None:
    """Project a provider usage object into a bounded integer mapping."""
    if not isinstance(value, dict):
        return None
    counts: dict[str, int] = {}
    for key, count in value.items():
        if len(counts) >= USAGE_KEY_LIMIT:
            break
        if not isinstance(key, str) or not key or len(key) > USAGE_KEY_CAP:
            continue
        if type(count) is not int or count < 0:
            continue
        counts[key] = count
    return counts or None


def _frame_usage(frame: dict) -> dict[str, int] | None:
    data = frame.get("data")
    if not isinstance(data, dict):
        return None
    return bounded_usage(data.get("usage"))


# Ordered widest-first: a reported total supersedes a sum of the parts.
_TOTAL_USAGE_KEYS = ("total_tokens", "totalTokens", "totalTokenCount", "tokenCount")
_INPUT_USAGE_KEYS = ("input_tokens", "inputTokens", "prompt_tokens", "promptTokenCount")
_OUTPUT_USAGE_KEYS = ("output_tokens", "outputTokens", "completion_tokens", "candidatesTokenCount")


def usage_token_count(usage: dict[str, int] | None) -> int:
    """Reduce a usage mapping to the single count a turn record carries."""
    if not usage:
        return 0
    for key in _TOTAL_USAGE_KEYS:
        if key in usage:
            return usage[key]
    # One alias per group only; two spellings of the same count would
    # otherwise be added together.
    return sum(
        next((usage[key] for key in keys if key in usage), 0)
        for keys in (_INPUT_USAGE_KEYS, _OUTPUT_USAGE_KEYS)
    )


def _clip(value: object, cap: int = TRACE_TEXT_CAP) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = str(value)
    return text if len(text) <= cap else text[:cap] + "…"


def normalize_trace_frame(frame: dict, *, text_cap: int = TRACE_TEXT_CAP) -> dict | None:
    """Project one SSE frame into a bounded, durable arena trace row.

    Partial text is dropped: it is superseded by the frame that follows it,
    and keeping it would multiply the log without adding information.

    A ``usage`` mapping is lifted to a top-level key rather than being left
    inside the clipped ``data`` string, so the token-usage exporter can read
    real counts if MiMo ever reports them.  It is bounded like everything
    else here; no unbounded provider object reaches a durable row.
    """
    event = str(frame.get("event") or "")
    if event in {"ping", "meta", "text-partial"}:
        return None
    row: dict[str, object] = {"event": _clip(event, DISCRIMINATOR_TEXT_CAP)}
    data = frame.get("data")
    usage = _frame_usage(frame)
    if usage is not None:
        row["usage"] = usage
    if event == "ui" and isinstance(data, dict):
        payload = data.get("ui") if isinstance(data.get("ui"), dict) else data
        kind = payload.get("kind") if isinstance(payload, dict) else None
        row["kind"] = _clip(kind, DISCRIMINATOR_TEXT_CAP) if kind is not None else None
        row["ui"] = _clip(payload, text_cap)
        return row
    if event == "error":
        row["error"] = _clip(data, text_cap)
        return row
    if event in {"busy", "idle", "closed", "permission"}:
        if isinstance(data, dict) and data:
            row["data"] = _clip(data, text_cap)
        return row
    status_type = _frame_status_type(frame)
    if status_type is not None:
        row["status"] = _clip(status_type, DISCRIMINATOR_TEXT_CAP)
        return row
    row["data"] = _clip(data, text_cap)
    return row


class _MimoServiceManager:
    """One HTTP client per event loop.

    MiMo Desktop is user-owned, so there is no process to supervise here:
    this only keeps a client (and its locks) from being shared between the
    control loop and the detached execution loop.
    """

    def __init__(self) -> None:
        self._clients: dict[asyncio.AbstractEventLoop, MimoClient] = {}
        self._locks: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}

    def _loop_lock(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Lock]:
        loop = asyncio.get_running_loop()
        lock = self._locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[loop] = lock
        return loop, lock

    async def client(self, environment: dict[str, str] | None = None) -> MimoClient:
        endpoint = discover_endpoint(environment)
        loop, lock = self._loop_lock()
        async with lock:
            current = self._clients.get(loop)
            if current is not None and current.endpoint == endpoint:
                return current
            if current is not None:
                self._clients.pop(loop, None)
                await current.close()
            client = MimoClient(endpoint, httpx.AsyncClient())
            self._clients[loop] = client
            return client

    async def shutdown(self) -> None:
        current_loop = asyncio.get_running_loop()
        entries = list(self._clients.items())
        self._clients.clear()
        self._locks.clear()
        for owner_loop, client in entries:
            # One client's failure to close must not orphan the rest: the dicts are
            # already cleared, so a propagating error leaks every later entry.
            with contextlib.suppress(Exception):
                if owner_loop is current_loop:
                    await client.close()
                elif not owner_loop.is_closed():
                    await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(client.close(), owner_loop)
                    )


_manager = _MimoServiceManager()


async def mimo_client(*, environment: dict[str, str] | None = None) -> MimoClient:
    return await _manager.client(environment)


async def shutdown_mimo_service() -> None:
    await _manager.shutdown()


async def validate_configuration(environment: dict[str, str] | None = None) -> str:
    """Prove MiMo is reachable and signed in, without exposing its token."""
    client = await mimo_client(environment=environment)
    health = await client.health()
    app_version = health.get("app")
    return f"MiMo Desktop {app_version}" if isinstance(app_version, str) and app_version else "MiMo Desktop"
