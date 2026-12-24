"""Durable, ID-only round execution for frozen authoring lanes."""

import asyncio
import codecs
from collections import deque
import contextlib
import hashlib
from html.parser import HTMLParser
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from arena_authoring.models import (
    AuthoringAttemptEvent,
    AuthoringCheckpoint,
    AuthoringLane,
    AuthoringLaneExecution,
    AuthoringLaneSet,
    AuthoringRoundAttempt,
)
from arena_authoring.config import SESSION_EXECUTION_MODES, settings
from arena_authoring.services import acp_provider, authoring_adapters, authoring_checkpoints, authoring_lanes, authoring_sessions, browser_preflight, capacity_backoff, cursor_cloud
from arena_authoring.services.attempt_logs import HEADER as ATTEMPT_LOG_HEADER, ToolProgressEncoder
from arena_authoring.services.harness_invocation import resolve_command
from arena_authoring.services.owned_process import OwnedProcessSpec, OwnedProcessTree, start_owned_process
from arena_authoring.services.token_usage import export_token_usage

ORPHAN_RESUMABLE_EXECUTION_MODES = SESSION_EXECUTION_MODES - {"cursor_cloud"}


class AuthoringExecutionError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class _HtmlResourceCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.references: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "script" and values.get("src"):
            self.references.append(values["src"])
        elif tag == "link" and values.get("href"):
            relations = set((values.get("rel") or "").lower().split())
            if relations.intersection({"stylesheet", "modulepreload", "preload"}):
                self.references.append(values["href"])
        elif tag in {"img", "audio", "video", "source"} and values.get("src"):
            self.references.append(values["src"])


class _LiveAttempt:
    def __init__(self) -> None:
        self.task = None
        self.tree: OwnedProcessTree | None = None
        self.remote: tuple[str, str, str] | None = None
        self.acp: acp_provider.AcpRunHandle | None = None
        self.log_snapshot: tuple[list[str], int, int, bool] = ([], 0, 0, False)


# Harness argv and the whole environment seed the redaction list, but they mix
# command vocabulary ("acp", "exec", "-m") and short flags/env values ("1",
# "true") in with any real secret.  Redacting the vocabulary rewrites structural
# JSON fields: dropping "acp" turned every ``acp_session_update`` and
# ``acp_turn_complete`` event type into ``[redacted]_*``, which silently broke
# token accounting for the MiniMax CLI.  Prompt text and paths are different --
# they are captured content, so even a one-character line must still be
# scrubbed (a prompt can legitimately contain a secret fragment).
_MIN_SECRET_CHARS = 8


class _BoundedRedactingLogCollector:
    """Continuously drain untrusted output without retaining secrets or raw bulk."""

    def __init__(self, max_bytes: int, max_lines: int, redactions: list[str], line_sink=None) -> None:
        self.max_bytes = max_bytes
        self.max_lines = max_lines
        self._redaction_lines: set[str] = set()
        self.redactions: tuple[str, ...] = ()
        self.add_redactions(redactions)
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._raw_line_tail = ""
        self._discarding_line = False
        self._lines: deque[str] = deque()
        self.line_count = 0
        self.byte_count = 0
        self.truncated = False
        self.line_sink = line_sink

    def add_redactions(self, redactions, *, min_chars: int = 1) -> None:
        """Extend the redaction list in place, longest match first.

        A secret is sometimes only discoverable after the collector already
        exists (a bearer token learned once the service connects).  Rebuilding
        the collector to add it would throw away everything collected so far,
        so it is added here instead.  Redaction happens at feed time, so this
        covers every line fed after the call; callers must not feed a secret's
        value before registering it.

        ``min_chars`` exists for the argv/environment seeds: those carry
        command vocabulary next to credentials, and only the credential-shaped
        entries should be scrubbed.  Content seeds (prompt, paths) keep the
        default so no prompt line escapes unredacted.
        """
        self._redaction_lines.update(
            line
            for value in redactions
            if value and len(value) >= min_chars
            for line in (value, *value.splitlines())
            if len(line) >= min_chars
        )
        self.redactions = tuple(sorted(self._redaction_lines, key=len, reverse=True))

    def feed(self, chunk: bytes) -> None:
        self._accept_text(self._decoder.decode(chunk, final=False))

    def feed_event(self, event: dict) -> None:
        """Redact values before encoding; never replace JSON syntax."""
        # Arrival time is stamped here because it is the only point every ACP
        # event passes through on its way to disk; the provider payload itself
        # carries no clock, and without one neither turn latency nor output
        # token rate can be recovered from a finished log.
        if isinstance(event, dict) and "ts_ms" not in event:
            event = {**event, "ts_ms": int(time.time() * 1000)}

        def redact(value):
            if isinstance(value, str):
                return self._redact(value)
            if isinstance(value, list):
                return [redact(item) for item in value]
            if isinstance(value, dict):
                return {key: redact(item) for key, item in value.items()}
            return value

        self._append_line(json.dumps(redact(event), ensure_ascii=False))

    def finish(self) -> tuple[list[str], int, int, bool]:
        self._accept_text(self._decoder.decode(b"", final=True))
        if self._raw_line_tail and not self._discarding_line:
            self._append_line(self._redact(self._raw_line_tail.removesuffix("\r")))
        self._raw_line_tail = ""
        self._discarding_line = False
        return list(self._lines), self.line_count, self.byte_count, self.truncated

    def snapshot(self) -> tuple[list[str], int, int, bool]:
        """Return only fully redacted, complete lines accumulated so far."""
        return list(self._lines), self.line_count, self.byte_count, self.truncated

    def _redact(self, text: str) -> str:
        for value in self.redactions:
            text = text.replace(value, "[redacted]")
        return text

    def _accept_text(self, text: str) -> None:
        if self._discarding_line:
            if "\n" not in text:
                return
            _, text = text.split("\n", 1)
            self._discarding_line = False
        self._raw_line_tail += text
        while "\n" in self._raw_line_tail:
            line, self._raw_line_tail = self._raw_line_tail.split("\n", 1)
            self._append_line(self._redact(line.removesuffix("\r")))
        if len(self._raw_line_tail.encode("utf-8")) > self.max_bytes:
            self.line_count += 1
            self.truncated = True
            self._raw_line_tail = ""
            self._discarding_line = True

    def _append_line(self, line: str) -> None:
        self.line_count += 1
        if self.line_sink is not None:
            self.line_sink(line)
        size = len(line.encode("utf-8")) + 1
        if size > self.max_bytes:
            self.truncated = True
            return
        while self._lines and (len(self._lines) >= self.max_lines or self.byte_count + size > self.max_bytes):
            removed = self._lines.popleft()
            self.byte_count -= len(removed.encode("utf-8")) + 1
            self.truncated = True
        if self.byte_count + size > self.max_bytes:
            self.truncated = True
            return
        self._lines.append(line)
        self.byte_count += size


_LIVE_ATTEMPTS: dict[str, _LiveAttempt] = {}
_RUNNER_LOOP: asyncio.AbstractEventLoop | None = None
_RUNNER_READY = threading.Event()
_RUNNER_LOCK = threading.Lock()
class _InactivityHeartbeat:
    def __init__(self) -> None:
        self.last_activity = asyncio.get_running_loop().time()
        self.generation = 0
        self.changed = asyncio.Event()

    def touch(self) -> None:
        self.last_activity = asyncio.get_running_loop().time()
        self.generation += 1
        self.changed.set()


async def _wait_until_complete_or_inactive(completion, heartbeat: _InactivityHeartbeat, timeout: float) -> None:
    loop = asyncio.get_running_loop()
    while not completion.done():
        generation = heartbeat.generation
        remaining = heartbeat.last_activity + timeout - loop.time()
        if remaining <= 0:
            raise asyncio.TimeoutError
        heartbeat.changed.clear()
        if heartbeat.generation != generation:
            continue
        changed = asyncio.create_task(heartbeat.changed.wait())
        try:
            done, _ = await asyncio.wait(
                (completion, changed), timeout=remaining, return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not changed.done():
                changed.cancel()
            await asyncio.gather(changed, return_exceptions=True)
        if completion in done:
            await completion
            return
        if not done and heartbeat.generation == generation:
            raise asyncio.TimeoutError


def _execution_runner_loop() -> asyncio.AbstractEventLoop:
    """Keep detached attempts alive beyond an individual ASGI request scope."""
    global _RUNNER_LOOP
    with _RUNNER_LOCK:
        if _RUNNER_LOOP is None:
            _RUNNER_READY.clear()

            def run() -> None:
                global _RUNNER_LOOP
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                _RUNNER_LOOP = loop
                _RUNNER_READY.set()
                loop.run_forever()

            threading.Thread(target=run, name="authoring-execution-runner", daemon=True).start()
    _RUNNER_READY.wait()
    assert _RUNNER_LOOP is not None
    return _RUNNER_LOOP


def _submit_attempt(coroutine):
    return asyncio.run_coroutine_threadsafe(coroutine, _execution_runner_loop())


async def shutdown_authoring_execution() -> None:
    """Stop every owned tree before the control service releases its data paths."""
    from arena_authoring.services.dsh_web import shutdown_dsh_web_service
    from arena_authoring.services.mimo import shutdown_mimo_service
    from arena_authoring.services.zcode import shutdown_zcode_service

    live_attempts = list(_LIVE_ATTEMPTS.values())
    for live in live_attempts:
        if live.tree is not None:
            termination = asyncio.run_coroutine_threadsafe(live.tree.terminate_and_reap(), _execution_runner_loop())
            await asyncio.wrap_future(termination)
        if live.remote is not None:
            cancellation = asyncio.run_coroutine_threadsafe(cursor_cloud.cancel_remote(live.remote), _execution_runner_loop())
            try:
                await asyncio.wrap_future(cancellation)
            except Exception:
                pass
        if live.acp is not None:
            cancellation = asyncio.run_coroutine_threadsafe(live.acp.cancel(), _execution_runner_loop())
            try:
                await asyncio.wrap_future(cancellation)
            except Exception:
                pass
        if live.task is not None and not live.task.done():
            live.task.cancel()
    for live in live_attempts:
        if live.task is not None:
            try:
                await asyncio.wrap_future(live.task)
            except (asyncio.CancelledError, Exception):
                pass
    # concurrent.futures marks cancellation before the runner's finally block
    # has disposed its isolated SQLite handle; let that cleanup finish.
    await asyncio.sleep(0.1)
    shutdown = asyncio.run_coroutine_threadsafe(
        acp_provider.shutdown_sessions(), _execution_runner_loop(),
    )
    await asyncio.wrap_future(shutdown)
    zcode_shutdown = asyncio.run_coroutine_threadsafe(
        shutdown_zcode_service(), _execution_runner_loop(),
    )
    await asyncio.wrap_future(zcode_shutdown)
    mimo_shutdown = asyncio.run_coroutine_threadsafe(
        shutdown_mimo_service(), _execution_runner_loop(),
    )
    await asyncio.wrap_future(mimo_shutdown)
    with contextlib.suppress(Exception):
        await shutdown_dsh_web_service()


def _dsh_binary_version(binary: str = "dsh") -> str | None:
    """Version string of the dsh binary actually on PATH, for the run record."""
    import subprocess

    resolved = shutil.which(binary) or binary
    try:
        completed = subprocess.run(
            [resolved, "--version"], capture_output=True, text=True, timeout=20, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = (completed.stdout or completed.stderr or "").strip()
    return value.splitlines()[0][:120] if value else None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _lane_paths(lane_set_id: str, ordinal: int) -> tuple[Path, Path]:
    root = authoring_lanes._owned_root(lane_set_id) / f"lane-{ordinal}"
    workspace = (root / "workspace").resolve()
    checkpoints = (root / "checkpoints").resolve()
    if not workspace.is_relative_to(root.resolve()) or not checkpoints.is_relative_to(root.resolve()):
        raise AuthoringExecutionError("workspace_invalid")
    return workspace, checkpoints


def _lane_state_path(lane_set_id: str, ordinal: int) -> Path:
    root = authoring_lanes._owned_root(lane_set_id) / f"lane-{ordinal}"
    state = (root / "state").resolve()
    if not state.is_relative_to(root.resolve()):
        raise AuthoringExecutionError("workspace_invalid")
    return state


def _attempt_log_path(lane_set_id: str, ordinal: int, attempt_id: str) -> Path:
    root = authoring_lanes._owned_root(lane_set_id) / f"lane-{ordinal}"
    logs = (root / "logs").resolve()
    path = (logs / f"attempt-{attempt_id}.jsonl").resolve()
    if not logs.is_relative_to(root.resolve()) or not path.is_relative_to(logs):
        raise AuthoringExecutionError("workspace_invalid")
    return path


def _launch_workspace(workspace: Path) -> None:
    """Open an already-authorized local workspace without invoking a shell."""
    if os.name == "nt":
        os.startfile(str(workspace))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(workspace)], start_new_session=True)
    else:
        subprocess.Popen(["xdg-open", str(workspace)], start_new_session=True)


def _round_prompt(lane_set: AuthoringLaneSet, position: int) -> str:
    rounds = lane_set.frozen_snapshot_json.get("rounds", []) if isinstance(lane_set.frozen_snapshot_json, dict) else []
    for ordinal, round_data in enumerate(rounds, start=1):
        if isinstance(round_data, dict) and round_data.get("position", ordinal) == position and isinstance(round_data.get("prompt"), str):
            return round_data["prompt"]
    raise AuthoringExecutionError("round_not_found")


def _agent_history(lines: list) -> list[str]:
    messages: dict[str, str] = {}
    cursor_deltas: list[str] = []
    acp_messages: dict[str, str] = {}
    for index, line in enumerate(lines):
        if not isinstance(line, str):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") if isinstance(event, dict) else None
        if (
            isinstance(event, dict)
            and event.get("type") in {"item.started", "item.completed"}
            and isinstance(item, dict)
            and item.get("type") == "agent_message"
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ):
            messages[str(item.get("id") or f"event-{index}")] = item["text"].strip()
        if isinstance(event, dict) and event.get("type") == "assistant":
            message = event.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, list):
                cursor_deltas.extend(
                    part["text"] for part in content
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
                )
        if isinstance(event, dict) and event.get("type") == "acp_session_update":
            update = event.get("update")
            content = update.get("content") if isinstance(update, dict) else None
            if (
                isinstance(update, dict)
                and update.get("sessionUpdate") == "agent_message_chunk"
                and isinstance(content, dict)
                and content.get("type") == "text"
                and isinstance(content.get("text"), str)
            ):
                message_id = str(update.get("messageId") or "acp-agent-message")
                acp_messages[message_id] = acp_messages.get(message_id, "") + content["text"]
    cursor_message = "".join(cursor_deltas).strip()
    return [
        *messages.values(),
        *([cursor_message] if cursor_message else []),
        *(message.strip() for message in acp_messages.values() if message.strip()),
    ]


def _complete_attempt_history(lane_set_id: str, lane_ordinal: int, attempt: AuthoringRoundAttempt) -> list[str]:
    try:
        lines = _attempt_log_path(lane_set_id, lane_ordinal, attempt.id).read_text(
            encoding="utf-8",
        ).splitlines()
    except OSError:
        lines = []
    messages = _agent_history(lines)
    for message in _agent_history(attempt.log_tail_json):
        if message not in messages:
            messages.append(message)
    return messages


async def _prompt_with_history(
    db: AsyncSession,
    lane_set: AuthoringLaneSet,
    lane_id: str,
    position: int,
    *,
    include_transcripts: bool = True,
) -> str:
    current = _round_prompt(lane_set, position)
    if position == 1:
        return "\n".join((
            "# Arena workspace contract",
            "",
            "Build the playable product at index.html in the workspace root. This file and its supporting",
            "assets are the single product that every later round will continue modifying in place.",
            "Do not create per-round copies such as rounds/cp1/index.html; Arena snapshots the workspace",
            "after the turn completes.",
            "This is an unattended execution and implementation is already authorized. Do not enter plan",
            "mode, ask for confirmation, or stop after describing a plan. Use the file tools now and do not",
            "finish the turn until a complete runnable index.html exists in the workspace root.",
            "Do not paste the implementation into your response: response text is discarded. Only changes",
            "made through file-writing tools are retained and counted as completing this task.",
            "",
            "# Current round 1 task",
            "",
            current,
        ))
    result = await db.execute(
        select(AuthoringRoundAttempt)
        .join(AuthoringCheckpoint, AuthoringCheckpoint.attempt_id == AuthoringRoundAttempt.id)
        .where(
            AuthoringCheckpoint.lane_id == lane_id,
            AuthoringCheckpoint.round_position < position,
            AuthoringCheckpoint.publish_state == "ready",
        )
        .order_by(AuthoringCheckpoint.round_position)
    )
    attempts = {attempt.round_position: attempt for attempt in result.scalars()}
    lane = next((item for item in lane_set.lanes if item.id == lane_id), None)
    if lane is None:
        raise AuthoringExecutionError("not_found")
    sections = [
        f"# Long-horizon build context for round {position}",
        "",
        f"The same workspace continues from the verified cp{position - 1} checkpoint.",
        "Continue modifying the existing playable product at index.html in the workspace root and update",
        "its supporting assets in place. Do not create a separate per-round product under rounds/cpN;",
        "Arena snapshots the workspace after each successful turn.",
    ]
    if include_transcripts:
        sections.append(
            "Historical agent messages below are context only; the current-round task is authoritative."
        )
        for previous_position in range(1, position):
            sections.extend((
                "",
                f"## Previous round {previous_position} user task",
                "",
                _round_prompt(lane_set, previous_position),
            ))
            messages = (
                _complete_attempt_history(lane_set.id, lane.ordinal, attempts[previous_position])
                if previous_position in attempts else []
            )
            sections.extend((
                "",
                f"## Previous round {previous_position} Agent messages",
                "",
                "\n\n".join(messages) if messages else "(No retained Agent message.)",
            ))
    else:
        # The live agent session already carries every previous round as real
        # conversation history; only the checkpoint-restoration rules matter.
        sections.append(
            "This is one continuing conversation: earlier rounds remain in your own message history, "
            "and the current-round task is authoritative."
        )
    sections.extend(("", f"# Current round {position} task", "", current))
    return "\n".join(sections)


def _snapshot_invocation(
    lane: AuthoringLane,
    workspace: Path,
    prompt: str,
    *,
    attempt_id: str | None = None,
    native_session_id: str | None = None,
) -> tuple[str, list[str], dict[str, str], bytes | None]:
    snapshot = lane.adapter_snapshot_json
    if not isinstance(snapshot, dict):
        raise AuthoringExecutionError("adapter_unavailable")
    binary, argv, allowlist = snapshot.get("binary"), snapshot.get("argv"), snapshot.get("environment_allowlist")
    if not isinstance(binary, str) or not binary or not isinstance(argv, list) or not all(isinstance(value, str) for value in argv):
        raise AuthoringExecutionError("adapter_unavailable")
    if not isinstance(allowlist, list) or not all(isinstance(value, str) for value in allowlist):
        raise AuthoringExecutionError("adapter_unavailable")
    if workspace.is_symlink() or not workspace.is_dir():
        raise AuthoringExecutionError("workspace_invalid")
    env = {key: os.environ[key] for key in allowlist if key in os.environ}
    env = authoring_adapters.isolated_codex_environment(snapshot.get("id"), env)
    session_id_flag = snapshot.get("session_id_flag")
    if native_session_id is not None:
        if not isinstance(session_id_flag, str) or not session_id_flag:
            raise AuthoringExecutionError("adapter_unavailable")
        if binary == "grok" or (isinstance(snapshot.get("id"), str) and str(snapshot.get("id")).startswith("grokbuild+")):
            from arena_authoring.services.grok_cli import native_session_args

            argv = [
                *argv,
                *native_session_args(
                    binary=binary,
                    session_id_flag=session_id_flag,
                    native_session_id=native_session_id,
                    workspace=workspace,
                    adapter_id=snapshot.get("id"),
                ),
            ]
        else:
            argv = [*argv, session_id_flag, native_session_id]
    if snapshot.get("execution_mode") in {"dsh_session", "zcode_session", "mimo_session"}:
        # Session-backed rounds run through one arena-owned service process;
        # the invocation recorded here is provenance, not a per-round launch.
        binary, argv = authoring_adapters.resolve_authoring_command(binary, list(argv), env)
        return binary, argv, env, None
    explicit_parameters = {
        name: item["value"]
        for name, item in lane.generation_parameters_json.items()
        if isinstance(item, dict) and item.get("source") == "explicit" and "value" in item
    }
    if explicit_parameters and snapshot.get("id") != "builtin-python":
        from arena_authoring.services.generation_parameters import apply_generation_parameters

        apply_generation_parameters(snapshot["id"], explicit_parameters, env, workspace)
    try:
        resolved = resolve_command(
            binary=binary,
            argv=argv,
            prompt_transport=snapshot.get("prompt_transport"),
            prompt_flag=snapshot.get("prompt_flag"),
            cwd_binding=snapshot.get("cwd_binding"),
            cwd_flag=snapshot.get("cwd_flag"),
            workspace=workspace,
            prompt=prompt,
            env=env,
        )
    except (TypeError, ValueError) as error:
        raise AuthoringExecutionError("adapter_unavailable") from error
    binary, argv = authoring_adapters.resolve_authoring_command(resolved.binary, resolved.argv, resolved.env)
    return binary, list(argv), resolved.env, resolved.stdin_payload


def _interrupted_continuation_prompt(
    original_prompt: str,
    terminal_reason: str | None = None,
) -> str:
    repair_instruction = {
        "index_missing": (
            "The previous turn ended without creating index.html. Stop investigating or planning: "
            "your next tool call must create index.html. Do not use read, search, shell, or planning tools "
            "until index.html exists; then verify it before finishing."
        ),
        "shared_product_unchanged": (
            "The previous turn did not change the shared product. Stop investigating or planning: "
            "modify index.html with a file-writing tool immediately and verify the change before finishing."
        ),
    }.get(terminal_reason)
    lines = [
        "The previous turn was interrupted. Continue that same turn from the current native session and workspace.",
        "Do not repeat work that is already complete. If the earlier request was not received, complete it now.",
    ]
    if repair_instruction:
        lines.append(repair_instruction)
    lines.extend((
        "",
        "# Original turn request",
        "",
        original_prompt,
    ))
    return "\n".join(lines)


def _accepted_turn_continuation_prompt() -> str:
    return (
        "Continue the interrupted turn from the current native session and workspace. "
        "Do not repeat work that is already complete."
    )


async def _retry_pause(
    retry_number: int,
    *,
    base_seconds: int = 1,
    maximum_seconds: int = 4,
    delay_seconds: float | None = None,
) -> None:
    delay = (
        max(0.0, float(delay_seconds))
        if delay_seconds is not None
        else min(base_seconds * 2 ** (retry_number - 1), maximum_seconds)
    )
    await asyncio.sleep(delay)


def _zcode_retry_delay_seconds(retry_number: int, turn) -> float:
    """Bound the Arena continuation delay after ZCode exhausted a turn.

    DSH uses a short provider retry window and then opens another turn over
    the same durable history.  ZCode has no equivalent retry RPC, so the
    execution layer sends a continuation prompt in the same persisted
    session.  A provider hint is honored but capped to keep 429 recovery
    responsive.
    """
    initial = max(0.1, float(getattr(settings, "zcode_retry_initial_delay_seconds", 1.0)))
    maximum = max(initial, float(getattr(settings, "zcode_retry_max_delay_seconds", 15.0)))
    hinted = getattr(turn, "retry_after_seconds", None)
    try:
        hinted = float(hinted) if hinted is not None else None
    except (TypeError, ValueError):
        hinted = None
    if hinted is not None and hinted > 0:
        return min(hinted, maximum)
    return min(initial * 2 ** max(0, retry_number - 1), maximum)


def _mimo_retry_delay_seconds(retry_number: int, turn) -> float:
    """Bound the Arena continuation delay after a failed MiMo turn.

    MiMo exposes no provider retry RPC and no retry-after hint, so this is a
    plain bounded backoff over the same persisted session.
    """
    del turn  # No provider hint is available on the desktop-api.
    initial = max(0.1, float(getattr(settings, "mimo_retry_initial_delay_seconds", 5.0)))
    maximum = max(initial, float(getattr(settings, "mimo_retry_max_delay_seconds", 5.0)))
    return min(initial * 2 ** max(0, retry_number - 1), maximum)


async def _run_owned_process(
    binary: str,
    argv: list[str],
    workspace: Path,
    env: dict[str, str],
    stdin: bytes | None,
    on_tree=None,
    on_output=None,
    line_sink=None,
) -> tuple[int | None, list[str], int, int, bool]:
    """Run one explicitly-owned tree and expose it only to its live attempt."""
    spec = OwnedProcessSpec(
        binary=binary,
        argv=tuple(argv),
        cwd=workspace,
        env=env,
        stdin=stdin,
        wall_timeout_seconds=_attempt_wall_timeout(),
        log_max_bytes=settings.authoring_log_max_bytes,
    )
    tree = await start_owned_process(spec)
    if on_tree is not None:
        on_tree(tree)
    process = tree.process
    assert process.stdout is not None and process.stderr is not None and process.stdin is not None
    if stdin is not None:
        process.stdin.write(stdin)
        await process.stdin.drain()
    process.stdin.close()
    prompt_secret = stdin.decode("utf-8", errors="replace") if stdin is not None else None
    # Captured content (the workspace path, the stdin prompt) is scrubbed at any length.  The
    # argv/env seed is different: it mixes credentials with command vocabulary, and redacting
    # "exec" rewrote mcode's ``exec.result`` event type and silently broke token accounting --
    # the same failure that "acp" caused on the ACP path above.  Only credential-shaped
    # values are scrubbed there.
    collector = _BoundedRedactingLogCollector(
        spec.log_max_bytes,
        spec.log_max_lines,
        [str(workspace.resolve())] + ([prompt_secret] if prompt_secret else []),
        line_sink=line_sink,
    )
    collector.add_redactions([*env.values(), binary, *argv], min_chars=_MIN_SECRET_CHARS)
    heartbeat = _InactivityHeartbeat()

    async def drain(stream) -> None:
        while chunk := await stream.read(4096):
            collector.feed(chunk)
            heartbeat.touch()
            if on_output is not None:
                on_output(collector.snapshot())

    readers = [asyncio.create_task(drain(process.stdout)), asyncio.create_task(drain(process.stderr))]
    completion = asyncio.gather(process.wait(), *readers)
    timed_out = False
    try:
        await _wait_until_complete_or_inactive(completion, heartbeat, spec.wall_timeout_seconds)
    except asyncio.TimeoutError:
        timed_out = True
        await asyncio.shield(tree.terminate_and_reap())
        await asyncio.gather(completion, return_exceptions=True)
    except asyncio.CancelledError:
        await asyncio.shield(tree.terminate_and_reap())
        await asyncio.gather(completion, return_exceptions=True)
        raise
    finally:
        for reader in readers:
            if not reader.done():
                reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
        if not tree._closed:
            await tree.close()
        if on_tree is not None:
            on_tree(None)
    lines, line_count, byte_count, truncated = collector.finish()
    if on_output is not None:
        on_output((lines, line_count, byte_count, truncated))
    return (None if timed_out else process.returncode, lines, line_count, byte_count, truncated)


def _publish_checkpoint(workspace: Path, checkpoints: Path, attempt: AuthoringRoundAttempt) -> tuple[str, str, str, str, int]:
    try:
        publication = authoring_checkpoints.publish_checkpoint(workspace, checkpoints, attempt, attempt.lane_id)
    except authoring_checkpoints.CheckpointPublicationError as error:
        raise AuthoringExecutionError(error.code) from error
    return publication.id, publication.manifest_sha256, publication.artifact_sha256, publication.entry_path, publication.file_count


def _checkpoint_path(checkpoints: Path, checkpoint: AuthoringCheckpoint) -> Path:
    return checkpoints / f"cp-{checkpoint.round_position}-{checkpoint.attempt_id}"


def _verify_checkpoint(checkpoints: Path, checkpoint: AuthoringCheckpoint) -> bool:
    return authoring_checkpoints.verify_checkpoint(checkpoints, checkpoint).valid


def _attempt_wall_timeout() -> float:
    """Read an optional local timeout override at each attempt boundary."""
    path = getattr(settings, "authoring_attempt_wall_timeout_file", None)
    if path is not None:
        try:
            seconds = float(path.expanduser().read_text(encoding="utf-8").strip())
            if 1 <= seconds <= 86400:
                return seconds
        except (OSError, ValueError):
            pass
    return float(settings.authoring_attempt_wall_timeout_seconds)


def _tree_state(root: Path, *, exclude_rounds: bool = False) -> list[tuple[str, int, str]] | None:
    """Hash the mutable workspace tree without checkpoint-only or reproducible cache files."""
    if root.is_symlink() or not root.is_dir():
        return None
    state = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.name == authoring_checkpoints.MANIFEST_NAME or "node_modules" in relative.parts:
            continue
        if relative.parts and relative.parts[0] == ".arena":
            continue
        if exclude_rounds and relative.parts and relative.parts[0] == "rounds":
            continue
        if path.is_symlink():
            return [("<invalid-workspace>", -1, "")]
        if not path.is_file():
            continue
        payload = path.read_bytes()
        state.append((relative.as_posix(), len(payload), _hash_bytes(payload)))
    return state


def _shared_product_state(root: Path) -> list[tuple[str, int, str]] | None:
    entry = root / authoring_checkpoints.ENTRY_NAME
    if entry.is_symlink() or not entry.is_file():
        return None
    return _tree_state(root, exclude_rounds=True)


def _static_resource_issue(root: Path) -> str | None:
    entry = root / authoring_checkpoints.ENTRY_NAME
    try:
        parser = _HtmlResourceCollector()
        parser.feed(entry.read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        return "local_dependency_missing"
    root = root.resolve()
    for reference in parser.references:
        parsed = urlsplit(reference)
        if parsed.netloc or parsed.scheme.lower() in {"http", "https"}:
            return "external_url_forbidden"
        if parsed.scheme or not parsed.path:
            continue
        relative = unquote(parsed.path).lstrip("/")
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root) or candidate.is_symlink() or not candidate.is_file():
            return "local_dependency_missing"
    return None


def _round_history_state(root: Path, *, exclude_round: int | None = None) -> list[tuple[str, int, str]] | None:
    rounds = root / "rounds"
    if not rounds.exists():
        return []
    state = _tree_state(rounds)
    if state is None or exclude_round is None:
        return state
    # The current round is the staged output being published; only older
    # snapshots must match the verified predecessor exactly.
    current_prefix = f"cp{exclude_round}/"
    return [item for item in state if not item[0].startswith(current_prefix)]


def _strip_round_history(workspace: Path, attempt_id: str) -> None:
    """Archive model-created ``rounds/`` copies out of the workspace before validation.

    Some authoring models mirror the product into ``rounds/cp1/`` despite the
    contract; the root product itself is unaffected, so with
    ``ARENA_STRIP_ROUND_HISTORY`` set the copies are moved next to the
    workspace (kept for audit) instead of failing the attempt as
    ``shared_product_forked``. Off by default: the shared-product hash already
    excludes ``rounds/``, so stripping changes no other validation outcome.
    """
    if os.environ.get("ARENA_STRIP_ROUND_HISTORY", "").strip().lower() not in {"1", "true", "yes"}:
        return
    rounds = workspace / "rounds"
    if not rounds.exists():
        return
    archive = workspace.parent / "round-history-archive"
    archive.mkdir(parents=True, exist_ok=True)
    target = archive / f"{attempt_id or uuid.uuid4().hex}"
    try:
        shutil.move(str(rounds), str(target))
    except OSError:
        shutil.rmtree(rounds, ignore_errors=True)


def _promote_workspace(workspace: Path, replacement: Path) -> None:
    state = workspace.parent / "state"
    state.mkdir(exist_ok=True)
    backup = state / f"{workspace.name}.backup-{uuid.uuid4().hex}"
    workspace_moved = False
    promoted = False
    try:
        if workspace.exists():
            os.replace(workspace, backup)
            workspace_moved = True
        try:
            os.replace(replacement, workspace)
        except OSError:
            # Windows can reject a directory replacement briefly even after the destination was
            # moved away. Copying from the verified staging tree keeps the old workspace in backup
            # until the new one is complete, so a failed rebuild never strands the lane root.
            shutil.copytree(replacement, workspace)
            shutil.rmtree(replacement)
    except Exception:
        if workspace_moved:
            if workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)
            try:
                os.replace(backup, workspace)
            except OSError:
                shutil.copytree(backup, workspace)
                shutil.rmtree(backup, ignore_errors=True)
        raise
    else:
        promoted = True
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    finally:
        if promoted and replacement.exists():
            shutil.rmtree(replacement, ignore_errors=True)


def _restore_checkpoint(workspace: Path, checkpoints: Path, checkpoint: AuthoringCheckpoint, *, seed: bool = False) -> None:
    source = _checkpoint_path(checkpoints, checkpoint)
    if not _verify_checkpoint(checkpoints, checkpoint):
        raise AuthoringExecutionError("checkpoint_invalid")
    state = workspace.parent / "state"
    state.mkdir(exist_ok=True)
    replacement = state / f"{workspace.name}.restore-{uuid.uuid4().hex}"
    try:
        shutil.copytree(source, replacement, ignore=shutil.ignore_patterns(".manifest.json"))
        if seed:
            # A predecessor already contains the accepted authored product.
            # Re-seeding the original task payload here would overwrite model
            # edits between rounds; only runner-owned dependencies may return.
            authoring_lanes.seed_lane_runtime(replacement)
        _promote_workspace(workspace, replacement)
    finally:
        if replacement.exists():
            shutil.rmtree(replacement, ignore_errors=True)


def _reset_workspace(workspace: Path) -> None:
    state = workspace.parent / "state"
    state.mkdir(exist_ok=True)
    replacement = state / f"{workspace.name}.reset-{uuid.uuid4().hex}"
    try:
        replacement.mkdir()
        authoring_lanes.seed_lane_workspace(replacement)
        _promote_workspace(workspace, replacement)
    finally:
        if replacement.exists():
            shutil.rmtree(replacement, ignore_errors=True)


async def _append_event(db: AsyncSession, attempt: AuthoringRoundAttempt, event_type: str, generation: int, *, from_status: str | None = None, to_status: str | None = None, reason_code: str | None = None) -> None:
    sequence = (await db.scalar(select(func.count(AuthoringAttemptEvent.id)).where(AuthoringAttemptEvent.attempt_id == attempt.id))) + 1
    db.add(AuthoringAttemptEvent(attempt_id=attempt.id, sequence=sequence, event_type=event_type, from_status=from_status, to_status=to_status, reason_code=reason_code, state_generation=generation))


async def _load_lane(db: AsyncSession, draft_id: str, lane_set_id: str, lane_id: str) -> tuple[AuthoringLaneSet, AuthoringLane]:
    result = await db.execute(
        select(AuthoringLaneSet)
        .where(AuthoringLaneSet.id == lane_set_id, AuthoringLaneSet.draft_id == draft_id)
        .options(
            selectinload(AuthoringLaneSet.lanes).selectinload(AuthoringLane.execution),
        )
    )
    lane_set = result.unique().scalar_one_or_none()
    lane = next((item for item in lane_set.lanes if item.id == lane_id), None) if lane_set else None
    if lane_set is None or lane is None:
        raise AuthoringExecutionError("not_found")
    return lane_set, lane


def _runner_sessions(db: AsyncSession):
    """Give the detached runner fresh sessions on the request's existing engine."""
    if db.bind is None:
        raise AuthoringExecutionError("runner_unavailable")
    return async_sessionmaker(db.bind, expire_on_commit=False)


async def _set_running(db: AsyncSession, lane_id: str, attempt_id: str, owner_token: str, generation: int) -> bool:
    claimed = await db.execute(
        update(AuthoringLaneExecution)
        .where(
            AuthoringLaneExecution.lane_id == lane_id,
            AuthoringLaneExecution.active_attempt_id == attempt_id,
            AuthoringLaneExecution.state_generation == generation,
            AuthoringLaneExecution.status == "starting",
        )
        .values(status="running")
    )
    attempt = await db.execute(
        update(AuthoringRoundAttempt)
        .where(
            AuthoringRoundAttempt.id == attempt_id,
            AuthoringRoundAttempt.owner_token == owner_token,
            AuthoringRoundAttempt.status == "starting",
        )
        .values(status="running")
    )
    if claimed.rowcount != 1 or attempt.rowcount != 1:
        await db.rollback()
        return False
    await db.commit()
    return True


async def _claim_publication(db: AsyncSession, lane_id: str, attempt_id: str, owner_token: str, generation: int) -> bool:
    claimed = await db.execute(
        update(AuthoringLaneExecution)
        .where(
            AuthoringLaneExecution.lane_id == lane_id,
            AuthoringLaneExecution.active_attempt_id == attempt_id,
            AuthoringLaneExecution.state_generation == generation,
            AuthoringLaneExecution.status.in_(("starting", "running")),
        )
        .values(status="publishing")
    )
    attempt = await db.execute(
        update(AuthoringRoundAttempt)
        .where(
            AuthoringRoundAttempt.id == attempt_id,
            AuthoringRoundAttempt.owner_token == owner_token,
            AuthoringRoundAttempt.status.in_(("starting", "running")),
        )
        .values(status="publishing")
    )
    if claimed.rowcount != 1 or attempt.rowcount != 1:
        await db.rollback()
        return False
    await db.commit()
    return True


async def _write_terminal(
    db: AsyncSession,
    *,
    lane_id: str,
    attempt_id: str,
    owner_token: str,
    generation: int,
    status: str,
    reason: str | None,
    next_round_position: int | None = None,
    checkpoint: AuthoringCheckpoint | None = None,
    process_result: tuple[int | None, list[str], int, int, bool] | None = None,
    from_status: str = "running",
) -> bool:
    """The only terminal writer: its owner-token/generation CAS chooses the winner."""
    allowed_statuses = ("cancelling",) if from_status == "cancelling" else ("starting", "running", "publishing")
    execution_values = {
        "status": status,
        "active_attempt_id": None,
        "state_generation": AuthoringLaneExecution.state_generation + 1,
    }
    if next_round_position is not None:
        execution_values["next_round_position"] = next_round_position
    claimed = await db.execute(
        update(AuthoringLaneExecution)
        .where(
            AuthoringLaneExecution.lane_id == lane_id,
            AuthoringLaneExecution.active_attempt_id == attempt_id,
            AuthoringLaneExecution.state_generation == generation,
            AuthoringLaneExecution.status.in_(allowed_statuses),
        )
        .values(**execution_values)
    )
    if claimed.rowcount != 1:
        await db.rollback()
        return False
    attempt_values = {"status": status, "terminal_reason": reason, "finished_at": _now()}
    if process_result is not None:
        exit_code, lines, line_count, byte_count, truncated = process_result
        attempt_values.update({
            "exit_code": exit_code,
            "log_tail_json": lines,
            "log_line_count": line_count,
            "log_byte_count": byte_count,
            "log_truncated": truncated,
        })
    updated_attempt = await db.execute(
        update(AuthoringRoundAttempt)
        .where(
            AuthoringRoundAttempt.id == attempt_id,
            AuthoringRoundAttempt.owner_token == owner_token,
            AuthoringRoundAttempt.status.in_(allowed_statuses),
        )
        .values(**attempt_values)
    )
    if updated_attempt.rowcount != 1:
        await db.rollback()
        return False
    attempt = await db.scalar(select(AuthoringRoundAttempt).where(AuthoringRoundAttempt.id == attempt_id))
    execution = await db.scalar(select(AuthoringLaneExecution).where(AuthoringLaneExecution.lane_id == lane_id))
    if attempt is None or execution is None:
        await db.rollback()
        return False
    if checkpoint is not None:
        db.add(checkpoint)
    await _append_event(
        db,
        attempt,
        "published" if checkpoint is not None else "terminal",
        execution.state_generation,
        from_status=from_status,
        to_status=status,
        reason_code=reason,
    )
    await db.commit()
    return True


async def _run_attempt(
    sessions,
    *,
    lane_id: str,
    attempt_id: str,
    owner_token: str,
    generation: int,
    workspace: Path,
    checkpoints: Path,
    binary: str,
    argv: list[str],
    env: dict[str, str],
    stdin: bytes | None,
    retry_invocation: tuple[str, list[str], dict[str, str], bytes | None] | None,
    execution_mode: str,
    prompt: str,
    retry_prompt: str,
    reconstruction_prompt: str,
    resume_interrupted: bool,
    fresh_session: bool,
    forced_reconstruction_reason: str | None = None,
    allow_session_reconstruction: bool,
    session_branch_id: str,
    state_directory: Path,
    adapter_identity: str,
    acp_model_id: str | None,
    acp_mode_id: str | None,
    acp_thought_level: str | None,
    selected_model_id: str | None,
    dsh_preset: str | None,
    selected_model_provider: str | None,
    round_position: int,
    predecessor_checkpoint_id: str | None,
    prompt_sha256: str,
    full_log_path: Path,
) -> None:
    live = _LIVE_ATTEMPTS[attempt_id]
    # A failed round is diagnosed from its exit code and bounded log, so the terminal write keeps
    # whatever the process produced before the failure instead of only its reason code.
    result: tuple[int | None, list[str], int, int, bool] | None = None
    full_log = None

    def record_recovery_error(original_reason: str, error: Exception) -> None:
        if full_log is None:
            return
        try:
            full_log.write(json.dumps({
                "type": "arena_workspace_recovery_error",
                "original_reason": original_reason,
                "error": str(error),
            }, ensure_ascii=False) + "\n")
            full_log.flush()
        except OSError:
            pass

    async def restore_nonresumable_failure() -> None:
        predecessor = None
        if predecessor_checkpoint_id is not None:
            async with sessions() as rollback_db:
                predecessor = await rollback_db.scalar(select(AuthoringCheckpoint).where(
                    AuthoringCheckpoint.id == predecessor_checkpoint_id,
                    AuthoringCheckpoint.lane_id == lane_id,
                    AuthoringCheckpoint.publish_state == "ready",
                ))
            if predecessor is None:
                raise AuthoringExecutionError("predecessor_missing")
        if predecessor is not None:
            _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
        elif round_position == 1:
            _reset_workspace(workspace)
        if execution_mode in SESSION_EXECUTION_MODES and execution_mode != "mimo_session":
            authoring_sessions.rebase(state_directory, lane_id)

    async def restore_for_session_reconstruction(_reason: str) -> None:
        predecessor = None
        if predecessor_checkpoint_id is not None:
            async with sessions() as rollback_db:
                predecessor = await rollback_db.scalar(select(AuthoringCheckpoint).where(
                    AuthoringCheckpoint.id == predecessor_checkpoint_id,
                    AuthoringCheckpoint.lane_id == lane_id,
                    AuthoringCheckpoint.publish_state == "ready",
                ))
            if predecessor is None:
                raise AuthoringExecutionError("predecessor_missing")
        if predecessor is not None:
            _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
        elif round_position == 1:
            _reset_workspace(workspace)

    try:
        full_log_path.parent.mkdir(parents=True, exist_ok=True)
        full_log = full_log_path.open("x", encoding="utf-8", newline="\n")
        log_encoder = ToolProgressEncoder() if execution_mode == "acp_process" else None
        if log_encoder is not None:
            full_log.write(ATTEMPT_LOG_HEADER + "\n")

        def write_full_log(line: str) -> None:
            assert full_log is not None
            if log_encoder is not None:
                line = log_encoder.encode(line)
            full_log.write(line + "\n")
            full_log.flush()

        user_message_payload = {
            "type": "arena_user_message",
            "role": "user",
            "round_position": round_position,
            "content": prompt,
        }
        if execution_mode == "acp_process":
            user_message_payload["ts_ms"] = int(time.time() * 1000)
        write_full_log(json.dumps(user_message_payload, ensure_ascii=False))
        async with sessions() as db:
            if not await _set_running(db, lane_id, attempt_id, owner_token, generation):
                return

        def set_tree(tree: OwnedProcessTree | None) -> None:
            live.tree = tree

        def set_output(snapshot: tuple[list[str], int, int, bool]) -> None:
            live.log_snapshot = snapshot

        async def record_retry(
            retry_number: int,
            reason: str,
            *,
            base_seconds: int = 1,
            maximum_seconds: int = 4,
            delay_seconds: float | None = None,
            details: dict | None = None,
            retry_limit: int | None = None,
        ) -> None:
            payload = {
                "type": "arena_retry",
                "retry_number": retry_number,
                "reason": reason,
            }
            if execution_mode == "acp_process":
                payload["ts_ms"] = int(time.time() * 1000)
            if retry_limit is not None:
                payload["retry_limit"] = retry_limit
            if delay_seconds is not None:
                payload["delay_seconds"] = round(max(0.0, float(delay_seconds)), 3)
            if details:
                payload.update(details)
            write_full_log(json.dumps(payload, ensure_ascii=False))
            await _retry_pause(
                retry_number,
                base_seconds=base_seconds,
                maximum_seconds=maximum_seconds,
                delay_seconds=delay_seconds,
            )

        if execution_mode == "cursor_cloud":
            def set_remote(remote: tuple[str, str, str] | None) -> None:
                live.remote = remote

            arguments = (
                workspace, prompt, round_position,
                settings.authoring_checkpoint_max_bytes,
                settings.authoring_log_max_bytes,
                set_output, set_remote,
            )
            optional = {"fresh_session": True} if fresh_session else {}
            if selected_model_id is not None:
                optional["model_id"] = selected_model_id
            try:
                result = await cursor_cloud.run_round(*arguments, **optional)
            except cursor_cloud.CursorCloudError as error:
                # Cursor does not expose an idempotency key for follow-up
                # runs. A transport failure may mean the prompt was accepted,
                # so automatic resubmission would be an unsafe duplicate.
                raise AuthoringExecutionError(error.code) from error
        elif execution_mode == "acp_process":
            collector = _BoundedRedactingLogCollector(
                settings.authoring_log_max_bytes,
                200,
                [str(workspace.resolve()), prompt],
                line_sink=write_full_log,
            )
            collector.add_redactions(
                [*env.values(), binary, *argv],
                min_chars=_MIN_SECRET_CHARS,
            )
            prompt_accepted = False

            def record_event(event: dict) -> None:
                nonlocal prompt_accepted
                if event.get("type") == "acp_session_update":
                    prompt_accepted = True
                collector.feed_event(event)
                set_output(collector.snapshot())

            def set_acp(handle: acp_provider.AcpRunHandle | None) -> None:
                live.acp = handle

            retry_number = 0
            capacity_retries = 0
            quota_retries = 0
            while True:
                try:
                    await acp_provider.run_round(
                        binary=binary,
                        argv=argv,
                        workspace=workspace,
                        state_directory=state_directory,
                        env=env,
                        prompt=(
                            prompt if retry_number == 0 and capacity_retries == 0 and quota_retries == 0
                            else _accepted_turn_continuation_prompt() if prompt_accepted
                            else retry_prompt
                        ),
                        round_position=round_position,
                        adapter_identity=adapter_identity,
                        model_id=acp_model_id,
                        mode_id=acp_mode_id,
                        thought_level=acp_thought_level,
                        wall_timeout_seconds=_attempt_wall_timeout(),
                        log_max_bytes=settings.authoring_log_max_bytes,
                        on_event=record_event,
                        on_handle=set_acp,
                        resume_interrupted=resume_interrupted or retry_number > 0 or capacity_retries > 0 or quota_retries > 0,
                        fresh_session=fresh_session and retry_number == 0 and capacity_retries == 0 and quota_retries == 0,
                        forced_reconstruction_reason=(
                            forced_reconstruction_reason
                            if retry_number == 0 and capacity_retries == 0 and quota_retries == 0
                            else None
                        ),
                        allow_session_reconstruction=allow_session_reconstruction,
                        reconstruction_prompt=reconstruction_prompt,
                        on_reconstruction=restore_for_session_reconstruction,
                    )
                    lines, line_count, byte_count, truncated = collector.finish()
                    result = (0, lines, line_count, byte_count, truncated)
                    set_output((lines, line_count, byte_count, truncated))
                    break
                except acp_provider.AcpProviderError as error:
                    if error.code == "quota_exhausted" and quota_retries < settings.kimi_quota_max_retries:
                        quota_retries += 1
                        await record_retry(
                            quota_retries,
                            error.code,
                            delay_seconds=float(settings.kimi_quota_retry_seconds),
                            retry_limit=settings.kimi_quota_max_retries,
                        )
                        continue
                    if error.code == capacity_backoff.CAPACITY_ERROR_CODE:
                        # Provider capacity outages retry on the ramp then
                        # steady schedule, separate from the transport retry
                        # budget, until the outage ends or the run is
                        # cancelled manually.
                        capacity_retries += 1
                        delay = capacity_backoff.capacity_retry_delay(capacity_retries)
                        capacity_backoff.announce_capacity_retry(
                            scope=f"round {round_position}",
                            adapter_id=adapter_identity,
                            retry=capacity_retries,
                            delay_seconds=delay,
                        )
                        await record_retry(capacity_retries, error.code, delay_seconds=delay)
                        continue
                    # Any non-capacity outcome means the provider was reached:
                    # the next capacity incident starts a fresh backoff
                    # sequence instead of continuing the count.
                    capacity_retries = 0
                    quota_retries = 0
                    budget = int(settings.authoring_attempt_retry_count)
                    if error.code in {"acp_request_failed", "wall_timeout"} and (
                        budget < 0 or retry_number < budget
                    ):
                        retry_number += 1
                        # The provider layer raises acp_request_failed from a
                        # bare ``raise ... from error``, so the underlying mcode
                        # message never reached the log. Every retry then
                        # looked identical and undiagnosable; record the
                        # original text so a recurring failure is actionable.
                        cause = error.__cause__ or error
                        detail = f"{type(cause).__name__}: {cause}"[:400]
                        # A transient transport failure recovers on its own
                        # given a little time, so space retries out instead of
                        # re-firing the same request immediately. The ramp
                        # mirrors the capacity backoff schedule.
                        delay = capacity_backoff.capacity_retry_delay(retry_number)
                        if retry_number > 1:
                            await asyncio.sleep(min(delay, 30.0))
                        await record_retry(
                            retry_number,
                            error.code,
                            delay_seconds=float(delay),
                            retry_limit=None if budget < 0 else budget,
                            details={"cause": detail} if detail else None,
                        )
                        continue
                    lines, line_count, byte_count, truncated = collector.finish()
                    result = (
                        None if error.code == "wall_timeout" else 1,
                        lines,
                        line_count,
                        byte_count,
                        truncated,
                    )
                    set_output((lines, line_count, byte_count, truncated))
                    raise AuthoringExecutionError(error.code) from error
        else:
            if execution_mode == "zcode_session":
                from arena_authoring.services import zcode

                set_tree(None)
                provider_key = selected_model_provider or "builtin:bigmodel"
                model_id = selected_model_id or "GLM-5.3-Flash"
                turn = None
                client = None
                last_zcode_error: str | None = None
                # A ZCode app-server turn can internally retry a provider
                # request many times (the adapter's maxRetries=20 override is
                # intentionally preserved).  Arena should add at most one
                # same-session continuation, with one aggregate deadline, so
                # exhausted turns cannot occupy a lane for the global retry
                # budget or race the next round indefinitely.
                # Deliberately capped at one even when the transport budget is
                # unbounded: a single aggregate deadline already bounds this
                # path, and an unbounded count here would let a broken session
                # hold the lane for the whole cap.
                zcode_retry_limit = 0 if int(settings.authoring_attempt_retry_count) < 0 else min(
                    1, max(0, int(settings.authoring_attempt_retry_count))
                )
                zcode_attempt_cap_seconds = max(
                    300.0,
                    float(getattr(settings, "zcode_attempt_hard_cap_seconds", 14400)),
                )
                zcode_attempt_deadline = time.monotonic() + zcode_attempt_cap_seconds
                # Each native turn, including a continuation, has its own configured
                # cap.  Do not clamp this to two hours: official max-tier turns can
                # legitimately finish just after that boundary.
                zcode_turn_cap_seconds = max(
                    0.1,
                    float(getattr(settings, "zcode_turn_hard_cap_seconds", 14400)),
                )
                for retry_number in range(zcode_retry_limit + 1):
                    turn = None
                    remaining_seconds = zcode_attempt_deadline - time.monotonic()
                    if remaining_seconds <= 0:
                        last_zcode_error = last_zcode_error or "wall_timeout"
                        break
                    retry_attempt_id = (
                        attempt_id
                        if retry_number == 0
                        else f"{attempt_id}-retry-{retry_number}"
                    )
                    retry_turn_prompt = (
                        prompt
                        if retry_number == 0
                        else _accepted_turn_continuation_prompt()
                    )
                    inactivity_seconds = (
                        _attempt_wall_timeout()
                        if retry_number == 0
                        else min(
                            float(getattr(settings, "zcode_continuation_inactivity_seconds", 900)),
                            remaining_seconds,
                        )
                    )
                    hard_cap_seconds = min(zcode_turn_cap_seconds, remaining_seconds)
                    if retry_number > 0:
                        hard_cap_seconds = min(
                            hard_cap_seconds,
                            float(getattr(settings, "zcode_continuation_hard_cap_seconds", 1800)),
                        )
                    for reconnect in range(2):
                        try:
                            client = await zcode.zcode_client(
                                binary=binary,
                                provider_key=provider_key,
                                model_id=model_id,
                                environment=env,
                            )
                            turn = await client.run_round(
                                lane_id=session_branch_id,
                                attempt_id=retry_attempt_id,
                                workspace=workspace,
                                state_directory=state_directory,
                                prompt=retry_turn_prompt,
                                inactivity_seconds=inactivity_seconds,
                                hard_cap_seconds=hard_cap_seconds,
                                startup_inactivity_seconds=float(
                                    getattr(settings, "zcode_startup_inactivity_seconds", 180)
                                ),
                            )
                            break
                        except zcode.ZcodeError as error:
                            if reconnect == 0 and error.code in {"service_unreachable", "zcode_protocol_timeout"}:
                                if client is not None:
                                    await zcode.restart_zcode_service(client)
                                continue
                            last_zcode_error = error.code
                            if (
                                retry_number < zcode_retry_limit
                                and error.code in {
                                    "service_unreachable",
                                    "zcode_protocol_timeout",
                                    "wall_timeout",
                                    "turn_hard_cap",
                                }
                                and time.monotonic() < zcode_attempt_deadline
                            ):
                                write_full_log(json.dumps({
                                    "type": "arena_zcode_error",
                                    "retry_number": retry_number,
                                    "reason": error.code,
                                    "message": str(error)[:800],
                                }, ensure_ascii=False))
                                await record_retry(
                                    retry_number + 1,
                                    error.code,
                                    delay_seconds=_zcode_retry_delay_seconds(retry_number + 1, None),
                                    retry_limit=zcode_retry_limit,
                                )
                                break
                            raise AuthoringExecutionError(error.code) from error
                    if turn is None:
                        if last_zcode_error and retry_number >= zcode_retry_limit:
                            raise AuthoringExecutionError(last_zcode_error)
                        continue
                    for entry in turn.trace:
                        write_full_log(json.dumps({"type": "arena_zcode_trace", **entry}, ensure_ascii=False))
                    turn_log = {
                        "type": "arena_zcode_turn",
                        "session_id": turn.session_id,
                        "provider": provider_key,
                        "model": model_id,
                        "seq": turn.final_seq,
                        "reason": turn.reason,
                        "retry_number": retry_number,
                        "token_count": turn.token_count,
                        "history_round_count": turn.history_round_count,
                        "context_used": turn.context_used,
                        "context_window": turn.context_window,
                    }
                    for field in ("error_code", "error_status", "provider_retry_after_ms"):
                        value = getattr(turn, field, None)
                        if value is not None:
                            turn_log[field] = value
                    if getattr(turn, "error_message", None):
                        turn_log["error_message"] = str(turn.error_message)[:800]
                    write_full_log(json.dumps(turn_log, ensure_ascii=False))
                    if turn.succeeded or not turn.retryable or retry_number >= zcode_retry_limit:
                        break
                    # ZCode does not expose dsh's provider retry RPC.  The
                    # exhausted turn is therefore continued with a new input
                    # id in the same persisted session/workspace, preserving
                    # all files and conversation history already produced.
                    delay_seconds = _zcode_retry_delay_seconds(retry_number + 1, turn)
                    await record_retry(
                        retry_number + 1,
                        turn.reason,
                        delay_seconds=delay_seconds,
                        details={
                            "session_id": turn.session_id,
                            "error_code": getattr(turn, "error_code", None),
                            "error_status": getattr(turn, "error_status", None),
                            "provider_retry_after_ms": getattr(turn, "provider_retry_after_ms", None),
                        },
                        retry_limit=zcode_retry_limit,
                    )
                if turn is None:
                    raise AuthoringExecutionError(last_zcode_error or "wall_timeout")
                text = turn.text
                log_lines = [text] if text else []
                result = (
                    0 if turn.succeeded else 1,
                    log_lines,
                    len(log_lines),
                    len(text.encode("utf-8", errors="replace")),
                    False,
                )
                set_output((log_lines, len(log_lines), len(text.encode("utf-8", errors="replace")), False))
            elif execution_mode == "mimo_session":
                from arena_authoring.services import mimo

                set_tree(None)
                model_id = selected_model_id or "mimo-x-pro-preview"
                turn = None
                client = None
                last_mimo_error: str | None = None
                # Arena adds at most one same-session continuation, with one
                # aggregate deadline, so a failing turn cannot occupy a lane
                # for the whole global retry budget.
                # One same-session continuation, even under an unbounded
                # transport budget: the aggregate deadline bounds this path and
                # MiMo owns its own session lifetime.
                mimo_retry_limit = 0 if int(settings.authoring_attempt_retry_count) < 0 else min(
                    1, max(0, int(settings.authoring_attempt_retry_count))
                )
                mimo_attempt_cap_seconds = max(
                    300.0,
                    float(getattr(settings, "mimo_attempt_hard_cap_seconds", 14400)),
                )
                mimo_attempt_deadline = time.monotonic() + mimo_attempt_cap_seconds
                mimo_turn_cap_seconds = max(
                    0.1,
                    float(getattr(settings, "mimo_turn_hard_cap_seconds", 14400)),
                )
                # A rebuild cannot clear a MiMo conversation through this API,
                # so it must claim a different pooled session instead.
                excluded_sessions: frozenset[str] = frozenset()
                for retry_number in range(mimo_retry_limit + 1):
                    turn = None
                    remaining_seconds = mimo_attempt_deadline - time.monotonic()
                    if remaining_seconds <= 0:
                        last_mimo_error = last_mimo_error or "wall_timeout"
                        break
                    retry_attempt_id = (
                        attempt_id
                        if retry_number == 0
                        else f"{attempt_id}-retry-{retry_number}"
                    )
                    retry_turn_prompt = (
                        prompt
                        if retry_number == 0
                        else _accepted_turn_continuation_prompt()
                    )
                    inactivity_seconds = (
                        settings.authoring_attempt_wall_timeout_seconds
                        if retry_number == 0
                        else min(
                            float(getattr(settings, "mimo_continuation_inactivity_seconds", 900)),
                            remaining_seconds,
                        )
                    )
                    hard_cap_seconds = min(mimo_turn_cap_seconds, remaining_seconds)
                    if retry_number > 0:
                        hard_cap_seconds = min(
                            hard_cap_seconds,
                            float(getattr(settings, "mimo_continuation_hard_cap_seconds", 14400)),
                        )
                    try:
                        client = await mimo.mimo_client(environment=env)
                        if retry_number == 0 and (
                            forced_reconstruction_reason is not None or fresh_session
                        ):
                            # Read the durable binding directly: a rebuild has
                            # already minted a new branch id, so a lane_id match
                            # would never find the session it must escape.
                            stale = client.persisted_session_id(state_directory)
                            if stale is not None:
                                excluded_sessions = frozenset({stale})
                        turn = await client.run_round(
                            lane_id=session_branch_id,
                            attempt_id=retry_attempt_id,
                            workspace=workspace,
                            state_directory=state_directory,
                            model_id=model_id,
                            prompt=retry_turn_prompt,
                            inactivity_seconds=inactivity_seconds,
                            hard_cap_seconds=hard_cap_seconds,
                            exclude_sessions=excluded_sessions,
                        )
                    except mimo.MimoError as error:
                        last_mimo_error = error.code
                        if (
                            retry_number < mimo_retry_limit
                            and error.code in {
                                "mimo_service_unreachable",
                                "mimo_engine_not_ready",
                                "mimo_session_busy",
                                "wall_timeout",
                                "turn_hard_cap",
                            }
                            and time.monotonic() < mimo_attempt_deadline
                        ):
                            write_full_log(json.dumps({
                                "type": "arena_mimo_error",
                                "retry_number": retry_number,
                                "reason": error.code,
                                "message": str(error)[:800],
                            }, ensure_ascii=False))
                            await record_retry(
                                retry_number + 1,
                                error.code,
                                delay_seconds=_mimo_retry_delay_seconds(retry_number + 1, None),
                                retry_limit=mimo_retry_limit,
                            )
                            continue
                        # A terminal MiMo failure is otherwise recorded by code
                        # alone; the message is what distinguishes "renderer
                        # rejected the create" from "cannot verify the created
                        # session", so it must reach the durable attempt log.
                        write_full_log(json.dumps({
                            "type": "arena_mimo_error",
                            "retry_number": retry_number,
                            "reason": error.code,
                            "message": str(error)[:800],
                        }, ensure_ascii=False))
                        raise AuthoringExecutionError(error.code) from error
                    for entry in turn.trace:
                        write_full_log(json.dumps({"type": "arena_mimo_trace", **entry}, ensure_ascii=False))
                    turn_log = {
                        "type": "arena_mimo_turn",
                        "session_id": turn.session_id,
                        "model": model_id,
                        "reason": turn.reason,
                        "retry_number": retry_number,
                        "token_count": turn.token_count,
                    }
                    if turn.error_message:
                        turn_log["error_message"] = str(turn.error_message)[:800]
                    write_full_log(json.dumps(turn_log, ensure_ascii=False))
                    if turn.succeeded or not turn.retryable or retry_number >= mimo_retry_limit:
                        break
                    await record_retry(
                        retry_number + 1,
                        turn.reason,
                        delay_seconds=_mimo_retry_delay_seconds(retry_number + 1, turn),
                        details={"session_id": turn.session_id},
                        retry_limit=mimo_retry_limit,
                    )
                if turn is None:
                    raise AuthoringExecutionError(last_mimo_error or "wall_timeout")
                text = turn.text
                log_lines = [text] if text else []
                result = (
                    0 if turn.succeeded else 1,
                    log_lines,
                    len(log_lines),
                    len(text.encode("utf-8", errors="replace")),
                    False,
                )
                set_output((log_lines, len(log_lines), len(text.encode("utf-8", errors="replace")), False))
            elif execution_mode == "dsh_session":
                from arena_authoring.services import dsh_web

                set_tree(None)
                preset = dsh_preset or "standard"
                session_id = dsh_web.lane_session_id(lane_id, session_branch_id)
                client = None
                since_seq = -1
                prompt_sent = False
                turn = final_seq = None
                trace: list[dict] = []
                attempt_started = time.monotonic()
                # Reconnect passes: the dsh web service is disposable (its
                # sessions persist on disk), so a dead service is respawned and
                # the same conversation continues instead of failing the round.
                # More than one pass is required in practice: when a burst of
                # lanes hits the same dead service they all respawn at once, and
                # the losers fail their first reconnect with EADDRINUSE against
                # the winner that is still binding its port. One pass turned a
                # single service death into N target failures.
                reconnect_limit = max(1, int(os.environ.get("ARENA_DSH_RECONNECT_LIMIT", "4")))
                for reconnect in range(reconnect_limit + 1):
                    try:
                        if client is None:
                            client = await dsh_web.dsh_web_client(binary=binary or "dsh")
                        await client.ensure_session(session_id, str(workspace.resolve()), preset)
                        if selected_model_id and selected_model_provider:
                            await client.select_model(session_id, selected_model_provider, selected_model_id)
                        baseline = await client.session_row(session_id)
                        baseline_seq = int(baseline.get("projections", {}).get("asOfSeq", -1)) if baseline else -1
                        if not prompt_sent:
                            if reconnect and baseline_seq > since_seq:
                                # The earlier prompt reached the service before
                                # the connection broke; never send it twice.
                                prompt_sent = True
                            else:
                                since_seq = baseline_seq
                                await client.prompt(session_id, prompt, request_id=f"arena-{attempt_id}")
                                prompt_sent = True
                        final_seq = await client.wait_turn(
                            session_id,
                            inactivity_seconds=settings.authoring_attempt_wall_timeout_seconds,
                            retry_count=settings.authoring_attempt_retry_count,
                            # Ops override for long authoring tasks: the 4h default
                            # turn budget starves rounds that legitimately run
                            # longer (multi-hour agentic builds). Unset keeps the
                            # default exactly.
                            hard_cap_seconds=float(os.environ.get("ARENA_TURN_HARD_CAP_SECONDS", "14400")),
                        )
                        turn = await client.read_turn(session_id, final_seq)
                        trace = await client.read_trace(session_id, final_seq, since_seq)
                        break
                    except dsh_web.DshWebError as error:
                        if reconnect < reconnect_limit and error.code in {
                            "service_unreachable", "service_not_running", "service_unauthorized",
                        }:
                            client = None
                            write_full_log(json.dumps({
                                "type": "arena_dsh_error",
                                "reconnect_number": reconnect + 1,
                                "reconnect_limit": reconnect_limit,
                                "reason": error.code,
                                "message": str(error)[:800],
                            }, ensure_ascii=False))
                            # Back off so the winning lane finishes binding the
                            # port before the rest try to spawn or adopt.
                            await asyncio.sleep(min(2.0 * (reconnect + 1), 10.0))
                            continue
                        raise AuthoringExecutionError(error.code) from error
                    except asyncio.CancelledError:
                        if client is not None:
                            await client.cancel(session_id)
                        raise
                assert turn is not None and final_seq is not None
                elapsed_seconds = round(time.monotonic() - attempt_started, 3)
                for entry in trace:
                    write_full_log(json.dumps({"type": "arena_dsh_trace", **entry}, ensure_ascii=False))
                write_full_log(json.dumps({
                    "type": "arena_dsh_turn",
                    "session_id": session_id,
                    "preset": preset,
                    "seq": final_seq,
                    "round_position": round_position,
                    "reason": turn.reason,
                    "elapsed_seconds": elapsed_seconds,
                    "model": {
                        "provider": selected_model_provider,
                        "id": selected_model_id,
                    },
                }, ensure_ascii=False))
                # What dsh is actually running with: preset variant, model id,
                # context window and reasoning effort. Read from dsh's own
                # dump-config rather than inferred, so the benchmark record
                # states the effective configuration instead of what we hoped
                # was configured.
                write_full_log(json.dumps({
                    "type": "arena_dsh_service_config",
                    "binary_version": _dsh_binary_version(binary or "dsh"),
                    "config": dsh_web.describe_service_config(binary or "dsh"),
                }, ensure_ascii=False))
                text = turn.text
                log_lines = [text] if text else []
                result = (
                    0 if turn.reason == "completed" else 1,
                    log_lines,
                    len(text),
                    len(text.encode("utf-8", errors="replace")),
                    False,
                )
                set_output((log_lines, len(log_lines), len(text), False))
            else:
                invocation = (binary, argv, env, stdin)
                retry_limit = 0
                for retry_number in range(retry_limit + 1):
                    current = invocation if retry_number == 0 else retry_invocation
                    assert current is not None
                    current_binary, current_argv, current_env, current_stdin = current
                    result = await _run_owned_process(
                        current_binary,
                        current_argv,
                        workspace,
                        current_env,
                        current_stdin,
                        on_tree=set_tree,
                        on_output=set_output,
                        line_sink=write_full_log,
                    )
                    exit_code = result[0]
                    if exit_code == 0 or retry_number >= retry_limit:
                        break
                    await record_retry(
                        retry_number + 1,
                        "wall_timeout" if exit_code is None else "process_failed",
                    )
        if execution_mode == "cursor_cloud":
            for line in result[1]:
                write_full_log(line)
        exit_code = result[0]
        if exit_code is None:
            raise AuthoringExecutionError("wall_timeout")
        if exit_code != 0:
            raise AuthoringExecutionError("process_failed")
        _strip_round_history(workspace, attempt_id)
        async with sessions() as db:
            if predecessor_checkpoint_id is not None:
                predecessor = await db.scalar(select(AuthoringCheckpoint).where(
                    AuthoringCheckpoint.id == predecessor_checkpoint_id,
                    AuthoringCheckpoint.lane_id == lane_id,
                    AuthoringCheckpoint.publish_state == "ready",
                ))
                verification = authoring_checkpoints.verify_checkpoint(checkpoints, predecessor) if predecessor else None
                if verification is None or not verification.valid or verification.root is None:
                    raise AuthoringExecutionError("checkpoint_invalid")
                if _shared_product_state(workspace) is None:
                    _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
                    raise AuthoringExecutionError("index_missing")
                resource_issue = _static_resource_issue(workspace)
                if resource_issue is not None:
                    _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
                    raise AuthoringExecutionError(resource_issue)
                if _shared_product_state(workspace) == _shared_product_state(verification.root):
                    _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
                    raise AuthoringExecutionError("shared_product_unchanged")
                if _round_history_state(workspace, exclude_round=round_position) != _round_history_state(
                    verification.root, exclude_round=round_position,
                ):
                    _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
                    raise AuthoringExecutionError("shared_product_forked")
            else:
                if _shared_product_state(workspace) is None:
                    raise AuthoringExecutionError("index_missing")
                resource_issue = _static_resource_issue(workspace)
                if resource_issue is not None:
                    raise AuthoringExecutionError(resource_issue)
                if _round_history_state(workspace, exclude_round=round_position):
                    raise AuthoringExecutionError("shared_product_forked")
            try:
                await browser_preflight.validate_workspace(workspace)
            except browser_preflight.BrowserPreflightError as error:
                if predecessor_checkpoint_id is not None:
                    _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
                raise AuthoringExecutionError(error.code) from error
            if not await _claim_publication(db, lane_id, attempt_id, owner_token, generation):
                return
            attempt = await db.scalar(select(AuthoringRoundAttempt).where(AuthoringRoundAttempt.id == attempt_id))
            if attempt is None:
                return
            checkpoint_id, manifest_sha, artifact_sha, entry_path, file_count = _publish_checkpoint(workspace, checkpoints, attempt)
            if execution_mode == "zcode_session":
                from arena_authoring.services import zcode

                checkpoint_root = checkpoints / f"cp-{round_position}-{attempt.id}"
                try:
                    render_evidence = await zcode.validate_rendered_checkpoint(
                        checkpoint_root,
                        entry_path,
                        full_log_path.parent,
                        attempt.id,
                    )
                except zcode.ZcodeError as error:
                    authoring_checkpoints._remove_ineligible_final(checkpoint_root, attempt)
                    raise AuthoringExecutionError(error.code) from error
                write_full_log(json.dumps({
                    "type": "arena_browser_validation",
                    **render_evidence,
                }, ensure_ascii=False))
            if execution_mode == "mimo_session":
                from arena_authoring.services import browser_validation

                checkpoint_root = checkpoints / f"cp-{round_position}-{attempt.id}"
                try:
                    render_evidence = await browser_validation.validate_rendered_checkpoint(
                        checkpoint_root,
                        entry_path,
                        full_log_path.parent,
                        attempt.id,
                        enabled=settings.mimo_browser_validation,
                    )
                except browser_validation.CheckpointValidationError as error:
                    authoring_checkpoints._remove_ineligible_final(checkpoint_root, attempt)
                    raise AuthoringExecutionError(error.code) from error
                write_full_log(json.dumps({
                    "type": "arena_browser_validation",
                    **render_evidence,
                }, ensure_ascii=False))
            checkpoint = AuthoringCheckpoint(
                id=checkpoint_id,
                lane_id=lane_id,
                round_position=round_position,
                attempt_id=attempt_id,
                predecessor_checkpoint_id=predecessor_checkpoint_id,
                prompt_sha256=prompt_sha256,
                manifest_sha256=manifest_sha,
                artifact_sha256=artifact_sha,
                entry_path=entry_path,
                file_count=file_count,
                publish_state="ready",
            )
            written = await _write_terminal(
                db,
                lane_id=lane_id,
                attempt_id=attempt_id,
                owner_token=owner_token,
                generation=generation,
                status="succeeded",
                reason=None,
                next_round_position=round_position + 1,
                checkpoint=checkpoint,
                process_result=result,
            )
            if written:
                with contextlib.suppress(OSError):
                    authoring_sessions.mark_replayed(state_directory, lane_id, session_branch_id)
    except asyncio.CancelledError:
        raise
    except AuthoringExecutionError as error:
        terminal_reason = error.code
        # MiMo may still hold the workspace while reporting a busy session.
        # Rolling the directory back here races that live turn on Windows and
        # masks the actionable error with workspace_recovery_failed.
        if error.code not in {"wall_timeout", "mimo_session_busy"}:
            try:
                await restore_nonresumable_failure()
            except Exception as recovery_error:
                record_recovery_error(error.code, recovery_error)
                terminal_reason = "workspace_recovery_failed"
        async with sessions() as db:
            await _write_terminal(
                db,
                lane_id=lane_id,
                attempt_id=attempt_id,
                owner_token=owner_token,
                generation=generation,
                status="timed_out" if error.code == "wall_timeout" else "failed",
                reason=terminal_reason,
                process_result=result,
            )
    except Exception:
        # The generic guard must leave the actual failure inspectable; the
        # attempt log carries the traceback.
        import traceback as _traceback
        try:
            if full_log is not None:
                full_log.write(json.dumps({
                    "type": "arena_runner_error",
                    "error": _traceback.format_exc()[-8000:],
                }, ensure_ascii=False) + "\n")
                full_log.flush()
        except Exception:
            pass
        terminal_reason = "runner_failed"
        try:
            await restore_nonresumable_failure()
        except Exception as recovery_error:
            record_recovery_error("runner_failed", recovery_error)
            terminal_reason = "workspace_recovery_failed"
        async with sessions() as db:
            await _write_terminal(
                db,
                lane_id=lane_id,
                attempt_id=attempt_id,
                owner_token=owner_token,
                generation=generation,
                status="failed",
                reason=terminal_reason,
                process_result=result,
            )
    finally:
        if full_log is not None:
            full_log.close()
        _LIVE_ATTEMPTS.pop(attempt_id, None)
        if full_log is not None:
            export_token_usage(
                full_log_path, lane_id=lane_id, attempt_id=attempt_id,
                round_position=round_position, adapter=adapter_identity,
                model=selected_model_id or acp_model_id,
            )


async def start_round_attempt(
    db: AsyncSession,
    draft_id: str,
    lane_set_id: str,
    lane_id: str,
    round_position: int,
    expected_draft_revision: int,
    expected_state_generation: int,
    *,
    workspace_prepared: bool = False,
    resume_interrupted: bool = False,
    fresh_session: bool = False,
    force_session_reconstruction: bool = False,
) -> dict:
    lane_set, lane = await _load_lane(db, draft_id, lane_set_id, lane_id)
    if lane_set.draft_revision != expected_draft_revision:
        raise AuthoringExecutionError("stale_revision")
    if lane_set.initialization_state != "ready" or round_position < 1:
        raise AuthoringExecutionError("lane_unavailable")
    spec = authoring_adapters.get_authoring_adapter_spec(lane.adapter_id)
    if spec is None:
        raise AuthoringExecutionError("adapter_unavailable")
    availability = await authoring_adapters.authoring_adapter_status(spec)
    if not availability.eligible or not availability.version:
        raise AuthoringExecutionError("adapter_unavailable")
    execution = lane.execution or AuthoringLaneExecution(lane_id=lane.id)
    if lane.execution is None:
        db.add(execution)
        await db.flush()
    if execution.state_generation != expected_state_generation or execution.status not in {"ready", "succeeded", "failed", "cancelled", "timed_out", "interrupted"} or execution.next_round_position != round_position:
        raise AuthoringExecutionError("stale_state")
    lane_snapshot = lane.adapter_snapshot_json if isinstance(lane.adapter_snapshot_json, dict) else {}
    history_in_session = lane_snapshot.get("execution_mode") in SESSION_EXECUTION_MODES
    resume_interrupted = resume_interrupted and history_in_session
    force_session_reconstruction = (
        force_session_reconstruction and resume_interrupted and history_in_session
    )
    state_directory = _lane_state_path(lane_set.id, lane.ordinal)
    session_branch = (
        authoring_sessions.rebase(state_directory, lane.id)
        if (fresh_session or force_session_reconstruction) and history_in_session
        else authoring_sessions.load(state_directory, lane.id)
    )
    replay_history = (
        history_in_session
        and session_branch.replay_required
        and (not resume_interrupted or force_session_reconstruction)
    )
    fresh_session = replay_history
    base_prompt = await _prompt_with_history(
        db, lane_set, lane.id, round_position,
        include_transcripts=not history_in_session or replay_history,
    )
    reconstruction_prompt = (
        base_prompt
        if not history_in_session or replay_history
        else await _prompt_with_history(
            db,
            lane_set,
            lane.id,
            round_position,
            include_transcripts=True,
        )
    )
    previous_attempt = await db.scalar(
        select(AuthoringRoundAttempt)
        .where(
            AuthoringRoundAttempt.lane_id == lane.id,
            AuthoringRoundAttempt.round_position == round_position,
        )
        .order_by(AuthoringRoundAttempt.attempt_ordinal.desc())
        .limit(1)
    )
    retry_prompt = _interrupted_continuation_prompt(
        base_prompt,
        previous_attempt.terminal_reason if previous_attempt is not None else None,
    )
    prompt = retry_prompt if resume_interrupted else base_prompt
    forced_reconstruction_reason = (
        f"repeated_{previous_attempt.terminal_reason}"
        if force_session_reconstruction and previous_attempt is not None
        else None
    )
    # max+1 rather than count+1: deleted attempts leave ordinal gaps, and
    # count+1 then lands on a surviving ordinal and violates the unique index.
    latest_ordinal = await db.scalar(select(func.max(AuthoringRoundAttempt.attempt_ordinal)).where(AuthoringRoundAttempt.lane_id == lane.id, AuthoringRoundAttempt.round_position == round_position))
    ordinal = (latest_ordinal or 0) + 1
    predecessor = (await db.scalar(select(AuthoringCheckpoint).where(AuthoringCheckpoint.lane_id == lane.id, AuthoringCheckpoint.round_position == round_position - 1))) if round_position > 1 else None
    workspace, checkpoints = _lane_paths(lane_set.id, lane.ordinal)
    if not workspace_prepared:
        try:
            if round_position == 1:
                _reset_workspace(workspace)
            elif predecessor is None:
                raise AuthoringExecutionError("predecessor_missing")
            elif history_in_session:
                predecessor_root = _checkpoint_path(checkpoints, predecessor)
                if workspace.is_symlink() or not workspace.is_dir():
                    raise AuthoringExecutionError("workspace_invalid")
                if not _verify_checkpoint(checkpoints, predecessor):
                    raise AuthoringExecutionError("checkpoint_invalid")
                # AGENTS.md is runner-owned: seed_lane_runtime force-refreshes
                # it to the current template bytes, so a seeded rewrite must
                # not fail the authored-tree comparison against a predecessor
                # whose copy predates the current template.
                workspace_tree = _tree_state(workspace)
                predecessor_tree = _tree_state(predecessor_root)
                if workspace_tree is None or predecessor_tree is None or (
                    [item for item in workspace_tree if item[0] != authoring_lanes.WORKSPACE_NOTE_NAME]
                    != [item for item in predecessor_tree if item[0] != authoring_lanes.WORKSPACE_NOTE_NAME]
                ):
                    raise AuthoringExecutionError("workspace_modified")
            else:
                _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
        except AuthoringExecutionError as error:
            if round_position == 1 or error.code != "checkpoint_invalid":
                raise
            execution.status, execution.active_attempt_id, execution.blocking_reason_code = "blocked", None, "checkpoint_invalid"
            await db.commit()
            raise
        except authoring_lanes.LaneSetupError as error:
            raise AuthoringExecutionError(error.code) from error
        except OSError as error:
            raise AuthoringExecutionError("workspace_invalid") from error
    attempt = AuthoringRoundAttempt(lane_id=lane.id, round_position=round_position, attempt_ordinal=ordinal, status="starting", predecessor_checkpoint_id=predecessor.id if predecessor else None, prompt_sha256=_hash_bytes(base_prompt.encode("utf-8")), adapter_id=lane.adapter_id, adapter_version=lane.adapter_version, generation_parameters_json=lane.generation_parameters_json, environment_policy_id=lane.environment_policy_id, owner_token=secrets.token_hex(16), started_at=_now())
    db.add(attempt)
    await db.flush()
    execution.status, execution.active_attempt_id, execution.state_generation = "starting", attempt.id, execution.state_generation + 1
    await _append_event(db, attempt, "admitted", execution.state_generation, to_status="starting")
    snapshot = lane.adapter_snapshot_json if isinstance(lane.adapter_snapshot_json, dict) else {}
    execution_mode = snapshot.get("execution_mode", "local_process")
    retry_invocation = None
    if execution_mode == "cursor_cloud":
        binary, argv, env, stdin = "", [], {}, None
    elif execution_mode in {"local_process", "native_cli_session", "dsh_session", "zcode_session", "mimo_session"}:
        native_session_id = (
            session_branch.id
            if execution_mode == "native_cli_session"
            else None
        )
        binary, argv, env, stdin = _snapshot_invocation(
            lane, workspace, prompt, attempt_id=attempt.id, native_session_id=native_session_id,
        )
        if execution_mode == "native_cli_session":
            retry_invocation = _snapshot_invocation(
                lane, workspace, retry_prompt, attempt_id=attempt.id, native_session_id=native_session_id,
            )
    elif execution_mode == "acp_process":
        binary, argv, env, _ = _snapshot_invocation(lane, workspace, "", attempt_id=attempt.id)
        stdin = None
    else:
        raise AuthoringExecutionError("adapter_unavailable")
    # Resolve the detached runner before committing the new durable chain.  If
    # this local prerequisite is unavailable, rebuild_round can still roll the
    # database and workspace back together.
    runner_sessions = _runner_sessions(db)
    await db.commit()
    live = _LiveAttempt()
    _LIVE_ATTEMPTS[attempt.id] = live
    runner = _run_attempt(
        runner_sessions,
        lane_id=lane.id,
        attempt_id=attempt.id,
        owner_token=attempt.owner_token,
        generation=execution.state_generation,
        workspace=workspace,
        checkpoints=checkpoints,
        binary=binary,
        argv=argv,
        env=env,
        stdin=stdin,
        retry_invocation=retry_invocation,
        execution_mode=execution_mode,
        prompt=prompt,
        retry_prompt=retry_prompt,
        reconstruction_prompt=reconstruction_prompt,
        resume_interrupted=resume_interrupted,
        fresh_session=fresh_session,
        forced_reconstruction_reason=forced_reconstruction_reason,
        allow_session_reconstruction=history_in_session and not fresh_session,
        session_branch_id=session_branch.id,
        state_directory=state_directory,
        adapter_identity=f"{lane.adapter_id}@{lane.adapter_version}",
        acp_model_id=snapshot.get("acp_model_id"),
        acp_mode_id=snapshot.get("acp_mode_id"),
        acp_thought_level=snapshot.get("acp_thought_level"),
        selected_model_id=snapshot.get("selected_model_id"),
        dsh_preset=snapshot.get("dsh_preset"),
        selected_model_provider=snapshot.get("selected_model_provider"),
        round_position=round_position,
        predecessor_checkpoint_id=attempt.predecessor_checkpoint_id,
        prompt_sha256=attempt.prompt_sha256,
        full_log_path=_attempt_log_path(lane_set.id, lane.ordinal, attempt.id),
    )
    try:
        live.task = _submit_attempt(runner)
    except Exception:
        runner.close()
        _LIVE_ATTEMPTS.pop(attempt.id, None)
        # The admission commit is already durable.  Never throw back into a
        # rebuild rollback after this boundary: either record the scheduler
        # failure now, or leave `starting` for startup recovery to reconcile.
        try:
            written = await _write_terminal(
                db,
                lane_id=lane.id,
                attempt_id=attempt.id,
                owner_token=attempt.owner_token,
                generation=execution.state_generation,
                status="failed",
                reason="runner_unavailable",
                from_status="starting",
            )
            if written:
                await db.refresh(execution)
        except Exception:
            pass
    return {"attempt_id": attempt.id, "state_generation": execution.state_generation}


async def retry_attempt(db: AsyncSession, draft_id: str, lane_set_id: str, attempt_id: str, expected_draft_revision: int, expected_state_generation: int) -> dict:
    attempt = await db.scalar(select(AuthoringRoundAttempt).where(AuthoringRoundAttempt.id == attempt_id))
    if attempt is None or attempt.status not in {"failed", "cancelled", "timed_out", "interrupted"}:
        raise AuthoringExecutionError("stale_state")
    lane_set, lane = await _load_lane(db, draft_id, lane_set_id, attempt.lane_id)
    execution = lane.execution
    if lane_set.draft_revision != expected_draft_revision:
        raise AuthoringExecutionError("stale_revision")
    if (
        execution is None
        or execution.state_generation != expected_state_generation
        or execution.status not in {"ready", "succeeded", "failed", "cancelled", "timed_out", "interrupted"}
        or execution.next_round_position != attempt.round_position
    ):
        raise AuthoringExecutionError("stale_state")
    session_mode = (lane.adapter_snapshot_json or {}).get("execution_mode") in SESSION_EXECUTION_MODES
    resume_interrupted = attempt.status in {"failed", "timed_out", "interrupted"} and session_mode
    recovery_failed = attempt.terminal_reason == "workspace_recovery_failed"
    if recovery_failed:
        workspace, checkpoints = _lane_paths(lane_set.id, lane.ordinal)
        try:
            if attempt.round_position == 1:
                _reset_workspace(workspace)
            else:
                predecessor = await db.scalar(select(AuthoringCheckpoint).where(
                    AuthoringCheckpoint.id == attempt.predecessor_checkpoint_id,
                    AuthoringCheckpoint.lane_id == lane.id,
                    AuthoringCheckpoint.publish_state == "ready",
                ))
                if predecessor is None:
                    raise AuthoringExecutionError("predecessor_missing")
                _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
        except OSError as error:
            raise AuthoringExecutionError("workspace_invalid") from error
    return await start_round_attempt(
        db, draft_id, lane_set.id, lane.id, attempt.round_position,
        expected_draft_revision, expected_state_generation,
        workspace_prepared=resume_interrupted or recovery_failed,
        resume_interrupted=resume_interrupted,
        fresh_session=False,
    )


async def resume_lane(
    db: AsyncSession,
    draft_id: str,
    lane_set_id: str,
    lane_id: str,
    expected_draft_revision: int,
    expected_state_generation: int,
    *,
    force_session_reconstruction: bool = False,
) -> dict:
    lane_set, lane = await _load_lane(db, draft_id, lane_set_id, lane_id)
    execution = lane.execution
    if execution is None:
        raise AuthoringExecutionError("stale_state")
    resume_interrupted = execution.status in {"failed", "timed_out", "interrupted"}
    return await start_round_attempt(
        db, draft_id, lane_set.id, lane.id, execution.next_round_position,
        expected_draft_revision, expected_state_generation,
        workspace_prepared=resume_interrupted,
        resume_interrupted=resume_interrupted,
        force_session_reconstruction=force_session_reconstruction,
    )


async def rebuild_round(
    db: AsyncSession,
    draft_id: str,
    lane_set_id: str,
    lane_id: str,
    round_position: int,
    predecessor_checkpoint_id: str | None,
    expected_draft_revision: int,
    expected_state_generation: int,
) -> dict:
    """Rewind the current checkpoint chain, then start one new attempt from the chosen base."""
    lane_set, lane = await _load_lane(db, draft_id, lane_set_id, lane_id)
    execution = lane.execution
    if lane_set.draft_revision != expected_draft_revision:
        raise AuthoringExecutionError("stale_revision")
    if execution is None or execution.state_generation != expected_state_generation:
        raise AuthoringExecutionError("stale_state")
    if execution.status not in {"ready", "succeeded", "failed", "cancelled", "timed_out", "interrupted"}:
        raise AuthoringExecutionError("stale_state")
    _round_prompt(lane_set, round_position)

    predecessor = None
    if round_position == 1:
        if predecessor_checkpoint_id is not None:
            raise AuthoringExecutionError("predecessor_mismatch")
    else:
        predecessor = await db.scalar(select(AuthoringCheckpoint).where(
            AuthoringCheckpoint.id == predecessor_checkpoint_id,
            AuthoringCheckpoint.lane_id == lane.id,
            AuthoringCheckpoint.round_position == round_position - 1,
            AuthoringCheckpoint.publish_state == "ready",
        ))
        if predecessor is None:
            raise AuthoringExecutionError("predecessor_mismatch")
        _, checkpoints_root = _lane_paths(lane_set.id, lane.ordinal)
        if not _verify_checkpoint(checkpoints_root, predecessor):
            raise AuthoringExecutionError("checkpoint_invalid")

    spec = authoring_adapters.get_authoring_adapter_spec(lane.adapter_id)
    if spec is None:
        raise AuthoringExecutionError("adapter_unavailable")
    availability = await authoring_adapters.authoring_adapter_status(spec)
    if not availability.eligible or not availability.version:
        raise AuthoringExecutionError("adapter_unavailable")
    if (
        round_position > 1
        and (lane.adapter_snapshot_json or {}).get("execution_mode") == "cursor_cloud"
    ):
        # Cursor's repository-less v1 API can create a fresh Agent, but it has
        # no API for seeding that Agent with our accepted local predecessor.
        # Refuse before deleting checkpoints instead of silently rebuilding
        # from an empty cloud workspace or leaking future conversation state.
        raise AuthoringExecutionError("cursor_rebuild_predecessor_unavailable")

    state_directory = _lane_state_path(lane_set.id, lane.ordinal)
    session_mode = (lane.adapter_snapshot_json or {}).get("execution_mode") in SESSION_EXECUTION_MODES
    original_branch = authoring_sessions.load(state_directory, lane.id) if session_mode else None

    await db.execute(delete(AuthoringCheckpoint).where(
        AuthoringCheckpoint.lane_id == lane.id,
        AuthoringCheckpoint.round_position >= round_position,
    ))
    rewound = await db.execute(
        update(AuthoringLaneExecution)
        .where(
            AuthoringLaneExecution.lane_id == lane.id,
            AuthoringLaneExecution.state_generation == expected_state_generation,
            AuthoringLaneExecution.status.in_(("ready", "succeeded", "failed", "cancelled", "timed_out", "interrupted")),
        )
        .values(
            status="ready",
            next_round_position=round_position,
            active_attempt_id=None,
            blocking_reason_code=None,
            state_generation=AuthoringLaneExecution.state_generation + 1,
        )
    )
    if rewound.rowcount != 1:
        await db.rollback()
        raise AuthoringExecutionError("stale_state")
    workspace, checkpoints_root = _lane_paths(lane_set.id, lane.ordinal)
    rollback_workspace = workspace.parent / "state" / f"{workspace.name}.rebuild-rollback-{uuid.uuid4().hex}"
    preserve_rollback = False
    try:
        shutil.copytree(workspace, rollback_workspace)
        if predecessor is not None:
            _restore_checkpoint(workspace, checkpoints_root, predecessor, seed=True)
        else:
            _reset_workspace(workspace)
        return await start_round_attempt(
            db, draft_id, lane_set.id, lane.id, round_position,
            expected_draft_revision, expected_state_generation + 1,
            workspace_prepared=True,
            fresh_session=(lane.adapter_snapshot_json or {}).get("execution_mode") in SESSION_EXECUTION_MODES,
        )
    except Exception as error:
        await db.rollback()
        recovery_error = None
        if rollback_workspace.exists():
            try:
                _promote_workspace(workspace, rollback_workspace)
            except Exception as restore_error:
                preserve_rollback = rollback_workspace.exists()
                recovery_error = restore_error
        if original_branch is not None:
            try:
                authoring_sessions.save(state_directory, original_branch)
            except Exception as branch_error:
                recovery_error = recovery_error or branch_error
        if recovery_error is not None:
            raise AuthoringExecutionError("workspace_recovery_failed") from recovery_error
        if isinstance(error, AuthoringExecutionError):
            raise
        if isinstance(error, OSError):
            raise AuthoringExecutionError("workspace_invalid") from error
        raise
    finally:
        if rollback_workspace.exists() and not preserve_rollback:
            shutil.rmtree(rollback_workspace, ignore_errors=True)


async def open_lane_workspace(db: AsyncSession, draft_id: str, lane_set_id: str, lane_id: str) -> dict:
    lane_set, lane = await _load_lane(db, draft_id, lane_set_id, lane_id)
    workspace, _ = _lane_paths(lane_set.id, lane.ordinal)
    if not workspace.is_dir() or workspace.is_symlink():
        raise AuthoringExecutionError("workspace_unavailable")
    try:
        _launch_workspace(workspace)
    except OSError as error:
        raise AuthoringExecutionError("workspace_open_failed") from error
    return {"opened": True}


async def cancel_attempt(db: AsyncSession, draft_id: str, lane_set_id: str, attempt_id: str, expected_draft_revision: int, expected_state_generation: int) -> dict:
    attempt = await db.scalar(select(AuthoringRoundAttempt).where(AuthoringRoundAttempt.id == attempt_id))
    if attempt is None:
        raise AuthoringExecutionError("not_found")
    lane_set, lane = await _load_lane(db, draft_id, lane_set_id, attempt.lane_id)
    execution = lane.execution
    if lane_set.draft_revision != expected_draft_revision or execution is None:
        raise AuthoringExecutionError("stale_state")
    if execution.status != "cancelling":
        claimed = await db.execute(
            update(AuthoringLaneExecution)
            .where(
                AuthoringLaneExecution.lane_id == lane.id,
                AuthoringLaneExecution.active_attempt_id == attempt.id,
                AuthoringLaneExecution.state_generation == expected_state_generation,
                AuthoringLaneExecution.status.in_(("starting", "running")),
            )
            .values(status="cancelling")
        )
        updated_attempt = await db.execute(
            update(AuthoringRoundAttempt)
            .where(
                AuthoringRoundAttempt.id == attempt.id,
                AuthoringRoundAttempt.owner_token == attempt.owner_token,
                AuthoringRoundAttempt.status.in_(("starting", "running")),
            )
            .values(status="cancelling")
        )
        if claimed.rowcount != 1 or updated_attempt.rowcount != 1:
            await db.rollback()
            raise AuthoringExecutionError("stale_state")
        await db.refresh(execution)
        await db.refresh(attempt)
        await _append_event(
            db, attempt, "cancellation_started", execution.state_generation,
            from_status="running", to_status="cancelling", reason_code="cancelled",
        )
        await db.commit()
    elif (
        execution.active_attempt_id != attempt.id
        or execution.state_generation != expected_state_generation
        or attempt.status != "cancelling"
    ):
        raise AuthoringExecutionError("stale_state")
    live = _LIVE_ATTEMPTS.get(attempt.id)
    if live is not None:
        try:
            if live.tree is not None:
                termination = asyncio.run_coroutine_threadsafe(live.tree.terminate_and_reap(), _execution_runner_loop())
                await asyncio.wrap_future(termination)
            if live.remote is not None:
                cancellation = asyncio.run_coroutine_threadsafe(cursor_cloud.cancel_remote(live.remote), _execution_runner_loop())
                await asyncio.wrap_future(cancellation)
            if live.acp is not None:
                cancellation = asyncio.run_coroutine_threadsafe(live.acp.cancel(), _execution_runner_loop())
                await asyncio.wrap_future(cancellation)
        except Exception as error:
            # Keep both the durable cancellation intent and the live handle so
            # a retry can finish stopping the same owned worker.
            raise AuthoringExecutionError("cancellation_incomplete") from error
        if live.task is not None and not live.task.done():
            live.task.cancel()
        if live.task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wrap_future(live.task)
            deadline = asyncio.get_running_loop().time() + 30
            while attempt.id in _LIVE_ATTEMPTS:
                if asyncio.get_running_loop().time() >= deadline:
                    raise AuthoringExecutionError("cancellation_incomplete")
                await asyncio.sleep(0.01)
    try:
        workspace, checkpoints = _lane_paths(lane_set.id, lane.ordinal)
        if attempt.round_position > 1:
            predecessor = await db.scalar(
                select(AuthoringCheckpoint).where(
                    AuthoringCheckpoint.lane_id == lane.id,
                    AuthoringCheckpoint.round_position == attempt.round_position - 1,
                )
            )
            if predecessor is None:
                raise AuthoringExecutionError("predecessor_missing")
            _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
        else:
            _reset_workspace(workspace)
        if (lane.adapter_snapshot_json or {}).get("execution_mode") in SESSION_EXECUTION_MODES:
            authoring_sessions.rebase(_lane_state_path(lane_set.id, lane.ordinal), lane.id)
    except (AuthoringExecutionError, OSError) as error:
        raise AuthoringExecutionError("cancellation_incomplete") from error
    written = await _write_terminal(
        db,
        lane_id=lane.id,
        attempt_id=attempt.id,
        owner_token=attempt.owner_token,
        generation=expected_state_generation,
        status="cancelled",
        reason="cancelled",
        from_status="cancelling",
    )
    if not written:
        raise AuthoringExecutionError("stale_state")
    await db.refresh(execution)
    return {"attempt_id": attempt.id, "state_generation": execution.state_generation}


async def recover_authoring_execution(db: AsyncSession) -> None:
    """Rebuild lane truth from durable rows and immutable checkpoint bytes."""
    await authoring_checkpoints.recover_checkpoint_publications(
        db,
        lambda lane_set_id, ordinal: _lane_paths(lane_set_id, ordinal)[1],
    )
    result = await db.execute(select(AuthoringLane).options(
        selectinload(AuthoringLane.execution),
        selectinload(AuthoringLane.attempts).selectinload(AuthoringRoundAttempt.events),
        selectinload(AuthoringLane.checkpoints),
        selectinload(AuthoringLane.lane_set),
    ))
    for lane in result.unique().scalars():
        execution = lane.execution
        if execution is None:
            continue
        workspace, checkpoints = _lane_paths(lane.lane_set_id, lane.ordinal)
        required = next((checkpoint for checkpoint in lane.checkpoints if checkpoint.round_position == execution.next_round_position - 1), None)
        if required is not None and not _verify_checkpoint(checkpoints, required):
            if execution.status != "blocked" or execution.blocking_reason_code != "checkpoint_invalid":
                execution.status, execution.active_attempt_id, execution.blocking_reason_code = "blocked", None, "checkpoint_invalid"
                active = next((item for item in lane.attempts if item.id == execution.active_attempt_id), None)
                if active is not None:
                    await _append_event(db, active, "recovery_blocked", execution.state_generation, reason_code="checkpoint_invalid")
            continue
        latest_attempt = lane.attempts[-1] if lane.attempts else None
        recoverable_publication_attempt = (
            latest_attempt
            if execution.status == "failed"
            and execution.active_attempt_id is None
            and latest_attempt is not None
            and latest_attempt.status == "failed"
            and latest_attempt.exit_code == 0
            # Only repair pre-ledger records. Current attempts already restore
            # their predecessor before recording a terminal failure, so
            # republishing that workspace would silently advance old bytes.
            and not latest_attempt.events
            and latest_attempt.terminal_reason in {"index_missing", "browser_validation_failed"}
            and (
                latest_attempt.terminal_reason == "index_missing"
                or lane.adapter_snapshot_json.get("execution_mode") in {"zcode_session", "mimo_session"}
            )
            and latest_attempt.round_position == execution.next_round_position
            and not any(item.round_position == latest_attempt.round_position for item in lane.checkpoints)
            and (
                latest_attempt.round_position == 1
                or required is not None and latest_attempt.predecessor_checkpoint_id == required.id
            )
            else None
        )
        if recoverable_publication_attempt is not None:
            try:
                # Refresh runner-owned dependencies without re-injecting the
                # source bundle over the model-authored recovery candidate.
                authoring_lanes.seed_lane_runtime(workspace)
                checkpoint_id, manifest_sha, artifact_sha, entry_path, file_count = _publish_checkpoint(
                    workspace, checkpoints, recoverable_publication_attempt,
                )
            except AuthoringExecutionError:
                pass
            else:
                if required is not None and artifact_sha == required.artifact_sha256:
                    # An eventless legacy/imported record does not prove that
                    # the workspace still contains this round's candidate.
                    # Never advance the cursor by republishing its predecessor.
                    authoring_checkpoints._remove_ineligible_final(
                        checkpoints / f"cp-{recoverable_publication_attempt.round_position}-{recoverable_publication_attempt.id}",
                        recoverable_publication_attempt,
                    )
                    continue
                if recoverable_publication_attempt.terminal_reason == "browser_validation_failed":
                    from arena_authoring.services import browser_validation

                    # Each session-backed adapter owns its own validation
                    # switch; recovery must honour the same one the round did.
                    recovery_validation_enabled = (
                        settings.mimo_browser_validation
                        if lane.adapter_snapshot_json.get("execution_mode") == "mimo_session"
                        else settings.zcode_browser_validation
                    )
                    checkpoint_root = (
                        checkpoints
                        / f"cp-{recoverable_publication_attempt.round_position}-{recoverable_publication_attempt.id}"
                    )
                    try:
                        render_evidence = await browser_validation.validate_rendered_checkpoint(
                            checkpoint_root,
                            entry_path,
                            _attempt_log_path(
                                lane.lane_set_id,
                                lane.ordinal,
                                recoverable_publication_attempt.id,
                            ).parent,
                            recoverable_publication_attempt.id,
                            enabled=recovery_validation_enabled,
                        )
                    except browser_validation.CheckpointValidationError:
                        authoring_checkpoints._remove_ineligible_final(
                            checkpoint_root,
                            recoverable_publication_attempt,
                        )
                        continue
                    with contextlib.suppress(OSError):
                        with _attempt_log_path(
                            lane.lane_set_id,
                            lane.ordinal,
                            recoverable_publication_attempt.id,
                        ).open("a", encoding="utf-8") as log:
                            log.write(json.dumps({
                                "type": "arena_browser_validation_recovery",
                                **render_evidence,
                            }, ensure_ascii=False) + "\n")
                db.add(AuthoringCheckpoint(
                    id=checkpoint_id,
                    lane_id=lane.id,
                    round_position=recoverable_publication_attempt.round_position,
                    attempt_id=recoverable_publication_attempt.id,
                    predecessor_checkpoint_id=recoverable_publication_attempt.predecessor_checkpoint_id,
                    prompt_sha256=recoverable_publication_attempt.prompt_sha256,
                    manifest_sha256=manifest_sha,
                    artifact_sha256=artifact_sha,
                    entry_path=entry_path,
                    file_count=file_count,
                    publish_state="ready",
                ))
                recovered_reason = recoverable_publication_attempt.terminal_reason
                recoverable_publication_attempt.status = "succeeded"
                recoverable_publication_attempt.terminal_reason = None
                execution.status = "succeeded"
                execution.blocking_reason_code = None
                execution.next_round_position = recoverable_publication_attempt.round_position + 1
                execution.state_generation += 1
                await _append_event(
                    db,
                    recoverable_publication_attempt,
                    "recovery_published",
                    execution.state_generation,
                    from_status="failed",
                    to_status="succeeded",
                    reason_code=recovered_reason,
                )
                continue
        if execution.status == "cancelling":
            attempt = next((item for item in lane.attempts if item.id == execution.active_attempt_id), None)
            if attempt is None:
                attempt = next((item for item in reversed(lane.attempts) if item.status == "cancelling"), None)
            if attempt is not None and attempt.status == "cancelling":
                try:
                    if attempt.round_position == 1:
                        _reset_workspace(workspace)
                    else:
                        predecessor = next((
                            item for item in lane.checkpoints
                            if item.id == attempt.predecessor_checkpoint_id
                            and item.round_position == attempt.round_position - 1
                        ), None)
                        if predecessor is None or not _verify_checkpoint(checkpoints, predecessor):
                            raise AuthoringExecutionError("predecessor_missing")
                        _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
                    if (lane.adapter_snapshot_json or {}).get("execution_mode") in SESSION_EXECUTION_MODES:
                        authoring_sessions.rebase(_lane_state_path(lane.lane_set_id, lane.ordinal), lane.id)
                except (AuthoringExecutionError, OSError):
                    # Cancellation intent remains durable and can be retried on the
                    # next startup or through the cancel endpoint.
                    continue
                attempt.status, attempt.terminal_reason, attempt.finished_at = "cancelled", "cancelled", _now()
                execution.status = "cancelled"
                execution.active_attempt_id = None
                execution.blocking_reason_code = None
                execution.state_generation += 1
                await _append_event(
                    db,
                    attempt,
                    "recovery_cancelled",
                    execution.state_generation,
                    from_status="cancelling",
                    to_status="cancelled",
                    reason_code="cancelled",
                )
                continue
        if execution.status in {"starting", "running", "publishing"}:
            attempt = next((item for item in lane.attempts if item.id == execution.active_attempt_id), None)
            if attempt is None:
                attempt = next((item for item in reversed(lane.attempts) if item.status in {"starting", "running", "publishing"}), None)
            adopted = next((item for item in lane.checkpoints if attempt is not None and item.attempt_id == attempt.id), None)
            if attempt is not None and adopted is not None and _verify_checkpoint(checkpoints, adopted):
                attempt.status, attempt.finished_at = "succeeded", _now()
                execution.status, execution.active_attempt_id, execution.next_round_position, execution.state_generation = "succeeded", None, adopted.round_position + 1, execution.state_generation + 1
                await _append_event(db, attempt, "recovery_published", execution.state_generation, to_status="succeeded")
                continue
            if attempt is not None and attempt.status in {"starting", "running", "publishing"}:
                execution_mode = (lane.adapter_snapshot_json or {}).get("execution_mode")
                resumable = execution_mode in ORPHAN_RESUMABLE_EXECUTION_MODES
                terminal_status = "interrupted" if resumable else "failed"
                terminal_reason = "interrupted" if resumable else "runner_lost"
                attempt.status, attempt.terminal_reason, attempt.finished_at = terminal_status, terminal_reason, _now()
                execution.status, execution.active_attempt_id, execution.state_generation = terminal_status, None, execution.state_generation + 1
                await _append_event(
                    db,
                    attempt,
                    "recovery_interrupted" if resumable else "terminal",
                    execution.state_generation,
                    to_status=terminal_status,
                    reason_code=terminal_reason,
                )
    await db.commit()


async def recover_orphaned_attempt(
    db: AsyncSession,
    lane_id: str,
    attempt_id: str,
) -> str | None:
    """Terminalize an active attempt whose detached runner no longer exists.

    Batch workers normally keep the live attempt in ``_LIVE_ATTEMPTS``.  A
    worker process can nevertheless disappear after the app-server has
    accepted a turn (for example while the server is recording usage
    telemetry), leaving durable ``running`` rows behind.  The old batch loop
    treated those rows as healthy forever.  Reconcile only the requested lane
    and never touch an attempt still owned by this process.

    A ready checkpoint is adopted as success. A safely resumable session is
    interrupted; non-resumable work fails; durable cancellation is completed.
    The returned disposition lets the batch worker choose whether to resume.
    """
    if not attempt_id or attempt_id in _LIVE_ATTEMPTS:
        return None
    result = await db.execute(
        select(AuthoringLane)
        .where(AuthoringLane.id == lane_id)
        .options(selectinload(AuthoringLane.execution), selectinload(AuthoringLane.lane_set))
    )
    lane = result.scalar_one_or_none()
    execution = lane.execution if lane is not None else None
    if lane is None or execution is None or execution.active_attempt_id != attempt_id:
        return None
    if execution.status not in {"starting", "running", "publishing", "cancelling"}:
        return None
    attempt = await db.get(AuthoringRoundAttempt, attempt_id)
    if attempt is None or attempt.lane_id != lane_id or attempt.status not in {"starting", "running", "publishing", "cancelling"}:
        return None
    # Re-check after the database read to avoid claiming the narrow window in
    # which a newly launched attempt registers its live handle.
    if attempt_id in _LIVE_ATTEMPTS:
        return None

    checkpoint = await db.scalar(
        select(AuthoringCheckpoint).where(
            AuthoringCheckpoint.attempt_id == attempt_id,
            AuthoringCheckpoint.publish_state == "ready",
        )
    )
    cancellation_status = (
        "cancelling"
        if execution.status == "cancelling" or attempt.status == "cancelling"
        else None
    )
    if cancellation_status is not None:
        workspace, checkpoints = _lane_paths(lane.lane_set_id, lane.ordinal)
        try:
            if attempt.round_position == 1:
                _reset_workspace(workspace)
            else:
                predecessor = await db.get(AuthoringCheckpoint, attempt.predecessor_checkpoint_id)
                if (
                    predecessor is None
                    or predecessor.lane_id != lane.id
                    or predecessor.round_position != attempt.round_position - 1
                    or not _verify_checkpoint(checkpoints, predecessor)
                ):
                    raise AuthoringExecutionError("predecessor_missing")
                _restore_checkpoint(workspace, checkpoints, predecessor, seed=True)
            if (lane.adapter_snapshot_json or {}).get("execution_mode") in SESSION_EXECUTION_MODES:
                authoring_sessions.rebase(_lane_state_path(lane.lane_set_id, lane.ordinal), lane.id)
        except (AuthoringExecutionError, OSError):
            return None
        attempt.status = "cancelled"
        attempt.terminal_reason = "cancelled"
        attempt.finished_at = _now()
        execution.status = "cancelled"
        execution.active_attempt_id = None
        execution.state_generation += 1
        await _append_event(
            db,
            attempt,
            "recovery_cancelled",
            execution.state_generation,
            from_status=cancellation_status,
            to_status="cancelled",
            reason_code="cancelled",
        )
        await db.commit()
        return "cancelled"
    adopted = False
    if checkpoint is not None:
        _workspace, checkpoints = _lane_paths(lane.lane_set_id, lane.ordinal)
        adopted = _verify_checkpoint(checkpoints, checkpoint)
    previous_status = attempt.status
    if adopted:
        attempt.status = "succeeded"
        attempt.terminal_reason = None
        attempt.finished_at = _now()
        execution.status = "succeeded"
        execution.active_attempt_id = None
        execution.next_round_position = checkpoint.round_position + 1
        execution.state_generation += 1
        await _append_event(
            db,
            attempt,
            "recovery_published",
            execution.state_generation,
            from_status=previous_status,
            to_status="succeeded",
            reason_code="runner_lost",
        )
    else:
        execution_mode = (lane.adapter_snapshot_json or {}).get("execution_mode")
        resumable = execution_mode in ORPHAN_RESUMABLE_EXECUTION_MODES
        terminal_status = "interrupted" if resumable else "failed"
        attempt.status = terminal_status
        attempt.terminal_reason = "runner_lost"
        attempt.finished_at = _now()
        execution.status = terminal_status
        execution.active_attempt_id = None
        execution.state_generation += 1
        await _append_event(
            db,
            attempt,
            "recovery_interrupted" if resumable else "terminal",
            execution.state_generation,
            from_status=previous_status,
            to_status=terminal_status,
            reason_code="runner_lost",
        )
    await db.commit()
    return "succeeded" if adopted else terminal_status


def _attempt_projection(item: AuthoringRoundAttempt) -> dict:
    return {"id": item.id, "round_position": item.round_position, "attempt_ordinal": item.attempt_ordinal, "status": item.status, "prompt_sha256": item.prompt_sha256, "exit_code": item.exit_code, "terminal_reason": item.terminal_reason, "bounded_log": {"line_count": item.log_line_count, "byte_count": item.log_byte_count, "truncated": item.log_truncated}, "log_tail": item.log_tail_json, "created_at": item.created_at, "started_at": item.started_at, "finished_at": item.finished_at}


def _checkpoint_projection(item: AuthoringCheckpoint) -> dict:
    return {"id": item.id, "attempt_id": item.attempt_id, "round_position": item.round_position, "prompt_sha256": item.prompt_sha256, "manifest_sha256": item.manifest_sha256, "artifact_sha256": item.artifact_sha256, "entry_path": item.entry_path, "file_count": item.file_count, "publish_state": item.publish_state, "published_at": item.published_at}


def _projection_inconsistent(lane: AuthoringLane) -> bool:
    if lane.execution is None or not lane.attempts:
        return False
    terminal_states = {"succeeded", "failed", "cancelled", "timed_out", "interrupted"}
    active_states = {"starting", "running", "publishing", "cancelling"}
    execution, latest = lane.execution, lane.attempts[-1]
    return (
        execution.status in terminal_states
        and (
            latest.status in active_states
            or latest.status != execution.status
            or execution.status != "succeeded" and latest.terminal_reason is None
        )
    )


def _lane_projection(lane_set: AuthoringLaneSet, lane: AuthoringLane) -> dict:
    execution = lane.execution or AuthoringLaneExecution(lane_id=lane.id, status="ready", next_round_position=1, state_generation=0)
    blocked = execution.blocking_reason_code == "checkpoint_invalid"
    action = (
        ["refresh_state"] if blocked
        else ["cancel"] if execution.status in {"starting", "running"}
        else ["refresh_state"] if execution.status == "publishing"
        else ["cancel"] if execution.status == "cancelling"
        else ["retry"] if execution.status in {"failed", "cancelled", "timed_out", "interrupted"}
        else ["start"]
    )
    origin = settings.preview_origin or f"http://{settings.preview_host}:{settings.preview_port}"
    checkpoints = []
    for checkpoint in lane.checkpoints:
        projection = _checkpoint_projection(checkpoint)
        if checkpoint.publish_state == "ready":
            # The preview endpoint verifies immutable checkpoint bytes before serving them.
            projection["preview_url"] = f"{origin}/authoring-checkpoints/{lane_set.id}/{lane.id}/{checkpoint.id}/{checkpoint.entry_path}"
        checkpoints.append(projection)
    ready = next((item for item in reversed(checkpoints) if item.get("preview_url")), None)
    attempts = []
    for item in reversed(lane.attempts):
        projection = _attempt_projection(item)
        live = _LIVE_ATTEMPTS.get(item.id) if item.id == execution.active_attempt_id else None
        if live is not None and item.status in {"starting", "running", "publishing"}:
            lines, line_count, byte_count, truncated = live.log_snapshot
            projection["log_tail"] = lines
            projection["bounded_log"] = {
                "line_count": line_count,
                "byte_count": byte_count,
                "truncated": truncated,
            }
        attempts.append(projection)
    return {"lane_id": lane.id, "status": execution.status, "next_round_position": execution.next_round_position, "state_generation": execution.state_generation, "active_attempt_id": execution.active_attempt_id, "attempts": attempts, "checkpoints": checkpoints, "available_actions": action, "blocking_reason": {"code": "checkpoint_invalid", "message": "Checkpoint verification failed. Restore the verified checkpoint before continuing."} if blocked else None, "preview_url": ready["preview_url"] if ready else None}


async def get_execution_projection(db: AsyncSession, draft_id: str, lane_set_id: str) -> dict:
    statement = select(AuthoringLaneSet).where(
        AuthoringLaneSet.id == lane_set_id,
        AuthoringLaneSet.draft_id == draft_id,
    ).options(
        selectinload(AuthoringLaneSet.lanes).selectinload(AuthoringLane.execution),
        selectinload(AuthoringLaneSet.lanes).selectinload(AuthoringLane.attempts),
        selectinload(AuthoringLaneSet.lanes).selectinload(AuthoringLane.checkpoints),
    )
    result = await db.execute(statement)
    lane_set = result.unique().scalar_one_or_none()
    if lane_set is None:
        raise AuthoringExecutionError("not_found")
    inconsistent = any(_projection_inconsistent(lane) for lane in lane_set.lanes)
    if inconsistent:
        # The select-in loaders issue separate reads. A very fast process can commit between them,
        # exposing a terminal Lane with the preceding Attempt snapshot. Start a fresh read snapshot
        # and replace identity-map values before returning a public projection.
        await db.rollback()
        result = await db.execute(statement.execution_options(populate_existing=True))
        lane_set = result.unique().scalar_one_or_none()
        if lane_set is None:
            raise AuthoringExecutionError("not_found")
    lanes = [_lane_projection(lane_set, lane) for lane in sorted(lane_set.lanes, key=lambda item: item.ordinal)]
    return {"lane_set_id": lane_set.id, "draft_id": lane_set.draft_id, "draft_revision": lane_set.draft_revision, "lanes": lanes}


async def get_lane_execution_projection(db: AsyncSession, draft_id: str, lane_set_id: str, lane_id: str) -> dict:
    statement = select(AuthoringLane).join(AuthoringLaneSet).where(
        AuthoringLane.id == lane_id,
        AuthoringLane.lane_set_id == lane_set_id,
        AuthoringLaneSet.draft_id == draft_id,
    ).options(
        selectinload(AuthoringLane.lane_set),
        selectinload(AuthoringLane.execution),
        selectinload(AuthoringLane.attempts),
        selectinload(AuthoringLane.checkpoints),
    )
    result = await db.execute(statement)
    lane = result.unique().scalar_one_or_none()
    if lane is None:
        raise AuthoringExecutionError("not_found")
    if _projection_inconsistent(lane):
        await db.rollback()
        result = await db.execute(statement.execution_options(populate_existing=True))
        lane = result.unique().scalar_one_or_none()
        if lane is None:
            raise AuthoringExecutionError("not_found")
    lane_set = lane.lane_set
    return {"lane_set_id": lane_set.id, "draft_id": lane_set.draft_id, "draft_revision": lane_set.draft_revision, "lanes": [_lane_projection(lane_set, lane)]}
