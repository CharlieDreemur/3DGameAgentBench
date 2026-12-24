"""Arena-owned ACP client for trusted local agent servers."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any, Awaitable, Callable

from acp import PROTOCOL_VERSION, connect_to_agent, text_block
from acp.schema import ClientCapabilities, Implementation

from arena_authoring.services.acp_runtime import (
    AcpProviderError,
    ArenaAcpClient as _ArenaAcpClient,
    clear_session_state as _clear_session_state,
    configure_session as _configure_session,
    discover_models as discover_models,
    read_session_id as _read_session_id,
    write_session_id as _write_session_id,
)

from arena_authoring.services.capacity_backoff import matches_capacity_message
from arena_authoring.services.kimi_failover import quota_signal
from arena_authoring.services.owned_process import OwnedProcessSpec, OwnedProcessTree, start_owned_process


def _quota_detection_enabled(adapter_identity: str) -> bool:
    """Quota classification is a kimi-family extension only.
    """
    return adapter_identity.split("@", 1)[0].split("+", 1)[0] == "kimi"


class AcpRunHandle:
    """The current turn's cancellable view of a lane-owned ACP session."""

    def __init__(self, session: "_AcpSession") -> None:
        self._session = session
        self.tree = session.tree
        self.connection = session.connection
        self.session_id = session.session_id

    async def cancel(self) -> None:
        await self._session.cancel()


class _AcpSession:
    """One ACP child, connection, and native conversation owned by one Lane."""

    def __init__(
        self,
        *,
        tree: OwnedProcessTree,
        client: _ArenaAcpClient,
        connection,
        session_id: str,
        workspace: Path,
        adapter_identity: str,
        round_position: int,
        continuity_mode: str,
        previous_session_id: str | None = None,
        reconstruction_reason: str | None = None,
    ) -> None:
        self.tree = tree
        self.client = client
        self.connection = connection
        self.session_id = session_id
        self.workspace = workspace.resolve()
        self.adapter_identity = adapter_identity
        self.round_position = round_position
        self.continuity_mode = continuity_mode
        self.previous_session_id = previous_session_id
        self.reconstruction_reason = reconstruction_reason
        self.stderr_reader: asyncio.Task | None = None
        self.closed = False

    def emit(self, event: dict[str, Any]) -> None:
        self.client._emit(event)

    async def cancel(self) -> None:
        if not self.closed:
            with contextlib.suppress(Exception):
                await self.connection.cancel(session_id=self.session_id)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.client.set_event_sink(lambda _event: None)
        with contextlib.suppress(Exception):
            await self.connection.close()
        if not self.tree._closed:
            with contextlib.suppress(Exception):
                await self.tree.terminate_and_reap()
        if self.stderr_reader is not None and not self.stderr_reader.done():
            self.stderr_reader.cancel()
        if self.stderr_reader is not None:
            await asyncio.gather(self.stderr_reader, return_exceptions=True)


_SESSIONS: dict[str, _AcpSession] = {}


def _resume_session_id(
    state_directory: Path,
    adapter_identity: str,
    round_position: int,
    *,
    resume_interrupted: bool,
) -> str | None:
    if resume_interrupted:
        saved = _read_session_id(
            state_directory,
            adapter_identity,
            round_position,
        )
        if saved is not None:
            return saved
    return _read_session_id(
        state_directory,
        adapter_identity,
        round_position - 1,
    )


async def _start_session(
    *,
    binary: str,
    argv: list[str],
    workspace: Path,
    state_directory: Path,
    env: dict[str, str],
    round_position: int,
    adapter_identity: str,
    model_id: str | None,
    mode_id: str | None,
    thought_level: str | None = None,
    wall_timeout_seconds: int,
    log_max_bytes: int,
    resume_interrupted: bool,
    fresh_session: bool,
) -> _AcpSession:
    tree = await start_owned_process(OwnedProcessSpec(
        binary=binary,
        argv=tuple(argv),
        cwd=workspace,
        env=env,
        wall_timeout_seconds=wall_timeout_seconds,
        log_max_bytes=log_max_bytes,
    ))
    process = tree.process
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    client = _ArenaAcpClient(lambda _event: None)
    connection = connect_to_agent(client, process.stdin, process.stdout)
    session: _AcpSession | None = None
    try:
        initialized = await connection.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(name="threejs-arena", title="Three.js Arena", version="0.1.0"),
        )
        saved_session_id = (
            None
            if fresh_session
            else _resume_session_id(
                state_directory,
                adapter_identity,
                round_position,
                resume_interrupted=resume_interrupted,
            )
        )
        if saved_session_id is not None:
            capabilities = initialized.agent_capabilities
            if capabilities is None or not capabilities.load_session:
                raise AcpProviderError("acp_session_resume_unsupported")
            try:
                response = await connection.load_session(
                    cwd=str(workspace.resolve()),
                    session_id=saved_session_id,
                    mcp_servers=[],
                )
            except Exception as error:
                raise AcpProviderError("acp_session_load_failed") from error
            session_id = saved_session_id
            continuity_mode = "native_resumed"
        else:
            if round_position != 1 and not fresh_session:
                raise AcpProviderError("acp_session_missing")
            response = await connection.new_session(cwd=str(workspace.resolve()), mcp_servers=[])
            session_id = response.session_id
            continuity_mode = "native_started"
        await _configure_session(connection, session_id, response, model_id, mode_id, thought_level)
        _write_session_id(
            state_directory,
            adapter_identity,
            session_id,
            round_position,
        )
        session = _AcpSession(
            tree=tree,
            client=client,
            connection=connection,
            session_id=session_id,
            workspace=workspace,
            adapter_identity=adapter_identity,
            round_position=round_position - 1,
            continuity_mode=continuity_mode,
            previous_session_id=(
                saved_session_id
                if continuity_mode == "native_resumed"
                else None
            ),
        )

        async def drain_stderr() -> None:
            while chunk := await process.stderr.read(4096):
                session.emit({"type": "acp_stderr", "text": chunk.decode("utf-8", errors="replace")})

        session.stderr_reader = asyncio.create_task(drain_stderr())
        return session
    except Exception:
        if session is not None:
            await session.close()
        else:
            with contextlib.suppress(Exception):
                await connection.close()
            if not tree._closed:
                with contextlib.suppress(Exception):
                    await tree.terminate_and_reap()
        raise


async def shutdown_sessions() -> None:
    """Close every Lane-owned ACP process on plugin shutdown."""
    sessions = list(_SESSIONS.values())
    _SESSIONS.clear()
    await asyncio.gather(*(session.close() for session in sessions), return_exceptions=True)


async def close_session(state_directory: Path) -> None:
    """Close the ACP process owned by one state directory, if present."""
    session = _SESSIONS.pop(str(state_directory.resolve()), None)
    if session is not None:
        await session.close()


async def run_round(
    *,
    binary: str,
    argv: list[str],
    workspace: Path,
    state_directory: Path,
    env: dict[str, str],
    prompt: str,
    round_position: int,
    adapter_identity: str,
    model_id: str | None,
    mode_id: str | None,
    thought_level: str | None = None,
    wall_timeout_seconds: int,
    log_max_bytes: int,
    on_event: Callable[[dict[str, Any]], None],
    on_handle: Callable[[AcpRunHandle | None], None],
    resume_interrupted: bool = False,
    fresh_session: bool = False,
    forced_reconstruction_reason: str | None = None,
    allow_session_reconstruction: bool = False,
    reconstruction_prompt: str | None = None,
    on_reconstruction: Callable[[str], Awaitable[None]] | None = None,
) -> str:
    """Send one prompt on the Lane's live native ACP conversation."""
    key = str(state_directory.resolve())
    session = _SESSIONS.get(key)
    forced_previous_session_id = None
    try:
        if fresh_session:
            forced_previous_session_id = (
                session.session_id
                if session is not None
                else _resume_session_id(
                    state_directory,
                    adapter_identity,
                    round_position,
                    resume_interrupted=True,
                )
            )
            if session is not None:
                _SESSIONS.pop(key, None)
                await session.close()
                session = None
            _clear_session_state(state_directory)
        if session is not None and (
            session.closed
            or session.adapter_identity != adapter_identity
            or session.workspace != workspace.resolve()
            or session.round_position not in (
                {round_position - 1, round_position}
                if resume_interrupted
                else {round_position - 1}
            )
        ):
            _SESSIONS.pop(key, None)
            await session.close()
            session = None
        if session is None:
            previous_session_id = (
                None
                if fresh_session
                else _resume_session_id(
                    state_directory,
                    adapter_identity,
                    round_position,
                    resume_interrupted=resume_interrupted,
                )
            )
            try:
                session = await _start_session(
                    binary=binary,
                    argv=argv,
                    workspace=workspace,
                    state_directory=state_directory,
                    env=env,
                    round_position=round_position,
                    adapter_identity=adapter_identity,
                    model_id=model_id,
                    mode_id=mode_id,
                    thought_level=thought_level,
                    wall_timeout_seconds=wall_timeout_seconds,
                    log_max_bytes=log_max_bytes,
                    resume_interrupted=resume_interrupted,
                    fresh_session=fresh_session,
                )
            except AcpProviderError as error:
                if (
                    not allow_session_reconstruction
                    or error.code not in {
                        "acp_session_load_failed",
                        "acp_session_missing",
                        "acp_session_resume_unsupported",
                    }
                ):
                    raise
                if on_reconstruction is not None:
                    await on_reconstruction(error.code)
                _clear_session_state(state_directory)
                session = await _start_session(
                    binary=binary,
                    argv=argv,
                    workspace=workspace,
                    state_directory=state_directory,
                    env=env,
                    round_position=round_position,
                    adapter_identity=adapter_identity,
                    model_id=model_id,
                    mode_id=mode_id,
                    thought_level=thought_level,
                    wall_timeout_seconds=wall_timeout_seconds,
                    log_max_bytes=log_max_bytes,
                    resume_interrupted=False,
                    fresh_session=True,
                )
                session.continuity_mode = "session_reconstructed"
                session.previous_session_id = previous_session_id
                session.reconstruction_reason = error.code
            _SESSIONS[key] = session
            if forced_reconstruction_reason is not None:
                session.continuity_mode = "session_reconstructed"
                session.previous_session_id = forced_previous_session_id
                session.reconstruction_reason = forced_reconstruction_reason
        else:
            session.continuity_mode = "native_continued"
            session.previous_session_id = session.session_id
            session.reconstruction_reason = None
        on_event({
            "type": "arena_session_continuity",
            "mode": session.continuity_mode,
            "session_id": session.session_id,
            "previous_session_id": session.previous_session_id,
            "reason": session.reconstruction_reason,
        })
        turn_error = None
        detect_quota = _quota_detection_enabled(adapter_identity)
        saw_content_update = False

        def record_event(event: dict) -> None:
            nonlocal turn_error, saw_content_update
            # Codex ACP may report an API failure as a text chunk, then return
            # end_turn. Preserve that failure instead of accepting an empty build.
            update = event.get("update") or {}
            if event.get("type") == "acp_session_update":
                content = update.get("content")
                if isinstance(content, dict) and content:
                    # Only content-bearing updates (text/thought/tool blocks)
                    # prove the model is actually working; bare title or
                    # status updates do not.
                    saw_content_update = True
            if (
                detect_quota
                and event.get("type") == "acp_stderr"
                and quota_signal(str(event.get("text", "")))
            ):
                turn_error = "quota_exhausted"
            if event.get("type") == "acp_session_update" and isinstance(update, dict):
                content = update.get("content") or {}
                if isinstance(content, dict) and content.get("type") == "text":
                    text = content.get("text")
                    try:
                        payload = json.loads(text)
                    except (ValueError, TypeError):
                        payload = None
                    if isinstance(payload, dict) and payload.get("type") == "error":
                        error = payload.get("error")
                        if isinstance(error, dict):
                            message = error.get("message", "")
                            turn_error = (
                                "codex_upgrade_required"
                                if isinstance(message, str) and "requires a newer version of Codex" in message
                                else "quota_exhausted"
                                if detect_quota and isinstance(message, str) and quota_signal(message)
                                else "process_failed"
                            )
                    elif (
                        turn_error is None
                        and update.get("sessionUpdate") == "agent_message_chunk"
                        and matches_capacity_message(text)
                    ):
                        # Capacity exhaustion arrives as a plain agent message,
                        # not a JSON error payload.
                        turn_error = "model_at_capacity"
            on_event(event)

        session.client.set_event_sink(record_event)
        handle = AcpRunHandle(session)
        on_handle(handle)
        on_event({
            "type": "acp_turn_start",
            "session_id": session.session_id,
        })
        result = await asyncio.wait_for(
            session.connection.prompt(
                session_id=session.session_id,
                prompt=[text_block(
                    prompt
                    if forced_reconstruction_reason is not None
                    else reconstruction_prompt
                    if session.continuity_mode == "session_reconstructed" and reconstruction_prompt is not None
                    else prompt
                )],
            ),
            timeout=wall_timeout_seconds,
        )
        on_event({
            "type": "acp_turn_complete",
            "session_id": session.session_id,
            "stop_reason": result.stop_reason,
            "usage": result.usage.model_dump(mode="json", by_alias=True) if result.usage is not None else None,
        })
        if turn_error is not None:
            raise AcpProviderError(turn_error)
        if detect_quota and not saw_content_update:
            raise AcpProviderError("quota_exhausted")
        if result.stop_reason == "cancelled":
            raise AcpProviderError("process_failed")
        session.round_position = round_position
        _write_session_id(
            state_directory,
            adapter_identity,
            session.session_id,
            round_position,
        )
        return result.stop_reason
    except asyncio.TimeoutError as error:
        if session is not None:
            await asyncio.shield(session.cancel())
        raise AcpProviderError("wall_timeout") from error
    except asyncio.CancelledError:
        if session is not None:
            await asyncio.shield(session.cancel())
        raise
    except AcpProviderError:
        raise
    except Exception as error:
        if session is not None:
            _SESSIONS.pop(key, None)
            await session.close()
        if detect_quota and quota_signal(str(error)):
            raise AcpProviderError("quota_exhausted") from error
        raise AcpProviderError("acp_request_failed") from error
    finally:
        if session is not None and not session.closed:
            session.client.set_event_sink(lambda _event: None)
        on_handle(None)
