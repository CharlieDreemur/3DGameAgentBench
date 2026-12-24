"""Shared ACP protocol client, discovery, configuration, and session state."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from acp import PROTOCOL_VERSION, Client, RequestError, connect_to_agent
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    DeclineElicitationResponse,
    DeniedOutcome,
    ElicitationMode,
    EnvVariable,
    Implementation,
    PermissionOption,
    ReadTextFileResponse,
    RequestPermissionResponse,
    SessionConfigOptionSelect,
    TerminalOutputResponse,
)

from .owned_process import OwnedProcessSpec, start_owned_process


class AcpProviderError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class ArenaAcpClient(Client):
    """Capture structured updates and apply Arena's permission policy."""

    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self._emit = emit

    def set_event_sink(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self._emit = emit

    async def request_permission(
        self,
        session_id: str,
        tool_call,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        selected = next((option for option in options if option.kind == "allow_once"), None)
        self._emit({
            "type": "acp_permission",
            "session_id": session_id,
            "tool_call": tool_call.model_dump(mode="json", by_alias=True),
            "decision": selected.kind if selected is not None else "cancelled",
        })
        outcome = (
            AllowedOutcome(outcome="selected", option_id=selected.option_id)
            if selected is not None
            else DeniedOutcome(outcome="cancelled")
        )
        return RequestPermissionResponse(outcome=outcome)

    async def session_update(self, session_id: str, update, **kwargs: Any) -> None:
        self._emit({
            "type": "acp_session_update",
            "session_id": session_id,
            "update": update.model_dump(mode="json", by_alias=True),
        })

    async def write_text_file(self, session_id: str, path: str, content: str, **kwargs: Any):
        raise RequestError.method_not_found("fs/write_text_file")

    async def read_text_file(
        self,
        session_id: str,
        path: str,
        line: int | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> ReadTextFileResponse:
        raise RequestError.method_not_found("fs/read_text_file")

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: list[EnvVariable] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kwargs: Any,
    ):
        raise RequestError.method_not_found("terminal/create")

    async def terminal_output(self, session_id: str, terminal_id: str, **kwargs: Any) -> TerminalOutputResponse:
        raise RequestError.method_not_found("terminal/output")

    async def release_terminal(self, session_id: str, terminal_id: str, **kwargs: Any):
        raise RequestError.method_not_found("terminal/release")

    async def wait_for_terminal_exit(self, session_id: str, terminal_id: str, **kwargs: Any):
        raise RequestError.method_not_found("terminal/wait_for_exit")

    async def kill_terminal(self, session_id: str, terminal_id: str, **kwargs: Any):
        raise RequestError.method_not_found("terminal/kill")

    async def create_elicitation(
        self,
        message: str,
        mode: ElicitationMode,
        **kwargs: Any,
    ) -> DeclineElicitationResponse:
        self._emit({"type": "acp_elicitation", "message": message, "decision": "decline"})
        return DeclineElicitationResponse(action="decline")

    async def complete_elicitation(self, elicitation_id: str, **kwargs: Any) -> None:
        self._emit({"type": "acp_elicitation_complete", "elicitation_id": elicitation_id})

    async def ext_method(self, method: str, params: dict) -> dict:
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict) -> None:
        if method == "auth/status_update":
            return
        raise RequestError.method_not_found(method)

    def on_connect(self, conn) -> None:
        return None


def clear_session_state(state_directory: Path) -> None:
    with contextlib.suppress(OSError):
        (state_directory / "acp-session.json").unlink(missing_ok=True)


def read_session_id(
    state_directory: Path,
    adapter_identity: str,
    expected_round_position: int,
    *,
    consume: bool = False,
) -> str | None:
    path = state_directory / "acp-session.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    finally:
        if consume:
            path.unlink(missing_ok=True)
    if (
        payload.get("adapter_identity") != adapter_identity
        or payload.get("round_position") != expected_round_position
    ):
        return None
    session_id = payload.get("session_id")
    return session_id if isinstance(session_id, str) and session_id else None


def write_session_id(
    state_directory: Path,
    adapter_identity: str,
    session_id: str,
    round_position: int,
) -> None:
    state_directory.mkdir(parents=True, exist_ok=True)
    destination = state_directory / "acp-session.json"
    temporary = state_directory / f".{destination.name}-{os.getpid()}.tmp"
    temporary.write_text(json.dumps({
        "adapter_identity": adapter_identity,
        "session_id": session_id,
        "round_position": round_position,
    }), encoding="utf-8")
    os.replace(temporary, destination)


def _select_values(option: SessionConfigOptionSelect) -> set[str]:
    values: set[str] = set()
    for item in option.options:
        if hasattr(item, "value"):
            values.add(item.value)
        else:
            values.update(child.value for child in item.options)
    return values


def _select_choices(option: SessionConfigOptionSelect) -> tuple[tuple[str, str], ...]:
    choices: list[tuple[str, str]] = []
    for item in option.options:
        if hasattr(item, "value"):
            choices.append((item.value, item.name))
        else:
            choices.extend((child.value, child.name) for child in item.options)
    return tuple(choices)


async def discover_models(
    *,
    binary: str,
    argv: tuple[str, ...],
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: int = 15,
) -> tuple[tuple[str, str], ...]:
    """Read one ACP server's model config without starting a prompt."""
    tree = await start_owned_process(OwnedProcessSpec(
        binary=binary,
        argv=argv,
        cwd=cwd,
        env=env,
        wall_timeout_seconds=timeout_seconds,
        log_max_bytes=64 * 1024,
    ))
    process = tree.process
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None

    async def drain_stderr() -> None:
        while await process.stderr.read(4096):
            pass

    stderr_reader = asyncio.create_task(drain_stderr())
    connection = None
    try:
        connection = connect_to_agent(ArenaAcpClient(lambda _event: None), process.stdin, process.stdout)

        async def inspect_session() -> tuple[tuple[str, str], ...]:
            await connection.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name="threejs-arena", title="Three.js Arena", version="0.1.0"),
            )
            response = await connection.new_session(cwd=str(cwd.resolve()), mcp_servers=[])
            options = [
                option for option in (response.config_options or [])
                if isinstance(option, SessionConfigOptionSelect)
                and (option.id == "model" or option.category == "model")
            ]
            seen: set[str] = set()
            choices: list[tuple[str, str]] = []
            for option in options:
                for value, name in _select_choices(option):
                    if value and value not in seen:
                        seen.add(value)
                        choices.append((value, name or value))
            return tuple(choices[:256])

        return await asyncio.wait_for(inspect_session(), timeout=timeout_seconds)
    finally:
        if connection is not None:
            with contextlib.suppress(Exception):
                await connection.close()
        if not tree._closed:
            with contextlib.suppress(Exception):
                await tree.terminate_and_reap()
        if not stderr_reader.done():
            stderr_reader.cancel()
        await asyncio.gather(stderr_reader, return_exceptions=True)


async def configure_session(connection, session_id: str, response, model_id: str | None, mode_id: str | None, thought_level: str | None = None) -> None:
    if model_id is not None:
        model_options = [
            option for option in (response.config_options or [])
            if isinstance(option, SessionConfigOptionSelect)
            and (option.id == "model" or option.category == "model")
        ]
        option = next((item for item in model_options if model_id in _select_values(item)), None)
        if option is None:
            raise AcpProviderError("acp_model_unavailable")
        if option.current_value != model_id:
            await connection.set_config_option(
                config_id=option.id,
                session_id=session_id,
                value=model_id,
            )
    if thought_level is not None:
        effort_options = [
            option for option in (response.config_options or [])
            if isinstance(option, SessionConfigOptionSelect)
            and (option.id == "thinking" or option.category == "thought_level")
        ]
        option = next((item for item in effort_options if thought_level in _select_values(item)), None)
        if option is None:
            raise AcpProviderError("acp_thought_level_unavailable")
        if option.current_value != thought_level:
            await connection.set_config_option(
                config_id=option.id,
                session_id=session_id,
                value=thought_level,
            )
    if mode_id is not None:
        modes = response.modes
        if modes is None or mode_id not in {mode.id for mode in modes.available_modes}:
            raise AcpProviderError("acp_mode_unavailable")
        if modes.current_mode_id != mode_id:
            await connection.set_session_mode(session_id=session_id, mode_id=mode_id)
