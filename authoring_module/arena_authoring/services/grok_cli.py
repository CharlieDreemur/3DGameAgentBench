"""Grok Build session flags: --session-id creates, --resume continues."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from urllib.parse import quote

GROK_SESSION_NAMESPACE = uuid.UUID("6b1e0d5a-3c8f-4d21-9a74-2e5b8c1f0a33")


def grok_session_uuid(native_session_id: str) -> str:
    try:
        return str(uuid.UUID(native_session_id))
    except ValueError:
        return str(uuid.uuid5(GROK_SESSION_NAMESPACE, native_session_id))


def grok_sessions_root() -> Path:
    override = os.environ.get("GROK_HOME")
    home = Path(override) if override else Path.home() / ".grok"
    return home / "sessions"


def grok_session_exists(session_id: str, workspace: Path, *, sessions_root: Path | None = None) -> bool:
    encoded_cwd = quote(str(workspace.resolve()), safe="")
    return ((sessions_root or grok_sessions_root()) / encoded_cwd / session_id).is_dir()


def is_grok_adapter(binary: str, adapter_id: object | None = None) -> bool:
    if binary == "grok":
        return True
    return isinstance(adapter_id, str) and adapter_id.startswith("grokbuild+")


def native_session_args(
    *,
    binary: str,
    session_id_flag: str,
    native_session_id: str,
    workspace: Path,
    adapter_id: object | None = None,
    sessions_root: Path | None = None,
) -> list[str]:
    if not is_grok_adapter(binary, adapter_id):
        return [session_id_flag, native_session_id]
    grok_id = grok_session_uuid(native_session_id)
    if grok_session_exists(grok_id, workspace, sessions_root=sessions_root):
        return ["--resume", grok_id]
    return ["--session-id", grok_id]
