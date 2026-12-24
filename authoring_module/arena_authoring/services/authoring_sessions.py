"""Persistent conversation branches for one authoring Lane."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path


STATE_NAME = "conversation-branch.json"


@dataclass(frozen=True, slots=True)
class ConversationBranch:
    id: str
    replay_required: bool


def _path(state_directory: Path) -> Path:
    return state_directory / STATE_NAME


def load(state_directory: Path, lane_id: str) -> ConversationBranch:
    try:
        payload = json.loads(_path(state_directory).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ConversationBranch(lane_id, False)
    except ValueError:
        return rebase(state_directory, lane_id)
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or not isinstance(payload.get("branch_id"), str)
        or not payload["branch_id"]
        or not isinstance(payload.get("replay_required"), bool)
    ):
        return rebase(state_directory, lane_id)
    return ConversationBranch(payload["branch_id"], payload["replay_required"])


def _write(state_directory: Path, branch: ConversationBranch) -> None:
    state_directory.mkdir(parents=True, exist_ok=True)
    destination = _path(state_directory)
    temporary = state_directory / f".{STATE_NAME}-{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps({
        "version": 1,
        "branch_id": branch.id,
        "replay_required": branch.replay_required,
    }), encoding="utf-8")
    os.replace(temporary, destination)


def rebase(state_directory: Path, lane_id: str) -> ConversationBranch:
    branch = ConversationBranch(f"{lane_id}-{uuid.uuid4()}", True)
    _write(state_directory, branch)
    return branch


def save(state_directory: Path, branch: ConversationBranch) -> None:
    _write(state_directory, branch)


def mark_replayed(state_directory: Path, lane_id: str, branch_id: str) -> None:
    branch = load(state_directory, lane_id)
    if branch.id == branch_id and branch.replay_required:
        _write(state_directory, ConversationBranch(branch.id, False))
