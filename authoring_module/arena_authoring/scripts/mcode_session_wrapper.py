#!/usr/bin/env python3
"""mcode round wrapper: same-session continuity plus per-round usage evidence.

The Arena authoring harness invokes this file in place of ``mcode``.  It:
  * reads the lane's saved session id from ``<state>/.arena-mcode/mcode-session.json``;
  * runs ``mcode exec`` with ``--session <id>`` when one exists, otherwise without it;
  * saves the ``sessionId`` mcode returns, so the next round continues that session;
  * appends one row per invocation to ``<state>/.arena-mcode/mcode-rounds.jsonl`` with
    the real input/output/reasoning tokens and duration from mcode's JSON result.

``<state>`` is deliberately the lane directory beside the workspace, not the workspace
itself: at the start of every round the harness replaces the whole workspace tree with
a copy of the previous checkpoint and checkpoints exclude ``.arena``, so session state
kept inside the workspace is deleted before round 2 can read it.  mcode's data dir
(auth, model cache, session store) moves out for the same reason.

Everything else (argv, prompt position, cwd) is forwarded untouched.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MCODE = (
    os.environ.get("MCODE_BIN")
    or shutil.which("mcode")
    or str(Path.home() / ".minimax-code" / "bin" / "mcode")
)
# One template per account: each carries that account's key, model limits and thinking effort.
DATA_TEMPLATE = Path(
    os.environ.get("MCODE_DATA_TEMPLATE")
    or Path.home() / ".minimax-code" / "lane-template"
)
STATE_DIR = ".arena-mcode"
SESSION_FILE = "mcode-session.json"
ROUNDS_FILE = "mcode-rounds.jsonl"
DATA_DIR = "data"
# Runs launched before the state moved out of the workspace wrote it here.
LEGACY_STATE_DIR = ".arena"


def _split(argv: list[str]) -> tuple[list[str], str | None]:
    workspace = None
    kept = []
    prompt = None
    index = 0
    while index < len(argv):
        item = argv[index]
        if item == "--cwd" and index + 1 < len(argv):
            workspace = argv[index + 1]
            kept.extend([item, argv[index + 1]])
            index += 2
            continue
        if item == "--session" and index + 1 < len(argv):
            # The harness never supplies this; drop a stale one if it appears.
            index += 2
            continue
        kept.append(item)
        index += 1
    if kept and not kept[-1].startswith("-"):
        prompt = kept[-1]
    return kept, workspace, prompt


def _state_root(cwd: Path) -> Path:
    """Parent of the workspace, which the harness leaves in place between rounds."""
    return cwd.parent if cwd.name == "workspace" else cwd


def _read_session(base: Path) -> str | None:
    try:
        value = json.loads((base / SESSION_FILE).read_text(encoding="utf-8")).get("session_id")
    except (OSError, ValueError):
        return None
    return value if isinstance(value, str) and value else None


def _saved_session(state_dir: Path, cwd: Path) -> str | None:
    return _read_session(state_dir) or _read_session(cwd / LEGACY_STATE_DIR)


def main() -> int:
    kept, workspace, prompt = _split(sys.argv[1:])
    cwd = Path(workspace or os.getcwd())
    state_dir = _state_root(cwd) / STATE_DIR
    session_id = _saved_session(state_dir, cwd)
    argv = [MCODE, *kept]
    if session_id:
        # Insert before the prompt (last positional) so mcode parses it as an option.
        if prompt is not None:
            argv = [MCODE, *kept[:-1], "--session", session_id, kept[-1]]
        else:
            argv = [MCODE, *kept, "--session", session_id]
    # Each lane needs its own mcode data directory: concurrent mcode processes sharing one
    # data dir collide in its app-server/session state and fail with "connection lost after
    # system resume".  Keeping it beside the workspace also preserves the session store and
    # auth across the harness's per-round workspace replacement.
    data_dir = state_dir / DATA_DIR
    if not data_dir.is_dir() and DATA_TEMPLATE.is_dir():
        import shutil
        data_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(DATA_TEMPLATE, data_dir)
    env = dict(os.environ)
    env["MINIMAX_DATA_DIR"] = str(data_dir)
    started = time.time()
    process = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, env=env)
    stdout = process.stdout or ""
    sys.stdout.write(stdout)
    sys.stderr.write(process.stderr or "")
    result = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "exec.result":
            result = event
    if result is None:
        return process.returncode
    new_session = result.get("sessionId")
    state_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(new_session, str) and new_session:
        (state_dir / SESSION_FILE).write_text(
            json.dumps({"session_id": new_session}, ensure_ascii=False) + "\n", encoding="utf-8")
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    record = {
        "ts": time.time(),
        "wall_ms": int((time.time() - started) * 1000),
        "session_id": new_session,
        "model": result.get("model"),
        "status": result.get("status"),
        "usage": usage,
        "duration_ms": result.get("durationMs"),
    }
    with (state_dir / ROUNDS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
