"""CLI execution and capture for scripts/run_archive_tasks.py.

Archive jobs inherit the caller's environment. Run only trusted tasks.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from arena_runtime.harness_invocation import resolve_command
from arena_runtime.owned_process import (
    OwnedProcessSpec,
    OwnedProcessTree,
    start_owned_process,
)

from app.config import (
    HarnessSpec,
    get_harness_definition,
    get_harness_spec,
    settings,
    validate_generation_parameters,
)
from app.services.archive_package_v3 import (
    ArchivePackageV3Error,
)
from app.services.archive_package_v3 import (
    find_qoder_session_file as find_archive_qoder_session_file,
)

log = logging.getLogger(__name__)


class HarnessCancelled(Exception):
    pass


def _parse_stream_line(line: str) -> str | None:
    """Parse a stream-json line from qwen CLI into human-readable progress text."""
    import json as _json
    line = line.strip()
    if not line or not line.startswith("{"):
        return line if line else None
    try:
        obj = _json.loads(line)
    except (ValueError, TypeError):
        return line[:200] if line else None

    msg_type = obj.get("type", "")
    subtype = obj.get("subtype", "")

    if msg_type == "system" and subtype == "init":
        model = obj.get("model", "?")
        return f"[init] model={model}, tools={len(obj.get('tools', []))}"

    if msg_type == "assistant":
        content = obj.get("message", {}).get("content", [])
        parts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "text":
                text = block.get("text", "")
                if text:
                    parts.append(text[:150])
            elif btype == "tool_use":
                name = block.get("name", "?")
                inp = block.get("input", {})
                # Show tool name + key arg
                if name in ("write_file", "edit"):
                    path = inp.get("file_path", inp.get("path", ""))
                    parts.append(f"[tool] {name} → {path}")
                elif name == "run_shell_command":
                    cmd = inp.get("command", "")[:80]
                    parts.append(f"[tool] {name} → {cmd}")
                elif name in ("read_file", "grep_search", "glob"):
                    pattern = inp.get("file_path", inp.get("pattern", inp.get("path", "")))
                    parts.append(f"[tool] {name} → {pattern}")
                else:
                    parts.append(f"[tool] {name}")
        return " | ".join(parts) if parts else None

    if msg_type == "result":
        text = obj.get("result", "")
        duration = obj.get("duration_ms", 0)
        return f"[done] {duration/1000:.1f}s — {text[:100]}" if text else f"[done] {duration/1000:.1f}s"

    if msg_type == "tool_result":
        return None  # Skip tool results, too verbose

    return None


EXECUTION_PROMPT = """Build a complete, self-contained web app/game based on the user request below.

## CRITICAL: Output Directory
You MUST write ALL files to this EXACT directory (use absolute paths):
{sandbox_path}

The main file MUST be: {sandbox_path}/index.html
Do NOT write files anywhere else. Do NOT write to parent directories.

## Requirements
- The entry point MUST be index.html in the directory above
- Follow the technical stack stated in the user request (Three.js / Canvas 2D / DOM — as specified). Do NOT assume a stack the request did not ask for.
- The app must work when index.html is opened in a browser via HTTP
- Make the canvas/app fill the viewport (width: 100vw, height: 100vh, margin: 0)
- Include all necessary logic, controls, and visuals

## CRITICAL: Expose state for automated testing
You MUST expose a live state object for automated evaluation:
```javascript
window.__arena_state = {{ /* the fields the request specifies */ }};
```
Update window.__arena_state every frame (or on every state change) with the exact fields the request lists.
If your implementation uses Three.js, ALSO expose `window.__arena_scene = scene; window.__arena_camera = camera; window.__arena_renderer = renderer;`.

## Code Quality
- No syntax errors; handle window resize; use requestAnimationFrame for any animation loop
- If the app has controls, use standard WASD/arrow keys (and mouse only if the request requires it)

User request: {prompt}

IMPORTANT: Write ALL files to {sandbox_path}/. The main file must be {sandbox_path}/index.html."""

CONTINUE_PROMPT = """The previous attempt had issues. Here is the feedback:

{feedback}

Please fix the issues and ensure:
1. The file {sandbox_path}/index.html exists and is a complete, working HTML file
2. It uses the technical stack the original request specified — do NOT switch stacks
3. It exposes window.__arena_state with the fields the request lists (plus
   window.__arena_scene / __arena_camera / __arena_renderer if, and only if, it uses Three.js)
4. The game/scene works when opened in a browser

Write the fixed file to {sandbox_path}/index.html"""


class _UseDefaultContinueTemplate:
    pass


_DEFAULT_CONTINUE_TEMPLATE = _UseDefaultContinueTemplate()


# Track running process trees and cancellation requested before process startup.
_running_procs: dict[str, OwnedProcessTree] = {}
_cancel_requested: set[str] = set()


async def cancel_run(run_id: str, *, allow_pending: bool = False) -> bool:
    """Request cancellation and terminate the process tree if it has started."""
    tree = _running_procs.get(run_id)
    if tree is None and not allow_pending:
        return False
    _cancel_requested.add(run_id)
    if tree is not None:
        await tree.terminate_tree()
    return True


def is_run_active(run_id: str) -> bool:
    return run_id in _running_procs


def _object_child(parent: dict, key: str, source: str) -> dict:
    value = parent.setdefault(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{source}.{key} must be an object")
    return value


def apply_generation_parameters(
    harness_id: str,
    generation_config: dict | None,
    env: dict[str, str],
    sandbox_path: Path,
) -> None:
    """Apply validated per-run controls through each CLI's supported config channel."""
    if not generation_config:
        return

    max_tokens = generation_config.get("max_tokens")
    temperature = generation_config.get("temperature")
    error = validate_generation_parameters(
        harness_id, max_tokens=max_tokens, temperature=temperature,
    )
    if error:
        raise ValueError(error)
    if max_tokens is None and temperature is None:
        return

    spec = get_harness_spec(harness_id)
    if spec is None:
        raise ValueError(f"Unknown harness: {harness_id}")
    binary = spec.binary
    if binary == "qwen":
        # Qwen Code reads project-local settings from the working tree.  The
        # directory is hidden from generated-file accounting and persists for
        # continuation runs in the same sandbox.
        path = sandbox_path / ".qwen" / "settings.json"
        config = {}
        if path.exists():
            try:
                config = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Cannot merge Qwen settings at {path}: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError(f"Qwen settings at {path} must contain a JSON object")
        model = _object_child(config, "model", "Qwen settings")
        generation = _object_child(model, "generationConfig", "Qwen settings.model")
        sampling = _object_child(generation, "samplingParams", "Qwen settings.model.generationConfig")
        if max_tokens is not None:
            sampling["max_tokens"] = max_tokens
        if temperature is not None:
            sampling["temperature"] = temperature
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return

    if binary == "opencode":
        inline = env.get("OPENCODE_CONFIG_CONTENT", "{}")
        try:
            config = json.loads(inline)
        except ValueError as exc:
            raise ValueError("OPENCODE_CONFIG_CONTENT must contain valid JSON") from exc
        if not isinstance(config, dict):
            raise ValueError("OPENCODE_CONFIG_CONTENT must contain a JSON object")
        if temperature is not None:
            agents = _object_child(config, "agent", "OpenCode config")
            build = _object_child(agents, "build", "OpenCode config.agent")
            build["temperature"] = temperature
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config, separators=(",", ":"))
        if max_tokens is not None:
            env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = str(max_tokens)
        return

    if binary == "kimi":
        if max_tokens is not None:
            env["KIMI_MODEL_MAX_COMPLETION_TOKENS"] = str(max_tokens)
        if temperature is not None:
            env["KIMI_MODEL_TEMPERATURE"] = str(temperature)
        return

    # validate_generation_parameters rejects configured values for every other
    # binary, so reaching this branch would mean the capability table drifted.
    raise ValueError(f"No generation-parameter adapter for binary '{binary}'")


@dataclass(slots=True)
class HarnessInvocation:
    """Fully resolved command passed to the shared subprocess runner."""

    spec: HarnessSpec
    args: list[str]
    cwd: str
    env: dict[str, str]
    stdin_payload: bytes | None


@dataclass(frozen=True, slots=True)
class HarnessCapturePaths:
    invocation_path: Path
    effective_prompt_path: Path
    stdout_path: Path
    stderr_path: Path


def harness_environment() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = (
        f"{Path.home()}/.local/bin:{Path.home()}/.kimi-code/bin:/opt/homebrew/bin:"
        f"/usr/local/bin:/usr/bin:/bin:{env.get('PATH', '')}"
    )
    env["QWEN_CODE_SUPPRESS_YOLO_WARNING"] = "1"
    env.setdefault("QODER_MODEL_STREAM_IDLE_TIMEOUT_MS", "600000")
    return env


def find_qoder_session_file(
    session_id: str,
    workspace: Path,
    projects_root: Path | None = None,
) -> Path | None:
    """Return the sole regular Qoder session file bound to this workspace."""
    try:
        return find_archive_qoder_session_file(
            session_id,
            workspace,
            projects_root,
        )
    except ArchivePackageV3Error:
        return None


def qoder_session_exists(session_id: str, workspace: Path) -> bool:
    return find_qoder_session_file(session_id, workspace) is not None


def build_harness_invocation(
    harness_id: str,
    prompt: str,
    sandbox_path: Path,
    generation_config: dict | None = None,
    *,
    session_id: str | None = None,
    session_mode: Literal["start", "resume"] | None = None,
) -> HarnessInvocation:
    spec = get_harness_spec(harness_id)
    definition = get_harness_definition(harness_id)
    if spec is None or definition is None or definition.evaluation is None:
        raise ValueError(f"Unknown harness: {harness_id}")
    if (session_id is None) != (session_mode is None):
        raise ValueError("session_id and session_mode must be provided together")
    if session_mode not in {None, "start", "resume"}:
        raise ValueError(f"Unknown session mode: {session_mode}")
    if session_id is not None and definition.binary == "qodercli":
        try:
            parsed_session_id = uuid.UUID(session_id)
        except ValueError as exc:
            raise ValueError("QoderCLI session_id must be a UUID") from exc
        if parsed_session_id.version != 4:
            raise ValueError("QoderCLI session_id must be a UUIDv4")

    sandbox_path.mkdir(parents=True, exist_ok=True)
    env = harness_environment()
    apply_generation_parameters(harness_id, generation_config, env, sandbox_path)
    profile = definition.evaluation
    argv = profile.argv
    if session_mode is not None:
        flag = (
            profile.session_start_flag
            if session_mode == "start"
            else profile.session_resume_flag
        )
        if flag is None:
            raise ValueError(
                f"Harness '{harness_id}' does not support session mode '{session_mode}'"
            )
        if argv[-1:] == ("--",):
            argv = (*argv[:-1], flag, session_id, "--")
        else:
            argv = (*argv, flag, session_id)
    resolved = resolve_command(
        binary=definition.binary,
        argv=argv,
        prompt_transport=profile.prompt_transport,
        prompt_flag=profile.prompt_flag,
        cwd_binding=profile.cwd_binding,
        cwd_flag=profile.cwd_flag,
        workspace=sandbox_path,
        prompt=prompt,
        env=env,
    )

    return HarnessInvocation(
        spec=spec,
        args=list(resolved.argv),
        cwd=str(resolved.cwd),
        env=resolved.env,
        stdin_payload=resolved.stdin_payload,
    )


def _append_tail(buffer: bytearray, data: bytes, limit: int) -> None:
    buffer.extend(data)
    if len(buffer) > limit:
        del buffer[:-limit]


_SENSITIVE_ENV_KEY = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|KEY|CREDENTIALS?|AUTH|COOKIE)(?:_|$)",
    re.IGNORECASE,
)


def _capture_reference(path: Path, size: int, sha256: str, complete: bool) -> dict:
    return {
        "path": str(path),
        "size": size,
        "sha256": sha256,
        "complete": complete,
    }


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written == 0:
            raise OSError("short write while capturing harness output")
        view = view[written:]


def _atomic_capture_write(path: Path, payload: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = None
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        _write_all(fd, payload)
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    except Exception:
        if fd is not None:
            os.close(fd)
        temporary.unlink(missing_ok=True)
        raise
    return _capture_reference(
        path, len(payload), hashlib.sha256(payload).hexdigest(), True,
    )


class _CaptureStream:
    def __init__(self, path: Path):
        self.path = path
        self.partial_path = Path(f"{path}.partial")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(
            self.partial_path,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        if hasattr(os, "fchmod"):
            os.fchmod(self._fd, 0o600)
        self._digest = hashlib.sha256()
        self._size = 0
        self._complete = False
        self._write_failed = False

    def write(self, payload: bytes) -> None:
        try:
            _write_all(self._fd, payload)
        except Exception:
            self._write_failed = True
            raise
        self._digest.update(payload)
        self._size += len(payload)

    def finalize(self) -> dict:
        synced = True
        if self._fd is not None:
            try:
                os.fsync(self._fd)
            except OSError:
                synced = False
            finally:
                os.close(self._fd)
                self._fd = None
        if synced and not self._write_failed:
            try:
                os.replace(self.partial_path, self.path)
                os.chmod(self.path, 0o600)
                self._complete = True
            except OSError:
                self._complete = False
        return _capture_reference(
            self.path, self._size, self._digest.hexdigest(), self._complete,
        )


_RUNNABLE_SUFFIXES = {
    ".bin", ".css", ".fbx", ".frag", ".gif", ".glb", ".gltf", ".glsl",
    ".hdr", ".html", ".jpeg", ".jpg", ".js", ".json", ".mjs", ".mp3",
    ".mp4", ".mtl", ".obj", ".ogg", ".otf", ".png", ".svg", ".ttf",
    ".vert", ".wasm", ".wav", ".webm", ".webp", ".woff", ".woff2",
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _workspace_signature(path: Path) -> tuple[tuple[str, str], ...]:
    """Content signature for regular files that can affect the rendered application."""
    rows = []
    skip_dirs = {"node_modules", ".git", "__pycache__", ".venv"}
    for root, dirs, filenames in os.walk(path):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
        for filename in filenames:
            file_path = Path(root) / filename
            if (
                filename.startswith(".")
                or file_path.is_symlink()
                or file_path.suffix.lower() not in _RUNNABLE_SUFFIXES
            ):
                continue
            try:
                if not file_path.is_file():
                    continue
                digest = _file_sha256(file_path)
            except OSError:
                continue
            rows.append((str(file_path.relative_to(path)), digest))
    return tuple(sorted(rows))


async def _run_harness_process(
    invocation: HarnessInvocation,
    sandbox_path: Path,
    *,
    timeout: int | None,
    run_id: str | None,
    on_output: Callable[[str], Awaitable[None]] | None,
    before_signature: tuple[tuple[str, str], ...],
    capture: HarnessCapturePaths | None = None,
    effective_prompt: str | None = None,
) -> dict:
    start = time.monotonic()
    metrics = {
        "tool_calls": 0,
        "stdout_lines": 0,
        "stderr_lines": 0,
        "stdout_bytes": 0,
        "stderr_bytes": 0,
        "stdout_display_truncated_lines": 0,
    }
    effective_timeout = timeout or settings.cli_timeout
    stdout_tail = bytearray()
    stderr_tail = bytearray()
    tree = None
    proc = None
    outcome = "failed"
    error = None
    stdout_capture = None
    stderr_capture = None
    capture_result = {} if capture is not None else None
    reader_tasks: list[asyncio.Task] = []
    process_wait_task = None
    stdin_task = None
    callback_task = None
    output_callback_error: Exception | None = None
    invocation_document: dict | None = None

    async def terminate_and_drain() -> None:
        if tree is None:
            return
        await tree.terminate_tree()
        tasks = [*reader_tasks]
        if stdin_task is not None:
            tasks.append(stdin_task)
        if process_wait_task is not None:
            tasks.append(process_wait_task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if callback_task is not None and not callback_task.done():
            callback_task.cancel()
            await asyncio.gather(callback_task, return_exceptions=True)

    async def finish_cleanup_uninterruptibly() -> None:
        cleanup = asyncio.create_task(terminate_and_drain())
        while True:
            try:
                await asyncio.shield(cleanup)
                return
            except asyncio.CancelledError:
                if cleanup.done():
                    cleanup.result()
                    return

    try:
        if capture is not None:
            stdout_capture = _CaptureStream(capture.stdout_path)
            stderr_capture = _CaptureStream(capture.stderr_path)
            prompt_payload = (effective_prompt or "").encode("utf-8")
            capture_result["effective_prompt"] = _atomic_capture_write(
                capture.effective_prompt_path, prompt_payload,
            )
            stdin_payload = invocation.stdin_payload or b""
            env_keys = sorted(invocation.env)
            invocation_document = {
                "binary": invocation.spec.binary,
                "argv": invocation.args,
                "cwd": invocation.cwd,
                "stdin_bytes": len(stdin_payload),
                "stdin_sha256": hashlib.sha256(stdin_payload).hexdigest(),
                "env_keys": [
                    key for key in env_keys if not _SENSITIVE_ENV_KEY.search(key)
                ],
                "omitted_sensitive_env_keys": [
                    key for key in env_keys if _SENSITIVE_ENV_KEY.search(key)
                ],
                "process_id": None,
                "process_group_id": None,
            }
            capture_result["invocation"] = _atomic_capture_write(
                capture.invocation_path,
                json.dumps(
                    invocation_document,
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8"),
            )

        if run_id and run_id in _cancel_requested:
            raise HarnessCancelled("Cancelled by user")
        tree = await start_owned_process(OwnedProcessSpec(
            binary=invocation.spec.binary,
            argv=tuple(invocation.args),
            cwd=Path(invocation.cwd),
            env=invocation.env,
            stdin=invocation.stdin_payload,
            wall_timeout_seconds=effective_timeout,
            stream_limit=8 * 1024 * 1024,
        ))
        proc = tree.process
        if capture is not None and invocation_document is not None:
            invocation_document["process_id"] = proc.pid
            try:
                process_group_id = (
                    os.getpgid(proc.pid) if hasattr(os, "getpgid") else None
                )
            except OSError:
                process_group_id = None
            invocation_document["process_group_id"] = process_group_id
            capture_result["invocation"] = _atomic_capture_write(
                capture.invocation_path,
                json.dumps(
                    invocation_document,
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8"),
            )
        if run_id:
            _running_procs[run_id] = tree
            if run_id in _cancel_requested:
                raise asyncio.CancelledError

        async def write_stdin() -> None:
            if invocation.stdin_payload is not None:
                proc.stdin.write(invocation.stdin_payload)
                await proc.stdin.drain()
            proc.stdin.close()

        callback_queue = asyncio.Queue(maxsize=1000) if on_output else None

        async def run_output_callbacks() -> None:
            nonlocal output_callback_error
            if callback_queue is None:
                return
            while True:
                display = await callback_queue.get()
                if display is None:
                    return
                if output_callback_error is not None:
                    continue
                try:
                    await asyncio.wait_for(on_output(display), timeout=5)
                except Exception as exc:
                    output_callback_error = exc

        async def emit_stdout_line(line: bytes) -> None:
            nonlocal output_callback_error
            metrics["stdout_lines"] += 1
            decoded = line.decode(errors="replace")
            if any(token in decoded for token in (
                '"tool_use"', '"tool_result"', '"function"', '"type":"tool',
            )):
                metrics["tool_calls"] += 1
            if callback_queue is not None and output_callback_error is None:
                display = _parse_stream_line(decoded)
                if display:
                    try:
                        callback_queue.put_nowait(display)
                    except asyncio.QueueFull:
                        output_callback_error = RuntimeError(
                            "output callback queue exceeded 1000 entries"
                        )

        async def read_stdout() -> None:
            pending = bytearray()
            display_truncated = False
            max_display_line_bytes = 1024 * 1024
            while chunk := await proc.stdout.read(64 * 1024):
                metrics["stdout_bytes"] += len(chunk)
                _append_tail(stdout_tail, chunk, 8_000)
                if stdout_capture is not None:
                    stdout_capture.write(chunk)
                pending.extend(chunk)
                while (newline := pending.find(b"\n")) >= 0:
                    line = bytes(pending[:newline])
                    del pending[:newline + 1]
                    if display_truncated:
                        metrics["stdout_lines"] += 1
                        metrics["stdout_display_truncated_lines"] += 1
                        display_truncated = False
                    else:
                        await emit_stdout_line(line)
                if len(pending) > max_display_line_bytes:
                    pending.clear()
                    display_truncated = True
            if display_truncated:
                metrics["stdout_lines"] += 1
                metrics["stdout_display_truncated_lines"] += 1
            elif pending:
                await emit_stdout_line(bytes(pending))

        async def read_stderr() -> None:
            has_partial_line = False
            while chunk := await proc.stderr.read(64 * 1024):
                metrics["stderr_bytes"] += len(chunk)
                metrics["stderr_lines"] += chunk.count(b"\n")
                if b"\n" in chunk:
                    has_partial_line = not chunk.endswith(b"\n")
                elif chunk:
                    has_partial_line = True
                _append_tail(stderr_tail, chunk, 4_000)
                if stderr_capture is not None:
                    stderr_capture.write(chunk)
            if has_partial_line:
                metrics["stderr_lines"] += 1

        stdin_task = asyncio.create_task(write_stdin())
        callback_task = (
            asyncio.create_task(run_output_callbacks())
            if callback_queue is not None
            else None
        )
        reader_tasks = [
            asyncio.create_task(read_stdout()),
            asyncio.create_task(read_stderr()),
        ]
        process_wait_task = asyncio.create_task(proc.wait())
        await asyncio.wait_for(
            asyncio.shield(process_wait_task),
            timeout=effective_timeout,
        )
        if run_id and run_id in _cancel_requested:
            raise HarnessCancelled("Cancelled by user")
        await asyncio.shield(tree.terminate_tree())
        await asyncio.gather(stdin_task, *reader_tasks)
        if callback_queue is not None and callback_task is not None:
            try:
                await asyncio.wait_for(callback_queue.put(None), timeout=1)
                await asyncio.wait_for(callback_task, timeout=5)
            except asyncio.TimeoutError:
                output_callback_error = RuntimeError(
                    "output callback did not drain within 5 seconds"
                )
                callback_task.cancel()
                await asyncio.gather(callback_task, return_exceptions=True)
        if output_callback_error is not None:
            raise output_callback_error
        if proc.returncode == 0:
            outcome = "completed"
        else:
            error = f"CLI exited with code {proc.returncode}"
    except asyncio.TimeoutError:
        outcome = "timeout"
        error = f"CLI timed out after {effective_timeout}s"
    except HarnessCancelled:
        raise
    except asyncio.CancelledError:
        raise
    except FileNotFoundError:
        outcome = "binary_missing"
        error = f"Binary '{invocation.spec.binary}' not found in PATH. Install it first."
    except Exception as exc:
        outcome = "failed"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            if tree is not None:
                await finish_cleanup_uninterruptibly()
        finally:
            if stdout_capture is not None:
                capture_result["stdout"] = stdout_capture.finalize()
            if stderr_capture is not None:
                capture_result["stderr"] = stderr_capture.finalize()
            if run_id and _running_procs.get(run_id) is tree:
                _running_procs.pop(run_id, None)
            if run_id:
                _cancel_requested.discard(run_id)

    exit_code = proc.returncode if proc is not None else None
    files = _list_files(sandbox_path)
    has_index = (sandbox_path / "index.html").is_file()
    after_signature = await asyncio.to_thread(_workspace_signature, sandbox_path)
    artifact_changed = after_signature != before_signature
    success = outcome == "completed" and has_index
    stderr_text = bytes(stderr_tail).decode(errors="replace")
    if outcome == "completed" and not has_index:
        error = "No index.html generated"
    elif error and stderr_text:
        error = f"{error}. Stderr: {stderr_text[-500:]}"

    result = {
        "success": success,
        "outcome": outcome,
        "exit_code": exit_code,
        "artifact_changed": artifact_changed,
        "error": error,
        "generation_time_ms": int((time.monotonic() - start) * 1000),
        "metrics": metrics,
        "files_created": files,
        "stdout_tail": bytes(stdout_tail).decode(errors="replace")[-2000:],
        "stderr_tail": stderr_text[-1000:],
    }
    if capture_result is not None:
        result["capture"] = capture_result
    return result


async def execute_harness(
    harness_id: str,
    prompt: str,
    sandbox_path: Path,
    timeout: int | None = None,
    run_id: str | None = None,
    on_output: Callable[[str], Awaitable[None]] | None = None,
    generation_config: dict | None = None,
    *,
    session_id: str | None = None,
    session_mode: Literal["start", "resume"] | None = None,
    capture: HarnessCapturePaths | None = None,
) -> dict:
    abs_sandbox = str(sandbox_path.resolve())
    full_prompt = EXECUTION_PROMPT.format(prompt=prompt, sandbox_path=abs_sandbox)
    before_signature = _workspace_signature(sandbox_path)
    invocation = build_harness_invocation(
        harness_id,
        full_prompt,
        sandbox_path,
        generation_config,
        session_id=session_id,
        session_mode=session_mode,
    )
    log.info(f"Starting {harness_id} in {sandbox_path}")
    return await _run_harness_process(
        invocation,
        sandbox_path,
        timeout=timeout,
        run_id=run_id,
        on_output=on_output,
        before_signature=before_signature,
        capture=capture,
        effective_prompt=full_prompt,
    )


async def continue_harness(
    harness_id: str,
    feedback: str,
    sandbox_path: Path,
    timeout: int | None = None,
    run_id: str | None = None,
    on_output: Callable[[str], Awaitable[None]] | None = None,
    generation_config: dict | None = None,
    *,
    session_id: str | None = None,
    session_mode: Literal["start", "resume"] | None = None,
    prompt_template: str | None | _UseDefaultContinueTemplate = _DEFAULT_CONTINUE_TEMPLATE,
    capture: HarnessCapturePaths | None = None,
) -> dict:
    """Send a follow-up prompt to fix issues from a previous run."""
    abs_sandbox = str(sandbox_path.resolve())
    template = (
        CONTINUE_PROMPT
        if isinstance(prompt_template, _UseDefaultContinueTemplate)
        else prompt_template
    )
    full_prompt = feedback if template is None else template.format(
        feedback=feedback,
        prompt=feedback,
        sandbox_path=abs_sandbox,
    )
    before_signature = _workspace_signature(sandbox_path)
    invocation = build_harness_invocation(
        harness_id,
        full_prompt,
        sandbox_path,
        generation_config,
        session_id=session_id,
        session_mode=session_mode,
    )
    log.info(f"Continuing {harness_id} in {sandbox_path}")
    return await _run_harness_process(
        invocation,
        sandbox_path,
        timeout=timeout,
        run_id=run_id,
        on_output=on_output,
        before_signature=before_signature,
        capture=capture,
        effective_prompt=full_prompt,
    )


def _list_files(path: Path) -> list[str]:
    files = []
    skip_dirs = {"node_modules", ".git", "__pycache__", ".venv"}
    for root, dirs, filenames in os.walk(path):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
        for f in filenames:
            if f.startswith("."):
                continue
            rel = os.path.relpath(os.path.join(root, f), path)
            files.append(rel)
            if len(files) >= 50:
                return sorted(files)
    return sorted(files)
