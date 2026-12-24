"""Use a local Codex CLI login as the judge for a fixed-evidence run."""
from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from app.services.local_judge_record import codex_usage
from app.services.model_call_retry import BACKOFF_SECONDS, usage_limit_reset_seconds
from app.services.scene_model_process import reap_model_process, start_model_process
from app.services.scoring import detect_infra_failure

TRANSPORT = "codex-cli"
MAX_ANSWER_ATTEMPTS = 3
DEFAULT_MIN_TIMEOUT_SECONDS = 1200
DEFAULT_USAGE_LIMIT_POLL_SECONDS = 600.0
USAGE_LIMIT_MARGIN_SECONDS = 60.0
WAIT_KINDS = {"usage_limit", "quota"}  # a subscription limit resets on its own
TRANSIENT_KINDS = {"rate_limit", "service", "stream_idle"}
FATAL_KINDS = {"auth", "access_denied"}
_EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh")
_STEP_DOWN = {"xhigh": "high", "high": "medium"}

PROMPT_PREAMBLE = (
    "You are called as a stateless JSON function by an evaluation harness. Everything you need "
    "is in this message and its attached images. Do not run shell commands, read files, browse "
    "or use any tool. Reply with exactly one JSON object and nothing else."
)
JSON_REMINDER = (
    "Your previous reply could not be used because it was not exactly one JSON object. "
    "Reply again with only the JSON object."
)
BROWSE_PREAMBLE = (
    "You are called as a JSON function by an evaluation harness. The game's project files are in "
    "your current working directory (read-only); the input lists them. Read the code you need with "
    "read-only shell commands such as rg -n, grep -n, sed -n, nl -ba, head or wc, on files in the "
    "current directory only. Do not try to read anything outside it, browse the web or modify files. "
    "Cite code as file:line with the files' own 1-based line numbers. Reply with exactly one JSON "
    "object and nothing else."
)
TOOL_REMINDER = (
    "Your previous attempt was discarded because it used a tool that is not allowed here "
    "(web search, MCP tools or file edits). Use only read-only shell commands in the current directory."
)
# Items a browsing judge may not produce; its answer is discarded and the call tried again.
FORBIDDEN_ITEM_TYPES = frozenset({"web_search", "mcp_tool_call", "file_change"})
# The OS-enforced permission profile of a browsing call (codex ``[permissions.<name>]``).
BROWSE_PERMISSION_PROFILE = "arena_judge"
BROWSE_FILESYSTEM = '{":minimal"="read", ":project_roots"={"."="read"}, ":tmpdir"="none", ":slash_tmp"="none"}'

CODEX_CONTEXTS = ("lean", "full")
DEFAULT_CODEX_CONTEXT = "lean"
JUDGE_INSTRUCTIONS = (
    "You are a careful, impartial evaluation judge called by an automated harness. "
    "Follow the instructions in the user message exactly.\n"
)
# Codex features and context blocks a judge never uses; each name is validated by the CLI.
LEAN_DISABLED_FEATURES = ("apps", "plugins", "remote_plugin", "multi_agent", "memories", "image_generation",
                          "browser_use", "computer_use", "goals", "tool_suggest", "pets", "hooks")
LEAN_CONFIG = ("include_apps_instructions=false", "include_permissions_instructions=false",
               "include_collaboration_mode_instructions=false", "include_environment_context=false",
               "skills.include_instructions=false", "agents.enabled=false")
# A call without a workspace answers from its message alone: no tools at all.
NO_TOOL_FEATURES = ("shell_tool", "unified_exec", "view_image", "code_mode_host")

Sleeper = Callable[[float], Awaitable[Any]]


class CodexCallError(RuntimeError):
    """A Codex call that could not produce an answer; ``kind`` says why."""

    def __init__(self, kind: str, message: str):
        super().__init__(f"codex {kind}: {message}")
        self.kind = kind


def codex_effort(effort: str | None, cap: str = "xhigh") -> str | None:
    """The reasoning effort Codex is asked for; None leaves the CLI default."""
    value = str(effort or "").strip().lower()
    if not value or value in {"none", "default", "not_applicable"}:
        return None
    if value == "max":
        return cap
    if value in _EFFORT_ORDER and cap in _EFFORT_ORDER and _EFFORT_ORDER.index(value) > _EFFORT_ORDER.index(cap):
        return cap
    return value


def compose_prompt(
    system_prompt: str,
    user_text: str,
    *,
    reminder: bool = False,
    browse: bool = False,
    tool_reminder: bool = False,
) -> str:
    parts = [BROWSE_PREAMBLE if browse else PROMPT_PREAMBLE, "", "# System instructions", "",
             system_prompt or "", "", "# Input", "", user_text or ""]
    notes = ([JSON_REMINDER] if reminder else []) + ([TOOL_REMINDER] if tool_reminder else [])
    if notes:
        parts += ["", "# Note", "", *notes]
    return "\n".join(parts) + "\n"


def codex_command(
    binary: str,
    model: str,
    effort: str | None,
    output: Path,
    images: list[Path],
    *,
    use_user_config: bool = False,
    browse: bool = False,
    instructions_file: Path | None = None,
) -> list[str]:
    """``instructions_file`` set = lean context (see module docstring)."""
    command = [binary, "exec", "--json"]
    if not use_user_config:
        command.append("--ignore-user-config")
    command += ["--ephemeral", "--skip-git-repo-check"]
    if instructions_file is not None:
        command += ["-c", f'model_instructions_file="{Path(instructions_file).resolve()}"']
        for setting in LEAN_CONFIG:
            command += ["-c", setting]
        for feature in LEAN_DISABLED_FEATURES + (() if browse else NO_TOOL_FEATURES):
            command += ["--disable", feature]
    if browse:
        name = BROWSE_PERMISSION_PROFILE
        command += ["-c", f'default_permissions="{name}"', "-c", f"permissions.{name}.filesystem={BROWSE_FILESYSTEM}",
                    "-c", 'approval_policy="never"', "-c", 'web_search="disabled"']
    else:
        command += ["--sandbox", "read-only"]
    command += ["-m", model]
    if effort:
        command += ["-c", f'model_reasoning_effort="{effort}"']
    command += ["--output-last-message", str(output)]
    for image in images:
        command += ["--image", str(Path(image).resolve())]
    command.append("-")
    return command


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _completed_items(raw_events: bytes) -> list[dict[str, Any]]:
    items = []
    for line in raw_events.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        item = event.get("item") if isinstance(event, dict) and event.get("type") == "item.completed" else None
        if isinstance(item, dict):
            items.append(item)
    return items


def command_log(raw_events: bytes) -> list[dict[str, Any]]:
    """The shell commands a call ran, for its record (output is not kept, only whether the OS sandbox refused it)."""
    log = []
    for item in _completed_items(raw_events):
        if item.get("type") != "command_execution":
            continue
        command = item.get("command")
        output = str(item.get("aggregated_output") or "")
        log.append({
            "command": " ".join(map(str, command)) if isinstance(command, list) else str(command or ""),
            "exit_code": item.get("exit_code"),
            "output_chars": len(output),
            "sandbox_denied": "Operation not permitted" in output,
        })
    return log


def _item_types(raw_events: bytes) -> dict[str, int]:
    """How many completed items of each type Codex reported (agent_message, command_execution...)."""
    counts: dict[str, int] = {}
    for line in raw_events.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        item = event.get("item") if isinstance(event, dict) and event.get("type") == "item.completed" else None
        if isinstance(item, dict):
            kind = str(item.get("type") or item.get("item_type") or "unknown")
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def _usage_limit_wait(detail: str, poll_seconds: float) -> float:
    """Sleep until the stated reset when it is sooner than the next poll, else one poll."""
    try:
        reset = usage_limit_reset_seconds(detail)
    except Exception:
        reset = None
    if reset is not None and reset != float("inf") and reset >= 0:
        return max(1.0, min(poll_seconds, reset + USAGE_LIMIT_MARGIN_SECONDS))
    return poll_seconds


def make_codex_llm_caller(
    *,
    model: str,
    binary: str = "codex",
    concurrency: int = 4,
    record_dir: str | Path | None = None,
    min_timeout: int = DEFAULT_MIN_TIMEOUT_SECONDS,
    effort_cap: str = "xhigh",
    use_user_config: bool = False,
    keep_prompts: bool = False,
    usage_limit_poll_seconds: float = DEFAULT_USAGE_LIMIT_POLL_SECONDS,
    sleep: Sleeper | None = None,
    env: dict[str, str] | None = None,
    browse_source: bool = False,
    lean_context: bool = True,
):
    """An ``LLMCallable`` that answers through ``codex exec`` (see module docstring).

    ``browse_source`` marks the caller (``_browses_source``) so Stage 2 hands over the source as a
    ``workspace`` instead of pasting it; calls without a workspace are unchanged.
    """
    semaphore = asyncio.Semaphore(max(1, int(concurrency)))
    record_root = Path(record_dir) if record_dir else Path("codex_calls")
    sequence = itertools.count(1)
    pause = sleep or asyncio.sleep
    instructions_file = record_root / "_judge_instructions.md" if lean_context else None

    def _ensure_instructions() -> None:
        # Written at the first call, not at construction: building a caller (preflight, tests) must
        # not create directories.
        if instructions_file is None:
            return
        if not instructions_file.is_file() or instructions_file.read_text(encoding="utf-8") != JUDGE_INSTRUCTIONS:
            record_root.mkdir(parents=True, exist_ok=True)
            instructions_file.write_text(JUDGE_INSTRUCTIONS, encoding="utf-8")
    stats: dict[str, Any] = {
        "transport": TRANSPORT, "calls": 0, "answers": 0, "errors": 0, "prompt_tokens": 0,
        "cached_input_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
        "wall_seconds": 0.0, "usage_limit_waits": 0, "usage_limit_wait_seconds": 0.0,
        "usage_unavailable": 0, "image_calls": 0, "workspace_calls": 0, "commands": 0,
        "sandbox_denied_commands": 0, "discarded_tool_use": 0,
    }

    async def _invoke(
        prompt: str, images: list[Path], effort: str | None, timeout: int,
        workspace: dict[str, Path] | None = None,
    ) -> dict[str, Any]:
        """One process; returns what happened, never raises for model or process failures."""
        call_dir = record_root / time.strftime("%Y%m%d") / f"{next(sequence):06d}-{uuid.uuid4().hex[:8]}"
        call_dir.mkdir(parents=True, exist_ok=True)
        output = call_dir / "answer.txt"
        prompt_bytes = prompt.encode("utf-8")
        request = {
            "transport": TRANSPORT, "model": model, "reasoning_effort": effort, "timeout_seconds": timeout,
            "prompt_sha256": _sha256(prompt_bytes), "prompt_bytes": len(prompt_bytes),
            "images": [{"path": str(p), "sha256": _sha256(Path(p).read_bytes())} for p in images],
            "ignored_parameters": ["temperature", "max_tokens", "response_format"],
            "source_access": "workspace" if workspace else "in_prompt",
            "codex_context": "lean" if lean_context else "full",
            "workspace_files": [{"path": rel, "sha256": _sha256(Path(src).read_bytes())}
                                for rel, src in sorted((workspace or {}).items())],
        }
        (call_dir / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
        if keep_prompts:
            (call_dir / "prompt.txt").write_bytes(prompt_bytes)
        _ensure_instructions()
        command = codex_command(binary, model, effort, output.resolve(), images,
                                use_user_config=use_user_config, browse=bool(workspace),
                                instructions_file=instructions_file)
        events_path, stderr_path = call_dir / "events.jsonl", call_dir / "stderr.log"
        started = time.monotonic()
        status, returncode, cleanup = "completed", None, None
        # Outside any repository. A browsing call's directory must not sit in a temp folder: the profile
        # denies those, and Codex lists the denied paths to the model, which then avoids its own files.
        if workspace:
            (record_root / "_workspaces").mkdir(parents=True, exist_ok=True)
        work = tempfile.mkdtemp(prefix="codex-judge-", dir=record_root / "_workspaces" if workspace else None)
        try:
            root = Path(work).resolve()
            for rel, src in (workspace or {}).items():
                target = (root / rel).resolve()
                if not target.is_relative_to(root) or target == root:
                    raise CodexCallError("workspace", f"workspace path escapes the call directory: {rel}")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
            with events_path.open("wb") as events, stderr_path.open("wb") as stderr:
                try:
                    tree = await start_model_process(
                        *command, cwd=work, stdin=asyncio.subprocess.PIPE,
                        stdout=events, stderr=stderr, env=env,
                    )
                except FileNotFoundError as error:
                    raise CodexCallError("binary_missing", f"{binary}: {error}") from error
                try:
                    await asyncio.wait_for(tree.process.communicate(prompt_bytes), timeout)
                    returncode = tree.process.returncode
                except asyncio.TimeoutError:
                    status = "timeout"
                finally:
                    cleanup = await reap_model_process(tree)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        duration = time.monotonic() - started
        raw_events = events_path.read_bytes()
        tail = (raw_events[-6000:] + b"\n" + stderr_path.read_bytes()[-6000:]).decode("utf-8", errors="replace")
        answer = output.read_text(encoding="utf-8-sig", errors="replace") if output.is_file() else None
        usage = codex_usage(raw_events)
        if status == "completed" and (returncode or answer is None):
            status = "failed"
        infra = detect_infra_failure(tail) if status != "completed" else None
        items = _completed_items(raw_events)
        result = {
            "status": status, "returncode": returncode, "duration_seconds": round(duration, 3),
            "item_types": _item_types(raw_events),
            "commands": command_log(raw_events),
            "forbidden_items": sorted({str(i.get("type")) for i in items if i.get("type") in FORBIDDEN_ITEM_TYPES}),
            "usage": usage.get("usage"), "usage_source": usage.get("usage_source"),
            "usage_issues": usage.get("usage_issues"), "infra": list(infra) if infra else None,
            "process_cleanup": cleanup,
        }
        (call_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return {**result, "answer": answer, "tail": tail, "call_dir": call_dir}

    def _count(outcome: dict[str, Any], images: list[Path], workspace: dict[str, Path] | None) -> None:
        stats["calls"] += 1
        stats["image_calls"] += 1 if images else 0
        stats["workspace_calls"] += 1 if workspace else 0
        stats["commands"] += len(outcome["commands"])
        stats["sandbox_denied_commands"] += sum(1 for c in outcome["commands"] if c["sandbox_denied"])
        stats["wall_seconds"] += outcome["duration_seconds"]
        usage = outcome.get("usage")
        if not usage:
            stats["usage_unavailable"] += 1
            return
        for key in ("prompt_tokens", "cached_input_tokens", "completion_tokens", "reasoning_tokens"):
            stats[key] += int(usage.get(key) or 0)

    async def _call(
        system_prompt: str,
        user_text: str,
        images: list[Path] | None = None,
        effort: str = "high",
        timeout: int = 420,
        max_tokens: int = 16384,
        allow_effort_fallback: bool = False,
        workspace: dict[str, Path] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from app.services.lean_assertion.cartographer import _extract_json

        pictures = [Path(p) for p in (images or [])]
        workspace = {str(rel): Path(src) for rel, src in (workspace or {}).items()} or None
        current = codex_effort(effort, effort_cap)
        limit = max(int(timeout or 0), int(min_timeout))
        answer_attempts, transient_retries, reminder, tool_reminder = 0, 0, False, False
        last = "no attempt"
        while True:
            prompt = compose_prompt(system_prompt, user_text, reminder=reminder,
                                    browse=bool(workspace), tool_reminder=tool_reminder)
            async with semaphore:
                outcome = await _invoke(prompt, pictures, current, limit, workspace)
            _count(outcome, pictures, workspace)
            infra = outcome["infra"]
            kind = infra[0] if infra else None
            if outcome["status"] == "completed" and outcome["forbidden_items"]:
                stats["discarded_tool_use"] += 1
                last = f"used forbidden tools {outcome['forbidden_items']}; see {outcome['call_dir']}"
                tool_reminder = True
            elif outcome["status"] == "completed":
                try:
                    parsed = _extract_json(outcome["answer"] or "")
                except Exception as error:
                    last = f"unparseable answer ({error}); see {outcome['call_dir']}"
                    reminder = True
                else:
                    stats["answers"] += 1
                    usage = dict(outcome.get("usage") or {})
                    usage["completion_tokens_details"] = {"reasoning_tokens": usage.get("reasoning_tokens", 0)}
                    usage.update(transport=TRANSPORT, model=model, reasoning_effort=current,
                                 duration_seconds=outcome["duration_seconds"], call_dir=str(outcome["call_dir"]),
                                 source_access="workspace" if workspace else "in_prompt",
                                 commands=len(outcome["commands"]))
                    return parsed, usage
            elif kind in WAIT_KINDS:
                wait = _usage_limit_wait(infra[1], usage_limit_poll_seconds)
                stats["usage_limit_waits"] += 1
                stats["usage_limit_wait_seconds"] += wait
                print(f"[CODEX-USAGE-LIMIT] {infra[1][:160]}; trying again in {wait:.0f}s (not counted)", flush=True)
                await pause(wait)
                continue
            elif kind in FATAL_KINDS:
                stats["errors"] += 1
                raise CodexCallError(kind, f"{infra[1]} (see {outcome['call_dir']})")
            elif kind in TRANSIENT_KINDS and transient_retries < len(BACKOFF_SECONDS):
                wait = float(BACKOFF_SECONDS[transient_retries])
                transient_retries += 1
                print(f"[CODEX-TRANSIENT] {kind}: {infra[1][:160]}; retry in {wait:.0f}s", flush=True)
                await pause(wait)
                continue
            else:
                last = f"{outcome['status']} (exit {outcome['returncode']}); see {outcome['call_dir']}"
                if outcome["status"] == "timeout" and allow_effort_fallback and current in _STEP_DOWN:
                    current = _STEP_DOWN[current]
            stats["errors"] += 1
            answer_attempts += 1
            print(f"[CODEX-ERR] attempt={answer_attempts}/{MAX_ANSWER_ATTEMPTS} {last}", flush=True)
            if answer_attempts >= MAX_ANSWER_ATTEMPTS:
                raise CodexCallError("no_answer", last)
            await pause(2.0 * answer_attempts)

    _call._browses_source = bool(browse_source)  # type: ignore[attr-defined]
    _call._codex_context = "lean" if lean_context else "full"  # type: ignore[attr-defined]
    _call._judge_model = model  # type: ignore[attr-defined]
    _call._judge_transport = TRANSPORT  # type: ignore[attr-defined]
    _call._stats = stats  # type: ignore[attr-defined]
    return _call


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


CODEX_SOURCES = ("paste", "browse")
DEFAULT_CODEX_SOURCE = "browse"


def codex_context(value: str | None) -> str:
    context = str(value or "").strip().lower() or DEFAULT_CODEX_CONTEXT
    if context not in CODEX_CONTEXTS:
        raise ValueError(f"Codex context must be one of {CODEX_CONTEXTS}, got {value!r}")
    return context


def codex_source(value: str | None) -> str:
    source = str(value or "").strip().lower() or DEFAULT_CODEX_SOURCE
    if source not in CODEX_SOURCES:
        raise ValueError(f"Codex source access must be one of {CODEX_SOURCES}, got {value!r}")
    return source


def channel_transport(env: dict[str, str], channel: str) -> str:
    value = str(env.get(f"{channel}_TRANSPORT", "")).strip().lower()
    return TRANSPORT if value in {"codex", "codex-cli", "codex_cli"} else "openai"


def codex_login_problem(binary: str = "codex", timeout: float = 30.0) -> str | None:
    """None when ``codex login status`` reports a login; else what is wrong. Spends no quota."""
    import subprocess

    try:
        done = subprocess.run([binary, "login", "status"], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:
        return f"{type(error).__name__}: {error}"
    text = (done.stdout + done.stderr).strip()
    if done.returncode == 0 and "logged in" in text.lower() and "not logged in" not in text.lower():
        return None
    return f"Check your Codex CLI login (status exited {done.returncode})."


JUDGE_MARKER = "judge_transport.json"
_RESULT_DIRS = ("stage1_route_a_v5", "stage2_hybrid_v2", "stage1_rejudge", "stage2_rejudge")


class JudgeMixError(RuntimeError):
    """A run would put Codex and API judgements together."""


def judge_identity_of(pairs: list[tuple[str, str]], source: str | None = None,
                      context: str | None = None) -> dict[str, str]:
    """The judge of a run from its channels' (transport, model); refuses a mix.

    A Codex judge also records how Stage 2 shows it the source (``paste`` or ``browse``): the two
    are different judges and keep their results apart.
    """
    transports = {transport for transport, _ in pairs}
    if len(transports) > 1:
        raise JudgeMixError(
            "Codex (codex-cli) and API channels cannot judge the same run: enable only one kind "
            "(Codex runs use their own channels file and output directory).")
    transport = transports.pop() if transports else "openai"
    identity = {"transport": transport}
    if transport == TRANSPORT:
        models = {model.strip() for _, model in pairs}
        if len(models) != 1 or "" in models:
            raise JudgeMixError(f"All Codex channels of one run must name the same CHn_MODEL, got {sorted(models)}.")
        identity["judge_model"] = models.pop()
        identity["codex_source"] = codex_source(source)
        identity["codex_context"] = codex_context(context)
    return identity


def root_judge(root: str | Path) -> dict[str, Any] | None:
    marker = Path(root) / JUDGE_MARKER
    if not marker.is_file():
        return None
    return json.loads(marker.read_text(encoding="utf-8"))


def _holds_results(root: Path) -> bool:
    if not root.is_dir():
        return False
    return any((sub / name).is_dir() for sub in root.iterdir() if sub.is_dir() for name in _RESULT_DIRS)


def bind_output_root(root: str | Path, identity: dict[str, str]) -> None:
    """Refuse to write one transport's judgements where the other's are kept.

    A Codex run needs a root marked for the same Codex judge, or one with no results yet
    (which it then marks). An API run refuses a root marked for Codex.
    """
    root = Path(root)
    marked = root_judge(root)
    if identity["transport"] == TRANSPORT:
        if marked is None:
            if _holds_results(root):
                raise JudgeMixError(
                    f"{root} already holds API judge results. Codex judgements go to their own "
                    "directory. Choose a fresh --judge-tag.")
            root.mkdir(parents=True, exist_ok=True)
            (root / JUDGE_MARKER).write_text(json.dumps(
                {**identity, "codex_source": identity.get("codex_source", DEFAULT_CODEX_SOURCE),
                 "codex_context": identity.get("codex_context", DEFAULT_CODEX_CONTEXT),
                 "marked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2), encoding="utf-8")
        elif (marked.get("transport") != TRANSPORT or marked.get("judge_model") != identity["judge_model"]
              # a marker from before source access was recorded is a paste judge
              or marked.get("codex_source", "paste") != identity.get("codex_source", DEFAULT_CODEX_SOURCE)
              # likewise a marker from before the lean context is a full-context judge
              or marked.get("codex_context", "full") != identity.get("codex_context", DEFAULT_CODEX_CONTEXT)):
            raise JudgeMixError(f"{root} belongs to judge {marked}; this run is {identity}.")
    elif marked is not None and marked.get("transport") == TRANSPORT:
        raise JudgeMixError(
            f"{root} holds Codex judge results ({marked.get('judge_model')}); API runs must use their own directory.")
