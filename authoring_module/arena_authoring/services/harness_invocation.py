"""Shell-free command resolution shared by evaluator and authoring harnesses."""

from dataclasses import dataclass
from pathlib import Path


PROMPT_TRANSPORTS = {"stdin", "argv_append", "argv_after_flag"}
CWD_BINDINGS = {"workspace", "argument"}


@dataclass(frozen=True, slots=True)
class ResolvedCommand:
    binary: str
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    stdin_payload: bytes | None


def resolve_command(
    *,
    binary: str,
    argv: tuple[str, ...] | list[str],
    prompt_transport: str,
    prompt_flag: str | None,
    cwd_binding: str,
    cwd_flag: str | None,
    workspace: Path,
    prompt: str,
    env: dict[str, str],
) -> ResolvedCommand:
    """Resolve structured metadata without evaluating a shell command."""
    if not binary or prompt_transport not in PROMPT_TRANSPORTS or cwd_binding not in CWD_BINDINGS:
        raise ValueError("invalid harness command profile")
    resolved_workspace = workspace.resolve()
    args = list(argv)
    if not all(isinstance(value, str) for value in args):
        raise ValueError("harness argv must contain strings")

    if cwd_binding == "argument":
        if not cwd_flag:
            raise ValueError("argument cwd binding requires cwd_flag")
        args = [cwd_flag, str(resolved_workspace), *args]
    elif cwd_flag is not None:
        raise ValueError("workspace cwd binding cannot declare cwd_flag")

    stdin_payload = None
    if prompt_transport == "stdin":
        if prompt_flag is not None:
            raise ValueError("stdin prompt transport cannot declare prompt_flag")
        stdin_payload = prompt.encode("utf-8")
    elif prompt_transport == "argv_append":
        if prompt_flag is not None:
            raise ValueError("argv_append cannot declare prompt_flag")
        args.append(prompt)
    else:
        if not prompt_flag or prompt_flag not in args:
            raise ValueError("argv_after_flag requires a present prompt_flag")
        args.insert(args.index(prompt_flag) + 1, prompt)

    return ResolvedCommand(
        binary=binary,
        argv=tuple(args),
        cwd=resolved_workspace,
        env=dict(env),
        stdin_payload=stdin_payload,
    )
