from dataclasses import dataclass
from pathlib import Path

from pydantic_settings import BaseSettings
from arena_runtime.browser import browser_launch_args as _runtime_browser_launch_args


@dataclass(frozen=True, slots=True)
class HarnessSpec:
    id: str
    display_name: str
    binary: str
    args_template: tuple[str, ...]
    stdin_prompt: bool
    cwd_arg: str | None = None
    session_start_flag: str | None = None
    session_resume_flag: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationProfile:
    argv: tuple[str, ...]
    prompt_transport: str
    prompt_flag: str | None = None
    cwd_binding: str = "workspace"
    cwd_flag: str | None = None
    session_start_flag: str | None = None
    session_resume_flag: str | None = None


@dataclass(frozen=True, slots=True)
class HarnessDefinition:
    binary: str
    evaluation: EvaluationProfile


def _preset(
    display_name: str,
    binary: str,
    args: tuple[str, ...],
    *,
    stdin_prompt: bool = False,
    cwd_arg: str | None = None,
    session_start_flag: str | None = None,
    session_resume_flag: str | None = None,
    evaluator_only: bool = False,
    judgment_chars: int | None = None,
    judgment_image_bytes: int | None = None,
) -> dict:
    return {
        "display_name": display_name,
        "binary": binary,
        "args_template": list(args),
        "stdin_prompt": stdin_prompt,
        **({"cwd_arg": cwd_arg} if cwd_arg else {}),
        **({"session_start_flag": session_start_flag} if session_start_flag else {}),
        **({"session_resume_flag": session_resume_flag} if session_resume_flag else {}),
        **({"evaluator_only": True} if evaluator_only else {}),
        **({"judgment_chars": judgment_chars} if judgment_chars is not None else {}),
        **({"judgment_image_bytes": judgment_image_bytes} if judgment_image_bytes is not None else {}),
    }


HARNESS_PRESETS: dict[str, dict] = {
    "qwencli+qwen3.7-plus": _preset("QwenCLI + Qwen3.7+", "qwen", ("-p", "-m", "qwen3.7-plus", "-o", "stream-json"), stdin_prompt=True),
    "qwencli+qwen3-coder-plus": _preset("QwenCLI + Qwen3-Coder+", "qwen", ("-p", "-m", "qwen3-coder-plus", "-o", "stream-json"), stdin_prompt=True),
    "qwencli+qwen3-max": _preset("QwenCLI + Qwen3-Max", "qwen", ("-p", "-m", "qwen3-max", "-o", "stream-json"), stdin_prompt=True),
    "opencode+glm-5.2": _preset("OpenCode + GLM-5.2", "opencode", ("run", "--dangerously-skip-permissions", "-m", "zhipuai-coding-plan/glm-5.2", "--"), cwd_arg="--dir"),
    "opencode+minimax-m3": _preset("OpenCode + MiniMax-M3", "opencode", ("run", "--dangerously-skip-permissions", "-m", "minimax-cn-coding-plan/MiniMax-M3", "--"), cwd_arg="--dir"),
    "opencode+step-3.7-flash": _preset("OpenCode + Step-3.7-Flash", "opencode", ("run", "--dangerously-skip-permissions", "-m", "stepfun/step-3.7-flash", "--"), cwd_arg="--dir"),
    "opencode+mimo-v2.5-pro": _preset("OpenCode + MiMo-V2.5-Pro", "opencode", ("run", "--dangerously-skip-permissions", "-m", "xiaomi-token-plan-cn/mimo-v2.5-pro", "--"), cwd_arg="--dir"),
    "qodercli+qwen3.8-max-preview": _preset(
        "QoderCLI + Qwen3.8-Max-Preview", "qodercli",
        ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.8-Max-Preview", "--"),
        session_start_flag="--session-id", session_resume_flag="-r",
    ),
    "qodercli+qwen3.8-max-1m": _preset(
        "QoderCLI + Qwen3.8-Max (1M)", "qodercli",
        ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.8-Max", "--context-window", "1000000", "--"),
        session_start_flag="--session-id", session_resume_flag="-r",
    ),
    "qodercli+qwen3.7-max": _preset(
        "QoderCLI + Qwen3.7-Max", "qodercli",
        ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.7-Max", "--"),
        session_start_flag="--session-id", session_resume_flag="-r",
    ),
    "qoderclicn+qwen3.8-max-preview": _preset("QoderCLI-CN + Qwen3.8-Max-Preview", "qoderclicn", ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.8-Max-Preview")),
    "qoderclicn+default": _preset("QoderCLI-CN + Default Model", "qoderclicn", ("--print", "--dangerously-skip-permissions")),
    "qoderclicn+qwen3.7-max": _preset("QoderCLI-CN + Qwen3.7-Max", "qoderclicn", ("--print", "--dangerously-skip-permissions", "-m", "Qwen3.7-Max")),
    "codex+gpt-6-astra": _preset("Codex + GPT-6-Astra", "codex", ("exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "-m", "gpt-6-astra")),
    "codex+gpt-5.6-sol": _preset("Codex + GPT-5.6-Sol", "codex", ("exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "-m", "gpt-5.6-sol")),
    "codex+gpt-5.6-terra": _preset("Codex + GPT-5.6-Terra", "codex", ("exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "-m", "gpt-5.6-terra")),
    "codex+gpt-5.5": _preset("Codex + GPT-5.5", "codex", ("exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "-m", "gpt-5.5")),
    "kimi+kimi-k3": _preset("Kimi CLI + K3", "kimi", ("-p",), stdin_prompt=True),
    "deepseek-harness+headless": _preset("DeepSeek Harness + Headless", "dsh", ("--profile", "headless")),
    "grokbuild+grok-4.6": _preset(
        "Grok Build + grok-4.6",
        "grok",
        ("-p", "--always-approve", "--permission-mode", "bypassPermissions", "--disable-web-search", "--no-plan", "-m", "grok-4.6"),
        stdin_prompt=True,
    ),
    # Legacy judge agent only, not evaluator_only and not a generation default. The
    # scene evaluator chain (app/services/scene_harness.py invoke_json) is Codex-only on
    # this commit, so an evaluator-only "claude+opus-5.5" preset would be dead. Add that
    # variant only once a real scene-evaluator chain accepts a Claude binary.
    "claudecode+opus-5.5": _preset(
        "Claude Code + Opus 5.5 (judge agent)",
        "claude",
        ("-p", "--dangerously-skip-permissions", "--model", "claude-opus-5-5",
         "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
         "--disable-slash-commands"),
    ),
}


GENERATION_PARAMETER_SPECS: dict[str, dict[str, dict[str, float | int]]] = {
    binary: {
        "max_tokens": {"min": 1, "max": 1_000_000, "step": 1024},
        "temperature": {"min": 0.0, "max": 2.0, "step": 0.1},
    }
    for binary in ("qwen", "opencode", "kimi")
}


def get_harness_spec(harness_id: str) -> HarnessSpec | None:
    raw = HARNESS_PRESETS.get(harness_id)
    if raw is None:
        return None
    return HarnessSpec(
        id=harness_id,
        display_name=raw["display_name"],
        binary=raw["binary"],
        args_template=tuple(raw["args_template"]),
        stdin_prompt=bool(raw["stdin_prompt"]),
        cwd_arg=raw.get("cwd_arg"),
        session_start_flag=raw.get("session_start_flag"),
        session_resume_flag=raw.get("session_resume_flag"),
    )


def get_harness_definition(harness_id: str) -> HarnessDefinition | None:
    spec = get_harness_spec(harness_id)
    if spec is None:
        return None
    # Derive the flag from the template itself: a binary-name allowlist silently
    # mis-describes any new preset that carries a flag (e.g. Claude Code's -p).
    prompt_flag = "-p" if "-p" in spec.args_template else None
    return HarnessDefinition(
        binary=spec.binary,
        evaluation=EvaluationProfile(
            argv=spec.args_template,
            prompt_transport="argv_after_flag" if prompt_flag else "argv_append",
            prompt_flag=prompt_flag,
            cwd_binding="argument" if spec.cwd_arg else "workspace",
            cwd_flag=spec.cwd_arg,
            session_start_flag=spec.session_start_flag,
            session_resume_flag=spec.session_resume_flag,
        ),
    )


def harness_supports_sessions(harness_id: str) -> bool:
    definition = get_harness_definition(harness_id)
    if definition is None:
        return False
    profile = definition.evaluation
    return bool(profile.session_start_flag and profile.session_resume_flag)


def generation_parameter_specs(harness_id: str) -> dict[str, dict[str, float | int]]:
    harness = get_harness_spec(harness_id)
    return GENERATION_PARAMETER_SPECS.get(harness.binary, {}) if harness else {}


def validate_generation_parameters(
    harness_id: str,
    *,
    max_tokens: int | None,
    temperature: float | None,
) -> str | None:
    specs = generation_parameter_specs(harness_id)
    for name, value in {"max_tokens": max_tokens, "temperature": temperature}.items():
        if value is None:
            continue
        spec = specs.get(name)
        if not spec:
            return f"Harness '{harness_id}' does not support {name}"
        if value < spec["min"] or value > spec["max"]:
            return f"{name} must be between {spec['min']} and {spec['max']}"
    return None


class Settings(BaseSettings):
    sandbox_dir: Path = Path("./sandbox")
    data_dir: Path = Path("./data")
    judge_model: str = "qwen3.7-plus"
    judge_max_steps: int = 15
    judge_timeout: int = 3600
    max_concurrent_runs: int = 3
    cli_timeout: int = 3600
    playwright_headless: bool = True
    playwright_viewport_width: int = 1280
    playwright_viewport_height: int = 720
    playwright_gpu: bool = True
    server_host: str = "127.0.0.1"
    server_port: int = 8400
    api_token: str | None = None
    preview_host: str = "127.0.0.1"
    preview_port: int = 8401
    preview_origin: str | None = None
    control_origin: str | None = None
    preview_server_enabled: bool = True

    # A check whose evidence fails host validation becomes UNKNOWN for that check only,
    # instead of voiding every sibling verdict in the same reply. Protocol violations
    # (a PASS with no post-input evidence) are never isolated.
    isolate_check_failures: bool = True
    # An uncertain shared bridge is executed and labelled instead of withholding every scene.
    # "unsafe" still blocks all scenes.
    downgrade_uncertain_bridge: bool = True

    # Earlier-round task prompts are context for requirement lineage, not evidence for the
    # current contracts, and they are a large identical block in every judgment call.
    drop_judgment_history: bool = True

    # After the general pipeline publishes UNKNOWN cases, route the ones a lean channel can own
    # (unplannable_adapter_route, insufficient_evidence, ...) through that channel and re-aggregate
    # their parents. Off by default: it spends an extra plan call per recoverable atom batch and
    # only replaces a case when the channel actually reaches a PASS/FAIL.
    lean_route_recovery: bool = False
    # Enable an observing agent for visual checks, with one model call per turn.
    lean_visual_agent: bool = False
    # Hard guardrails for per-atom lean recovery passes so large parents cannot run unbounded:
    # cap the number of atoms per channel pass and the wall-clock seconds per atom agent loop.
    lean_max_atoms_per_channel: int = 12
    lean_atom_wall_seconds: int = 300
    # Optional separate harness for lean agent exploration (falls back to progress_harness/harness_id),
    # while independent visual dual-judgment always stays on the formal judge harness.
    lean_explorer_harness: str = ""
    # Opt-in parallel independent repeat judgments in _judge_scene_attempt (1=sequential, >1=concurrent).
    # Off (False) by default to preserve strict sequential determinism unless explicitly enabled.
    parallel_independent_judgments: bool = False
    # Maximum concurrent atom recovery jobs. A value of one runs sequentially.
    lean_atom_concurrency: int = 1
    # Maximum turns per atom.
    lean_atom_turns: int = 20
    # Optional max image width (px) for VLM judge transport downscaling (0=no downscale).
    judge_image_max_width: int = 0
    # Optionally re-encode PNG frames as JPEG for transport.
    # Keep the original bytes and digest as the provenance record.
    judge_image_jpeg_reencode: bool = False
    judge_image_jpeg_quality: int = 85
    # Allow native-only lean channels (which run on the unmodified original game copy with no
    # builder insertions or prepare_js) to recover BLOCKED_ADAPTER:evaluator_error cases withheld
    # by advisory audit. Still requires full dual-judge / host-predicate thresholds.
    lean_recover_blocked_adapter: bool = True
    # Third-slot tie-break arbitration for dual_judge_visual when 2 independent slots split
    # cleanly (1 PASS vs 1 FAIL). Mirrors main pipeline arbitration_repeats=1; 0 disables.
    lean_visual_arbitration_repeats: int = 1
    # When enabled alongside lean_route_recovery, a parent whose atomic cases are ALL classified
    # as pure_visual by presplit skips fixed-plan build/review gambling and routes straight to
    # native observing agent + independent dual visual judgment.
    lean_presplit_direct_visual: bool = False
    # Deterministic zero-LLM fast path: when every atom in a parent satisfies a complete
    # static_source route with zero semantic gap, construct the canonical acquisition_mode="source"
    # plan directly and skip build LLM, review LLM, and browser startup.
    lean_presplit_direct_source: bool = False
    # Enable scripted state and arrival channels during recovery.
    lean_scripted_channels: bool = False
    # Opt-in fast path: when a plan has zero insertions, zero prepare_js, and zero mechanical
    # readonly violations, certify bridge_safety="inert" directly without an extra LLM review call.
    skip_review_for_native_only_plan: bool = False

    model_config = {"env_prefix": "ARENA_"}


def resolve_control_origin() -> str:
    return settings.control_origin or f"http://{settings.preview_host}:{settings.server_port}"


def browser_launch_args() -> list[str]:
    return _runtime_browser_launch_args(settings.playwright_gpu)


settings = Settings()
