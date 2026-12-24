"""Registered authoring-adapter lookup and bounded version probes."""

import asyncio
from dataclasses import dataclass, replace
import hashlib
import inspect
import json
import os
import re
import secrets
import shutil
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from arena_authoring.config import (
    AUTHORING_ADAPTER_SPECS,
    AUTHORING_EXECUTION_MODES,
    AuthoringAdapterSpec,
    load_authoring_adapter_specs,
    settings,
)
from arena_authoring.services.harness_invocation import CWD_BINDINGS, PROMPT_TRANSPORTS

from arena_authoring.services import acp_provider, cursor_cloud
from arena_authoring.services.owned_process import (
    OwnedProcessSpec,
    OwnedProcessTree,
    start_owned_process,
)


@dataclass(frozen=True, slots=True)
class AuthoringAdapterProbe:
    available: bool
    version: str | None = None
    reason: str | None = None


ISOLATION_CONTROLS = (
    "filesystem",
    "process_tree_termination",
    "cpu",
    "memory",
    "output",
    "network",
)
# ``kimi --version`` alone takes ~2s; during a parallel adapters refresh
# several such CLIs contend for CPU, and a 3s cap produced spurious
# version_probe_timeout.  Keep discovery bounded but above startup jitter.
PROBE_TIMEOUT_SECONDS = 10
# ``zcode.cjs version`` starts the full ZCode runtime on macOS.  A cold start
# can exceed ten seconds while several authoring sessions are active, so keep
# the probe bound above normal startup jitter without making discovery unbounded.
ZCODE_PROBE_TIMEOUT_SECONDS = 30
PROBE_OUTPUT_BYTES = 8 * 1024
PROBE_TREE_REAP_SECONDS = 1
CURSOR_MODEL_OUTPUT_BYTES = 64 * 1024
CURSOR_MODEL_TIMEOUT_SECONDS = 10
CURSOR_MODEL_CACHE_SECONDS = 30.0
ZCODE_STATUS_CACHE_SECONDS = 30.0
CURSOR_MODEL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,112}")
MODEL_VALUE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,199}")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

_cursor_model_specs: tuple[AuthoringAdapterSpec, ...] = ()
_cursor_model_cache_expires = 0.0
_cursor_model_cache_key = None
_dynamic_model_specs: dict[str, tuple[AuthoringAdapterSpec, ...]] = {}
_model_catalog_cache_expires = 0.0
_model_catalog_cache_key = None
_model_catalog_lock = asyncio.Lock()
_zcode_status_cache: dict[tuple[object, ...], tuple[float, object]] = {}
_zcode_status_locks: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}
MODEL_CATALOG_REPLACES_PRESETS = {
    "qwencli", "opencode", "qodercli", "qoderclicn", "codex", "opencode-acp",
}


@dataclass(frozen=True, slots=True)
class IsolationCapabilityReport:
    """Current runtime-owned evidence for custom adapter confinement."""

    reporter_id: str
    policy_id: str
    observed_at: datetime
    expires_at: datetime
    filesystem: str
    process_tree_termination: str
    cpu: str
    memory: str
    output: str
    network: str


@dataclass(frozen=True, slots=True)
class AuthoringAdapterAvailability:
    spec: AuthoringAdapterSpec
    available: bool
    eligible: bool
    version: str | None
    reason: str | None
    isolation_report: IsolationCapabilityReport | None = None


def _default_isolation_report(spec: AuthoringAdapterSpec) -> IsolationCapabilityReport | None:
    """This host has no confinement integration, so custom adapters fail closed."""
    return None


def _codex_config_override() -> tuple[str | None, str | None]:
    config_path = Path.home() / ".codex" / "config.toml"
    try:
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None, None
    if not isinstance(config, dict):
        return None, None

    provider_id = config.get("model_provider")
    providers = config.get("model_providers")
    provider = providers.get(provider_id) if isinstance(providers, dict) and isinstance(provider_id, str) else None
    if not isinstance(provider, dict):
        return None, None

    provider_config = {
        key: provider[key]
        for key in (
            "name",
            "base_url",
            "wire_api",
            "requires_openai_auth",
            "http_headers",
            "env_http_headers",
            "env_key",
            "query_params",
        )
        if key in provider
    }
    if not isinstance(provider_config.get("base_url"), str) or not provider_config["base_url"]:
        return None, None

    override = {
        key: config[key]
        for key in (
            "model",
            "model_provider",
            "model_reasoning_effort",
            "service_tier",
            "disable_response_storage",
            "approval_policy",
            "sandbox_mode",
        )
        if key in config
    }
    override["model_provider"] = provider_id
    override["model_providers"] = {provider_id: provider_config}
    return json.dumps(override, ensure_ascii=False, separators=(",", ":")), provider_id


def isolated_codex_environment(adapter_id: object, env: dict[str, str]) -> dict[str, str]:
    """Give codex-family harness launches a plugin-free CODEX_HOME.

    Codex loads interactive operator plugins (for example brainstorming skills
    whose workflow waits for user approval) from its home directory. An
    unattended arena turn must not follow those workflows, so evaluation
    launches point CODEX_HOME at a sandbox home that carries only the shared
    login credential. Operator-facing version probes keep the real home.
    """
    if not (isinstance(adapter_id, str) and adapter_id.startswith("codex")):
        return env
    # Absolute on purpose: the child runs with its own workspace cwd, so a
    # relative CODEX_HOME would resolve against the workspace and fail.
    home = (settings.sandbox_dir / "codex-home").resolve()
    credential = Path.home() / ".codex" / "auth.json"
    link = home / "auth.json"
    config_override, provider_id = _codex_config_override()
    try:
        home.mkdir(parents=True, exist_ok=True)
        if credential.is_file():
            try:
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(credential)
            except OSError:
                # Windows without symlink privilege cannot link the credential.
                # Fall back to copying it; a copy can go stale after a token
                # refresh, so re-copy on every launch when the bytes differ.
                if not link.is_file() or link.read_bytes() != credential.read_bytes():
                    shutil.copy2(credential, link)
    except OSError:
        return env
    isolated = {**env, "CODEX_HOME": str(home)}
    if config_override is not None:
        isolated["CODEX_CONFIG"] = config_override
    if provider_id is not None and "MODEL_PROVIDER" not in isolated:
        isolated["MODEL_PROVIDER"] = provider_id
    return isolated


def registered_authoring_adapters() -> tuple[AuthoringAdapterSpec, ...]:
    configured = (*AUTHORING_ADAPTER_SPECS, *load_authoring_adapter_specs(settings.authoring_adapter_config))
    dynamic = dict(_dynamic_model_specs)
    if _cursor_model_specs:
        dynamic["cursor"] = _cursor_model_specs
    last_family_index = {
        spec.id.split("+", 1)[0]: index for index, spec in enumerate(configured)
    }
    specs_list: list[AuthoringAdapterSpec] = []
    for index, spec in enumerate(configured):
        family = spec.id.split("+", 1)[0]
        dynamic_ids = {item.id for item in dynamic.get(family, ())}
        replace_presets = family in MODEL_CATALOG_REPLACES_PRESETS and bool(dynamic_ids)
        if not replace_presets or spec.id in dynamic_ids:
            specs_list.append(spec)
        if last_family_index[family] == index:
            specs_list.extend(item for item in dynamic.get(family, ()) if item.id not in {existing.id for existing in specs_list})
    specs = tuple(specs_list)
    ids = [spec.id for spec in specs]
    if not ids or any(not adapter_id.strip() for adapter_id in ids):
        if not ids:
            return specs
        raise ValueError("authoring adapter ID must be non-empty")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate authoring adapter ID")
    for spec in specs:
        if spec.kind not in {"built_in", "custom", "local_trusted", "remote_api"}:
            raise ValueError("invalid authoring adapter kind")
        if spec.execution_mode not in AUTHORING_EXECUTION_MODES:
            raise ValueError("invalid authoring adapter execution mode")
        if (spec.kind == "remote_api") != (spec.execution_mode == "cursor_cloud"):
            raise ValueError("remote authoring adapter metadata is inconsistent")
        if not all(isinstance(value, tuple) for value in (spec.argv, spec.version_probe_argv, spec.environment_allowlist)):
            raise ValueError("authoring adapter vectors must be tuples")
        if not spec.binary or not spec.environment_policy_id:
            raise ValueError("authoring adapter metadata is incomplete")
        if spec.prompt_transport not in PROMPT_TRANSPORTS or spec.cwd_binding not in CWD_BINDINGS:
            raise ValueError("invalid authoring adapter command strategy")
        if (spec.prompt_transport == "argv_after_flag") != bool(spec.prompt_flag):
            raise ValueError("authoring prompt strategy does not match prompt_flag")
        if (spec.cwd_binding == "argument") != bool(spec.cwd_flag):
            raise ValueError("authoring cwd strategy does not match cwd_flag")
    return specs


def dynamic_authoring_adapter_ids() -> set[str]:
    configured_ids = {
        spec.id for spec in (*AUTHORING_ADAPTER_SPECS, *load_authoring_adapter_specs(settings.authoring_adapter_config))
    }
    return {
        spec.id for specs in _dynamic_model_specs.values() for spec in specs
        if spec.id not in configured_ids
    } | {spec.id for spec in _cursor_model_specs if spec.id not in configured_ids}


def _cursor_specs_from_output(base: AuthoringAdapterSpec, output: bytes) -> tuple[AuthoringAdapterSpec, ...]:
    """Convert Cursor's authenticated model list into bounded server-owned adapter specs."""
    text = ANSI_ESCAPE_RE.sub("", output.decode("utf-8", errors="replace"))
    models: list[AuthoringAdapterSpec] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if " - " not in line:
            continue
        model_id, label = (part.strip() for part in line.split(" - ", 1))
        if model_id == "auto" or model_id in seen or not CURSOR_MODEL_ID_RE.fullmatch(model_id):
            continue
        if not label or len(label) > 200 or any(ord(character) < 32 for character in label):
            continue
        seen.add(model_id)
        model_profile = (
            {"acp_model_id": model_id}
            if base.execution_mode == "acp_process"
            else {"argv": (*base.argv, "--model", model_id)}
        )
        models.append(replace(
            base,
            id=f"cursor+{model_id}",
            display_name=f"Cursor CLI + {label}",
            selected_model_id=model_id,
            **model_profile,
        ))
        if len(models) == 256:
            break
    return tuple(models)


async def refresh_cursor_model_specs(*, force_refresh: bool = False) -> tuple[AuthoringAdapterSpec, ...]:
    """Refresh the models exposed by the logged-in Cursor CLI without invoking a shell."""
    global _cursor_model_specs, _cursor_model_cache_expires, _cursor_model_cache_key
    base = next((spec for spec in (*AUTHORING_ADAPTER_SPECS, *load_authoring_adapter_specs(settings.authoring_adapter_config)) if spec.id == "cursor+default"), None)
    if base is None:
        _cursor_model_specs = ()
        _cursor_model_cache_expires = 0.0
        _cursor_model_cache_key = None
        return ()
    cache_key = (base, id(_start_owned_probe))
    now = time.monotonic()
    if not force_refresh and _cursor_model_cache_key == cache_key and _cursor_model_cache_expires > now:
        return _cursor_model_specs

    probe_directory = _probe_directory()
    if probe_directory is None:
        return _cursor_model_specs
    tree = None
    discovered: tuple[AuthoringAdapterSpec, ...] = ()
    try:
        env = {name: os.environ[name] for name in base.environment_allowlist if name in os.environ}
        model_probe = replace(base, version_probe_argv=("models",))
        tree = await _start_owned_probe(model_probe, cwd=probe_directory, env=env)
        collected = await _collect_probe_output(
            tree,
            timeout_seconds=CURSOR_MODEL_TIMEOUT_SECONDS,
            output_limit=CURSOR_MODEL_OUTPUT_BYTES,
        )
        if collected is not None:
            stdout, _stderr, returncode = collected
            if returncode == 0:
                discovered = _cursor_specs_from_output(base, stdout)
    except asyncio.CancelledError:
        raise
    except Exception:
        discovered = ()
    finally:
        if tree is not None:
            try:
                await asyncio.shield(tree.terminate_and_reap())
            except (OSError, asyncio.TimeoutError):
                pass
        shutil.rmtree(probe_directory, ignore_errors=True)

    _cursor_model_specs = discovered
    _cursor_model_cache_key = cache_key
    _cursor_model_cache_expires = time.monotonic() + CURSOR_MODEL_CACHE_SECONDS
    return discovered


def _model_adapter_id(family: str, model_id: str) -> str:
    candidate = f"{family}+{model_id}"
    if len(candidate) <= 120 and CURSOR_MODEL_ID_RE.fullmatch(model_id):
        return candidate
    digest = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:16]
    return f"{family}+model-{digest}"


def _valid_model_choice(model_id: object, label: object) -> tuple[str, str] | None:
    if (
        not isinstance(model_id, str) or not MODEL_VALUE_RE.fullmatch(model_id)
        or not isinstance(label, str) or not label or len(label) > 200
        or any(ord(character) < 32 for character in label)
    ):
        return None
    return model_id, label


def _argv_with_model(base: AuthoringAdapterSpec, model_id: str) -> tuple[str, ...]:
    family = base.id.split("+", 1)[0]
    flag = "--model" if family == "geminicli" else "-m"
    argv = list(base.argv)
    for known_flag in ("-m", "--model"):
        if known_flag in argv:
            index = argv.index(known_flag)
            if index + 1 < len(argv):
                argv[index:index + 2] = [flag, model_id]
                return tuple(argv)
    if base.prompt_flag and base.prompt_flag in argv:
        index = argv.index(base.prompt_flag)
        argv[index:index] = [flag, model_id]
    elif "--" in argv:
        index = argv.index("--")
        argv[index:index] = [flag, model_id]
    else:
        argv.extend((flag, model_id))
    return tuple(argv)


def _direct_specs_from_choices(
    base: AuthoringAdapterSpec,
    choices: tuple[tuple[str, str], ...],
) -> tuple[AuthoringAdapterSpec, ...]:
    family = base.id.split("+", 1)[0]
    harness = base.display_name.split(" + ", 1)[0]
    specs: list[AuthoringAdapterSpec] = []
    seen: set[str] = set()
    for raw_model_id, raw_label in choices:
        choice = _valid_model_choice(raw_model_id, raw_label)
        if choice is None or choice[0] in seen:
            continue
        model_id, label = choice
        seen.add(model_id)
        specs.append(replace(
            base,
            id=_model_adapter_id(family, model_id),
            display_name=f"{harness} + {label}",
            argv=_argv_with_model(base, model_id),
            selected_model_id=model_id,
        ))
        if len(specs) == 256:
            break
    return tuple(specs)


def _acp_specs_from_choices(
    base: AuthoringAdapterSpec,
    choices: tuple[tuple[str, str], ...],
) -> tuple[AuthoringAdapterSpec, ...]:
    family = base.id.split("+", 1)[0]
    harness = base.display_name.split(" + ", 1)[0]
    specs: list[AuthoringAdapterSpec] = []
    seen: set[str] = set()
    for raw_model_id, raw_label in choices:
        choice = _valid_model_choice(raw_model_id, raw_label)
        if choice is None or choice[0] in seen:
            continue
        model_id, label = choice
        seen.add(model_id)
        specs.append(replace(
            base,
            id=_model_adapter_id(family, model_id),
            display_name=f"{harness} + {label}",
            acp_model_id=model_id,
            selected_model_id=model_id,
        ))
        if len(specs) == 256:
            break
    return tuple(specs)


def _model_specs_from_choices(
    base: AuthoringAdapterSpec,
    choices: tuple[tuple[str, str], ...],
) -> tuple[AuthoringAdapterSpec, ...]:
    if base.execution_mode == "acp_process":
        return _acp_specs_from_choices(base, choices)
    return _direct_specs_from_choices(base, choices)


async def _run_catalog_command(base: AuthoringAdapterSpec, argv: tuple[str, ...]) -> bytes:
    probe_directory = _probe_directory()
    if probe_directory is None:
        return b""
    tree = None
    try:
        env = {name: os.environ[name] for name in base.environment_allowlist if name in os.environ}
        tree = await _start_owned_probe(replace(base, version_probe_argv=argv), cwd=probe_directory, env=env)
        collected = await _collect_probe_output(
            tree,
            timeout_seconds=CURSOR_MODEL_TIMEOUT_SECONDS,
            output_limit=CURSOR_MODEL_OUTPUT_BYTES,
        )
        if collected is None or collected[2] != 0:
            return b""
        return collected[0]
    finally:
        if tree is not None:
            try:
                await asyncio.shield(tree.terminate_and_reap())
            except (OSError, asyncio.TimeoutError):
                pass
        shutil.rmtree(probe_directory, ignore_errors=True)


def _opencode_choices(output: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(output, bytes):
        return ()
    text = ANSI_ESCAPE_RE.sub("", output.decode("utf-8", errors="replace"))
    choices: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        model_id = raw_line.strip()
        if "/" not in model_id or model_id in seen or not MODEL_VALUE_RE.fullmatch(model_id):
            continue
        seen.add(model_id)
        choices.append((model_id, model_id))
        if len(choices) == 256:
            break
    return tuple(choices)


def _qoder_choices(output: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(output, bytes):
        return ()
    text = ANSI_ESCAPE_RE.sub("", output.decode("utf-8", errors="replace"))
    choices: list[tuple[str, str]] = []
    seen: set[str] = set()
    ignored = {"available", "model", "models", "name", "id", "current"}
    for raw_line in text.splitlines():
        line = raw_line.strip().strip("|│*•- ")
        if not line:
            continue
        columns = [part.strip() for part in re.split(r"\s*[|│\t]\s*|\s+-\s+", line) if part.strip()]
        first = columns[0].split(maxsplit=1)[0] if columns else ""
        if first.lower().rstrip(":") in ignored or first in seen or not MODEL_VALUE_RE.fullmatch(first):
            continue
        seen.add(first)
        choices.append((first, columns[0] if len(columns[0]) <= 200 else first))
        if len(choices) == 256:
            break
    return tuple(choices)


async def _codex_choices(base: AuthoringAdapterSpec) -> tuple[tuple[str, str], ...]:
    probe_directory = _probe_directory()
    if probe_directory is None:
        return ()
    tree = None
    stderr_reader = None
    try:
        env = {name: os.environ[name] for name in base.environment_allowlist if name in os.environ}
        binary, argv = resolve_authoring_command("codex", ("app-server", "--listen", "stdio://"), env)
        tree = await start_owned_process(OwnedProcessSpec(
            binary=binary,
            argv=argv,
            cwd=probe_directory,
            env=env,
            log_max_bytes=CURSOR_MODEL_OUTPUT_BYTES,
        ))
        process = tree.process
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None
        stderr_reader = asyncio.create_task(_read_limited(process.stderr, CURSOR_MODEL_OUTPUT_BYTES))
        messages = (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "arena-model-probe", "version": "1.0"}, "capabilities": {}}},
            {"jsonrpc": "2.0", "method": "initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "model/list", "params": {"limit": 256, "includeHidden": False}},
        )
        process.stdin.write(b"".join((json.dumps(message) + "\n").encode("utf-8") for message in messages))
        await process.stdin.drain()

        async def response() -> dict | None:
            total = 0
            while True:
                line = await process.stdout.readline()
                if not line:
                    return None
                total += len(line)
                if total > CURSOR_MODEL_OUTPUT_BYTES:
                    return None
                try:
                    payload = json.loads(line)
                except ValueError:
                    continue
                if isinstance(payload, dict) and payload.get("id") == 2:
                    return payload

        payload = await asyncio.wait_for(response(), timeout=CURSOR_MODEL_TIMEOUT_SECONDS)
        data = payload.get("result", {}).get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            return ()
        choices: list[tuple[str, str]] = []
        for item in data[:256]:
            choice = _valid_model_choice(
                item.get("model") if isinstance(item, dict) else None,
                item.get("displayName") if isinstance(item, dict) else None,
            )
            if choice is not None:
                choices.append(choice)
        return tuple(choices)
    finally:
        if tree is not None:
            try:
                await asyncio.shield(tree.terminate_and_reap())
            except (OSError, asyncio.TimeoutError):
                pass
        if stderr_reader is not None:
            if not stderr_reader.done():
                stderr_reader.cancel()
            await asyncio.gather(stderr_reader, return_exceptions=True)
        shutil.rmtree(probe_directory, ignore_errors=True)


async def _acp_choices(base: AuthoringAdapterSpec, argv: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    probe_directory = _probe_directory()
    if probe_directory is None:
        return ()
    try:
        env = {name: os.environ[name] for name in base.environment_allowlist if name in os.environ}
        binary, resolved_argv = resolve_authoring_command(base.binary, argv, env)
        return await acp_provider.discover_models(
            binary=binary,
            argv=resolved_argv,
            cwd=probe_directory,
            env=env,
            timeout_seconds=CURSOR_MODEL_TIMEOUT_SECONDS,
        )
    finally:
        shutil.rmtree(probe_directory, ignore_errors=True)


DSH_PRESET_VARIANTS = (("standard", "标准"), ("minimal", "极简"))


async def _dsh_specs(base: AuthoringAdapterSpec, *, allow_spawn: bool = False) -> tuple[AuthoringAdapterSpec, ...]:
    from arena_authoring.services import dsh_web

    try:
        client = await dsh_web.dsh_web_client(binary=base.binary, spawn=allow_spawn)
        catalog = await client.model_catalog()
    except dsh_web.DshWebError:
        return ()
    groups = catalog.get("groups") if isinstance(catalog, dict) else None
    if not isinstance(groups, list):
        return ()
    specs: list[AuthoringAdapterSpec] = []
    seen: set[tuple[str, str, str]] = set()
    for group in groups:
        provider_id = group.get("id") if isinstance(group, dict) else None
        provider_name = group.get("name") if isinstance(group, dict) else None
        models = group.get("models") if isinstance(group, dict) else None
        if not isinstance(provider_id, str) or not MODEL_VALUE_RE.fullmatch(provider_id) or not isinstance(models, list):
            continue
        for item in models:
            choice = _valid_model_choice(
                item.get("id") if isinstance(item, dict) else None,
                item.get("name") if isinstance(item, dict) else None,
            )
            if choice is None or (provider_id, choice[0]) in seen:
                continue
            model_id, label = choice
            for preset_id, preset_label in DSH_PRESET_VARIANTS:
                if (provider_id, model_id, preset_id) in seen:
                    continue
                seen.add((provider_id, model_id, preset_id))
                identity = f"{provider_id}\0{model_id}\0{preset_id}"
                specs.append(replace(
                    base,
                    id=f"deepseek-harness+model-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:16]}",
                    display_name=f"DeepSeek Harness + {provider_name or provider_id} / {label}（{preset_label}）",
                    selected_model_id=model_id,
                    selected_model_provider=provider_id,
                    dsh_preset=preset_id,
                ))
                if len(specs) == 256:
                    return tuple(specs)
    return tuple(specs)


async def _refresh_authoring_model_specs(*, force_refresh: bool = False) -> dict[str, tuple[AuthoringAdapterSpec, ...]]:
    global _dynamic_model_specs, _model_catalog_cache_expires, _model_catalog_cache_key
    configured = (*AUTHORING_ADAPTER_SPECS, *load_authoring_adapter_specs(settings.authoring_adapter_config))
    by_family: dict[str, AuthoringAdapterSpec] = {}
    for spec in configured:
        by_family.setdefault(spec.id.split("+", 1)[0], spec)
    cache_key = (
        configured,
        bool(cursor_cloud.api_key()),
        settings.dsh_web_port,
        str(settings.dsh_web_home),
        id(_start_owned_probe),
        id(acp_provider.discover_models),
    )
    now = time.monotonic()
    if not force_refresh and _model_catalog_cache_key == cache_key and _model_catalog_cache_expires > now:
        return dict(_dynamic_model_specs)

    await refresh_cursor_model_specs(force_refresh=force_refresh)

    async def safe(coroutine):
        try:
            return await coroutine
        except asyncio.CancelledError:
            raise
        except Exception:
            return ()

    task_names: list[str] = []
    tasks: list = []
    for family, command in (("opencode", ("models",)), ("qodercli", ("--list-models",)), ("qoderclicn", ("--list-models",))):
        if family in by_family:
            task_names.append(family)
            tasks.append(safe(_run_catalog_command(by_family[family], command)))
    for family, command in (
        ("kimi", ("acp",)),
        ("geminicli", ("--acp",)),
        ("qwencli", ("--acp",)),
        ("agy", ("acp", "--dangerously-skip-permissions")),
    ):
        if family in by_family:
            task_names.append(family)
            tasks.append(safe(_acp_choices(by_family[family], command)))
    for family, factory in (
        ("codex", lambda: _codex_choices(by_family["codex"])),
        # A plain listing only adopts an already-running dsh web service; the
        # explicit force-refresh path may start one so the picker can fill.
        ("deepseek-harness", lambda: _dsh_specs(by_family["deepseek-harness"], allow_spawn=force_refresh)),
    ):
        if family in by_family:
            task_names.append(family)
            tasks.append(safe(factory()))
    if "cursor-backend" in by_family and cursor_cloud.api_key() is not None:
        async def cursor_backend_choices():
            client = cursor_cloud.CursorCloudClient(cursor_cloud.api_key() or "")
            try:
                return await client.list_models()
            finally:
                await client.close()
        task_names.append("cursor-backend")
        tasks.append(safe(cursor_backend_choices()))

    results = await asyncio.gather(*tasks)
    raw = dict(zip(task_names, results, strict=True))
    discovered: dict[str, tuple[AuthoringAdapterSpec, ...]] = {}
    if "opencode" in raw:
        choices = _opencode_choices(raw["opencode"])
        discovered["opencode"] = _model_specs_from_choices(by_family["opencode"], choices)
        if "opencode-acp" in by_family:
            discovered["opencode-acp"] = _acp_specs_from_choices(by_family["opencode-acp"], choices)
    for family in ("qodercli", "qoderclicn"):
        if family in raw:
            discovered[family] = _model_specs_from_choices(by_family[family], _qoder_choices(raw[family]))
    for family in ("kimi", "geminicli", "qwencli", "agy"):
        if family in raw:
            discovered[family] = _model_specs_from_choices(by_family[family], raw[family])
    if "codex" in raw:
        discovered["codex"] = _model_specs_from_choices(by_family["codex"], raw["codex"])
    if "deepseek-harness" in raw:
        discovered["deepseek-harness"] = raw["deepseek-harness"]
    if "cursor-backend" in raw:
        discovered["cursor-backend"] = tuple(replace(
            by_family["cursor-backend"],
            id=_model_adapter_id("cursor-backend", model_id),
            display_name=f"Cursor Backend + {label}",
            selected_model_id=model_id,
        ) for model_id, label in raw["cursor-backend"] if _valid_model_choice(model_id, label) is not None)
    discovered["cursor"] = _cursor_model_specs
    _dynamic_model_specs = discovered
    _model_catalog_cache_key = cache_key
    _model_catalog_cache_expires = time.monotonic() + CURSOR_MODEL_CACHE_SECONDS
    return dict(discovered)


async def refresh_authoring_model_specs(*, force_refresh: bool = False) -> dict[str, tuple[AuthoringAdapterSpec, ...]]:
    """Refresh account-scoped model catalogs once for concurrent callers."""
    async with _model_catalog_lock:
        return await _refresh_authoring_model_specs(force_refresh=force_refresh)


def get_authoring_adapter_spec(adapter_id: str) -> AuthoringAdapterSpec | None:
    canonical_id = adapter_id.replace("codex-acp+", "codex+", 1) if adapter_id.startswith("codex-acp+") else adapter_id
    spec = next((spec for spec in registered_authoring_adapters() if spec.id == canonical_id), None)
    # Keep persisted lane/session identities readable without advertising a second family.
    return replace(spec, id=adapter_id) if spec is not None and canonical_id != adapter_id else spec


async def _read_limited(stream, limit: int = PROBE_OUTPUT_BYTES) -> bytes:
    return await stream.read(limit + 1)


def _probe_directory() -> Path | None:
    """Create one validated, server-owned cwd for exactly one metadata probe."""
    try:
        sandbox_root = settings.sandbox_dir.resolve()
        probe_root = sandbox_root / "authoring-probes"
        probe_root.mkdir(parents=True, exist_ok=True)
        resolved_probe_root = probe_root.resolve()
        if not resolved_probe_root.is_relative_to(sandbox_root):
            return None
        probe_directory = resolved_probe_root / secrets.token_hex(16)
        probe_directory.mkdir(mode=0o700)
        resolved_probe_directory = probe_directory.resolve()
        if not resolved_probe_directory.is_relative_to(resolved_probe_root):
            shutil.rmtree(probe_directory, ignore_errors=True)
            return None
        return resolved_probe_directory
    except OSError:
        return None


async def _start_owned_probe(spec: AuthoringAdapterSpec, *, cwd: Path, env: dict[str, str]) -> OwnedProcessTree:
    binary, argv = resolve_authoring_command(spec.binary, spec.version_probe_argv, env)
    return await start_owned_process(OwnedProcessSpec(
        binary=binary,
        argv=argv,
        cwd=cwd,
        env=env,
        log_max_bytes=PROBE_OUTPUT_BYTES,
    ))


def resolve_authoring_command(binary: str, argv: tuple[str, ...], env: dict[str, str]) -> tuple[str, tuple[str, ...]]:
    """Resolve trusted Windows script shims to owned Node processes without invoking a shell."""
    if os.name != "nt":
        return binary, argv
    if binary == "npx":
        shim = shutil.which("npx.cmd", path=env.get("PATH"))
        if shim is None:
            return binary, argv
        root = Path(shim).resolve().parent
        node = (root / "node.exe").resolve()
        entry = (root / "node_modules" / "npm" / "bin" / "npx-cli.js").resolve()
        if node.is_file() and entry.is_file() and node.is_relative_to(root) and entry.is_relative_to(root):
            return str(node), (str(entry), *argv)
        return binary, argv
    if binary == "dsh":
        shim = shutil.which("dsh.cmd", path=env.get("PATH"))
        node = shutil.which("node.exe", path=env.get("PATH"))
        if shim is None or node is None:
            return binary, argv
        root = Path(shim).resolve().parent
        entry = (root / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js").resolve()
        if Path(node).is_file() and entry.is_file() and entry.is_relative_to(root):
            return str(Path(node).resolve()), (str(entry), *argv)
        return binary, argv
    if binary not in {"cursor-agent", "agent"}:
        return binary, argv
    local_app_data = env.get("LOCALAPPDATA")
    if not local_app_data:
        return binary, argv
    root = (Path(local_app_data) / "cursor-agent").resolve()
    versions = root / "versions"
    if root.is_symlink() or versions.is_symlink() or not versions.is_dir():
        return binary, argv
    candidates = sorted(
        (
            path for path in versions.iterdir()
            if path.is_dir() and not path.is_symlink()
            and re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}(?:-\d{2}-\d{2}-\d{2})?-[a-f0-9]+", path.name)
        ),
        key=lambda path: path.name,
        reverse=True,
    )
    for version in candidates:
        node = version / "node.exe"
        entry = version / "index.js"
        if node.is_file() and entry.is_file() and not node.is_symlink() and not entry.is_symlink():
            return str(node), (str(entry), *argv)
    return binary, argv


async def _collect_probe_output(
    tree: OwnedProcessTree,
    *,
    timeout_seconds: int = PROBE_TIMEOUT_SECONDS,
    output_limit: int = PROBE_OUTPUT_BYTES,
) -> tuple[bytes, bytes, int | None] | None:
    readers = [
        asyncio.create_task(_read_limited(tree.process.stdout, output_limit)),
        asyncio.create_task(_read_limited(tree.process.stderr, output_limit)),
    ]
    waiter = asyncio.create_task(tree.process.wait())
    tasks = set(readers + [waiter])
    results: dict[asyncio.Task, object] = {}
    try:
        while tasks:
            done, tasks = await asyncio.wait(
                tasks,
                timeout=timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                return None
            for task in done:
                results[task] = task.result()
                if task in readers and len(results[task]) > output_limit:
                    return b"", b"", None
        stdout, stderr = (results[readers[0]], results[readers[1]])
        return stdout, stderr, results[waiter]
    finally:
        for task in readers + [waiter]:
            if not task.done():
                task.cancel()
        await asyncio.gather(*readers, waiter, return_exceptions=True)


async def probe_authoring_adapter(spec: AuthoringAdapterSpec) -> AuthoringAdapterProbe:
    """Return bounded public availability facts without surfacing process output."""
    if spec.id == "folder-draft+local":
        return AuthoringAdapterProbe(available=True, version="folder-draft 1.0")
    if spec.execution_mode == "mimo_session":
        # MiMo Desktop has no CLI: availability is an HTTP health call
        # against the running app, not a version probe of a binary.
        from arena_authoring.services import mimo

        environment = {name: os.environ[name] for name in spec.environment_allowlist if name in os.environ}
        try:
            version = await mimo.validate_configuration(environment)
        except mimo.MimoError as error:
            available = error.code == "authentication_required"
            return AuthoringAdapterProbe(
                available=available,
                version="MiMo Desktop" if available else None,
                reason=error.code,
            )
        except Exception:
            # Every other probe branch is wrapped by this function's broad
            # handler; this branch returns before that try block, so it needs
            # its own. An adapter listing must never crash on a probe.
            return AuthoringAdapterProbe(available=False, reason="version_probe_failed")
        return AuthoringAdapterProbe(available=True, version=version[:300])
    probe_directory = _probe_directory()
    if probe_directory is None:
        return AuthoringAdapterProbe(available=False, reason="version_probe_failed")
    tree = None
    try:
        env = {name: os.environ[name] for name in spec.environment_allowlist if name in os.environ}
        tree = await _start_owned_probe(spec, cwd=probe_directory, env=env)
        probe_timeout = (
            30
            if spec.execution_mode == "acp_process" and spec.binary == "npx"
            else ZCODE_PROBE_TIMEOUT_SECONDS
            if spec.execution_mode == "zcode_session"
            else PROBE_TIMEOUT_SECONDS
        )
        collected = await _collect_probe_output(tree, timeout_seconds=probe_timeout)
        if collected is None:
            return AuthoringAdapterProbe(available=False, reason="version_probe_timeout")
        stdout, stderr, returncode = collected
        if returncode is None:
            return AuthoringAdapterProbe(available=False, reason="version_probe_output_limited")
        version = stdout.decode("utf-8", errors="replace").strip().splitlines()
        if returncode != 0 or not version:
            return AuthoringAdapterProbe(available=False, reason="version_probe_failed")
        if spec.id.startswith("cursor+") and not (env.get("CURSOR_API_KEY") or env.get("CURSOR_AUTH_TOKEN")):
            authenticated = False
            for _attempt in range(2):
                auth_tree = None
                try:
                    auth_tree = await _start_owned_probe(replace(spec, version_probe_argv=("status",)), cwd=probe_directory, env=env)
                    auth_result = await _collect_probe_output(auth_tree)
                    if auth_result is not None:
                        auth_stdout, auth_stderr, auth_returncode = auth_result
                        auth_text = (auth_stdout + auth_stderr).decode("utf-8", errors="replace").lower()
                        if auth_returncode == 0 and "not logged in" not in auth_text:
                            authenticated = True
                            break
                finally:
                    if auth_tree is not None:
                        try:
                            await asyncio.shield(auth_tree.terminate_and_reap())
                        except (OSError, asyncio.TimeoutError):
                            pass
            if not authenticated:
                return AuthoringAdapterProbe(available=True, version=version[0][:300], reason="authentication_required")
        return AuthoringAdapterProbe(available=True, version=version[0][:300])
    except asyncio.CancelledError:
        return AuthoringAdapterProbe(available=False, reason="version_probe_failed")
    except Exception:
        return AuthoringAdapterProbe(available=False, reason="version_probe_failed")
    finally:
        if tree is not None:
            try:
                await asyncio.shield(tree.terminate_and_reap())
            except (OSError, asyncio.TimeoutError):
                pass
        shutil.rmtree(probe_directory, ignore_errors=True)


def custom_adapter_is_eligible(
    spec: AuthoringAdapterSpec,
    report: IsolationCapabilityReport | None,
    *,
    now: datetime | None = None,
) -> bool:
    if report is None or report.policy_id != spec.environment_policy_id or not report.reporter_id:
        return False
    current = now or datetime.now(timezone.utc)
    if report.observed_at > current or report.expires_at <= current:
        return False
    return all(getattr(report, control) == "enforced" for control in ISOLATION_CONTROLS)


async def _authoring_adapter_status_uncached(spec: AuthoringAdapterSpec) -> AuthoringAdapterAvailability:
    """Project one registered identity into fresh availability and safety evidence."""
    if spec.execution_mode == "cursor_cloud":
        key = cursor_cloud.api_key()
        if key is None:
            return AuthoringAdapterAvailability(spec, True, False, "Cursor Cloud Agents API v1", "authentication_required")
        client = cursor_cloud.CursorCloudClient(key)
        try:
            version = await client.probe()
        except cursor_cloud.CursorCloudError:
            return AuthoringAdapterAvailability(spec, False, False, None, "version_probe_failed")
        finally:
            await client.close()
        return AuthoringAdapterAvailability(spec, True, True, version, None)
    result = probe_authoring_adapter(spec)
    probe = await result if inspect.isawaitable(result) else result
    if not probe.available or not probe.version:
        return AuthoringAdapterAvailability(spec, False, False, None, probe.reason or "version_probe_failed")
    if spec.execution_mode == "zcode_session":
        from arena_authoring.services import zcode

        env = {name: os.environ[name] for name in spec.environment_allowlist if name in os.environ}
        try:
            zcode.validate_configuration(
                spec.selected_model_provider or "builtin:bigmodel",
                spec.selected_model_id or "GLM-5.3-Flash",
                env,
            )
        except zcode.ZcodeError as error:
            return AuthoringAdapterAvailability(spec, True, False, probe.version, error.code)
    if probe.reason == "authentication_required":
        return AuthoringAdapterAvailability(spec, True, False, probe.version, probe.reason)
    report = _default_isolation_report(spec) if spec.kind == "custom" else None
    if spec.kind == "custom" and not custom_adapter_is_eligible(spec, report):
        return AuthoringAdapterAvailability(spec, True, False, probe.version, "isolation_unknown", report)
    return AuthoringAdapterAvailability(spec, True, True, probe.version, None, report)


def _zcode_status_key(spec: AuthoringAdapterSpec) -> tuple[object, ...]:
    return (
        spec.id,
        spec.binary,
        spec.version_probe_argv,
        spec.selected_model_provider,
        spec.selected_model_id,
    )


async def authoring_adapter_status(spec: AuthoringAdapterSpec) -> AuthoringAdapterAvailability:
    """Return adapter availability, coalescing concurrent ZCode probes.

    ``zcode.cjs version`` is a real process startup and is relatively slow on
    macOS.  Probing it once per concurrent round caused six workers to hit the
    three-second probe deadline together and falsely report the adapter as
    unavailable.  A short cache is sufficient because the binary/configuration
    snapshot is immutable for a running batch; a per-loop lock avoids sharing
    asyncio primitives between the control and detached execution loops.
    """
    if spec.execution_mode != "zcode_session":
        return await _authoring_adapter_status_uncached(spec)
    key = _zcode_status_key(spec)
    now = time.monotonic()
    cached = _zcode_status_cache.get(key)
    if cached is not None and cached[0] > now:
        return cached[1]  # type: ignore[return-value]
    loop = asyncio.get_running_loop()
    lock = _zcode_status_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _zcode_status_locks[loop] = lock
    async with lock:
        now = time.monotonic()
        cached = _zcode_status_cache.get(key)
        if cached is not None and cached[0] > now:
            return cached[1]  # type: ignore[return-value]
        result = await _authoring_adapter_status_uncached(spec)
        # A failed version/configuration probe can be transient (especially
        # while the shared ZCode app-server is busy).  Never fan one such
        # false negative out to every queued target for the full positive
        # cache TTL; the next caller must be able to re-check it.
        if result.eligible:
            _zcode_status_cache[key] = (now + ZCODE_STATUS_CACHE_SECONDS, result)
        else:
            _zcode_status_cache.pop(key, None)
        return result
