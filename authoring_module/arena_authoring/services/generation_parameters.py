import json
from pathlib import Path

from arena_authoring.config import get_harness_spec, validate_generation_parameters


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
        harness_id,
        max_tokens=max_tokens,
        temperature=temperature,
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

    raise ValueError(f"No generation-parameter adapter for binary '{binary}'")
