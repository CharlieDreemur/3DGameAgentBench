"""Version-bound progress plugins: immutable manifests and disposable byte overlays.

No writes to the game, model calls, or execution here. The caller must verify review
provenance before making a package available; a hash is integrity, not a signature.
Uninstall means discard this overlay AND the browser realm, then serve the source.
"""
import hashlib
import json
from pathlib import Path

from app.services.scene_harness import Plan, digest_files, insert_bytes
from app.services.progress_contract import ProgressPlan


FORMAT = "arena-progress-plugin/v1"
CONTROL_FORMAT = "arena-progress-plugin/v2"


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode()).hexdigest()


def package_plugin(source: Path, entry: str, plan: Plan, validated_scenarios: list[str]):
    manifest = {"format": FORMAT, "entry": entry, "source_sha256": digest_files(source),
                "plan": plan.model_dump(), "validated_scenarios": validated_scenarios}
    return {**manifest, "plugin_id": fingerprint(manifest)}


def package_controls(source: Path, entry: str, plan: ProgressPlan, validated_controls: list[str]):
    manifest = {"format": CONTROL_FORMAT, "entry": entry, "source_sha256": digest_files(source),
                "plan": plan.model_dump(), "validated_controls": validated_controls}
    return {**manifest, "plugin_id": fingerprint(manifest)}


def install_plugin(source: Path, package: dict) -> dict[str, bytes]:
    """Reapply always starts from pristine bytes, never from an already-patched file."""
    manifest = {k: v for k, v in package.items() if k != "plugin_id"}
    if manifest.get("format") not in {FORMAT, CONTROL_FORMAT} or fingerprint(manifest) != package.get("plugin_id"):
        raise ValueError("进度插件格式或完整性校验失败。")
    source = source.resolve()
    if not manifest.get("source_sha256") or digest_files(source) != manifest["source_sha256"]:
        raise ValueError("游戏版本与插件不匹配，需要重新生成适配器。")
    entry = (source / manifest["entry"]).resolve()
    if not entry.is_relative_to(source) or not entry.is_file() or entry.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Invalid plugin entry")
    independent = manifest["format"] == CONTROL_FORMAT
    plan = (ProgressPlan if independent else Plan).model_validate(manifest["plan"])
    allowed = {s.id for s in plan.controls if not s.unsupported_reason} if independent else {s.id for s in plan.scenarios}
    if not set(manifest["validated_controls" if independent else "validated_scenarios"]) <= allowed:
        raise ValueError("Invalid plugin scenario list")
    overlay = {}
    for edit in plan.insertions:
        path = (source / edit.path).resolve()
        if not path.is_relative_to(source) or not path.is_file() or path.suffix.lower() not in {".html", ".js", ".mjs"}:
            raise ValueError("Invalid plugin insertion path")
        name = path.relative_to(source).as_posix()
        raw = overlay.get(name)
        overlay[name] = insert_bytes(path.read_bytes() if raw is None else raw, edit)
    return overlay
