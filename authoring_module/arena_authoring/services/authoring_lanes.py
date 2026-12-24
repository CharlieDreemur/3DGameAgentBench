"""Setup-only authoring lane persistence and owned namespace provisioning."""

import asyncio
import json
import logging
import math
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi.encoders import jsonable_encoder
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from arena_authoring.config import AuthoringAdapterSpec, get_authoring_adapter_setup_guide, settings
from arena_authoring.models import AuthoringLane, AuthoringLaneSet, AuthoringRoundAttempt
from arena_authoring.schemas import AuthoringHarnessBuildRequest, AuthoringLaneSetupRequest
from arena_authoring.services import authoring_adapters, task_authoring

logger = logging.getLogger(__name__)

_ADAPTER_DISCOVERY_CACHE_SECONDS = 30.0
_adapter_discovery_cache = None
_adapter_discovery_lock = asyncio.Lock()


def _fault_hook(_boundary: str) -> None:
    """Test seam for simulating an interruption after a durable boundary."""


# Every lane workspace is seeded with the repository's already-vendored three.js so a published
# checkpoint is playable under the preview origin's `default-src 'self'`, which blocks a CDN.
WORKSPACE_VENDOR_DIR = "vendor/three"
_THREE_SOURCE_ROOT = Path(__file__).parent.parent / "vendor" / "three"
WORKSPACE_VENDOR_SOURCES = {
    "three.module.min.js": _THREE_SOURCE_ROOT / "build" / "three.module.min.js",
    "three.core.min.js": _THREE_SOURCE_ROOT / "build" / "three.core.min.js",
    "LICENSE": _THREE_SOURCE_ROOT / "LICENSE",
}
WORKSPACE_NOTE_NAME = "AGENTS.md"
WORKSPACE_BROWSER_LAUNCHER = ".arena/chrome-for-testing"
RUNNER_OWNED_WORKSPACE_ROOTS = {".arena", "agents.md", "vendor"}
SOURCE_BUNDLE_DIR = "source-bundle"
SOURCE_BUNDLE_MANIFEST = "bundle.json"
WORKSPACE_BROWSER_LAUNCHER_CONTENT = b"""#!/bin/bash
set -u

if [ "$(uname -s)" != "Darwin" ]; then
  echo "arena chrome-for-testing launcher currently supports macOS only" >&2
  exit 64
fi

shopt -s nullglob
candidates=(
  "$HOME"/Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/Google\\ Chrome\\ for\\ Testing.app/Contents/MacOS/Google\\ Chrome\\ for\\ Testing
  "$HOME"/Library/Caches/ms-playwright/chromium-*/chrome-mac/Google\\ Chrome\\ for\\ Testing.app/Contents/MacOS/Google\\ Chrome\\ for\\ Testing
)
if [ "${#candidates[@]}" -eq 0 ]; then
  echo "Google Chrome for Testing was not found in the Playwright cache" >&2
  exit 127
fi

chrome="${candidates[${#candidates[@]} - 1]}"
exec "$chrome" --password-store=basic --use-mock-keychain "$@"
"""
# States properties of the serving environment only. The round prompt is the sole owner of what
# gets built, so nothing here may describe the deliverable or how to structure it.
WORKSPACE_NOTE = (
    "# Workspace environment\n"
    "\n"
    "This file records how the files in this workspace are served and run. It says nothing\n"
    "about what to build; the round prompt is the only source for that.\n"
    "\n"
    "## There is no network at play time\n"
    "\n"
    "The result is served from a preview origin whose responses carry\n"
    "`Content-Security-Policy: default-src 'self'`. Every script, stylesheet, image, font,\n"
    "fetch and module import that is *loaded from a URL* must therefore resolve to a file inside\n"
    "this workspace through a relative path. A reference to a CDN or any other remote host will\n"
    "not load. Inline `<script>` and `<style>` blocks do run, so a single-file page is fine.\n"
    "\n"
    "## three.js is already vendored here\n"
    "\n"
    "three.js r185 (npm `three@0.185.1`) is present in this workspace:\n"
    "\n"
    "- `./vendor/three/three.module.min.js` - the ES module build; import it with that exact\n"
    "  relative specifier.\n"
    "- `./vendor/three/three.core.min.js` - imported by the build above and must stay beside it.\n"
    "- `./vendor/three/LICENSE` - the upstream license.\n"
    "\n"
    "Do not edit, move or delete anything under `vendor/`.\n"
    "\n"
    "## Browser checks on macOS\n"
    "\n"
    "Use `./.arena/chrome-for-testing` when a check needs the full Chrome for Testing binary.\n"
    "It selects the Playwright-managed browser and automatically supplies the unattended macOS\n"
    "keychain flags; pass your normal `--headless`, remote-debugging, profile, GPU and URL arguments\n"
    "after the launcher. Do not invoke the app bundle's executable directly, because macOS will\n"
    "otherwise open an interactive Chromium Safe Storage prompt and block the run.\n"
    "Playwright's normal managed launch and `chrome-headless-shell` are also safe to use directly.\n"
    "Close every browser process you start after the check completes.\n"
    "\n"
    "Only stop browser processes you started. Use their exact process IDs.\n"
)


def _seeded_file_matches(target: Path, expected: bytes) -> bool:
    """Compare runner-owned bytes directly; no content fingerprint heuristic is used."""
    try:
        return not target.is_symlink() and target.is_file() and target.read_bytes() == expected
    except OSError:
        return False


def _write_seeded_file(target: Path, expected: bytes) -> None:
    if _seeded_file_matches(target, expected):
        return
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(expected)


def seed_lane_runtime(workspace: Path) -> None:
    """Restore runner-owned offline dependencies without touching authored product files."""
    if workspace.is_symlink() or not workspace.is_dir():
        return
    vendor = workspace / WORKSPACE_VENDOR_DIR
    if vendor.is_symlink() or vendor.is_file():
        vendor.unlink()
    vendor.mkdir(parents=True, exist_ok=True)
    for name, source in WORKSPACE_VENDOR_SOURCES.items():
        _write_seeded_file(vendor / name, source.read_bytes())
    _write_seeded_file(workspace / WORKSPACE_NOTE_NAME, WORKSPACE_NOTE.encode("utf-8"))
    launcher = workspace / WORKSPACE_BROWSER_LAUNCHER
    _write_seeded_file(launcher, WORKSPACE_BROWSER_LAUNCHER_CONTENT)
    launcher.chmod(0o755)


def seed_lane_workspace(workspace: Path) -> None:
    """Initialize one lane with runtime files and the immutable source bundle.

    A missing workspace is left alone on purpose. Recreating one here would erase the
    `workspace_invalid` diagnosis that a cancelled round already depends on, and this change has
    no business creating a workspace it did not provision. Runtime files are compared as exact
    bytes and only replaced when necessary. The source bundle is injected here only for initial
    setup; checkpoint restoration calls `seed_lane_runtime` so authored edits are preserved.
    """
    if workspace.is_symlink() or not workspace.is_dir():
        return
    seed_lane_runtime(workspace)
    _seed_lane_source_bundle(workspace)


def _source_bundle_for_workspace(workspace: Path) -> Path | None:
    state = workspace.parent if workspace.parent.name == "state" else workspace.parent / "state"
    bundle = state / SOURCE_BUNDLE_DIR
    return bundle if bundle.is_dir() and not bundle.is_symlink() else None


def _seed_lane_source_bundle(workspace: Path) -> None:
    bundle = _source_bundle_for_workspace(workspace)
    if bundle is None:
        return
    try:
        manifest = json.loads((bundle / SOURCE_BUNDLE_MANIFEST).read_text(encoding="utf-8"))
        content = bundle / "content"
        payload_files = manifest.get("payload_files", [])
        if not isinstance(payload_files, list):
            raise ValueError("invalid payload files")
        for item in payload_files:
            relative = item.get("relative") if isinstance(item, dict) else None
            relative_path = Path(relative) if isinstance(relative, str) else Path()
            if (
                not relative
                or relative_path.is_absolute()
                or ".." in relative_path.parts
            ):
                raise ValueError("invalid payload path")
            source = content / relative_path
            destination = (
                Path(*relative_path.parts[1:])
                if relative_path.parts[0] == "seed" and len(relative_path.parts) > 1
                else relative_path
            )
            if not destination.parts or destination.parts[0].casefold() in RUNNER_OWNED_WORKSPACE_ROOTS:
                raise ValueError("reserved workspace path")
            target = workspace / destination
            if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(content.resolve()):
                raise ValueError("workspace source unavailable")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        raise LaneSetupError("source_bundle_invalid") from error


def install_lane_source_bundle(lane_set_id: str, ordinal: int, bundle_path: Path) -> None:
    """Install one verified immutable input snapshot outside the mutable Lane workspace.

    Batch recovery may repeat this operation after one or more rounds have already authored the
    shared workspace.  Installing the immutable source must therefore never materialize it into
    that workspace.  Round one does that atomically through ``_reset_workspace`` immediately
    before the first model invocation.
    """
    lane_root = _owned_root(lane_set_id) / f"lane-{ordinal}"
    state = lane_root / "state"
    source = bundle_path.resolve()
    if source.is_symlink() or not source.is_dir() or not (source / SOURCE_BUNDLE_MANIFEST).is_file():
        raise LaneSetupError("source_bundle_invalid")
    stage = state / f".{SOURCE_BUNDLE_DIR}-{uuid.uuid4().hex}.tmp"
    target = state / SOURCE_BUNDLE_DIR
    try:
        shutil.copytree(source, stage)
        if target.exists():
            source_files = [
                path.relative_to(stage)
                for path in sorted(stage.rglob("*"))
                if path.is_file() and not path.is_symlink()
            ]
            target_files = [
                path.relative_to(target)
                for path in sorted(target.rglob("*"))
                if path.is_file() and not path.is_symlink()
            ]
            if (
                target.is_symlink()
                or source_files != target_files
                or any((stage / relative).read_bytes() != (target / relative).read_bytes() for relative in source_files)
            ):
                raise LaneSetupError("source_bundle_conflict")
            return
        os.replace(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


class LaneSetupError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _setup_guide(spec: AuthoringAdapterSpec) -> dict:
    guide = get_authoring_adapter_setup_guide(spec)
    return {
        "harness_label": guide.harness_label,
        "install_commands": list(guide.install_commands),
        "configuration_steps": list(guide.configuration_steps),
        "verification_commands": list(guide.verification_commands),
        "docs_url": guide.docs_url,
        "notes": list(guide.notes),
    }


async def _status(spec: AuthoringAdapterSpec) -> dict:
    status = await authoring_adapters.authoring_adapter_status(spec)
    return {
        "id": spec.id,
        "display_name": spec.display_name,
        "kind": spec.kind,
        "checked": True,
        "available": status.available,
        "eligible": status.eligible,
        "execution_eligible": status.eligible,
        "unavailable_reason_code": None if status.eligible else (status.reason or "adapter_unavailable"),
        "reason": status.reason,
        "version": status.version,
        "capabilities": spec.capabilities,
        "setup": _setup_guide(spec),
    }


def _unchecked_status(spec: AuthoringAdapterSpec) -> dict:
    return {
        "id": spec.id,
        "display_name": spec.display_name,
        "kind": spec.kind,
        "checked": False,
        "available": False,
        "eligible": False,
        "execution_eligible": False,
        "unavailable_reason_code": "not_checked",
        "reason": "not_checked",
        "version": None,
        "capabilities": spec.capabilities,
        "setup": _setup_guide(spec),
    }


def _copy_adapter_statuses(statuses: tuple[dict, ...] | list[dict]) -> list[dict]:
    return [{
        **status,
        "capabilities": dict(status["capabilities"]),
        "setup": {
            **status["setup"],
            "install_commands": list(status["setup"]["install_commands"]),
            "configuration_steps": list(status["setup"]["configuration_steps"]),
            "verification_commands": list(status["setup"]["verification_commands"]),
            "notes": list(status["setup"]["notes"]),
        },
    } for status in statuses]


def _clear_adapter_discovery_cache() -> None:
    global _adapter_discovery_cache
    _adapter_discovery_cache = None


async def _checked_statuses(specs: tuple[AuthoringAdapterSpec, ...]) -> list[dict]:
    """Probe each harness once, then project that result onto discovered model choices."""
    dynamic_models = authoring_adapters.dynamic_authoring_adapter_ids()
    directly_checked = [spec for spec in specs if spec.id not in dynamic_models]
    checked = list(await asyncio.gather(*(_status(spec) for spec in directly_checked)))
    by_id = {item["id"]: item for item in checked}
    by_family: dict[str, dict] = {}
    for item in checked:
        by_family.setdefault(item["id"].split("+", 1)[0], item)
    statuses: list[dict] = []
    for spec in specs:
        if spec.id not in dynamic_models:
            statuses.append(by_id[spec.id])
            continue
        base = by_family.get(spec.id.split("+", 1)[0])
        if base is None:
            statuses.append(await _status(spec))
            continue
        statuses.append({
            **base,
            "id": spec.id,
            "display_name": spec.display_name,
            "capabilities": spec.capabilities,
            "setup": _setup_guide(spec),
        })
    return statuses


async def _list_global_authoring_adapter_statuses(*, force_refresh: bool = False) -> dict:
    global _adapter_discovery_cache
    await authoring_adapters.refresh_authoring_model_specs(force_refresh=force_refresh)
    specs = authoring_adapters.registered_authoring_adapters()
    cache_key = (
        specs,
        id(authoring_adapters.authoring_adapter_status),
        id(authoring_adapters.probe_authoring_adapter),
    )
    now = time.monotonic()
    if (
        not force_refresh
        and _adapter_discovery_cache is not None
        and _adapter_discovery_cache[0] > now
        and _adapter_discovery_cache[1] == cache_key
    ):
        statuses = _copy_adapter_statuses(_adapter_discovery_cache[2])
    else:
        statuses = await _checked_statuses(specs)
        _adapter_discovery_cache = (
            now + _ADAPTER_DISCOVERY_CACHE_SECONDS,
            cache_key,
            tuple(_copy_adapter_statuses(statuses)),
        )
    registry_status = "empty" if not statuses else "available" if any(item["eligible"] for item in statuses) else "unavailable"
    return {"registry_status": registry_status, "adapters": statuses}


async def list_global_authoring_adapter_statuses(*, force_refresh: bool = False) -> dict:
    async with _adapter_discovery_lock:
        return await _list_global_authoring_adapter_statuses(force_refresh=force_refresh)


async def list_authoring_adapter_statuses(
    db: AsyncSession,
    draft_id: str,
    revision: int,
    *,
    force_refresh: bool = False,
) -> dict:
    draft = await task_authoring._load_draft(db, draft_id)
    if draft is None:
        raise LaneSetupError("draft_not_found")
    if draft.revision != revision:
        raise LaneSetupError("stale_revision")
    return await list_global_authoring_adapter_statuses(force_refresh=force_refresh)


async def list_registered_authoring_adapters(db: AsyncSession, draft_id: str, revision: int) -> dict:
    draft = await task_authoring._load_draft(db, draft_id)
    if draft is None:
        raise LaneSetupError("draft_not_found")
    if draft.revision != revision:
        raise LaneSetupError("stale_revision")
    await authoring_adapters.refresh_authoring_model_specs()
    statuses = [_unchecked_status(spec) for spec in authoring_adapters.registered_authoring_adapters()]
    return {"registry_status": "available" if statuses else "empty", "adapters": statuses}


async def get_authoring_adapter_status(
    db: AsyncSession,
    draft_id: str,
    revision: int,
    adapter_id: str,
) -> dict:
    draft = await task_authoring._load_draft(db, draft_id)
    if draft is None:
        raise LaneSetupError("draft_not_found")
    if draft.revision != revision:
        raise LaneSetupError("stale_revision")
    spec = authoring_adapters.get_authoring_adapter_spec(adapter_id)
    if spec is None:
        raise LaneSetupError("unknown_adapter")
    return await _status(spec)


def _owned_root(lane_set_id: str) -> Path:
    base = _owned_base()
    try:
        uuid.UUID(lane_set_id)
    except (ValueError, AttributeError):
        raise LaneSetupError("namespace_root_invalid")
    return base / lane_set_id


def _owned_base() -> Path:
    sandbox = Path(settings.sandbox_dir).resolve()
    return sandbox / "authoring-lanes"


def _staging_root(request_marker: str) -> Path:
    base = _owned_base()
    root = (base / ".staging" / request_marker).resolve()
    if not root.is_relative_to(base):
        raise LaneSetupError("namespace_root_invalid")
    return root


def _marker_path(root: Path) -> Path:
    return root / ".authoring-lane-marker.json"


_PUBLISH_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4)


def _publish_namespace_root(staging_root: Path, final_root: Path) -> None:
    """Rename a verified staging tree into its final name, absorbing a transient Windows handle.

    Windows refuses a directory rename with ERROR_ACCESS_DENIED while any file inside the tree is
    still open, and provisioning now writes the seeded three.js build there immediately before
    this call, so a scanner reading those fresh megabytes can hold one for a few milliseconds
    after the copy returns. The last attempt is deliberately unguarded: a durable denial, such as
    a destination that already exists, must still surface as the OSError callers map to
    `namespace_provisioning_failed`.
    """
    for delay in _PUBLISH_RETRY_DELAYS:
        try:
            os.replace(staging_root, final_root)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(staging_root, final_root)


def _create_lane_namespace_directories(root: Path, ordinal: int) -> None:
    lane_root = root / f"lane-{ordinal}"
    lane_root.mkdir()
    for name in ("workspace", "state", "logs", "checkpoints"):
        (lane_root / name).mkdir()
    # A missing vendor source raises FileNotFoundError, which `initialize_lane_set` already maps
    # to `namespace_provisioning_failed`: provisioning fails closed rather than handing back a
    # lane that can never serve a playable checkpoint.
    seed_lane_workspace(lane_root / "workspace")


def _write_inventory_marker(
    root: Path,
    lane_set_id: str,
    request_marker: str,
    lanes: list[dict[str, object]],
) -> None:
    """Replace the inventory marker without ever exposing a partially written JSON file."""
    temporary = root.parent / f".{root.name}-marker-{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps({
            "lane_set_id": lane_set_id,
            "request_marker": request_marker,
            "lanes": lanes,
        }), encoding="utf-8")
        os.replace(temporary, _marker_path(root))
    finally:
        temporary.unlink(missing_ok=True)


def _provision_namespaces(
    lane_set_id: str,
    request_marker: str,
    lanes: list[dict[str, object]],
) -> Path:
    root = _staging_root(request_marker)
    root.mkdir(parents=True, exist_ok=False)
    marker = {"lane_set_id": lane_set_id, "request_marker": request_marker, "lanes": lanes}
    _marker_path(root).write_text(json.dumps(marker), encoding="utf-8")
    for lane in lanes:
        _create_lane_namespace_directories(root, int(lane["ordinal"]))
    _verify_inventory(root, lane_set_id, request_marker, lanes)
    return root


def _read_inventory(root: Path) -> dict[str, object] | None:
    marker = _marker_path(root)
    if root.is_symlink() or not root.is_dir() or not marker.is_file() or marker.is_symlink():
        return None
    try:
        inventory = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return inventory if isinstance(inventory, dict) else None


def _verify_inventory(
    root: Path,
    lane_set_id: str,
    request_marker: str,
    lanes: list[dict[str, object]],
) -> None:
    if root.is_symlink() or not root.is_dir():
        raise LaneSetupError("namespace_inventory_incomplete")
    inventory = _read_inventory(root)
    if inventory is None:
        raise LaneSetupError("namespace_inventory_incomplete")
    if (
        inventory.get("lane_set_id") != lane_set_id
        or inventory.get("request_marker") != request_marker
        or inventory.get("lanes") != lanes
    ):
        raise LaneSetupError("namespace_inventory_incomplete")
    for lane in lanes:
        lane_root = root / f"lane-{lane['ordinal']}"
        if lane_root.is_symlink() or not lane_root.is_dir():
            raise LaneSetupError("namespace_inventory_incomplete")
        if any((lane_root / name).is_symlink() or not (lane_root / name).is_dir() for name in ("workspace", "state", "logs", "checkpoints")):
            raise LaneSetupError("namespace_inventory_incomplete")


def _remove_owned_root(
    root: Path,
    lane_set_id: str,
    request_marker: str,
    lanes: list[dict[str, object]],
) -> None:
    inventory = _read_inventory(root)
    owned = bool(
        inventory
        and inventory.get("lane_set_id") == lane_set_id
        and inventory.get("request_marker") == request_marker
        and inventory.get("lanes") == lanes
    )
    if owned:
        shutil.rmtree(root)
        if root.parent.name == ".staging":
            try:
                root.parent.rmdir()
                root.parent.parent.rmdir()
            except OSError:
                pass


def delete_owned_lane_root(lane_set: AuthoringLaneSet) -> bool:
    """Remove only the verified namespace tree owned by a deleted lane set."""
    root = _owned_root(lane_set.id)
    if not root.exists():
        return True
    inventory = _verified_inventory(lane_set, root)
    marker = _read_inventory(root)
    request_marker = marker.get("request_marker") if marker else None
    if inventory is None or not isinstance(request_marker, str) or not request_marker:
        return False
    _remove_owned_root(root, lane_set.id, request_marker, inventory)
    return not root.exists()


def _persisted_inventory(lane_set: AuthoringLaneSet) -> list[dict[str, object]] | None:
    lanes = sorted(lane_set.lanes, key=lambda item: item.ordinal)
    if not isinstance(lane_set.frozen_snapshot_json, dict) or not lane_set.frozen_snapshot_json:
        return None
    if not 1 <= len(lanes) <= 10 or [lane.ordinal for lane in lanes] != list(range(1, len(lanes) + 1)):
        return None
    namespaces: set[str] = set()
    inventory = []
    for lane in lanes:
        snapshot = lane.adapter_snapshot_json
        values = {
            "workspace": lane.workspace_namespace,
            "state": lane.state_namespace,
            "log": lane.log_namespace,
            "checkpoint": lane.checkpoint_namespace,
        }
        if (
            not lane.adapter_id
            or not lane.adapter_version
            or not lane.environment_policy_id
            or not isinstance(snapshot, dict)
            or not snapshot.get("binary")
            or not isinstance(lane.generation_parameters_json, dict)
            or any(not isinstance(value, str) or not value for value in values.values())
            or namespaces.intersection(values.values())
        ):
            return None
        namespaces.update(values.values())
        inventory.append({"ordinal": lane.ordinal, "namespaces": values})
    return inventory


def _verified_inventory(lane_set: AuthoringLaneSet, root: Path | None = None) -> list[dict[str, object]] | None:
    persisted = _persisted_inventory(lane_set)
    if persisted is None:
        return None
    final_root = root or _owned_root(lane_set.id)
    marker = _read_inventory(final_root)
    if (
        marker is None
        or marker.get("lane_set_id") != lane_set.id
        or not isinstance(marker.get("request_marker"), str)
        or not marker["request_marker"]
        or marker.get("lanes") != persisted
    ):
        return None
    try:
        _verify_inventory(final_root, lane_set.id, marker["request_marker"], persisted)
    except LaneSetupError:
        return None
    return persisted


def _ready_response(lane_set: AuthoringLaneSet) -> dict | None:
    inventory = _verified_inventory(lane_set) if lane_set.initialization_state == "ready" else None
    return _serialize_lane_set(lane_set, len(inventory)) if inventory is not None else None


async def _existing_lane_set(db: AsyncSession, draft_id: str, revision: int) -> AuthoringLaneSet | None:
    result = await db.execute(
        select(AuthoringLaneSet)
        .where(
            AuthoringLaneSet.draft_id == draft_id,
            AuthoringLaneSet.draft_revision == revision,
            AuthoringLaneSet.initialization_state == "ready",
        )
        .options(selectinload(AuthoringLaneSet.lanes))
    )
    lane_set = result.unique().scalar_one_or_none()
    return lane_set if lane_set and _ready_response(lane_set) is not None else None


async def _await_existing_lane_set(
    db: AsyncSession,
    draft_id: str,
    revision: int,
    *,
    attempts: int = 40,
) -> dict | None:
    for _ in range(attempts):
        existing = await _existing_lane_set(db, draft_id, revision)
        if existing is not None:
            return _ready_response(existing)
        await db.rollback()
        await asyncio.sleep(0.05)
    return None


def _generation_provenance(spec: AuthoringAdapterSpec, values: dict[str, float | int]) -> dict:
    if set(values) - set(spec.generation_parameters):
        raise LaneSetupError("unsupported_generation_parameter")
    output = {}
    for name, bounds in spec.generation_parameters.items():
        value = values.get(name)
        if value is None:
            output[name] = {"source": "adapter_default"}
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise LaneSetupError("generation_parameter_invalid")
        if value < bounds["min"] or value > bounds["max"]:
            raise LaneSetupError("generation_parameter_out_of_bounds")
        output[name] = {"source": "explicit", "value": value}
    return output


def _adapter_snapshot(spec: AuthoringAdapterSpec, version: str) -> dict:
    return {
        "id": spec.id,
        "display_name": spec.display_name,
        "kind": spec.kind,
        "execution_mode": spec.execution_mode,
        "acp_model_id": spec.acp_model_id,
        "acp_mode_id": spec.acp_mode_id,
        "acp_thought_level": getattr(spec, "acp_thought_level", None),
        "session_id_flag": spec.session_id_flag,
        "selected_model_id": spec.selected_model_id,
        "selected_model_provider": spec.selected_model_provider,
        "dsh_preset": spec.dsh_preset,
        "binary": spec.binary,
        "argv": list(spec.argv),
        "prompt_transport": spec.prompt_transport,
        "prompt_flag": spec.prompt_flag,
        "cwd_binding": spec.cwd_binding,
        "cwd_flag": spec.cwd_flag,
        "environment_allowlist": list(spec.environment_allowlist),
        "version_probe_argv": list(spec.version_probe_argv),
        "capabilities": spec.capabilities,
        "probe": {
            "identity": "authoring_adapter_status",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "version": version,
        },
    }


def _serialize_lane(lane: AuthoringLane) -> dict:
    snapshot = lane.adapter_snapshot_json
    return {
        "id": lane.id,
        "ordinal": lane.ordinal,
        "label": lane.label,
        "adapter": {
            "id": lane.adapter_id,
            "display_name": snapshot.get("display_name", lane.adapter_id),
            "kind": snapshot.get("kind", "legacy"),
            "version": lane.adapter_version,
            "capabilities": snapshot.get("capabilities", {}),
            "execution_eligible": True,
            "unavailable_reason_code": None,
            "unavailable_reason": None,
        },
        "namespaces": {
            "workspace": lane.workspace_namespace,
            "state": lane.state_namespace,
            "log": lane.log_namespace,
            "checkpoint": lane.checkpoint_namespace,
        },
        "created_at": _timezone_aware(lane.created_at),
    }


def _serialize_lane_set(lane_set: AuthoringLaneSet, expected_lane_count: int) -> dict:
    return {
        "id": lane_set.id,
        "draft_id": lane_set.draft_id,
        "draft_revision": lane_set.draft_revision,
        "frozen_snapshot": lane_set.frozen_snapshot_json,
        "initialization_state": lane_set.initialization_state,
        "expected_lane_count": expected_lane_count,
        "lanes": [_serialize_lane(lane) for lane in sorted(lane_set.lanes, key=lambda item: item.ordinal)],
        "created_at": _timezone_aware(lane_set.created_at),
    }


def _timezone_aware(value):
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


async def initialize_lane_set(db: AsyncSession, draft_id: str, payload: AuthoringLaneSetupRequest) -> dict:
    if not 1 <= len(payload.selections) <= 10:
        raise LaneSetupError("selection_cardinality")
    if len({selection.adapter_id for selection in payload.selections}) != len(payload.selections):
        raise LaneSetupError("duplicate_adapter")
    await recover_authoring_lane_provisioning(db, stale_only=True)
    await db.rollback()
    candidates: list[tuple[AuthoringAdapterSpec, str, dict]] = []
    for selection in payload.selections:
        spec = authoring_adapters.get_authoring_adapter_spec(selection.adapter_id)
        if spec is None:
            raise LaneSetupError("unknown_adapter")
        status = await authoring_adapters.authoring_adapter_status(spec)
        if not status.eligible or not status.version:
            raise LaneSetupError("adapter_unavailable")
        candidates.append((spec, status.version, _generation_provenance(spec, selection.generation_parameters)))

    existing = await _existing_lane_set(db, draft_id, payload.base_revision)
    if existing is not None:
        return _ready_response(existing)  # type: ignore[return-value]
    await db.rollback()

    lane_set_id = str(uuid.uuid4())
    request_marker = uuid.uuid4().hex
    lane_inventory = [
        {"ordinal": ordinal, "namespaces": {
            "workspace": str(uuid.uuid4()), "state": str(uuid.uuid4()),
            "log": str(uuid.uuid4()), "checkpoint": str(uuid.uuid4()),
        }}
        for ordinal in range(1, len(candidates) + 1)
    ]
    lane_set: AuthoringLaneSet | None = None
    staging_root: Path | None = None
    final_root: Path | None = None
    interrupted = False
    provisioning = False
    try:
        async with db.begin():
            draft = await task_authoring._load_draft(db, draft_id)
            if draft is None:
                raise LaneSetupError("draft_not_found")
            if draft.revision != payload.base_revision:
                raise LaneSetupError("stale_revision")
            if draft.validation_status != "ready" or task_authoring.blocking_issues(task_authoring._issues_from_draft(draft)):
                raise LaneSetupError("draft_not_ready")
            lane_set = AuthoringLaneSet(
                id=lane_set_id,
                draft_id=draft.id,
                draft_revision=draft.revision,
                frozen_snapshot_json=jsonable_encoder(task_authoring._snapshot(draft)),
                initialization_state="provisioning",
            )
            for inventory, (spec, version, parameters) in zip(lane_inventory, candidates, strict=True):
                namespaces = inventory["namespaces"]
                lane_set.lanes.append(AuthoringLane(
                    ordinal=inventory["ordinal"], label=f"Lane {inventory['ordinal']}",
                    adapter_id=spec.id, adapter_version=version,
                    adapter_snapshot_json=_adapter_snapshot(spec, version),
                    generation_parameters_json=parameters, environment_policy_id=spec.environment_policy_id,
                    workspace_namespace=namespaces["workspace"], state_namespace=namespaces["state"],
                    log_namespace=namespaces["log"], checkpoint_namespace=namespaces["checkpoint"],
                ))
            db.add(lane_set)
            provisioning = True
        interrupted = True
        _fault_hook("provisioning_committed")
        interrupted = False

        staging_root = _staging_root(request_marker)
        _provision_namespaces(lane_set_id, request_marker, lane_inventory)
        _verify_inventory(staging_root, lane_set_id, request_marker, lane_inventory)
        interrupted = True
        _fault_hook("staging_verified")
        interrupted = False

        final_root = _owned_root(lane_set_id)
        if final_root.exists():
            raise LaneSetupError("namespace_root_collision")
        _publish_namespace_root(staging_root, final_root)
        staging_root = None
        _verify_inventory(final_root, lane_set_id, request_marker, lane_inventory)
        interrupted = True
        _fault_hook("final_published")
        interrupted = False

        async with db.begin():
            lane_set.initialization_state = "ready"
        provisioning = False
        response = _ready_response(lane_set)
        if response is None:
            raise LaneSetupError("namespace_inventory_incomplete")
        interrupted = True
        _fault_hook("ready_committed")
        interrupted = False
        return response
    except IntegrityError:
        await db.rollback()
        response = await _await_existing_lane_set(db, draft_id, payload.base_revision)
        if response is not None:
            return response
        raise LaneSetupError("lane_set_provisioning") from None
    except OSError as error:
        await db.rollback()
        response = await _await_existing_lane_set(db, draft_id, payload.base_revision)
        if response is not None:
            return response
        # The author only sees an opaque code, so the operator needs the failing syscall on record.
        logger.warning("lane namespace provisioning failed for set %s", lane_set_id, exc_info=True)
        raise LaneSetupError("namespace_provisioning_failed") from error
    except LaneSetupError as error:
        if error.code == "namespace_root_collision":
            await db.rollback()
            response = await _await_existing_lane_set(db, draft_id, payload.base_revision)
            if response is not None:
                return response
        raise
    finally:
        if lane_set is not None and not interrupted and provisioning:
            await db.rollback()
            async with db.begin():
                current = await db.get(AuthoringLaneSet, lane_set_id)
                if current is not None and current.initialization_state == "provisioning":
                    await db.delete(current)
        if not interrupted:
            if staging_root is not None:
                _remove_owned_root(staging_root, lane_set_id, request_marker, lane_inventory)
            if final_root is not None and final_root.exists() and lane_set is not None and lane_set.initialization_state != "ready":
                _remove_owned_root(final_root, lane_set_id, request_marker, lane_inventory)


async def append_harness_build(
    db: AsyncSession,
    draft_id: str,
    lane_set_id: str,
    payload: AuthoringHarnessBuildRequest,
) -> dict:
    """Append one isolated Harness Build without modifying any existing lane artifacts."""
    draft = await task_authoring._load_draft(db, draft_id)
    if draft is None:
        raise LaneSetupError("draft_not_found")
    if draft.revision != payload.base_revision:
        raise LaneSetupError("stale_revision")
    result = await db.execute(
        select(AuthoringLaneSet)
        .where(AuthoringLaneSet.id == lane_set_id, AuthoringLaneSet.draft_id == draft_id)
        .options(selectinload(AuthoringLaneSet.lanes))
    )
    lane_set = result.unique().scalar_one_or_none()
    if lane_set is None or lane_set.initialization_state != "ready":
        raise LaneSetupError("lane_set_not_found")
    if lane_set.draft_revision != payload.base_revision:
        raise LaneSetupError("stale_revision")
    old_inventory = _verified_inventory(lane_set)
    if old_inventory is None:
        raise LaneSetupError("namespace_inventory_incomplete")
    if len(lane_set.lanes) >= 10:
        raise LaneSetupError("build_capacity")
    if any(lane.adapter_id == payload.selection.adapter_id for lane in lane_set.lanes):
        raise LaneSetupError("harness_build_duplicate_adapter")

    spec = authoring_adapters.get_authoring_adapter_spec(payload.selection.adapter_id)
    if spec is None:
        raise LaneSetupError("unknown_adapter")
    adapter_status = await authoring_adapters.authoring_adapter_status(spec)
    if not adapter_status.eligible or not adapter_status.version:
        raise LaneSetupError("adapter_unavailable")
    parameters = _generation_provenance(spec, payload.selection.generation_parameters)

    ordinal = len(lane_set.lanes) + 1
    inventory = {"ordinal": ordinal, "namespaces": {
        "workspace": str(uuid.uuid4()), "state": str(uuid.uuid4()),
        "log": str(uuid.uuid4()), "checkpoint": str(uuid.uuid4()),
    }}
    new_inventory = [*old_inventory, inventory]
    final_root = _owned_root(lane_set.id)
    marker = _read_inventory(final_root)
    request_marker = marker.get("request_marker") if marker else None
    if not isinstance(request_marker, str) or not request_marker:
        raise LaneSetupError("namespace_inventory_incomplete")

    append_marker = uuid.uuid4().hex
    staging_root = _staging_root(append_marker)
    published_root = final_root / f"lane-{ordinal}"
    published = False
    committed = False
    try:
        staging_root.mkdir(parents=True, exist_ok=False)
        _marker_path(staging_root).write_text(json.dumps({
            "lane_set_id": lane_set_id,
            "request_marker": append_marker,
            "operation": "append_harness_build",
            "ordinal": ordinal,
        }), encoding="utf-8")
        _create_lane_namespace_directories(staging_root, ordinal)
        staged_lane = staging_root / f"lane-{ordinal}"
        _publish_namespace_root(staged_lane, published_root)
        published = True
        _write_inventory_marker(final_root, lane_set_id, request_marker, new_inventory)

        namespaces = inventory["namespaces"]
        lane_set.lanes.append(AuthoringLane(
            ordinal=ordinal,
            label=f"Lane {ordinal}",
            adapter_id=spec.id,
            adapter_version=adapter_status.version,
            adapter_snapshot_json=_adapter_snapshot(spec, adapter_status.version),
            generation_parameters_json=parameters,
            environment_policy_id=spec.environment_policy_id,
            workspace_namespace=namespaces["workspace"],
            state_namespace=namespaces["state"],
            log_namespace=namespaces["log"],
            checkpoint_namespace=namespaces["checkpoint"],
        ))
        await db.flush()
        response = _ready_response(lane_set)
        if response is None:
            raise LaneSetupError("namespace_inventory_incomplete")
        await db.commit()
        committed = True
        return response
    except IntegrityError:
        await db.rollback()
        raise LaneSetupError("harness_build_duplicate_adapter") from None
    except LaneSetupError:
        await db.rollback()
        raise
    except OSError as error:
        await db.rollback()
        logger.warning("harness build provisioning failed for set %s", lane_set_id, exc_info=True)
        raise LaneSetupError("namespace_provisioning_failed") from error
    finally:
        if staging_root.exists():
            staging_marker = _read_inventory(staging_root)
            if staging_marker and staging_marker.get("request_marker") == append_marker:
                shutil.rmtree(staging_root)
        if published and not committed:
            _write_inventory_marker(final_root, lane_set_id, request_marker, old_inventory)
            if published_root.is_dir() and not published_root.is_symlink():
                shutil.rmtree(published_root)


async def recover_authoring_lane_provisioning(
    db: AsyncSession,
    *,
    startup: bool = False,
    now: datetime | None = None,
    stale_only: bool = False,
) -> None:
    """Finish or compensate durable provisioning rows without claiming a cross-resource transaction."""
    result = await db.execute(
        select(AuthoringLaneSet)
        .where(AuthoringLaneSet.initialization_state == "provisioning")
        .options(selectinload(AuthoringLaneSet.lanes))
    )
    lane_sets = list(result.unique().scalars())
    for lane_set in lane_sets:
        # A concurrent setup may still be writing the workspace under staging.
        # Give its owner time to finish before another request tries to publish.
        reference = now or datetime.now(timezone.utc)
        updated = _timezone_aware(lane_set.updated_at)
        recent = (reference - updated).total_seconds() < 30
        if stale_only and recent:
            continue
        inventory = _persisted_inventory(lane_set)
        final_root = _owned_root(lane_set.id)
        staging_root = None
        staging_base = _owned_base() / ".staging"
        if inventory is not None and staging_base.is_dir() and not staging_base.is_symlink():
            for candidate in staging_base.iterdir():
                marker = _read_inventory(candidate)
                if (
                    candidate.is_dir() and not candidate.is_symlink() and marker
                    and marker.get("lane_set_id") == lane_set.id
                    and marker.get("lanes") == inventory
                ):
                    request_marker = marker.get("request_marker")
                    if isinstance(request_marker, str):
                        try:
                            _verify_inventory(candidate, lane_set.id, request_marker, inventory)
                        except LaneSetupError:
                            continue
                        staging_root = candidate
                        break
        if inventory is not None and _verified_inventory(lane_set, final_root) is not None:
            lane_set.initialization_state = "ready"
            await db.commit()
            continue
        if staging_root is not None and not final_root.exists():
            marker = _read_inventory(staging_root)
            request_marker = marker.get("request_marker") if marker else None
            if isinstance(request_marker, str) and request_marker:
                try:
                    _publish_namespace_root(staging_root, final_root)
                except OSError:
                    # Windows reports a destination directory that already exists and a destination
                    # held open by another process with the same error, and the first case means a
                    # competing pass published this very inventory while we were deciding to.
                    if _verified_inventory(lane_set, final_root) is None:
                        logger.warning(
                            "could not publish recovered namespaces for lane set %s", lane_set.id, exc_info=True,
                        )
                        raise
                if _verified_inventory(lane_set, final_root) is not None:
                    lane_set.initialization_state = "ready"
                    await db.commit()
                    continue
        if not startup and recent:
            continue
        marker = _read_inventory(staging_root) if staging_root is not None else None
        if marker and isinstance(marker.get("request_marker"), str):
            _remove_owned_root(staging_root, lane_set.id, marker["request_marker"], inventory or [])
        marker = _read_inventory(final_root)
        if marker and isinstance(marker.get("request_marker"), str):
            _remove_owned_root(final_root, lane_set.id, marker["request_marker"], inventory or [])
        await db.delete(lane_set)
        await db.commit()


async def get_lane_set(db: AsyncSession, draft_id: str, lane_set_id: str) -> dict | None:
    result = await db.execute(
        select(AuthoringLaneSet)
        .where(AuthoringLaneSet.id == lane_set_id, AuthoringLaneSet.draft_id == draft_id)
        .options(selectinload(AuthoringLaneSet.lanes))
    )
    lane_set = result.unique().scalar_one_or_none()
    return _ready_response(lane_set) if lane_set else None


async def list_lane_sets(db: AsyncSession, draft_id: str) -> list[dict]:
    result = await db.execute(
        select(AuthoringLaneSet)
        .where(
            AuthoringLaneSet.draft_id == draft_id,
            AuthoringLaneSet.initialization_state == "ready",
        )
        .options(selectinload(AuthoringLaneSet.lanes))
        .order_by(AuthoringLaneSet.created_at.asc())
    )
    return [response for lane_set in result.unique().scalars().all() if (response := _ready_response(lane_set))]


async def delete_harness_build(
    db: AsyncSession,
    draft_id: str,
    lane_set_id: str,
    lane_id: str,
) -> None:
    """Delete one Harness Build while preserving every other isolated Build."""
    result = await db.execute(
        select(AuthoringLaneSet)
        .where(AuthoringLaneSet.id == lane_set_id, AuthoringLaneSet.draft_id == draft_id)
        .options(selectinload(AuthoringLaneSet.lanes))
    )
    lane_set = result.unique().scalar_one_or_none()
    if lane_set is None or lane_set.initialization_state != "ready":
        raise LaneSetupError("lane_set_not_found")
    lane = next((item for item in lane_set.lanes if item.id == lane_id), None)
    if lane is None:
        raise LaneSetupError("harness_build_not_found")
    active_attempt = await db.scalar(
        select(AuthoringRoundAttempt.id).where(
            AuthoringRoundAttempt.lane_id == lane_id,
            AuthoringRoundAttempt.status.in_(("starting", "running", "publishing", "cancelling")),
        )
    )
    if active_attempt is not None:
        raise LaneSetupError("harness_build_active")

    old_inventory = _verified_inventory(lane_set)
    root = _owned_root(lane_set.id)
    marker = _read_inventory(root)
    request_marker = marker.get("request_marker") if marker else None
    if old_inventory is None or not isinstance(request_marker, str) or not request_marker:
        raise LaneSetupError("namespace_inventory_incomplete")

    if len(lane_set.lanes) == 1:
        await db.delete(lane_set)
        await db.commit()
        _remove_owned_root(root, lane_set.id, request_marker, old_inventory)
        return

    remaining = sorted((item for item in lane_set.lanes if item.id != lane_id), key=lambda item: item.ordinal)
    owned_lane_set_id = lane_set.id
    trash_root = _owned_base() / ".deleting" / uuid.uuid4().hex
    target_root = root / f"lane-{lane.ordinal}"
    moved: list[tuple[Path, Path]] = []
    try:
        trash_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(target_root, trash_root)
        lane_set.lanes.remove(lane)
        await db.flush()
        for new_ordinal, item in enumerate(remaining, start=1):
            old_root = root / f"lane-{item.ordinal}"
            new_root = root / f"lane-{new_ordinal}"
            if old_root != new_root:
                os.replace(old_root, new_root)
                moved.append((old_root, new_root))
            item.ordinal = new_ordinal
            item.label = f"Lane {new_ordinal}"
        new_inventory = _persisted_inventory(lane_set)
        if new_inventory is None:
            raise LaneSetupError("namespace_inventory_incomplete")
        _write_inventory_marker(root, owned_lane_set_id, request_marker, new_inventory)
        await db.commit()
    except BaseException:
        await db.rollback()
        for old_root, new_root in reversed(moved):
            if new_root.exists() and not old_root.exists():
                os.replace(new_root, old_root)
        if trash_root.exists() and not target_root.exists():
            os.replace(trash_root, target_root)
        _write_inventory_marker(root, owned_lane_set_id, request_marker, old_inventory)
        raise
    else:
        try:
            shutil.rmtree(trash_root)
        except OSError:
            logger.warning("preserved undeletable Harness Build trash %s", trash_root, exc_info=True)
            return
        try:
            trash_root.parent.rmdir()
        except OSError:
            pass


async def get_current_lane_set(db: AsyncSession, draft_id: str, revision: int) -> dict | None:
    lane_set = await _existing_lane_set(db, draft_id, revision)
    return _ready_response(lane_set) if lane_set else None
