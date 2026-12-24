"""Immutable, manifest-backed publication for authoring checkpoints."""

import hashlib
import json
import os
import shutil
import stat
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from arena_authoring.config import settings
from arena_authoring.models import AuthoringCheckpoint, AuthoringLane, AuthoringRoundAttempt


MANIFEST_NAME = ".manifest.json"
STAGE_MARKER = ".authoring-checkpoint-stage.json"
MANIFEST_VERSION = 1
ENTRY_NAME = "index.html"


class CheckpointPublicationError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


_PUBLISH_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4)


def _publish_stage(stage: Path, final: Path) -> None:
    """Rename a verified stage into its checkpoint name, absorbing a transient Windows handle.

    Windows refuses a directory rename with ERROR_ACCESS_DENIED while any file inside the tree is
    still open, and a stage now holds the megabytes of vendored three.js copied out of the
    workspace moments earlier, so a scanner reading those fresh bytes can hold one briefly. The
    last attempt is deliberately unguarded so a durable denial still surfaces to the caller.
    """
    for delay in _PUBLISH_RETRY_DELAYS:
        try:
            os.replace(stage, final)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(stage, final)


@dataclass(frozen=True, slots=True)
class CheckpointPublication:
    id: str
    manifest_sha256: str
    artifact_sha256: str
    entry_path: str
    file_count: int


@dataclass(frozen=True, slots=True)
class CheckpointVerification:
    valid: bool
    root: Path | None = None


def _fault_hook(_boundary: str) -> None:
    """Test seam for publication crash-boundary simulation."""


def _hash(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _fsync_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _is_unsafe(entry: Path) -> bool:
    try:
        details = entry.lstat()
    except OSError:
        return True
    return (
        entry.is_symlink()
        or bool(getattr(details, "st_file_attributes", 0) & 0x400)
        or not stat.S_ISREG(details.st_mode) and not stat.S_ISDIR(details.st_mode)
        or (stat.S_ISREG(details.st_mode) and details.st_nlink != 1)
    )


def _relative_path(root: Path, path: Path) -> str:
    relative = path.relative_to(root)
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise CheckpointPublicationError("checkpoint_invalid")
    if any("\\" in part or ":" in part for part in relative.parts):
        raise CheckpointPublicationError("checkpoint_invalid")
    return relative.as_posix()


def _walk_regular_files(root: Path, *, excluded: set[str] | None = None) -> list[tuple[str, Path]]:
    if root.is_symlink() or not root.is_dir():
        raise CheckpointPublicationError("checkpoint_invalid")
    output: list[tuple[str, Path]] = []
    seen_folded: set[str] = set()
    for current, directories, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        # node_modules is a reproducible dependency tree (npm install restores
        # it) whose .bin directory is full of symlinks; archiving it would both
        # bloat every checkpoint and fail the no-symlink publication rule.
        directories[:] = [
            d for d in directories
            if d != "node_modules" and (not excluded or _relative_path(root, current_path / d) not in excluded)
        ]
        for directory in directories:
            if _is_unsafe(current_path / directory):
                raise CheckpointPublicationError("checkpoint_invalid")
        for name in names:
            source = current_path / name
            if _is_unsafe(source):
                raise CheckpointPublicationError("checkpoint_invalid")
            relative = _relative_path(root, source)
            if excluded and relative in excluded:
                continue
            folded = relative.casefold()
            if folded in seen_folded:
                raise CheckpointPublicationError("checkpoint_invalid")
            seen_folded.add(folded)
            output.append((relative, source))
    return sorted(output, key=lambda item: item[0])


def _artifact_sha256(files: list[dict[str, object]]) -> str:
    return _hash(_canonical_json(files))


def _resolve_entry_path(paths: set[str], round_position: object) -> str:
    """Resolve the playable entry from the round's own delivered files.

    The candidate is composed only from the server-side integer round position and
    ENTRY_NAME, then required to be a member of the already-walked path set, so the
    returned value can only ever be a path `_relative_path` normalized and cleared of
    backslashes, colons, `..` segments and absoluteness. No harness-supplied text is
    parsed or interpolated. Root wins, followed by the Long-Horizon `rounds/cpN`
    contract and the legacy `cpN` form, which keeps every already-published checkpoint
    resolving to the same entry it was published with.
    """
    if ENTRY_NAME in paths:
        return ENTRY_NAME
    if isinstance(round_position, int) and not isinstance(round_position, bool) and round_position > 0:
        for candidate in (
            f"rounds/cp{round_position}/{ENTRY_NAME}",
            f"cp{round_position}/{ENTRY_NAME}",
        ):
            if candidate in paths:
                return candidate
    raise CheckpointPublicationError("index_missing")


def build_manifest(
    root: Path,
    *,
    checkpoint_id: str,
    lane_id: str,
    attempt: AuthoringRoundAttempt,
) -> tuple[dict[str, object], bytes, str]:
    files = []
    for relative, source in _walk_regular_files(root, excluded={STAGE_MARKER, ".arena"}):
        payload = source.read_bytes()
        files.append({"path": relative, "size": len(payload), "sha256": _hash(payload)})
    if not files:
        raise CheckpointPublicationError("index_missing")
    entry_path = _resolve_entry_path({item["path"] for item in files}, attempt.round_position)
    manifest = {
        "version": MANIFEST_VERSION,
        "checkpoint_id": checkpoint_id,
        "attempt_id": attempt.id,
        "lane_id": lane_id,
        "round_position": attempt.round_position,
        "predecessor_checkpoint_id": attempt.predecessor_checkpoint_id,
        "prompt_sha256": attempt.prompt_sha256,
        "entry_path": entry_path,
        "files": files,
    }
    raw = _canonical_json(manifest)
    return manifest, raw, _artifact_sha256(files)


def _owned_stage(stage: Path, attempt: AuthoringRoundAttempt, checkpoint_id: str) -> bool:
    marker = stage / STAGE_MARKER
    if stage.is_symlink() or not stage.is_dir() or marker.is_symlink() or not marker.is_file():
        return False
    try:
        return json.loads(marker.read_text(encoding="utf-8")) == {
            "attempt_id": attempt.id,
            "checkpoint_id": checkpoint_id,
        }
    except (OSError, json.JSONDecodeError):
        return False


def _stage_has_identity(stage: Path, attempt: AuthoringRoundAttempt, checkpoint_id: str) -> bool:
    if _owned_stage(stage, attempt, checkpoint_id):
        return True
    try:
        manifest = json.loads((stage / MANIFEST_NAME).read_text(encoding="utf-8"))
        return isinstance(manifest, dict) and manifest.get("attempt_id") == attempt.id and manifest.get("checkpoint_id") == checkpoint_id
    except (OSError, json.JSONDecodeError):
        return False


def _remove_owned_stage(stage: Path, attempt: AuthoringRoundAttempt, checkpoint_id: str) -> None:
    if _stage_has_identity(stage, attempt, checkpoint_id):
        shutil.rmtree(stage, ignore_errors=True)


def _remove_ineligible_final(final: Path, attempt: AuthoringRoundAttempt) -> None:
    """Remove only a canonical final directory tied to a non-publishable attempt."""
    if final.is_symlink():
        return
    try:
        raw = (final / MANIFEST_NAME).read_bytes()
        manifest = json.loads(raw)
        if (
            isinstance(manifest, dict)
            and _canonical_json(manifest) == raw
            and manifest.get("attempt_id") == attempt.id
            and manifest.get("round_position") == attempt.round_position
        ):
            shutil.rmtree(final, ignore_errors=True)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return


def _checkpoint_path(checkpoints: Path, checkpoint: AuthoringCheckpoint) -> Path:
    return checkpoints / f"cp-{checkpoint.round_position}-{checkpoint.attempt_id}"


def _verify_root(root: Path, checkpoint: AuthoringCheckpoint) -> CheckpointVerification:
    manifest_path = root / MANIFEST_NAME
    if root.is_symlink() or not root.is_dir() or manifest_path.is_symlink() or not manifest_path.is_file():
        return CheckpointVerification(False)
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or _canonical_json(manifest) != raw:
            return CheckpointVerification(False)
        required = {
            "version": MANIFEST_VERSION, "checkpoint_id": checkpoint.id, "attempt_id": checkpoint.attempt_id,
            "lane_id": checkpoint.lane_id, "round_position": checkpoint.round_position,
            "predecessor_checkpoint_id": checkpoint.predecessor_checkpoint_id,
            "prompt_sha256": checkpoint.prompt_sha256,
        }
        if any(manifest.get(key) != value for key, value in required.items()):
            return CheckpointVerification(False)
        files = manifest.get("files")
        if not isinstance(files, list) or not files:
            return CheckpointVerification(False)
        # The entry is re-derived from the manifest's own file list rather than trusted, so a
        # forged entry_path fails even when the canonical bytes and file hashes are intact.
        expected_entry = _resolve_entry_path({item["path"] for item in files}, checkpoint.round_position)
        if manifest.get("entry_path") != expected_entry or checkpoint.entry_path != expected_entry:
            return CheckpointVerification(False)
        observed = []
        for relative, source in _walk_regular_files(root):
            if relative in {MANIFEST_NAME, STAGE_MARKER}:
                continue
            payload = source.read_bytes()
            observed.append({"path": relative, "size": len(payload), "sha256": _hash(payload)})
        if files != observed or checkpoint.file_count != len(files):
            return CheckpointVerification(False)
        if _hash(raw) != checkpoint.manifest_sha256 or _artifact_sha256(files) != checkpoint.artifact_sha256:
            return CheckpointVerification(False)
        entry = root / checkpoint.entry_path
        if entry.is_symlink() or not entry.is_file():
            return CheckpointVerification(False)
        return CheckpointVerification(True, root)
    except (CheckpointPublicationError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return CheckpointVerification(False)


def verify_checkpoint(checkpoints: Path, checkpoint: AuthoringCheckpoint) -> CheckpointVerification:
    return _verify_root(_checkpoint_path(checkpoints, checkpoint), checkpoint)


def publish_checkpoint(workspace: Path, checkpoints: Path, attempt: AuthoringRoundAttempt, lane_id: str) -> CheckpointPublication:
    checkpoint_id = str(uuid.uuid4())
    checkpoints.mkdir(parents=True, exist_ok=True)
    stage = checkpoints / f".stage-{attempt.id}"
    final = checkpoints / f"cp-{attempt.round_position}-{attempt.id}"
    if stage.exists() or final.exists():
        raise CheckpointPublicationError("checkpoint_collision")
    stage.mkdir(mode=0o700)
    try:
        (stage / STAGE_MARKER).write_bytes(_canonical_json({"attempt_id": attempt.id, "checkpoint_id": checkpoint_id}))
        _fsync_file(stage / STAGE_MARKER)
        total = 0
        for relative, source in _walk_regular_files(workspace, excluded={".arena"}):
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as reader, target.open("xb") as writer:
                while chunk := reader.read(1024 * 1024):
                    total += len(chunk)
                    if total > settings.authoring_checkpoint_max_bytes:
                        raise CheckpointPublicationError("checkpoint_size_limit")
                    writer.write(chunk)
                writer.flush()
                os.fsync(writer.fileno())
        _fault_hook("copied")
        manifest, raw, artifact_sha = build_manifest(stage, checkpoint_id=checkpoint_id, lane_id=lane_id, attempt=attempt)
        manifest_path = stage / MANIFEST_NAME
        manifest_path.write_bytes(raw)
        _fsync_file(manifest_path)
        _fault_hook("manifest_written")
        # Retain the marker through every pre-rename failure so restart cleanup
        # can prove this stage belongs to the recorded attempt.
        (stage / STAGE_MARKER).unlink()
        provisional = AuthoringCheckpoint(
            id=checkpoint_id, lane_id=lane_id, round_position=attempt.round_position, attempt_id=attempt.id,
            predecessor_checkpoint_id=attempt.predecessor_checkpoint_id, prompt_sha256=attempt.prompt_sha256,
            manifest_sha256=_hash(raw), artifact_sha256=artifact_sha, entry_path=manifest["entry_path"], file_count=len(manifest["files"]), publish_state="ready",
        )
        if not _verify_root(stage, provisional).valid:
            raise CheckpointPublicationError("checkpoint_invalid")
        _fsync_directory(stage)
        _fault_hook("verified")
        _publish_stage(stage, final)
        _fsync_directory(checkpoints)
        _fault_hook("renamed")
        if not verify_checkpoint(checkpoints, provisional).valid:
            raise CheckpointPublicationError("checkpoint_invalid")
        _fault_hook("final_verified")
        return CheckpointPublication(checkpoint_id, provisional.manifest_sha256, artifact_sha, manifest["entry_path"], len(manifest["files"]))
    except Exception:
        _remove_owned_stage(stage, attempt, checkpoint_id)
        raise


async def recover_checkpoint_publications(db: AsyncSession, checkpoints_for_lane) -> None:
    """Clean marker-owned stages and adopt an exactly matching post-rename final."""
    result = await db.execute(select(AuthoringLane).options(
        selectinload(AuthoringLane.attempts).selectinload(AuthoringRoundAttempt.checkpoint),
    ))
    for lane in result.unique().scalars():
        checkpoints = checkpoints_for_lane(lane.lane_set_id, lane.ordinal)
        for attempt in lane.attempts:
            stage = checkpoints / f".stage-{attempt.id}"
            if stage.exists():
                marker = stage / STAGE_MARKER
                try:
                    marker_data = json.loads(marker.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    marker_data = json.loads((stage / MANIFEST_NAME).read_text(encoding="utf-8")) if (stage / MANIFEST_NAME).is_file() else {}
                checkpoint_id = marker_data.get("checkpoint_id") if isinstance(marker_data, dict) else None
                if isinstance(checkpoint_id, str):
                    _remove_owned_stage(stage, attempt, checkpoint_id)
            if attempt.checkpoint is not None:
                continue
            final = checkpoints / f"cp-{attempt.round_position}-{attempt.id}"
            if attempt.status != "publishing":
                _remove_ineligible_final(final, attempt)
                continue
            manifest_path = final / MANIFEST_NAME
            try:
                raw = manifest_path.read_bytes()
                manifest = json.loads(raw)
                if not isinstance(manifest, dict) or _canonical_json(manifest) != raw:
                    continue
                checkpoint_id = manifest.get("checkpoint_id")
                files = manifest.get("files")
                if not isinstance(checkpoint_id, str) or not isinstance(files, list):
                    continue
                if any(manifest.get(key) != value for key, value in {
                    "version": MANIFEST_VERSION,
                    "attempt_id": attempt.id,
                    "lane_id": lane.id,
                    "round_position": attempt.round_position,
                    "predecessor_checkpoint_id": attempt.predecessor_checkpoint_id,
                    "prompt_sha256": attempt.prompt_sha256,
                }.items()):
                    continue
                # A manifest whose entry disagrees with the deterministic resolution is not adopted.
                expected_entry = _resolve_entry_path({item["path"] for item in files}, attempt.round_position)
                if manifest.get("entry_path") != expected_entry:
                    continue
                checkpoint = AuthoringCheckpoint(
                    id=checkpoint_id,
                    lane_id=lane.id,
                    round_position=attempt.round_position,
                    attempt_id=attempt.id,
                    predecessor_checkpoint_id=attempt.predecessor_checkpoint_id,
                    prompt_sha256=attempt.prompt_sha256,
                    manifest_sha256=_hash(raw),
                    artifact_sha256=_artifact_sha256(files),
                    entry_path=expected_entry,
                    file_count=len(files),
                    publish_state="ready",
                )
                if _verify_root(final, checkpoint).valid:
                    db.add(checkpoint)
            except (OSError, TypeError, ValueError, json.JSONDecodeError, CheckpointPublicationError):
                continue


async def resolve_checkpoint_file(
    db: AsyncSession, lane_set_id: str, lane_id: str, checkpoint_id: str, file_path: str, checkpoints_for_lane,
) -> Path | None:
    if not file_path or "\\" in file_path or Path(file_path).is_absolute() or ".." in Path(file_path).parts:
        return None
    checkpoint = await db.scalar(
        select(AuthoringCheckpoint).options(selectinload(AuthoringCheckpoint.lane))
        .join(AuthoringLane)
        .where(AuthoringCheckpoint.id == checkpoint_id, AuthoringCheckpoint.lane_id == lane_id, AuthoringLane.lane_set_id == lane_set_id)
    )
    if checkpoint is None or checkpoint.publish_state != "ready":
        return None
    verification = verify_checkpoint(checkpoints_for_lane(lane_set_id, checkpoint.lane.ordinal), checkpoint)
    if not verification.valid or verification.root is None:
        return None
    manifest = json.loads((verification.root / MANIFEST_NAME).read_text(encoding="utf-8"))
    if file_path not in {item["path"] for item in manifest["files"]}:
        return None
    return verification.root / file_path
