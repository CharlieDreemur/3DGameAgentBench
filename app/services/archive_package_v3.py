"""Database-free helpers for producing verifiable archive v3 packages."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FORMAT_NAME = "archive-v3"
FORMAT_VERSION = 3
PACKAGE_STAGE_NAME = ".archive-v3.inprogress"
PACKAGE_FINAL_NAME = "archive-v3"
PACKAGE_MANIFEST_NAME = "manifest.json"
CHECKPOINT_MANIFEST_NAME = ".manifest.json"
CHECKPOINT_METADATA_NAME = "checkpoint.json"
CHECKPOINT_STAGE_MARKER = ".archive-v3-checkpoint.inprogress"
DEFAULT_ENTRY_PATH = "index.html"
EXCLUDED_DIRECTORY_NAMES = {
    "node_modules",
    ".git",
    ".venv",
    "__pycache__",
}
ARTIFACT_STATES = {"captured", "reconstructed", "inferred", "missing"}


class ArchivePackageV3Error(ValueError):
    """A stable, machine-readable archive helper failure."""

    def __init__(self, code: str, detail: str | None = None):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True, slots=True)
class SessionFileSnapshot:
    path: str
    exists: bool
    device: int | None
    inode: int | None
    size: int
    mtime_ns: int | None
    prefix_sha256: str


@dataclass(frozen=True, slots=True)
class SessionSlice:
    source_path: str
    destination_path: str
    start: int
    end: int
    size: int
    sha256: str


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_file(path: Path, *, limit: int | None = None) -> str:
    digest = hashlib.sha256()
    remaining = limit
    with Path(path).open("rb") as handle:
        while remaining is None or remaining > 0:
            chunk = handle.read(
                1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
            )
            if not chunk:
                break
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return digest.hexdigest()


def _ensure_within_root(path: Path, root: Path) -> None:
    try:
        root_resolved = root.resolve(strict=True)
        parent_resolved = path.parent.resolve(strict=True)
        parent_resolved.relative_to(root_resolved)
    except (OSError, ValueError) as error:
        raise ArchivePackageV3Error("path_outside_root", str(path)) from error


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes(path: Path, payload: bytes, *, root: Path | None = None) -> None:
    """Atomically write owner-only bytes beside the destination."""

    path = Path(path)
    if root is not None:
        _ensure_within_root(path, Path(root))
    if path.exists() or path.is_symlink():
        details = path.lstat()
        if path.is_symlink() or not stat.S_ISREG(details.st_mode):
            raise ArchivePackageV3Error("unsafe_destination", str(path))
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    descriptor = None
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_write_json(path: Path, value: object, *, root: Path | None = None) -> None:
    atomic_write_bytes(path, canonical_json(value), root=root)


def safe_relative_path(value: str | Path) -> str:
    raw = str(value)
    if not raw or "\x00" in raw or raw.startswith(("/", "\\")):
        raise ArchivePackageV3Error("unsafe_relative_path", raw)
    normalized = raw.replace("\\", "/")
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise ArchivePackageV3Error("unsafe_relative_path", raw)
    return "/".join(parts)


def _relative_path(root: Path, path: Path) -> str:
    try:
        return safe_relative_path(path.relative_to(root).as_posix())
    except ValueError as error:
        raise ArchivePackageV3Error("unsafe_relative_path", str(path)) from error


def _regular_file(path: Path) -> os.stat_result:
    try:
        details = path.lstat()
    except OSError as error:
        raise ArchivePackageV3Error("file_missing", str(path)) from error
    if path.is_symlink() or not stat.S_ISREG(details.st_mode):
        raise ArchivePackageV3Error("special_file", str(path))
    return details


def walk_regular_files(
    root: Path,
    *,
    excluded: Iterable[str] | None = None,
    exclude_dependencies: bool = True,
) -> list[tuple[str, Path]]:
    """Walk a tree without following links and reject non-portable collisions."""

    root = Path(root)
    try:
        root_details = root.lstat()
    except OSError as error:
        raise ArchivePackageV3Error("root_missing", str(root)) from error
    if root.is_symlink() or not stat.S_ISDIR(root_details.st_mode):
        raise ArchivePackageV3Error("unsafe_root", str(root))

    excluded_paths = {safe_relative_path(item) for item in (excluded or ())}
    output: list[tuple[str, Path]] = []
    seen: dict[str, str] = {}
    for current, directories, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        kept_directories = []
        for name in sorted(directories):
            child = current_path / name
            details = child.lstat()
            if child.is_symlink() or not stat.S_ISDIR(details.st_mode):
                raise ArchivePackageV3Error("special_file", str(child))
            relative = _relative_path(root, child)
            if name in EXCLUDED_DIRECTORY_NAMES:
                if exclude_dependencies:
                    continue
                raise ArchivePackageV3Error(
                    "excluded_directory_present", relative
                )
            folded = relative.casefold()
            if folded in seen and seen[folded] != relative:
                raise ArchivePackageV3Error("case_collision", relative)
            seen[folded] = relative
            kept_directories.append(name)
        directories[:] = kept_directories
        for name in sorted(names):
            source = current_path / name
            _regular_file(source)
            relative = _relative_path(root, source)
            if relative in excluded_paths:
                continue
            folded = relative.casefold()
            if folded in seen and seen[folded] != relative:
                raise ArchivePackageV3Error("case_collision", relative)
            seen[folded] = relative
            output.append((relative, source))
    return sorted(output)


def _valid_uuid4(value: str) -> bool:
    try:
        parsed = uuid.UUID(value)
    except (AttributeError, TypeError, ValueError):
        return False
    return parsed.version == 4 and str(parsed) == value.casefold()


def find_qoder_session_file(
    session_id: str, workspace: Path, projects_root: Path | None = None
) -> Path:
    """Find the one regular Qoder session whose first line matches the workspace."""

    if not _valid_uuid4(session_id):
        raise ArchivePackageV3Error("invalid_session_id")
    projects = Path(projects_root) if projects_root is not None else Path.home() / ".qoder" / "projects"
    workspace_resolved = workspace.resolve()
    matches: list[Path] = []
    if not projects.exists():
        raise ArchivePackageV3Error("session_missing")
    for candidate in projects.glob(f"*/{session_id}.jsonl"):
        try:
            _regular_file(candidate)
            with candidate.open("rb") as handle:
                first_line = handle.readline(1024 * 1024 + 1)
            if not first_line or len(first_line) > 1024 * 1024:
                continue
            event = json.loads(first_line)
            if not isinstance(event, dict):
                continue
            directories = event.get("directories")
            if event.get("sessionId") != session_id or not isinstance(directories, list):
                continue
            resolved_directories = {
                Path(item).expanduser().resolve()
                for item in directories
                if isinstance(item, str) and item
            }
            if workspace_resolved in resolved_directories:
                matches.append(candidate)
        except (ArchivePackageV3Error, OSError, UnicodeError, json.JSONDecodeError):
            continue
    if not matches:
        raise ArchivePackageV3Error("session_missing")
    if len(matches) != 1:
        raise ArchivePackageV3Error("session_ambiguous")
    return matches[0]


def snapshot_session_file(path: Path) -> SessionFileSnapshot:
    path = Path(path)
    try:
        details = _regular_file(path)
    except ArchivePackageV3Error as error:
        if error.code == "file_missing":
            return SessionFileSnapshot(str(path), False, None, None, 0, None, hashlib.sha256(b"").hexdigest())
        raise
    return SessionFileSnapshot(
        path=str(path),
        exists=True,
        device=details.st_dev,
        inode=details.st_ino,
        size=details.st_size,
        mtime_ns=details.st_mtime_ns,
        prefix_sha256=sha256_file(path, limit=details.st_size),
    )


def _same_file(details: os.stat_result, snapshot: SessionFileSnapshot) -> bool:
    return details.st_dev == snapshot.device and details.st_ino == snapshot.inode


def write_session_slice(
    session_path: Path,
    destination: Path,
    *,
    start: int | None = None,
    end: int | None = None,
    start_snapshot: SessionFileSnapshot | None = None,
    root: Path | None = None,
) -> SessionSlice:
    """Write one stable ``[start:end)`` session slice and reject append races."""

    session_path = Path(session_path)
    destination = Path(destination)
    baseline = start_snapshot
    if baseline is not None and Path(baseline.path) != session_path:
        raise ArchivePackageV3Error("session_snapshot_path_mismatch")
    expected_start = baseline.size if baseline and baseline.exists else 0
    if start is None:
        start = expected_start
    if baseline is not None and start != expected_start:
        raise ArchivePackageV3Error("session_slice_start_mismatch")
    if start < 0 or (end is not None and end < start):
        raise ArchivePackageV3Error("session_slice_invalid")

    try:
        before = _regular_file(session_path)
    except ArchivePackageV3Error as error:
        raise ArchivePackageV3Error("session_missing") from error
    if baseline and baseline.exists:
        if not _same_file(before, baseline):
            raise ArchivePackageV3Error("session_replaced")
        if before.st_size < baseline.size:
            raise ArchivePackageV3Error("session_truncated")
        if sha256_file(session_path, limit=baseline.size) != baseline.prefix_sha256:
            raise ArchivePackageV3Error("session_prefix_mismatch")
    if end is None:
        end = before.st_size
    if before.st_size < end:
        raise ArchivePackageV3Error("session_truncated")

    prefix_digest = hashlib.sha256()
    payload_parts: list[bytes] = []
    with session_path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ArchivePackageV3Error("session_replaced")
        position = 0
        while position < end:
            chunk = handle.read(min(1024 * 1024, end - position))
            if not chunk:
                raise ArchivePackageV3Error("session_truncated")
            prefix_digest.update(chunk)
            chunk_end = position + len(chunk)
            if chunk_end > start:
                payload_parts.append(chunk[max(0, start - position) :])
            position = chunk_end
    payload = b"".join(payload_parts)
    if len(payload) != end - start:
        raise ArchivePackageV3Error("session_truncated")
    after = _regular_file(session_path)
    if (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino):
        raise ArchivePackageV3Error("session_replaced")
    if after.st_size < end:
        raise ArchivePackageV3Error("session_truncated")
    if sha256_file(session_path, limit=end) != prefix_digest.hexdigest():
        raise ArchivePackageV3Error("session_prefix_mismatch")
    if baseline and baseline.exists and sha256_file(session_path, limit=baseline.size) != baseline.prefix_sha256:
        raise ArchivePackageV3Error("session_prefix_mismatch")

    atomic_write_bytes(destination, payload, root=root)
    return SessionSlice(
        source_path=str(session_path),
        destination_path=str(destination),
        start=start,
        end=end,
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def capture_session_slice(
    session_path: Path,
    destination: Path,
    start_snapshot: SessionFileSnapshot,
    *,
    root: Path | None = None,
) -> SessionSlice:
    return write_session_slice(
        session_path, destination, start_snapshot=start_snapshot, root=root
    )


def _event_type(event: dict[str, Any]) -> str:
    for key in ("type", "eventType", "event_type", "kind", "name"):
        value = event.get(key)
        if isinstance(value, str) and value:
            return value
    return "unknown"


def _walk_dicts(value: object):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk_dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_dicts(item)


def _integer(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _first_integer(value: dict[str, Any], names: tuple[str, ...]) -> int | None:
    for name in names:
        selected = _integer(value.get(name))
        if selected is not None:
            return selected
    return None


def _normalized_usage(value: dict[str, Any]) -> dict[str, int]:
    aliases = {
        "promptTokenCount": "input_tokens",
        "prompt_tokens": "input_tokens",
        "inputTokens": "input_tokens",
        "input_tokens": "input_tokens",
        "candidatesTokenCount": "output_tokens",
        "completion_tokens": "output_tokens",
        "outputTokens": "output_tokens",
        "output_tokens": "output_tokens",
        "cachedContentTokenCount": "cache_read_tokens",
        "cacheReadTokens": "cache_read_tokens",
        "cache_read_input_tokens": "cache_read_tokens",
        "cached_tokens": "cache_read_tokens",
        "cacheCreationTokens": "cache_write_tokens",
        "cache_creation_input_tokens": "cache_write_tokens",
        "cacheWriteTokens": "cache_write_tokens",
        "thoughtsTokenCount": "reasoning_tokens",
        "reasoningTokens": "reasoning_tokens",
        "totalTokenCount": "total_tokens",
        "totalTokens": "total_tokens",
        "total_tokens": "total_tokens",
    }
    output: dict[str, int] = {}
    for key, item in value.items():
        if isinstance(item, int) and not isinstance(item, bool) and key in aliases:
            output[aliases[key]] = item
        elif isinstance(item, dict) and key in {
            "input_tokens_details",
            "output_tokens_details",
        }:
            output.update(_normalized_usage(item))
    return output


def _anchor(value: dict[str, Any], *, line: int) -> dict[str, object]:
    allowed = (
        "id",
        "uuid",
        "promptId",
        "prompt_id",
        "timestamp",
        "createdAt",
        "finishReason",
        "finish_reason",
        "type",
        "eventType",
        "kind",
        "path",
        "snapshotId",
        "snapshot_id",
    )
    return {"line": line, **{key: value[key] for key in allowed if key in value}}


def _context_ratio(value: dict[str, Any], usage: dict[str, int]) -> float | None:
    for key in ("contextRatio", "context_ratio"):
        ratio = value.get(key)
        if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
            return float(ratio)
    limit = _first_integer(
        value,
        ("contextWindow", "context_window", "contextLimit", "maxContextTokens"),
    )
    used = usage.get("total_tokens") or usage.get("input_tokens")
    if limit and used is not None:
        return used / limit
    return None


def parse_qoder_jsonl(source: Path | bytes | str) -> dict[str, object]:
    """Parse Qoder JSONL without retaining prompt or assistant message bodies."""

    if isinstance(source, Path):
        raw = source.read_bytes()
    elif isinstance(source, bytes):
        raw = source
    else:
        raw = source.encode("utf-8")
    lines = raw.splitlines()
    event_counts: dict[str, int] = {}
    parse_errors: list[dict[str, object]] = []
    compact_boundaries: list[dict[str, object]] = []
    usage_records: list[dict[str, object]] = []
    unknown_events: list[dict[str, object]] = []
    external_users: list[dict[str, object]] = []
    terminal_assistant: dict[str, object] | None = None
    last_prompt: dict[str, object] | None = None
    file_history: list[dict[str, object]] = []
    tool_use_count = 0
    tool_result_count = 0
    ratios: list[float] = []

    known_fragments = (
        "session",
        "message",
        "user",
        "assistant",
        "tool",
        "usage",
        "compact",
        "prompt",
        "file",
        "history",
    )
    for line_number, line in enumerate(lines, start=1):
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise TypeError("event is not an object")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
            parse_errors.append(
                {"line": line_number, "error": type(error).__name__}
            )
            continue
        event_type = _event_type(event)
        event_counts[event_type] = event_counts.get(event_type, 0) + 1
        lowered_type = event_type.casefold().replace("_", "-")
        if not any(fragment in lowered_type for fragment in known_fragments):
            unknown_events.append(
                {
                    "line": line_number,
                    "event_type": event_type,
                    "keys": sorted(str(key) for key in event),
                    "anchor": _anchor(event, line=line_number),
                }
            )

        if lowered_type == "last-prompt":
            last_prompt = _anchor(event, line=line_number)

        seen_compactions: set[int] = set()
        seen_usage: set[int] = set()
        for value in _walk_dicts(event):
            identity = id(value)
            compact_keys = {
                "trigger": value.get("trigger"),
                "preTokens": _first_integer(value, ("preTokens", "pre_tokens")),
                "postTokens": _first_integer(value, ("postTokens", "post_tokens")),
                "messagesSummarized": _first_integer(
                    value, ("messagesSummarized", "messages_summarized")
                ),
            }
            if (
                any(item is not None for item in compact_keys.values())
                and any(key in value for key in ("preTokens", "pre_tokens", "postTokens", "post_tokens", "messagesSummarized", "messages_summarized"))
                and identity not in seen_compactions
            ):
                seen_compactions.add(identity)
                compact_boundaries.append(
                    {"line": line_number, **compact_keys}
                )

            for usage_key in ("usage", "usageMetadata", "tokenUsage"):
                usage_value = value.get(usage_key)
                if not isinstance(usage_value, dict) or id(usage_value) in seen_usage:
                    continue
                normalized = _normalized_usage(usage_value)
                if normalized:
                    seen_usage.add(id(usage_value))
                    ratio = _context_ratio(value, normalized)
                    record: dict[str, object] = {
                        "line": line_number,
                        "tokens": normalized,
                    }
                    if ratio is not None:
                        record["context_ratio"] = ratio
                        ratios.append(ratio)
                    usage_records.append(record)

            role = value.get("role")
            if role == "user" and any(
                isinstance(value.get(key), str)
                for key in ("uuid", "promptId", "prompt_id")
            ):
                external_users.append(_anchor(value, line=line_number))
            if role == "assistant":
                terminal_assistant = _anchor(value, line=line_number)
            value_type = _event_type(value).casefold().replace("_", "-")
            if "file-history" in value_type or "fileHistory" in value or "file_history" in value:
                file_history.append(_anchor(value, line=line_number))
            if value_type in {"tool-use", "tool-call", "tooluse"} or "toolUse" in value or "tool_call" in value:
                tool_use_count += 1
            if value_type in {"tool-result", "tool-response", "toolresult"} or "toolResult" in value or "tool_result" in value:
                tool_result_count += 1

    totals: dict[str, int] = {}
    for record in usage_records:
        for key, value in record["tokens"].items():
            totals[key] = totals.get(key, 0) + value
    return {
        "line_count": len(lines),
        "parsed_event_count": sum(event_counts.values()),
        "event_counts": event_counts,
        "parse_errors": parse_errors,
        "compact_boundaries": compact_boundaries,
        "usage": {"records": usage_records, "totals": totals},
        "context_ratio": {
            "final": ratios[-1] if ratios else None,
            "max": max(ratios) if ratios else None,
        },
        "semantic_anchors": {
            "external_users": external_users,
            "terminal_assistant": terminal_assistant,
            "last_prompt": last_prompt,
            "file_history_snapshots": file_history,
            "tool_use_count": tool_use_count,
            "tool_result_count": tool_result_count,
        },
        "unknown_events": unknown_events,
    }


def parse_qoder_session(source: Path | bytes | str) -> dict[str, object]:
    return parse_qoder_jsonl(source)


def _file_record(path: Path, relative: str) -> dict[str, object]:
    details = _regular_file(path)
    return {
        "path": relative,
        "size": details.st_size,
        "sha256": sha256_file(path),
    }


def file_reference(root: Path, path: Path) -> dict[str, object]:
    root = Path(root)
    path = Path(path)
    return _file_record(path, _relative_path(root, path))


def _copy_regular_file(source: Path, target: Path) -> None:
    before = _regular_file(source)
    with source.open("rb") as reader, target.open("xb") as writer:
        opened = os.fstat(reader.fileno())
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ArchivePackageV3Error("source_replaced", str(source))
        shutil.copyfileobj(reader, writer, length=1024 * 1024)
        writer.flush()
        os.fsync(writer.fileno())
    after = _regular_file(source)
    if (
        (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        != (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    ):
        raise ArchivePackageV3Error("source_changed", str(source))


def _make_read_only(root: Path) -> None:
    files = walk_regular_files(root)
    for _, path in files:
        os.chmod(path, 0o444)
    directories = [path for path in root.rglob("*") if path.is_dir()]
    for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        os.chmod(path, 0o555)
    os.chmod(root, 0o555)


def _is_read_only(path: Path) -> bool:
    return not bool(path.stat().st_mode & 0o222)


def verify_checkpoint(root: Path, *, require_read_only: bool = True) -> dict[str, object]:
    root = Path(root)
    try:
        if root.is_symlink() or not root.is_dir():
            raise ArchivePackageV3Error("checkpoint_invalid")
        if (root / CHECKPOINT_STAGE_MARKER).exists():
            raise ArchivePackageV3Error("checkpoint_stage_marker_present")
        manifest_path = root / CHECKPOINT_MANIFEST_NAME
        manifest_raw = manifest_path.read_bytes()
        manifest = json.loads(manifest_raw)
        if not isinstance(manifest, dict) or canonical_json(manifest) != manifest_raw:
            raise ArchivePackageV3Error("checkpoint_invalid")
        if (
            manifest.get("format") != "archive-v3-checkpoint"
            or manifest.get("version") != FORMAT_VERSION
            or manifest.get("excluded_directories")
            != sorted(EXCLUDED_DIRECTORY_NAMES)
        ):
            raise ArchivePackageV3Error("checkpoint_invalid")
        expected = manifest.get("files")
        if not isinstance(expected, list) or not expected:
            raise ArchivePackageV3Error("checkpoint_invalid")
        observed = [
            _file_record(path, relative)
            for relative, path in walk_regular_files(
                root,
                excluded={CHECKPOINT_MANIFEST_NAME, CHECKPOINT_STAGE_MARKER},
                exclude_dependencies=False,
            )
        ]
        if expected != observed:
            raise ArchivePackageV3Error("checkpoint_verification_failed")
        entry_path = safe_relative_path(str(manifest.get("entry_path") or ""))
        if entry_path not in {item["path"] for item in expected} or entry_path == CHECKPOINT_METADATA_NAME:
            raise ArchivePackageV3Error("checkpoint_invalid")
        metadata = json.loads((root / CHECKPOINT_METADATA_NAME).read_bytes())
        if metadata.get("checkpoint_id") != manifest.get("checkpoint_id") or metadata.get("entry_path") != entry_path:
            raise ArchivePackageV3Error("checkpoint_invalid")
        if require_read_only:
            paths = [root, *(path for path in root.rglob("*") if path.is_dir())]
            paths.extend(path for _, path in walk_regular_files(root))
            if not all(_is_read_only(path) for path in paths):
                raise ArchivePackageV3Error("checkpoint_mutable")
        return {
            "checkpoint_id": manifest["checkpoint_id"],
            "entry_path": entry_path,
            "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
            "artifact_sha256": hashlib.sha256(canonical_json(expected)).hexdigest(),
            "file_count": len(expected),
            "files": expected,
        }
    except ArchivePackageV3Error:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ArchivePackageV3Error("checkpoint_invalid") from error


def publish_checkpoint(
    workspace: Path,
    checkpoints_root: Path,
    checkpoint_id: str,
    *,
    metadata: dict[str, object] | None = None,
    previous_checkpoint: Path | None = None,
    entry_path: str = DEFAULT_ENTRY_PATH,
) -> dict[str, object]:
    workspace = Path(workspace)
    checkpoints_root = Path(checkpoints_root)
    checkpoint_name = safe_relative_path(checkpoint_id)
    if "/" in checkpoint_name:
        raise ArchivePackageV3Error("checkpoint_id_invalid")
    entry_path = safe_relative_path(entry_path)
    if checkpoints_root.exists():
        details = checkpoints_root.lstat()
        if checkpoints_root.is_symlink() or not stat.S_ISDIR(details.st_mode):
            raise ArchivePackageV3Error("unsafe_root")
    else:
        checkpoints_root.mkdir(parents=True, mode=0o700)
    final = checkpoints_root / checkpoint_name
    stage = checkpoints_root / f".{checkpoint_name}.{uuid.uuid4().hex}.stage"
    if final.exists() or final.is_symlink():
        raise ArchivePackageV3Error("checkpoint_collision")

    previous_name: str | None = None
    if previous_checkpoint is not None:
        previous_checkpoint = Path(previous_checkpoint)
        verify_checkpoint(previous_checkpoint)
        previous_name = previous_checkpoint.name

    stage.mkdir(mode=0o700)
    try:
        atomic_write_json(
            stage / CHECKPOINT_STAGE_MARKER,
            {"checkpoint_id": checkpoint_id},
            root=stage,
        )
        workspace_files = walk_regular_files(workspace)
        if entry_path not in {relative for relative, _ in workspace_files}:
            raise ArchivePackageV3Error("index_missing")
        for relative, source in workspace_files:
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            _copy_regular_file(source, target)
        checkpoint_metadata = {
            "format": "archive-v3-checkpoint",
            "version": FORMAT_VERSION,
            "checkpoint_id": checkpoint_id,
            "entry_path": entry_path,
            "previous_checkpoint": previous_name,
            "metadata": metadata or {},
        }
        atomic_write_json(
            stage / CHECKPOINT_METADATA_NAME, checkpoint_metadata, root=stage
        )
        files = [
            _file_record(path, relative)
            for relative, path in walk_regular_files(
                stage,
                excluded={CHECKPOINT_MANIFEST_NAME, CHECKPOINT_STAGE_MARKER},
            )
        ]
        manifest = {
            "format": "archive-v3-checkpoint",
            "version": FORMAT_VERSION,
            "checkpoint_id": checkpoint_id,
            "entry_path": entry_path,
            "excluded_directories": sorted(EXCLUDED_DIRECTORY_NAMES),
            "files": files,
        }
        atomic_write_json(stage / CHECKPOINT_MANIFEST_NAME, manifest, root=stage)
        (stage / CHECKPOINT_STAGE_MARKER).unlink()
        verify_checkpoint(stage, require_read_only=False)
        _make_read_only(stage)
        verify_checkpoint(stage)
        os.replace(stage, final)
        _fsync_directory(checkpoints_root)
        result = verify_checkpoint(final)
        return {**result, "path": str(final), "previous_checkpoint": previous_name}
    except Exception:
        if stage.exists() and not stage.is_symlink():
            try:
                os.chmod(stage, 0o700)
                for path in stage.rglob("*"):
                    try:
                        os.chmod(path, 0o700 if path.is_dir() else 0o600)
                    except OSError:
                        pass
                shutil.rmtree(stage)
            except OSError:
                pass
        raise


def build_package_manifest(
    root: Path, *, metadata: dict[str, object] | None = None
) -> dict[str, object]:
    files = [
        _file_record(path, relative)
        for relative, path in walk_regular_files(
            Path(root),
            excluded={PACKAGE_MANIFEST_NAME, PACKAGE_STAGE_NAME},
            exclude_dependencies=False,
        )
    ]
    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "metadata": metadata or {},
        "files": files,
    }


def verify_package(root: Path) -> dict[str, object]:
    root = Path(root)
    try:
        if root.is_symlink() or not root.is_dir():
            raise ArchivePackageV3Error("package_invalid")
        if (root / PACKAGE_STAGE_NAME).exists():
            raise ArchivePackageV3Error("package_stage_marker_present")
        raw = (root / PACKAGE_MANIFEST_NAME).read_bytes()
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or canonical_json(manifest) != raw:
            raise ArchivePackageV3Error("package_invalid")
        if manifest.get("format") != FORMAT_NAME or manifest.get("version") != FORMAT_VERSION:
            raise ArchivePackageV3Error("package_invalid")
        expected = manifest.get("files")
        metadata = manifest.get("metadata")
        if not isinstance(expected, list) or not isinstance(metadata, dict):
            raise ArchivePackageV3Error("package_invalid")
        observed = build_package_manifest(root, metadata=metadata)["files"]
        if expected != observed:
            raise ArchivePackageV3Error("package_verification_failed")
        return {
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "file_count": len(expected),
            "total_bytes": sum(int(item["size"]) for item in expected),
            "manifest": manifest,
        }
    except ArchivePackageV3Error:
        raise
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ArchivePackageV3Error("package_invalid") from error


def finalize_package(
    stage_root: Path,
    final_root: Path | None = None,
    *,
    metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    stage_root = Path(stage_root)
    if stage_root.name != PACKAGE_STAGE_NAME:
        raise ArchivePackageV3Error("package_stage_invalid")
    final_root = Path(final_root) if final_root is not None else stage_root.parent / PACKAGE_FINAL_NAME
    if final_root.parent.resolve() != stage_root.parent.resolve():
        raise ArchivePackageV3Error("path_outside_root")
    if final_root.name != PACKAGE_FINAL_NAME:
        raise ArchivePackageV3Error("package_final_invalid")
    if final_root.exists() or final_root.is_symlink():
        raise ArchivePackageV3Error("package_collision")
    marker = stage_root / PACKAGE_STAGE_NAME
    if marker.exists() or marker.is_symlink():
        _regular_file(marker)
    manifest = build_package_manifest(stage_root, metadata=metadata)
    atomic_write_json(
        stage_root / PACKAGE_MANIFEST_NAME, manifest, root=stage_root
    )
    if marker.exists():
        marker.unlink()
    verify_package(stage_root)
    _fsync_directory(stage_root)
    os.replace(stage_root, final_root)
    _fsync_directory(final_root.parent)
    try:
        return {**verify_package(final_root), "path": str(final_root)}
    except Exception:
        if final_root.exists() and not stage_root.exists():
            os.replace(final_root, stage_root)
            _fsync_directory(stage_root.parent)
        raise


def artifact_reference(
    state: str,
    *,
    completeness: float | bool | str,
    confidence: float | str,
    source_refs: Iterable[str] = (),
    notes: Iterable[str] = (),
) -> dict[str, object]:
    if state not in ARTIFACT_STATES:
        raise ArchivePackageV3Error("artifact_state_invalid")
    refs = [safe_relative_path(item) for item in source_refs]
    return {
        "status": state,
        "completeness": completeness,
        "confidence": confidence,
        "source_refs": refs,
        "notes": [str(item) for item in notes],
    }


def session_snapshot_dict(
    snapshot: SessionFileSnapshot,
    *,
    include_path: bool = True,
) -> dict[str, object]:
    payload = asdict(snapshot)
    if not include_path:
        payload.pop("path", None)
    return payload


def session_slice_dict(session_slice: SessionSlice) -> dict[str, object]:
    return {
        "start": session_slice.start,
        "end": session_slice.end,
        "size": session_slice.size,
        "sha256": session_slice.sha256,
    }
