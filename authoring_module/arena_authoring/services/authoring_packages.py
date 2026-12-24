"""Portable, round-trippable archives for a complete authoring task and every Harness Build."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import os
import re
import secrets
import shutil
import stat
import uuid
import zipfile
from collections import deque
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from arena_authoring.config import HARNESS_DEFINITIONS, settings
from arena_authoring.models import (
    AuthoringAttemptEvent,
    AuthoringCheckpoint,
    AuthoringLane,
    AuthoringLaneExecution,
    AuthoringLaneSet,
    AuthoringRoundAttempt,
    DraftEditEvent,
    DraftRound,
    DraftTask,
)
from arena_authoring.services import authoring_checkpoints, authoring_exports, authoring_execution, authoring_lanes
from arena_authoring.services.attempt_logs import HEADER as ATTEMPT_LOG_HEADER, ToolProgressEncoder, iter_log_lines
from arena_authoring.services.token_usage import aggregate_usage, export_token_usage, log_time_span


FORMAT_NAME = "arena-authoring-task-package"
FORMAT_VERSION = 2
SUPPORTED_VERSIONS = {1, FORMAT_VERSION}
MANIFEST_NAME = "manifest.json"
MARKER_NAME = ".arena-task-package.json"
ACTIVE_ATTEMPT_STATES = {"starting", "running", "publishing", "cancelling"}


class AuthoringPackageError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _safe_relative(value: str) -> bool:
    if not value or value.startswith(("/", "\\")):
        return False
    parts = value.replace("\\", "/").split("/")
    return all(part not in {"", ".", ".."} and ":" not in part and "\x00" not in part for part in parts)


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return normalized[:64] or "harness-build"


def _package_base() -> Path:
    return Path(settings.sandbox_dir).resolve() / "authoring-task-packages"


def _package_root(package_id: str) -> Path:
    try:
        uuid.UUID(package_id)
    except (TypeError, ValueError) as error:
        raise AuthoringPackageError("package_not_found") from error
    return _package_base() / package_id


def _package_zip(package_id: str) -> Path:
    return _package_base() / f"{package_id}.zip"


def _assets_root(draft_id: str) -> Path:
    try:
        uuid.UUID(draft_id)
    except (TypeError, ValueError) as error:
        raise AuthoringPackageError("package_invalid") from error
    return Path(settings.sandbox_dir).resolve() / "authoring-assets" / draft_id


def _iso(value) -> str | None:
    return value.isoformat() if value is not None else None


def _round_payload(round_item: DraftRound) -> dict:
    return {
        "id": round_item.id,
        "position": round_item.position,
        "turn_type": round_item.turn_type,
        "prompt": round_item.prompt,
    }


def _attempt_payload(attempt: AuthoringRoundAttempt) -> dict:
    return {
        "id": attempt.id,
        "round_position": attempt.round_position,
        "attempt_ordinal": attempt.attempt_ordinal,
        "status": attempt.status,
        "predecessor_checkpoint_id": attempt.predecessor_checkpoint_id,
        "prompt_sha256": attempt.prompt_sha256,
        "adapter_id": attempt.adapter_id,
        "adapter_version": attempt.adapter_version,
        "generation_parameters": attempt.generation_parameters_json,
        "environment_policy_id": attempt.environment_policy_id,
        "bounded_log": {
            "line_count": attempt.log_line_count,
            "byte_count": attempt.log_byte_count,
            "truncated": attempt.log_truncated,
        },
        "exit_code": attempt.exit_code,
        "terminal_reason": attempt.terminal_reason,
        "created_at": _iso(attempt.created_at),
        "started_at": _iso(attempt.started_at),
        "finished_at": _iso(attempt.finished_at),
        "events": [
            {
                "sequence": event.sequence,
                "event_type": event.event_type,
                "from_status": event.from_status,
                "to_status": event.to_status,
                "reason_code": event.reason_code,
                "message": event.message,
                "state_generation": event.state_generation,
                "metadata": event.metadata_json,
                "occurred_at": _iso(event.occurred_at),
            }
            for event in sorted(attempt.events, key=lambda item: item.sequence)
        ],
    }


def _normalized_usage(value: dict) -> dict[str, int]:
    aliases = {
        "promptTokenCount": "input_tokens",
        "prompt_tokens": "input_tokens",
        "inputTokens": "input_tokens",
        "candidatesTokenCount": "output_tokens",
        "completion_tokens": "output_tokens",
        "outputTokens": "output_tokens",
        "cachedContentTokenCount": "cache_read_tokens",
        "cachedReadTokens": "cache_read_tokens",
        "cacheReadTokens": "cache_read_tokens",
        "cache_read_input_tokens": "cache_read_tokens",
        "cached_read_tokens": "cache_read_tokens",
        "cached_input_tokens": "cache_read_tokens",
        "cached_tokens": "cache_read_tokens",
        "cacheCreationTokens": "cache_write_tokens",
        "cachedWriteTokens": "cache_write_tokens",
        "cacheWriteTokens": "cache_write_tokens",
        "cache_creation_input_tokens": "cache_write_tokens",
        "cache_write_input_tokens": "cache_write_tokens",
        "cached_write_tokens": "cache_write_tokens",
        "thoughtsTokenCount": "reasoning_tokens",
        "thoughtTokens": "reasoning_tokens",
        "thought_tokens": "reasoning_tokens",
        "reasoningTokens": "reasoning_tokens",
        "thinking_tokens": "reasoning_tokens",
        "totalTokenCount": "total_tokens",
        "totalTokens": "total_tokens",
    }
    normalized: dict[str, int] = {}
    for key, item in value.items():
        if isinstance(item, int) and not isinstance(item, bool):
            normalized[aliases.get(key, key)] = item
        elif isinstance(item, dict) and key in {"input_tokens_details", "output_tokens_details"}:
            normalized.update(_normalized_usage(item))
    return normalized


def _event_usage(event: dict) -> dict[str, int] | None:
    for key, value in event.items():
        if key in {"usage", "usageMetadata"} and isinstance(value, dict):
            normalized = _normalized_usage(value)
            if normalized:
                return normalized
        if isinstance(value, dict):
            nested = _event_usage(value)
            if nested:
                return nested
    return None


def _usage_from_lines(lines: list[str]) -> list[dict[str, int]]:
    usage: list[dict[str, int]] = []
    for line in lines:
        try:
            event = json.loads(line)
        except (TypeError, json.JSONDecodeError):
            continue
        selected = _event_usage(event) if isinstance(event, dict) else None
        if selected:
            usage.append(selected)
    return usage


def _conversation_document(attempt: AuthoringRoundAttempt, prompt: str, log_path: str, source: str) -> dict:
    return {
        "round_position": attempt.round_position,
        "attempt_ordinal": attempt.attempt_ordinal,
        "status": attempt.status,
        "input": {"role": "user", "content": prompt},
        "history": {
            "source": source,
            "log_path": log_path,
            "complete": source == "full_jsonl",
            "missing": source == "missing",
            "bounded_log_truncated": attempt.log_truncated,
        },
    }


_ACP_EVIDENCE_MARKERS = (
    '"acp_turn_start"', '"[redacted]_turn_start"',
    '"acp_session_update"', '"[redacted]_session_update"',
    '"acp_turn_complete"', '"[redacted]_turn_complete"',
)
_NON_ACP_TRACE_MARKERS = ('"desktop_turn_complete"', '"PLANNER_RESPONSE"')


def _execution_evidence(lines: Iterable[str]) -> dict:
    """Summarize which execution protocol an attempt log actually contains.

    Deliberately tolerant of the redacted event names old logs carry, and
    narrow about what counts as a conflicting trace: only explicit non-ACP
    markers (Antigravity Desktop trajectories) set ``non_acp_trace``.
    """
    evidence = {"lines": 0, "acp_events": False, "non_acp_trace": False}
    for line in lines:
        evidence["lines"] += 1
        if not evidence["acp_events"] and any(marker in line for marker in _ACP_EVIDENCE_MARKERS):
            evidence["acp_events"] = True
        if not evidence["non_acp_trace"] and any(marker in line for marker in _NON_ACP_TRACE_MARKERS):
            evidence["non_acp_trace"] = True
    return evidence


def _declared_execution_mode(adapter_id: str) -> str | None:
    for definition in HARNESS_DEFINITIONS:
        if definition.id == adapter_id and definition.authoring is not None:
            return definition.authoring.execution_mode
    return None


def _check_execution_evidence(adapter_id: str, evidence: dict) -> None:
    """Refuse a package that declares ACP but carries a non-ACP trajectory.

    Only a positive mismatch fails: a non-empty log with a known non-ACP trace
    marker and no ACP event at all. Unknown adapters, empty logs, legacy logs
    without per-turn markers and truncated tails pass unchanged.
    """
    if _declared_execution_mode(adapter_id) != "acp_process":
        return
    if evidence["lines"] == 0 or evidence["acp_events"]:
        return
    if evidence["non_acp_trace"]:
        raise AuthoringPackageError("adapter_evidence_mismatch")


def _pack_attempt_log(lines: Iterable[str]) -> tuple[bytes, list[str], dict]:
    encoder = ToolProgressEncoder()
    payload = bytearray()
    summary_lines = []
    evidence = {"lines": 0, "acp_events": False, "non_acp_trace": False}
    for line in iter_log_lines(lines):
        evidence["lines"] += 1
        if not evidence["acp_events"] and any(marker in line for marker in _ACP_EVIDENCE_MARKERS):
            evidence["acp_events"] = True
        if not evidence["non_acp_trace"] and any(marker in line for marker in _NON_ACP_TRACE_MARKERS):
            evidence["non_acp_trace"] = True
        if not payload:
            payload.extend((ATTEMPT_LOG_HEADER + "\n").encode("utf-8"))
        payload.extend((encoder.encode(line) + "\n").encode("utf-8"))
        if any(key in line for key in ('"usage"', '"usageMetadata"', '"arena_session_continuity"')):
            summary_lines.append(line)
    return bytes(payload), summary_lines, evidence


def _read_log_tail(path: Path) -> tuple[list[str], int, int, dict]:
    evidence = {"lines": 0, "acp_events": False, "non_acp_trace": False}
    if not path.is_file():
        return [], 0, 0, evidence
    tail: deque[tuple[str, int]] = deque()
    tail_bytes = 0
    line_count = 0
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in iter_log_lines(source):
            line_count += 1
            evidence["lines"] += 1
            if not evidence["acp_events"] and any(marker in line for marker in _ACP_EVIDENCE_MARKERS):
                evidence["acp_events"] = True
            if not evidence["non_acp_trace"] and any(marker in line for marker in _NON_ACP_TRACE_MARKERS):
                evidence["non_acp_trace"] = True
            size = len(line.encode("utf-8")) + 1
            if size > settings.authoring_log_max_bytes:
                continue
            while tail and (len(tail) >= 200 or tail_bytes + size > settings.authoring_log_max_bytes):
                _, dropped_size = tail.popleft()
                tail_bytes -= dropped_size
            tail.append((line, size))
            tail_bytes += size
    return [line for line, _ in tail], line_count, tail_bytes, evidence


def _session_continuity(lines: list[str]) -> dict | None:
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(event, dict) or event.get("type") != "arena_session_continuity":
            continue
        events.append({
            "mode": event.get("mode"),
            "session_id": event.get("session_id"),
            "previous_session_id": event.get("previous_session_id"),
            "reason": event.get("reason"),
        })
    return {"final": events[-1], "events": events} if events else None


async def _load_task(db: AsyncSession, draft_id: str) -> DraftTask:
    result = await db.execute(
        select(DraftTask)
        .where(DraftTask.id == draft_id)
        .options(
            selectinload(DraftTask.rounds),
            selectinload(DraftTask.edit_events),
            selectinload(DraftTask.lane_sets)
            .selectinload(AuthoringLaneSet.lanes)
            .selectinload(AuthoringLane.execution),
            selectinload(DraftTask.lane_sets)
            .selectinload(AuthoringLaneSet.lanes)
            .selectinload(AuthoringLane.attempts)
            .selectinload(AuthoringRoundAttempt.events),
            selectinload(DraftTask.lane_sets)
            .selectinload(AuthoringLaneSet.lanes)
            .selectinload(AuthoringLane.checkpoints),
        )
    )
    draft = result.unique().scalar_one_or_none()
    if draft is None:
        raise AuthoringPackageError("draft_not_found")
    return draft


def _checkpoint_entries(
    entries: dict[str, bytes],
    build_path: str,
    lane_set: AuthoringLaneSet,
    lane: AuthoringLane,
    checkpoint: AuthoringCheckpoint,
) -> dict:
    _, checkpoints_root = authoring_execution._lane_paths(lane_set.id, lane.ordinal)
    verified = authoring_checkpoints.verify_checkpoint(checkpoints_root, checkpoint)
    if not verified.valid or verified.root is None:
        raise AuthoringPackageError("checkpoint_invalid")
    raw_manifest = (verified.root / authoring_checkpoints.MANIFEST_NAME).read_bytes()
    manifest = json.loads(raw_manifest)
    prefix = f"{build_path}/checkpoints/cp{checkpoint.round_position}"
    excluded = []
    for item in manifest["files"]:
        relative = item["path"]
        reason = authoring_exports._excluded_reason(relative)
        if reason is not None:
            excluded.append({**item, "reason": reason})
            continue
        try:
            payload = authoring_exports._read_verified_file(
                verified.root, relative, item["size"], item["sha256"],
            )
        except ValueError as error:
            raise AuthoringPackageError("checkpoint_invalid") from error
        entries[f"{prefix}/game/{relative}"] = payload
    redirect = (
        "<!doctype html><meta charset=\"utf-8\">"
        f"<meta http-equiv=\"refresh\" content=\"0;url=game/{html.escape(checkpoint.entry_path, quote=True)}\">"
        f"<a href=\"game/{html.escape(checkpoint.entry_path, quote=True)}\">Open checkpoint</a>"
    ).encode("utf-8")
    entries[f"{prefix}/index.html"] = redirect
    entries[f"{prefix}/checkpoint.json"] = _canonical_json({
        "source_checkpoint_id": checkpoint.id,
        "source_attempt_id": checkpoint.attempt_id,
        "source_predecessor_checkpoint_id": checkpoint.predecessor_checkpoint_id,
        "round_position": checkpoint.round_position,
        "prompt_sha256": checkpoint.prompt_sha256,
        "source_manifest_sha256": checkpoint.manifest_sha256,
        "source_artifact_sha256": checkpoint.artifact_sha256,
        "entry_path": checkpoint.entry_path,
        "file_count": checkpoint.file_count,
        "publish_state": checkpoint.publish_state,
        "published_at": _iso(checkpoint.published_at),
        "excluded": sorted(excluded, key=lambda item: item["path"]),
    })
    return {"round_position": checkpoint.round_position, "path": f"{prefix}/checkpoint.json"}


def _write_package_sync(root: Path, package_id: str, entries: dict[str, bytes]) -> dict:
    if root.exists() or root.is_symlink():
        raise AuthoringPackageError("package_collision")
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = root.parent / f".stage-{package_id}"
    if stage.exists():
        raise AuthoringPackageError("package_collision")
    stage.mkdir(mode=0o700)
    try:
        files = [
            {"path": path, "size": len(payload), "sha256": _sha256(payload)}
            for path, payload in sorted(entries.items())
        ]
        manifest = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "package_id": package_id,
            "files": files,
        }
        entries = {**entries, MANIFEST_NAME: _canonical_json(manifest)}
        marker = {"format": FORMAT_NAME, "version": FORMAT_VERSION, "package_id": package_id}
        entries[MARKER_NAME] = _canonical_json(marker)
        for relative, payload in sorted(entries.items()):
            if not _safe_relative(relative):
                raise AuthoringPackageError("package_invalid")
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        stage.rename(root)
        zip_path = _package_zip(package_id)
        temporary_zip = root.parent / f".{package_id}.zip.tmp"
        with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in sorted(item for item in root.rglob("*") if item.is_file()):
                archive.write(path, path.relative_to(root).as_posix())
        os.replace(temporary_zip, zip_path)
        return _verify_package_folder(root)
    except Exception:
        if stage.exists() and not stage.is_symlink():
            shutil.rmtree(stage, ignore_errors=True)
        raise


def _verify_package_folder(root: Path) -> dict:
    if root.is_symlink() or not root.is_dir():
        raise AuthoringPackageError("package_invalid")
    try:
        marker_path = root / MARKER_NAME
        manifest_path = root / MANIFEST_NAME
        if marker_path.is_symlink() or manifest_path.is_symlink():
            raise AuthoringPackageError("package_invalid")
        marker = json.loads(marker_path.read_bytes())
        manifest_raw = manifest_path.read_bytes()
        manifest = json.loads(manifest_raw)
        version = marker.get("version")
        if (
            type(version) is not int or version not in SUPPORTED_VERSIONS
            or marker != {"format": FORMAT_NAME, "version": version, "package_id": marker.get("package_id")}
        ):
            raise AuthoringPackageError("package_invalid")
        if (
            manifest.get("format") != FORMAT_NAME
            or manifest.get("version") != version
            or manifest.get("package_id") != marker.get("package_id")
        ):
            raise AuthoringPackageError("package_invalid")
        expected = {item["path"]: item for item in manifest.get("files", [])}
        observed = {}
        for path in root.rglob("*"):
            details = path.lstat()
            if path.is_symlink() or not (stat.S_ISDIR(details.st_mode) or stat.S_ISREG(details.st_mode)):
                raise AuthoringPackageError("package_invalid")
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            if relative in {MANIFEST_NAME, MARKER_NAME}:
                continue
            payload = path.read_bytes()
            observed[relative] = {"path": relative, "size": len(payload), "sha256": _sha256(payload)}
        if expected != observed:
            raise AuthoringPackageError("package_verification_failed")
        return {
            "package_id": marker["package_id"],
            "manifest_sha256": _sha256(manifest_raw),
            "file_count": len(expected),
            "total_bytes": sum(item["size"] for item in expected.values()),
        }
    except AuthoringPackageError:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise AuthoringPackageError("package_invalid") from error


async def export_task_package(db: AsyncSession, draft_id: str) -> dict:
    draft = await _load_task(db, draft_id)
    for lane_set in draft.lane_sets:
        for lane in lane_set.lanes:
            if any(attempt.status in ACTIVE_ATTEMPT_STATES for attempt in lane.attempts):
                raise AuthoringPackageError("execution_active")
    package_id = str(uuid.uuid4())
    entries: dict[str, bytes] = {}
    rounds = [_round_payload(item) for item in sorted(draft.rounds, key=lambda item: (item.position, item.id))]
    entries["task.json"] = _canonical_json({
        "source_draft_id": draft.id,
        "title": draft.title,
        "revision": draft.revision,
        "validation_status": draft.validation_status,
        "created_at": _iso(draft.created_at),
        "updated_at": _iso(draft.updated_at),
    })
    entries["rounds.json"] = _canonical_json({"rounds": rounds})
    entries["assets/manifest.json"] = _canonical_json({"files": []})
    source_assets = _assets_root(draft.id)
    asset_files = []
    if source_assets.exists():
        for source in sorted(source_assets.rglob("*")):
            if source.is_symlink() or (source.exists() and not source.is_file() and not source.is_dir()):
                raise AuthoringPackageError("asset_invalid")
            if not source.is_file():
                continue
            relative = source.relative_to(source_assets).as_posix()
            if not _safe_relative(relative):
                raise AuthoringPackageError("asset_invalid")
            payload = source.read_bytes()
            target = f"assets/files/{relative}"
            entries[target] = payload
            asset_files.append({"path": relative, "size": len(payload), "sha256": _sha256(payload)})
        entries["assets/manifest.json"] = _canonical_json({"files": asset_files})

    package_builds = []
    build_number = 0
    for lane_set in sorted(draft.lane_sets, key=lambda item: (item.created_at, item.id)):
        for lane in sorted(lane_set.lanes, key=lambda item: (item.ordinal, item.id)):
            build_number += 1
            build_path = f"builds/{build_number:03d}-{_slug(lane.adapter_id)}"
            prompt_by_round = {
                index: item.get("prompt", "")
                for index, item in enumerate(lane_set.frozen_snapshot_json.get("rounds", []), start=1)
            }
            attempts = sorted(lane.attempts, key=lambda item: (item.round_position, item.attempt_ordinal, item.id))
            attempt_documents = []
            usage_attempts = []
            usage_totals: dict[str, int] = {}
            usage_paths: list[Path] = []
            elapsed_by_round: dict[int, float] = {}
            for attempt in attempts:
                full_path = authoring_execution._attempt_log_path(lane_set.id, lane.ordinal, attempt.id)
                attempt_timing = None
                attempt_elapsed = None
                if full_path.is_file() and not full_path.is_symlink():
                    with full_path.open(encoding="utf-8", errors="replace") as log:
                        log_payload, summary_lines, evidence = _pack_attempt_log(log)
                    log_source = "full_jsonl"
                    _check_execution_evidence(lane.adapter_id, evidence)
                    usage_path = export_token_usage(
                        full_path,
                        attempt_id=attempt.id,
                        round_position=attempt.round_position,
                    )
                    usage_paths.append(usage_path)
                    exported_usage = json.loads(usage_path.read_text(encoding="utf-8"))
                    attempt_timing = exported_usage.get("timing")
                    attempt_elapsed = log_time_span(full_path)
                    if attempt_elapsed is not None:
                        elapsed_by_round[attempt.round_position] = max(
                            elapsed_by_round.get(attempt.round_position, 0.0),
                            attempt_elapsed,
                        )
                elif attempt.log_tail_json:
                    log_payload, summary_lines, evidence = _pack_attempt_log(attempt.log_tail_json)
                    log_source = "bounded_log_tail"
                else:
                    log_payload, summary_lines = b"", []
                    evidence = {"lines": 0, "acp_events": False, "non_acp_trace": False}
                    log_source = "missing"
                stem = f"round-{attempt.round_position:02d}/attempt-{attempt.attempt_ordinal:02d}"
                log_path = f"logs/{stem}.jsonl"
                entries[f"{build_path}/{log_path}"] = log_payload
                conversation = _conversation_document(
                    attempt, prompt_by_round.get(attempt.round_position, ""), log_path, log_source,
                )
                entries[f"{build_path}/conversations/{stem}.json"] = _canonical_json(conversation)
                usage = _usage_from_lines(summary_lines)
                selected_usage = usage[-1] if usage else None
                if selected_usage:
                    for key, value in selected_usage.items():
                        if isinstance(value, int) and not isinstance(value, bool):
                            usage_totals[key] = usage_totals.get(key, 0) + value
                usage_attempts.append({
                    "source_attempt_id": attempt.id,
                    "round_position": attempt.round_position,
                    "attempt_ordinal": attempt.attempt_ordinal,
                    "usage": selected_usage,
                    "timing": attempt_timing,
                    "elapsed_seconds": round(attempt_elapsed, 3) if attempt_elapsed is not None else None,
                    "source": log_source,
                    "execution_evidence": evidence,
                })
                attempt_documents.append({
                    **_attempt_payload(attempt),
                    "log_source": log_source,
                    "log_path": log_path,
                    "session_continuity": _session_continuity(summary_lines),
                })
            aggregated = aggregate_usage(usage_paths) if usage_paths else None
            entries[f"{build_path}/token-usage.json"] = _canonical_json({
                "complete": all(item["usage"] is not None for item in usage_attempts),
                "totals": usage_totals,
                "timing": aggregated["timing"] if aggregated is not None else None,
                "elapsed_seconds": round(sum(elapsed_by_round.values()), 3) if elapsed_by_round else None,
                "elapsed_by_round": {
                    str(key): round(value, 3) for key, value in sorted(elapsed_by_round.items())
                },
                "attempts": usage_attempts,
            })
            checkpoint_documents = []
            for checkpoint in sorted(lane.checkpoints, key=lambda item: (item.round_position, item.id)):
                checkpoint_documents.append(_checkpoint_entries(entries, build_path, lane_set, lane, checkpoint))
            execution = lane.execution
            build_document = {
                "source_lane_set_id": lane_set.id,
                "source_lane_id": lane.id,
                "source_lane_ordinal": lane.ordinal,
                "source_lane_label": lane.label,
                "draft_revision": lane_set.draft_revision,
                "created_at": _iso(lane_set.created_at),
                "initialization_state": lane_set.initialization_state,
                "task_snapshot": lane_set.frozen_snapshot_json,
                "harness": {
                    "adapter_id": lane.adapter_id,
                    "adapter_version": lane.adapter_version,
                    "adapter_snapshot": lane.adapter_snapshot_json,
                    "generation_parameters": lane.generation_parameters_json,
                    "environment_policy_id": lane.environment_policy_id,
                },
                "execution": {
                    "status": execution.status if execution else "ready",
                    "next_round_position": execution.next_round_position if execution else 1,
                    "blocking_reason_code": execution.blocking_reason_code if execution else None,
                    "state_generation": execution.state_generation if execution else 0,
                    "evidence": {
                        "declared_execution_mode": _declared_execution_mode(lane.adapter_id),
                        "acp_attempts": sum(
                            1 for item in usage_attempts if item["execution_evidence"]["acp_events"]
                        ),
                        "non_acp_trace_attempts": sum(
                            1 for item in usage_attempts if item["execution_evidence"]["non_acp_trace"]
                        ),
                    },
                },
                "attempts": attempt_documents,
                "checkpoints": checkpoint_documents,
            }
            entries[f"{build_path}/build.json"] = _canonical_json(build_document)
            package_builds.append({
                "number": build_number,
                "path": build_path,
                "adapter_id": lane.adapter_id,
                "adapter_version": lane.adapter_version,
                "rounds": len(lane_set.frozen_snapshot_json.get("rounds", [])),
                "checkpoints": len(checkpoint_documents),
            })
    entries["package.json"] = _canonical_json({
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "package_id": package_id,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "task": "task.json",
        "rounds": "rounds.json",
        "assets": "assets/manifest.json",
        "builds": package_builds,
    })
    if len(entries) > settings.authoring_export_max_files or sum(len(value) for value in entries.values()) > settings.authoring_export_max_bytes:
        raise AuthoringPackageError("package_quota")
    verified = await asyncio.to_thread(_write_package_sync, _package_root(package_id), package_id, entries)
    zip_path = _package_zip(package_id)
    return {
        **verified,
        "draft_id": draft.id,
        "folder_path": str(_package_root(package_id).resolve()),
        "zip_name": f"{_slug(draft.title)}-{package_id[:12]}.zip",
        "zip_size_bytes": zip_path.stat().st_size,
        "build_count": len(package_builds),
        "checkpoint_count": sum(item["checkpoints"] for item in package_builds),
    }


def resolve_package_download(package_id: str) -> tuple[Path, str]:
    root = _package_root(package_id)
    verified = _verify_package_folder(root)
    zip_path = _package_zip(package_id)
    if not zip_path.is_file() or zip_path.is_symlink():
        raise AuthoringPackageError("package_not_found")
    try:
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            expected = sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
            if names != expected or len(names) != len(set(names)):
                raise AuthoringPackageError("package_verification_failed")
            for name in expected:
                if archive.read(name) != (root / name).read_bytes():
                    raise AuthoringPackageError("package_verification_failed")
    except AuthoringPackageError:
        raise
    except (OSError, zipfile.BadZipFile) as error:
        raise AuthoringPackageError("package_verification_failed") from error
    package = json.loads((root / "package.json").read_bytes())
    task = json.loads((root / package["task"]).read_bytes())
    return zip_path, f"{_slug(task.get('title', 'task'))}-{verified['package_id'][:12]}.zip"


def package_task_identity(package_id: str) -> dict:
    root = _package_root(package_id)
    _verify_package_folder(root)
    package = _read_json(root, "package.json")
    return _read_json(root, str(package.get("task") or ""))


def _safe_extract_zip(archive_path: Path, destination: Path) -> Path:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            infos = archive.infolist()
            if len(infos) > settings.authoring_export_max_files:
                raise AuthoringPackageError("package_quota")
            total = 0
            for info in infos:
                name = info.filename.rstrip("/")
                if not name:
                    continue
                if not _safe_relative(name) or info.is_dir():
                    raise AuthoringPackageError("package_invalid")
                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    raise AuthoringPackageError("package_invalid")
                total += info.file_size
                if total > settings.authoring_export_max_bytes:
                    raise AuthoringPackageError("package_quota")
            destination.mkdir(mode=0o700, parents=True)
            for info in infos:
                target = destination / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        _verify_package_folder(destination)
        return destination
    except AuthoringPackageError:
        raise
    except (OSError, zipfile.BadZipFile) as error:
        raise AuthoringPackageError("package_invalid") from error


def stage_uploaded_zip(payload: bytes) -> Path:
    if not payload or len(payload) > settings.authoring_export_max_bytes:
        raise AuthoringPackageError("package_quota")
    base = Path(settings.sandbox_dir).resolve() / "authoring-package-imports"
    stage = base / str(uuid.uuid4())
    stage.mkdir(parents=True, mode=0o700)
    archive_path = stage / "upload.zip"
    archive_path.write_bytes(payload)
    extracted = stage / "package"
    try:
        return _safe_extract_zip(archive_path, extracted)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def remove_import_stage(package_root: Path) -> None:
    stage = package_root.parent
    imports_root = (Path(settings.sandbox_dir).resolve() / "authoring-package-imports").resolve()
    try:
        resolved = stage.resolve()
    except OSError:
        return
    if resolved.parent == imports_root and resolved.is_dir() and not resolved.is_symlink():
        shutil.rmtree(resolved, ignore_errors=True)


def _read_json(root: Path, relative: str) -> dict:
    if not _safe_relative(relative):
        raise AuthoringPackageError("package_invalid")
    try:
        value = json.loads((root / relative).read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise AuthoringPackageError("package_invalid") from error
    if not isinstance(value, dict):
        raise AuthoringPackageError("package_invalid")
    return value


def _round_fields(value: dict) -> dict:
    """Import only the fields used to replay one prompt."""
    if not isinstance(value, dict):
        raise AuthoringPackageError("package_invalid")
    return {key: value[key] for key in ("id", "position", "turn_type", "prompt") if key in value}


def read_package_rounds(root: Path, package: dict) -> dict:
    """Read the public rounds file or the legacy mixed metadata file."""
    relative = package.get("rounds") or package.get("rounds_and_scoring") or "rounds.json"
    if not isinstance(relative, str):
        raise AuthoringPackageError("package_invalid")
    rows = _read_json(root, relative).get("rounds")
    if not isinstance(rows, list):
        raise AuthoringPackageError("package_invalid")
    return {"rounds": [_round_fields(row) for row in rows]}


def _remap_snapshot(snapshot: dict, new_draft_id: str, id_map: dict[str, str]) -> dict:
    result = {
        key: snapshot[key]
        for key in ("title", "revision", "validation_status", "round_count", "created_at", "updated_at")
        if key in snapshot
    }
    result["id"] = new_draft_id
    result["issues"] = []
    result["rounds"] = [_round_fields(row) for row in snapshot.get("rounds", [])]
    for round_item in result["rounds"]:
        if isinstance(round_item.get("id"), str):
            round_item["id"] = id_map.setdefault(round_item["id"], str(uuid.uuid4()))
    return result


def _replace_workspace(workspace: Path, source: Path) -> None:
    replacement = workspace.parent / f".import-{uuid.uuid4().hex}"
    shutil.copytree(source, replacement)
    backup = workspace.parent / f".workspace-backup-{uuid.uuid4().hex}"
    os.replace(workspace, backup)
    try:
        os.replace(replacement, workspace)
    except Exception:
        os.replace(backup, workspace)
        raise
    shutil.rmtree(backup)


async def import_task_package(db: AsyncSession, folder: Path) -> dict:
    root = folder.resolve()
    verified = _verify_package_folder(root)
    package = _read_json(root, "package.json")
    if package.get("format") != FORMAT_NAME or package.get("version") != _read_json(root, MARKER_NAME)["version"]:
        raise AuthoringPackageError("package_version_unsupported")
    task = _read_json(root, package.get("task", ""))
    rounds_document = read_package_rounds(root, package)
    builds = package.get("builds")
    rounds = rounds_document.get("rounds")
    if not isinstance(builds, list) or not isinstance(rounds, list):
        raise AuthoringPackageError("package_invalid")
    build_records: list[dict] = []
    for build_ref in sorted(builds, key=lambda item: int(item.get("number") or 0)):
        build_path = str(build_ref.get("path") or "")
        build = _read_json(root, f"{build_path}/build.json")
        if str(build.get("execution", {}).get("status")) in ACTIVE_ATTEMPT_STATES:
            raise AuthoringPackageError("package_execution_active")
        source_lane_set_id = str(build.get("source_lane_set_id") or "")
        build_records.append({
            "ref": build_ref,
            "path": build_path,
            "build": build,
            "lane_set_key": source_lane_set_id or f"missing:{build_path}",
        })
    new_draft_id = str(uuid.uuid4())
    id_map: dict[str, str] = {str(task.get("source_draft_id", "")): new_draft_id}
    owned_roots: list[Path] = []
    assets_target = _assets_root(new_draft_id)
    try:
        async with db.begin():
            draft = DraftTask(
                id=new_draft_id,
                title=f"{str(task.get('title') or 'Imported task')}（导入）",
                revision=max(1, int(task.get("revision") or 1)),
                validation_status=str(task.get("validation_status") or "incomplete"),
            )
            db.add(draft)
            for round_data in sorted(rounds, key=lambda item: (item.get("position", 0), item.get("id", ""))):
                source_round_id = str(round_data.get("id") or uuid.uuid4())
                round_id = id_map.setdefault(source_round_id, str(uuid.uuid4()))
                round_item = DraftRound(
                    id=round_id,
                    draft_id=new_draft_id,
                    position=int(round_data.get("position") or 0),
                    turn_type=str(round_data.get("turn_type") or "build"),
                    prompt=str(round_data.get("prompt") or ""),
                )
                db.add(round_item)
            db.add(DraftEditEvent(
                draft_id=new_draft_id,
                revision=draft.revision,
                action="导入完整任务包",
                detail_json={"source_package_id": verified["package_id"], "source_draft_id": task.get("source_draft_id")},
            ))
            checkpoint_id_map: dict[str, str] = {}
            attempt_id_map: dict[str, str] = {}
            imported_builds = 0
            imported_checkpoints = 0
            grouped_builds: dict[str, list[dict]] = {}
            for record in build_records:
                grouped_builds.setdefault(record["lane_set_key"], []).append(record)
            build_contexts: list[dict] = []
            seen_source_lane_ids: set[str] = set()
            for lane_set_key, group in grouped_builds.items():
                first_build = group[0]["build"]
                lane_set_id = str(uuid.uuid4())
                source_lane_set_id = str(first_build.get("source_lane_set_id") or "")
                if source_lane_set_id:
                    id_map[source_lane_set_id] = lane_set_id
                snapshot = _remap_snapshot(first_build.get("task_snapshot") or {}, new_draft_id, id_map)
                lane_set = AuthoringLaneSet(
                    id=lane_set_id,
                    draft_id=new_draft_id,
                    draft_revision=int(first_build.get("draft_revision") or draft.revision),
                    frozen_snapshot_json=snapshot,
                    initialization_state="ready",
                )
                db.add(lane_set)
                inventory = []
                used_ordinals: set[int] = set()
                for group_position, record in enumerate(group, start=1):
                    build = record["build"]
                    source_lane_id = str(build.get("source_lane_id") or "")
                    if source_lane_id and source_lane_id in seen_source_lane_ids:
                        raise AuthoringPackageError("package_invalid")
                    if source_lane_id:
                        seen_source_lane_ids.add(source_lane_id)
                    lane_id = str(uuid.uuid4())
                    if source_lane_id:
                        id_map[source_lane_id] = lane_id
                    ordinal = int(build.get("source_lane_ordinal") or group_position)
                    if ordinal <= 0 or ordinal in used_ordinals:
                        ordinal = 1
                        while ordinal in used_ordinals:
                            ordinal += 1
                    used_ordinals.add(ordinal)
                    harness = build.get("harness") or {}
                    namespaces = {name: str(uuid.uuid4()) for name in ("workspace", "state", "log", "checkpoint")}
                    lane = AuthoringLane(
                        id=lane_id,
                        lane_set_id=lane_set_id,
                        ordinal=ordinal,
                        label=str(build.get("source_lane_label") or f"Lane {ordinal}"),
                        adapter_id=str(harness.get("adapter_id") or "imported-harness"),
                        adapter_version=str(harness.get("adapter_version") or "unknown"),
                        adapter_snapshot_json=harness.get("adapter_snapshot") if isinstance(harness.get("adapter_snapshot"), dict) else {},
                        generation_parameters_json=harness.get("generation_parameters") if isinstance(harness.get("generation_parameters"), dict) else {},
                        environment_policy_id=str(harness.get("environment_policy_id") or "imported-package"),
                        workspace_namespace=namespaces["workspace"],
                        state_namespace=namespaces["state"],
                        log_namespace=namespaces["log"],
                        checkpoint_namespace=namespaces["checkpoint"],
                    )
                    db.add(lane)
                    inventory.append({"ordinal": ordinal, "namespaces": namespaces})
                    build_contexts.append({**record, "lane_set": lane_set, "lane": lane})
                request_marker = secrets.token_hex(16)
                stage = authoring_lanes._provision_namespaces(lane_set_id, request_marker, inventory)
                final_root = authoring_lanes._owned_root(lane_set_id)
                authoring_lanes._publish_namespace_root(stage, final_root)
                owned_roots.append(final_root)
            for context in sorted(build_contexts, key=lambda item: int(item["ref"].get("number") or 0)):
                build_path = context["path"]
                build = context["build"]
                lane_set = context["lane_set"]
                lane = context["lane"]
                lane_set_id = lane_set.id
                lane_id = lane.id
                attempts_by_source: dict[str, AuthoringRoundAttempt] = {}
                for attempt_data in build.get("attempts", []):
                    source_attempt_id = str(attempt_data.get("id") or uuid.uuid4())
                    attempt_id = str(uuid.uuid4())
                    attempt_id_map[source_attempt_id] = attempt_id
                    bounded = attempt_data.get("bounded_log") or {}
                    log_relative = f"{build_path}/{attempt_data.get('log_path')}"
                    if not _safe_relative(log_relative):
                        raise AuthoringPackageError("package_invalid")
                    log_path = root / log_relative
                    try:
                        log_tail, line_count, tail_bytes, evidence = _read_log_tail(log_path)
                    except ValueError as error:
                        raise AuthoringPackageError("package_invalid") from error
                    _check_execution_evidence(lane.adapter_id, evidence)
                    attempt = AuthoringRoundAttempt(
                        id=attempt_id,
                        lane_id=lane_id,
                        round_position=int(attempt_data.get("round_position") or 1),
                        attempt_ordinal=int(attempt_data.get("attempt_ordinal") or 1),
                        status=str(attempt_data.get("status") or "interrupted"),
                        predecessor_checkpoint_id=None,
                        prompt_sha256=str(attempt_data.get("prompt_sha256") or "0" * 64),
                        adapter_id=str(attempt_data.get("adapter_id") or lane.adapter_id),
                        adapter_version=str(attempt_data.get("adapter_version") or lane.adapter_version),
                        generation_parameters_json=attempt_data.get("generation_parameters") if isinstance(attempt_data.get("generation_parameters"), dict) else {},
                        environment_policy_id=str(attempt_data.get("environment_policy_id") or lane.environment_policy_id),
                        owner_token=secrets.token_hex(16),
                        log_tail_json=log_tail,
                        log_line_count=int(bounded.get("line_count") or line_count),
                        log_byte_count=min(int(bounded.get("byte_count") or tail_bytes), settings.authoring_log_max_bytes),
                        log_truncated=(bool(bounded.get("truncated")) or len(log_tail) < line_count
                                       or attempt_data.get("log_source") != "full_jsonl"),
                        exit_code=attempt_data.get("exit_code"),
                        terminal_reason=attempt_data.get("terminal_reason"),
                    )
                    db.add(attempt)
                    attempts_by_source[source_attempt_id] = attempt
                    target_log = authoring_execution._attempt_log_path(lane_set_id, lane.ordinal, attempt_id)
                    if log_path.is_file():
                        shutil.copyfile(log_path, target_log)
                    else:
                        target_log.touch()
                    for event_data in attempt_data.get("events", []):
                        db.add(AuthoringAttemptEvent(
                            attempt_id=attempt_id,
                            sequence=int(event_data.get("sequence") or 1),
                            event_type=str(event_data.get("event_type") or "imported"),
                            from_status=event_data.get("from_status"),
                            to_status=event_data.get("to_status"),
                            reason_code=event_data.get("reason_code"),
                            message=event_data.get("message"),
                            state_generation=int(event_data.get("state_generation") or 0),
                            metadata_json=event_data.get("metadata") if isinstance(event_data.get("metadata"), dict) else {},
                        ))
                await db.flush()
                workspace, checkpoints_root = authoring_execution._lane_paths(lane_set_id, lane.ordinal)
                for checkpoint_ref in sorted(build.get("checkpoints", []), key=lambda item: int(item.get("round_position") or 0)):
                    metadata = _read_json(root, str(checkpoint_ref.get("path") or ""))
                    source_attempt_id = str(metadata.get("source_attempt_id") or "")
                    attempt = attempts_by_source.get(source_attempt_id)
                    if attempt is None:
                        raise AuthoringPackageError("package_invalid")
                    source_predecessor = metadata.get("source_predecessor_checkpoint_id")
                    attempt.predecessor_checkpoint_id = checkpoint_id_map.get(str(source_predecessor)) if source_predecessor else None
                    game = root / str(checkpoint_ref["path"]).removesuffix("checkpoint.json") / "game"
                    if game.is_symlink() or not game.is_dir():
                        raise AuthoringPackageError("package_invalid")
                    _replace_workspace(workspace, game)
                    publication = authoring_checkpoints.publish_checkpoint(workspace, checkpoints_root, attempt, lane_id)
                    source_checkpoint_id = str(metadata.get("source_checkpoint_id") or "")
                    checkpoint_id_map[source_checkpoint_id] = publication.id
                    db.add(AuthoringCheckpoint(
                        id=publication.id,
                        lane_id=lane_id,
                        round_position=attempt.round_position,
                        attempt_id=attempt.id,
                        predecessor_checkpoint_id=attempt.predecessor_checkpoint_id,
                        prompt_sha256=attempt.prompt_sha256,
                        manifest_sha256=publication.manifest_sha256,
                        artifact_sha256=publication.artifact_sha256,
                        entry_path=publication.entry_path,
                        file_count=publication.file_count,
                        publish_state="ready",
                    ))
                    imported_checkpoints += 1
                for attempt_data in build.get("attempts", []):
                    attempt = attempts_by_source.get(str(attempt_data.get("id") or ""))
                    source_predecessor = attempt_data.get("predecessor_checkpoint_id")
                    if attempt is not None and source_predecessor:
                        attempt.predecessor_checkpoint_id = checkpoint_id_map.get(str(source_predecessor))
                execution_data = build.get("execution") or {}
                db.add(AuthoringLaneExecution(
                    lane_id=lane_id,
                    status=str(execution_data.get("status") or "ready"),
                    next_round_position=int(execution_data.get("next_round_position") or 1),
                    active_attempt_id=None,
                    blocking_reason_code=execution_data.get("blocking_reason_code"),
                    state_generation=int(execution_data.get("state_generation") or 0),
                ))
                imported_builds += 1
            assets_manifest = _read_json(root, package.get("assets", ""))
            asset_files = assets_manifest.get("files", [])
            if asset_files:
                assets_target.mkdir(parents=True, mode=0o700)
                for item in asset_files:
                    relative = str(item.get("path") or "")
                    if not _safe_relative(relative):
                        raise AuthoringPackageError("asset_invalid")
                    source = root / "assets" / "files" / relative
                    payload = source.read_bytes()
                    if len(payload) != item.get("size") or _sha256(payload) != item.get("sha256"):
                        raise AuthoringPackageError("asset_invalid")
                    target = assets_target / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(payload)
        return {
            "package_id": verified["package_id"],
            "draft_id": new_draft_id,
            "title": draft.title,
            "build_count": imported_builds,
            "checkpoint_count": imported_checkpoints,
        }
    except Exception:
        await db.rollback()
        for owned_root in owned_roots:
            if owned_root.exists() and not owned_root.is_symlink():
                shutil.rmtree(owned_root, ignore_errors=True)
        if assets_target.exists() and not assets_target.is_symlink():
            shutil.rmtree(assets_target, ignore_errors=True)
        raise


async def import_task_package_from_folder(db: AsyncSession, folder_path: str) -> dict:
    if not folder_path or "\x00" in folder_path:
        raise AuthoringPackageError("package_invalid")
    return await import_task_package(db, Path(folder_path))
