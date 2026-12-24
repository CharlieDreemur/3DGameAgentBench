"""Materialize stable, game-named results from UUID-owned authoring lanes."""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from arena_authoring.config import settings
from arena_authoring.models import (
    AuthoringBatch,
    AuthoringBatchTarget,
    AuthoringLane,
)
from arena_authoring.services import authoring_execution
from arena_authoring.services.token_usage import (
    aggregate_usage,
    export_token_usage,
    log_time_span,
)


def _component(value: str) -> str:
    cleaned = "".join(
        character if character not in {"/", "\\", "\0", ":"} else "_"
        for character in value.strip()
    )
    return cleaned if cleaned not in {"", ".", ".."} else "unnamed"


def result_path(target: AuthoringBatchTarget) -> Path:
    return (
        settings.authoring_results_dir
        / _component(target.game_key)
        / _component(target.adapter_id)
        / target.batch_id
    ).resolve()


def _elapsed_and_config(log_paths: list[Path]) -> tuple[dict[int, float], dict | None]:
    """Collect per-round wall time and the harness's own effective config.

    Read back out of the attempt logs the runner already writes, so no harness
    needs a new reporting hook: ``arena_dsh_turn`` carries the elapsed seconds
    and the model actually selected, ``arena_dsh_service_config`` carries the
    resolved dsh generation config (context window, reasoning effort, max
    tokens, preset variant, binary version). A game that never reached a turn
    still reports whatever the lane knew, and ``None`` means "not captured".
    """
    elapsed: dict[int, float] = {}
    config: dict | None = None
    for log_path in log_paths:
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "arena_dsh_turn":
                seconds = event.get("elapsed_seconds")
                if type(seconds) in {int, float}:
                    position = int(event.get("round_position") or 0)
                    elapsed[position] = max(elapsed.get(position, 0.0), float(seconds))
                if config is None:
                    config = {
                        "preset": event.get("preset"),
                        "model": event.get("model"),
                        "status": "reported",
                    }
            elif kind == "arena_dsh_service_config" and isinstance(event.get("config"), dict):
                reported = dict(event["config"])
                if config is None:
                    config = {}
                config.setdefault("preset", None)
                config["binary_version"] = event.get("binary_version")
                config["service"] = reported
    return elapsed, config


def _harness_run(elapsed_by_round: dict[int, float], snapshot: dict | None) -> dict:
    """The adapter's own view of itself, for the run record.

    Taken from the lane snapshot rather than by asking the harness, because the
    snapshot is the arena's own record of what it dispatched and therefore does
    not depend on any harness keeping a stable reporting interface.
    """
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    elapsed_by_round = elapsed_by_round if isinstance(elapsed_by_round, dict) else {}
    return {
        "execution_mode": snapshot.get("execution_mode"),
        "display_name": snapshot.get("display_name"),
        "binary": snapshot.get("binary"),
        "binary_version": (snapshot.get("probe") or {}).get("version"),
        "provider": snapshot.get("selected_model_provider"),
        "model": snapshot.get("selected_model_id"),
        "dsh_preset": snapshot.get("dsh_preset"),
        "acp_model_id": snapshot.get("acp_model_id"),
        "acp_thought_level": snapshot.get("acp_thought_level"),
        "elapsed_seconds_by_round": {key: round(value, 3) for key, value in sorted(elapsed_by_round.items())},
    }


def _continuity(log_path: Path) -> list[dict]:
    records = []
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return records
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "arena_session_continuity":
            records.append({
                "mode": event.get("mode"),
                "session_id": event.get("session_id"),
                "previous_session_id": event.get("previous_session_id"),
                "reason": event.get("reason"),
            })
    return records


async def materialize_target_result(db: AsyncSession, target_id: str) -> Path | None:
    target = await db.get(AuthoringBatchTarget, target_id)
    if target is None or target.status in {"queued", "preparing", "running"}:
        return None
    batch = await db.get(AuthoringBatch, target.batch_id)
    if batch is None:
        return None
    lane = None
    if target.lane_id:
        lane = await db.scalar(
            select(AuthoringLane)
            .where(AuthoringLane.id == target.lane_id)
            .options(
                selectinload(AuthoringLane.attempts),
                selectinload(AuthoringLane.checkpoints),
            )
        )

    destination = result_path(target)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}-{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    usage_paths = []
    attempt_logs: list[Path] = []
    _elapsed: dict[int, float] = {}
    _config: dict | None = None
    snapshot = None
    continuity = []
    completed_rounds = []
    if lane is not None:
        snapshot = lane.adapter_snapshot_json or None
    try:
        if lane is not None:
            lane_root = authoring_execution._lane_paths(lane.lane_set_id, lane.ordinal)[0].parent
            logs_destination = temporary / "logs"
            logs_destination.mkdir()
            for attempt in sorted(
                lane.attempts,
                key=lambda item: (item.round_position, item.attempt_ordinal, item.id),
            ):
                log_path = authoring_execution._attempt_log_path(
                    lane.lane_set_id,
                    lane.ordinal,
                    attempt.id,
                )
                if not log_path.is_file() or log_path.is_symlink():
                    continue
                log_name = f"round-{attempt.round_position:02d}-attempt-{attempt.attempt_ordinal:02d}-{attempt.id}.jsonl"
                shutil.copy2(log_path, logs_destination / log_name)
                usage_path = export_token_usage(
                    log_path,
                    lane_id=lane.id,
                    attempt_id=attempt.id,
                    round_position=attempt.round_position,
                    adapter=f"{lane.adapter_id}@{lane.adapter_version}",
                    model=(lane.adapter_snapshot_json or {}).get("selected_model_id"),
                )
                shutil.copy2(usage_path, logs_destination / usage_path.name)
                usage_paths.append(usage_path)
                continuity.extend(_continuity(log_path))
                attempt_logs.append(log_path)
                span = log_time_span(log_path)
                if span is not None:
                    current = _elapsed.get(attempt.round_position, 0.0)
                    _elapsed[attempt.round_position] = max(current, span)
            _dsh_elapsed, _config = _elapsed_and_config(attempt_logs)
            # DSH reports its own elapsed seconds; ACP logs only carry stamps,
            # so keep whichever evidence exists per round.
            for position, seconds in _dsh_elapsed.items():
                _elapsed[position] = max(_elapsed.get(position, 0.0), seconds)

            checkpoints_destination = temporary / "checkpoints"
            checkpoints_destination.mkdir()
            ready_checkpoints = [
                checkpoint
                for checkpoint in lane.checkpoints
                if checkpoint.publish_state == "ready"
            ]
            for checkpoint in sorted(ready_checkpoints, key=lambda item: item.round_position):
                source = authoring_execution._checkpoint_path(
                    lane_root / "checkpoints",
                    checkpoint,
                )
                if not source.is_dir() or source.is_symlink():
                    continue
                shutil.copytree(source, checkpoints_destination / f"cp{checkpoint.round_position}")
                completed_rounds.append(checkpoint.round_position)
            if ready_checkpoints:
                latest = max(ready_checkpoints, key=lambda item: item.round_position)
                source = authoring_execution._checkpoint_path(
                    lane_root / "checkpoints",
                    latest,
                )
                if source.is_dir() and not source.is_symlink():
                    shutil.copytree(source, temporary / "final")

        usage = aggregate_usage(usage_paths)
        usage["parser"] = {
            "status": "unavailable",
            "reason": "Parser usage is not currently persisted by the batch importer.",
        }
        (temporary / "token-usage.json").write_text(
            json.dumps(usage, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (temporary / "run.json").write_text(
            json.dumps({
                "schema_version": 1,
                "run_id": target.batch_id,
                "batch_id": target.batch_id,
                "target_id": target.id,
                "game_name": target.game_key,
                "input_root": batch.source_root,
                "adapter_id": target.adapter_id,
                "status": target.status,
                "error_code": target.error_code,
                "completed_rounds": sorted(set(completed_rounds)),
                "total_rounds": target.total_rounds,
                "session_continuity": continuity,
                "elapsed_seconds": round(sum(_elapsed.values()), 3),
                "elapsed_by_round": {key: round(value, 3) for key, value in sorted(_elapsed.items())},
                "harness_run": _harness_run(_elapsed, snapshot),
                "token_usage": {
                    "status": usage["status"],
                    "totals": usage["totals"],
                    "timing": usage["timing"],
                },
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
        return destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


async def materialize_batch_results(db: AsyncSession, batch_id: str) -> list[Path]:
    targets = list((await db.execute(
        select(AuthoringBatchTarget).where(AuthoringBatchTarget.batch_id == batch_id)
    )).scalars())
    results = []
    for target in targets:
        # Result export is bookkeeping, not the benchmark itself. A defect here
        # used to propagate out of the batch CLI and kill the runner process,
        # which orphaned every in-flight lane and turned one bad report into a
        # whole batch of service_unreachable failures. Losing one target's
        # exported directory is strictly better than losing the run.
        try:
            result = await materialize_target_result(db, target.id)
        except Exception:  # noqa: BLE001 - never let reporting end the run
            logging.getLogger(__name__).exception(
                "result export failed for target %s (%s); continuing",
                target.id, target.game_key,
            )
            continue
        if result is not None:
            results.append(result)
    return results
