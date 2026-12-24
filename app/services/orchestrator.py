"""Task events and scene judging for imported artifacts."""
import asyncio
from contextlib import suppress
import logging

from sqlalchemy import select

from app.models import EvalTask, ModelRun

log = logging.getLogger(__name__)
LEGACY_OPT_IN = "Use scoring_mode=scene_harness for all evaluations."


_task_events: dict[str, asyncio.Queue] = {}
_terminal_tasks: set[str] = set()


MAX_EVENT_AGE = 50  # cleanup queues for tasks beyond this count
EVENT_QUEUE_MAX = 500


def get_event_queue(task_id: str) -> asyncio.Queue:
    if task_id not in _task_events:
        _task_events[task_id] = asyncio.Queue(maxsize=EVENT_QUEUE_MAX)
    return _task_events[task_id]


def _cleanup_task(task_id: str):
    """Remove event queue for a completed task."""
    _terminal_tasks.add(task_id)
    # Lazy cleanup: only purge when dict grows too large
    if len(_task_events) > MAX_EVENT_AGE:
        for tid in list(_terminal_tasks):
            _task_events.pop(tid, None)
        _terminal_tasks.clear()


async def emit_event(task_id: str, event: dict):
    """Publish without letting an unconsumed SSE queue block a model process."""
    q = get_event_queue(task_id)
    if q.full():
        with suppress(asyncio.QueueEmpty):
            q.get_nowait()
    q.put_nowait(event)


def run_scoring_mode(run: ModelRun) -> str:
    metrics = run.metrics_json or {}
    mode = metrics.get("scoring_mode")
    if mode == "checkpoint_judge" or metrics.get("checkpoint_evidence") is not None:
        raise ValueError("checkpoint_judge has been removed and cannot be rejudged; historical evidence is read-only")
    if mode is None:
        if metrics.get("scene_harness") is True:
            return "scene_harness"
        if metrics.get("scene_harness") is False and metrics.get("scene_evidence") is None:
            return "legacy"
        raise ValueError("Missing persisted scoring mode; this run can only be inspected")
    if mode not in {"legacy", "scene_harness"}:
        raise ValueError(f"Unknown scoring mode {mode!r}")
    if "scene_harness" in metrics and metrics["scene_harness"] is not (mode == "scene_harness"):
        raise ValueError("Persisted scoring_mode conflicts with scene_harness")
    if mode == "legacy" and metrics.get("scene_evidence") is not None:
        raise ValueError("Persisted legacy scoring mode conflicts with scene evidence")
    return mode


def rejudge_scoring_mode(runs: list[ModelRun], *, allow_legacy: bool = False) -> str:
    modes = {run_scoring_mode(run) for run in runs}
    if not modes:
        raise ValueError("No runs to rejudge")
    if len(modes) > 1:
        raise ValueError(f"Mixed scoring modes are not supported: {sorted(modes)}")
    mode = modes.pop()
    if mode == "legacy":
        raise ValueError(LEGACY_OPT_IN)
    if mode == "scene_harness" and allow_legacy is True:
        raise ValueError("Cannot rejudge a scene_harness run in legacy mode")
    return mode


async def run_rejudge(task_id: str, db_factory, *, allow_legacy: bool = False):
    """Re-run only the judging phase without re-executing models (scene_harness only)."""
    try:
        async with db_factory() as db:
            task = await db.get(EvalTask, task_id)
            if not task or not task.criteria_json:
                return
            runs = (await db.execute(select(ModelRun).where(ModelRun.task_id == task_id))).scalars().all()
            mode = rejudge_scoring_mode(runs, allow_legacy=allow_legacy)
            if mode != "scene_harness":
                raise ValueError(LEGACY_OPT_IN)
            from app.services.scene_evaluation import run_scene_judging
            await run_scene_judging(task_id, db_factory, emit_event)
            _cleanup_task(task_id)
    except Exception as e:
        log.exception(f"Rejudge {task_id} failed")
        await emit_event(task_id, {"phase": "failed", "error": str(e)})
        _cleanup_task(task_id)
