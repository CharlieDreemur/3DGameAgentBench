"""Worker process of scene_by_parent: evaluate one parent view, write one outcome document.

Usage: python -m app.services.scene_parent_worker <request.json> <outcome.json>

A process per parent keeps one parent's host work (hashing, prompt assembly, syntax checks) off
the event loop that times another parent's browser inputs, and lets the scheduler stop a parent
without touching the others.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from contextlib import ExitStack
from pathlib import Path

# Causes that fail every parent alike. The scheduler stops the run instead of repeating them.
STOP_ALL_KINDS = frozenset({"auth", "quota", "access_denied", "binary_missing", "model_mismatch",
                            "request_rejected", "usage_limit", "unsupported_judge_configuration",
                            "evaluator_mismatch"})
GATE_POLL_SECONDS = 0.5
ORPHAN_POLL_SECONDS = 2


def failure_outcome(error):
    """The first cause in the exception chain that names a run-wide failure decides the kind."""
    from app.services.scoring import JudgeUnmeasurable
    from app.services.trajectory_evaluator import EVALUATOR_MISMATCH, EvaluatorMismatch
    kinds, link, seen = [], error, set()
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        if isinstance(link, EvaluatorMismatch):
            kinds.append(EVALUATOR_MISMATCH)
        elif isinstance(link, JudgeUnmeasurable):
            kinds.append(link.kind)
        link = link.__cause__ or (None if link.__suppress_context__ else link.__context__)
    run_wide = next((kind for kind in kinds if kind in STOP_ALL_KINDS), None)
    return {"status": "failed", "kind": run_wide or (kinds[0] if kinds else type(error).__name__),
            "infrastructure": run_wide is not None, "error": f"{type(error).__name__}: {error}"[:4000]}


def install_browser_gate(lock_path):
    """Let only one parent of a run drive a browser at a time.

    Concurrent Chromium instances compete for CPU and GPU, which changes what a timed scene
    observes. evaluate_scenes resolves `execute_plan` as a module global at every call, so
    replacing that global covers each capture this process starts.
    """
    import fcntl
    from app.services import scene_harness
    execute_plan = scene_harness.execute_plan

    async def gated_execute_plan(*args, **kwargs):
        with open(lock_path, "ab") as handle:
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(GATE_POLL_SECONDS)
            try:
                return await execute_plan(*args, **kwargs)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    scene_harness.execute_plan = gated_execute_plan


async def stop_when_orphaned(work, scheduler_pid, poll=ORPHAN_POLL_SECONDS):
    """A worker whose scheduler died would keep spending model calls on a result nobody reads."""
    while os.getppid() == scheduler_pid:
        await asyncio.sleep(poll)
    work.cancel()


async def evaluate(request):
    from app.services import terra_judge
    from app.services.scene_harness import evaluate_scenes
    from app.services.trajectory_evaluator import require_loaded_evaluator, require_pinned_judge
    evaluator = request.get("evaluator_sha256")
    with ExitStack() as pinned:
        if evaluator is not None:
            require_pinned_judge()
            require_loaded_evaluator(evaluator)
        if request.get("judge_api_sha256") is not None:
            pinned.enter_context(terra_judge.pin_direct_judge(request["judge_api_sha256"]))
        if request.get("browser_gate"):
            install_browser_gate(request["browser_gate"])
        results, evidence = await evaluate_scenes(
            source=Path(request["source"]), entry=request["entry"], criteria=request["criteria"],
            prompt=request["prompt"], destination=Path(request["destination"]),
            harness_id=request["harness_id"], progress_harness=request["progress_harness"],
            timeout=request["timeout"], record_video=request["record_video"],
            rubric_specification=request["rubric_specification"],
            evaluation_policy=request["evaluation_policy"],
            **({"initial_repair_feedback": request["initial_repair_feedback"]}
               if request.get("initial_repair_feedback") else {}))
        if evaluator is not None:
            require_loaded_evaluator(evaluator)
    rows = [row for row in results if row["criterion_id"] == request["parent_id"]]
    if len(rows) != 1:
        raise ValueError(f"evaluator returned {len(rows)} rows for parent {request['parent_id']}")
    return {"status": "completed", "result": rows[0], "evidence": evidence}


def main(argv=None):
    request_path, outcome_path = (Path(value) for value in (sys.argv[1:] if argv is None else argv))

    async def run():
        work = asyncio.current_task()
        if os.name != "nt":
            # The scheduler stops a parent with SIGTERM; cancelling here lets model calls and the
            # browser run their own cleanup instead of being orphaned.
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, work.cancel)
        watch = asyncio.create_task(stop_when_orphaned(work, os.getppid()))
        try:
            return await evaluate(json.loads(request_path.read_text(encoding="utf-8")))
        finally:
            watch.cancel()

    try:
        outcome = asyncio.run(run())
    except asyncio.CancelledError:
        outcome = {"status": "failed", "kind": "stopped", "infrastructure": False,
                   "error": "stopped by the per-parent scheduler"}
    except Exception as error:
        outcome = failure_outcome(error)
    from app.services.scene_harness import write_json
    write_json(outcome_path, outcome)
    return 0 if outcome["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
