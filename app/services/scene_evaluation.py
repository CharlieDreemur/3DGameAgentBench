"""Transactional publication for rubric-driven scene evaluations."""
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path

from sqlalchemy import delete, select

from app.config import settings
from app.models import EvalTask, JudgeResult, ModelRun
from app.services.atomic_plugin import validate_case_policies
from app.services.folder_eval import entry_path
from app.services.plugin_starts import acquire_plugin_starts
from app.services.evaluation_policy import policy_settings
from app.services.scene_by_parent import evaluate_scenes_by_parent
from app.services.scene_harness import evaluate_scenes
from app.services.scoring import score_run
from app.services import terra_judge
from app.services.start_mapping import case_items
from app.services.trajectory_evaluator import require_loaded_evaluator, require_pinned_judge


_active: set[str] = set()


def _claim(task_id):
    """OS-held lock also prevents a CLI job racing the web server's publication."""
    path = settings.sandbox_dir / task_id / ".scene-evaluation.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def _check_recovery_binding(recovery_from, requested_binding):
    """A requested plugin must recover the same saved selection, never remap."""
    path = Path(recovery_from) / "atomic-start.json"
    try:
        saved = json.loads(path.read_bytes())
        binding = saved["atomic_start_binding"]["binding"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError("Atomic plugin recovery requires a saved atomic-start.json binding") from error
    if (not isinstance(binding, dict)
            or binding.get("plugin_job") != requested_binding["job_id"]
            or binding.get("plugin_attempt") != requested_binding["attempt_id"]):
        raise ValueError("Atomic plugin recovery differs from the requested job or attempt")


async def run_scene_judging(task_id, db_factory, emit, *, recovery_from=None):
    if task_id in _active:
        return
    claim = _claim(task_id)
    if claim is None:
        await emit(task_id, {"phase": "scene_busy", "detail": "This task already has an active scene evaluation."})
        return
    _active.add(task_id)
    try:
        async with db_factory() as db:
            task = await db.get(EvalTask, task_id)
            runs = (await db.execute(select(ModelRun).where(ModelRun.task_id == task_id))).scalars().all()
            frozen_mode = task.rubric_specification_json is not None
            previous_status = task.status
            if frozen_mode:
                task.status = "judging"
                await db.commit()
            completed = True
            incomplete = False
            for run in runs:
                async def on_step(info):
                    await emit(task_id, {"phase": "judge_step", "run_id": run.id, **info})
                api_context = ExitStack()
                try:
                    evaluator = (run.metrics_json or {}).get("evaluator_sha256")
                    if evaluator is not None:
                        require_pinned_judge()
                        await asyncio.to_thread(require_loaded_evaluator, evaluator)
                    if direct := terra_judge.select(task.judge_harness, task.progress_harness):
                        fingerprint = (run.metrics_json or {}).get("judge_api_sha256")
                        if not fingerprint:
                            raise ValueError("Missing direct judge API fingerprint")
                        api_context.enter_context(terra_judge.pin_direct_judge(fingerprint, direct))
                    start_binding = None
                    start_policies = None
                    previous_attempt = dict((run.metrics_json or {}).get("evaluation_attempt") or {})
                    start_record = previous_attempt.get("start") if recovery_from is not None else None
                    if frozen_mode:
                        run.metrics_json = {**(run.metrics_json or {}),
                                            "evaluation_attempt": {"status": "running", "start": start_record}}
                        await db.commit()
                    root = settings.sandbox_dir / task_id / run.id
                    binding = (run.metrics_json or {}).get("checkpoint_binding")
                    if binding:
                        if not frozen_mode or (run.metrics_json or {}).get("scoring_mode") != "scene_harness":
                            raise ValueError("Atomic plugin bindings require frozen scene_harness mode")
                        if binding.get("case_policies") is None:
                            raise ValueError("Atomic plugin bindings require explicit policies for every case")
                        start_policies = [policy.model_dump(mode="json") for policy in
                                          validate_case_policies(task.rubric_specification_json,
                                                                 binding["case_policies"])]
                        if recovery_from is not None:
                            _check_recovery_binding(recovery_from, binding)
                        else:
                            start_binding, start_record = await acquire_plugin_starts(
                                source=root, entry=entry_path(run.generated_html_path, root),
                                items=case_items(task.rubric_specification_json),
                                harness=task.progress_harness or task.judge_harness,
                                job_id=binding["job_id"], attempt_id=binding["attempt_id"], emit=on_step)
                            run.metrics_json = {**(run.metrics_json or {}),
                                                "evaluation_attempt": {"status": "running", "start": start_record,
                                                    "failure_kind": start_record.get("error_kind")}}
                            await db.commit()
                            if start_binding is None or start_record.get("status") == "mapping_failed":
                                raise ValueError(f"Explicit atomic plugin mapping failed: {start_record.get('error')}")
                    # The policy bound at submission is the only source of evaluation behaviour here.
                    policy = (run.metrics_json or {}).get("evaluation_policy")
                    by_parent = policy is not None and policy_settings(policy)["evidence_unit"] == "parent"
                    results, evidence = await (evaluate_scenes_by_parent if by_parent else evaluate_scenes)(
                        # Each parent's worker process pins the same evaluator and judge API itself.
                        **({"evaluator_sha256": evaluator,
                            "browser_gate": settings.sandbox_dir / ".scene-browser.lock",
                            "judge_api_sha256": (run.metrics_json or {}).get("judge_api_sha256")
                            if terra_judge.select(task.judge_harness, task.progress_harness) else None}
                           if by_parent else {}),
                        source=root, entry=entry_path(run.generated_html_path, root),
                        criteria=task.criteria_json, prompt=task.prompt,
                        destination=settings.sandbox_dir / task_id / f"judge_{run.id}" / "scene-attempts",
                        harness_id=task.judge_harness, timeout=task.judge_timeout or 900,
                        progress_harness=task.progress_harness,
                        rubric_specification=task.rubric_specification_json,
                        atomic_start_binding=start_binding,
                        atomic_start_policies=start_policies,
                        record_video=task.record_video, on_step=on_step,
                        **({"recovery_from": recovery_from} if recovery_from is not None else {}),
                        **({"evaluation_policy": policy} if policy is not None else {}))
                    outcome, rows = score_run(task.criteria_json, results,
                                              rubric_specification=task.rubric_specification_json)
                    if evaluator is not None:
                        require_pinned_judge()
                        await asyncio.to_thread(require_loaded_evaluator, evaluator)
                    # All validation has finished. Replace rows, score and evidence pointer
                    # in ONE transaction, never clear an earlier result at attempt start.
                    await db.execute(delete(JudgeResult).where(JudgeResult.run_id == run.id))
                    for row in rows:
                        db.add(JudgeResult(
                            run_id=run.id, criterion_id=row["criterion_id"], passed=row["passed"],
                            evidence_type=row["evidence_type"], judge_reasoning=row["judge_reasoning"],
                            failure_category=row.get("failure_category"), judge_model=task.judge_harness,
                            judge_prompt_hash=evidence.get("judge_prompt_hash"),
                            fusion_metadata_json={"scene_status": row["scene_status"],
                                "diagnostics": row["diagnostics"],
                                **{key: row[key] for key in (
                                    "required_case_count", "completed_case_count", "missing_case_ids",
                                    "judgments_completed", "decided_by_required_failure",
                                    "unknown_case_ids", "unresolved_requirement_count",
                                    "judged_only_status", "judged_atom_cases", "undecided_atom_cases",
                                    "repeat_summary") if key in row},
                                "repeat_slots": evidence.get("repeat_slots", [])}))
                    run.score = outcome.score
                    missing_judgments = outcome.evaluation_completed is False
                    run.status = "unmeasurable" if missing_judgments else "completed"
                    run.unmeasurable_reason = "incomplete_scene_judgments" if missing_judgments else None
                    run.error = run.unmeasurable_reason
                    if missing_judgments:
                        completed, incomplete = False, True
                    run.metrics_json = {**(run.metrics_json or {}), "scene_evidence": evidence,
                                        "scoring": {**outcome.as_metrics(),
                                            "independent_judgments": evidence.get("independent_judgments", 0),
                                            "repeatability_verified": evidence.get("repeatability_verified") is True,
                                            "repeat_summary": evidence.get("repeat_summary"),
                                            **({"evaluator_sha256": evaluator} if evaluator is not None else {}),
                                            **({"evaluation_policy": policy} if policy is not None else {}),
                                            "score_use": "diagnostic", "formal_ranking": False}}
                    if frozen_mode:
                        run.metrics_json = {**run.metrics_json, "evaluation_attempt": {
                            "status": "incomplete" if missing_judgments else "completed", "start": start_record,
                            "directory": evidence.get("directory"), "attempt": evidence.get("attempt")}}
                    await db.commit()
                    await emit(task_id, {"phase": "judge_done", "run_id": run.id, "score": run.score,
                                         "evaluation_completed": not missing_judgments})
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    # Preserve any accepted scores/evidence. A first failed frozen
                    # evaluation must still reach a terminal state for batch polling.
                    await db.rollback()
                    await db.refresh(task)
                    for existing in runs:
                        await db.refresh(existing)
                    completed = False
                    # P1 fix: reach terminal state so pollers don't hang—but only
                    # when there's no prior accepted evidence to preserve.
                    if frozen_mode or not (run.metrics_json or {}).get("scene_evidence"):
                        attempt = dict((run.metrics_json or {}).get("evaluation_attempt") or {})
                        run.metrics_json = {**(run.metrics_json or {}),
                                            "evaluation_attempt": {**attempt, "status": "failed", "error": str(error)}}
                        if not (run.metrics_json or {}).get("scene_evidence"):
                            run.status = "unmeasurable"
                            run.unmeasurable_reason = str(error)
                            run.error = str(error)
                        await db.commit()
                    await emit(task_id, {"phase": "scene_retry_required", "error": str(error),
                                         "detail": "No result updated. Retry after resolving the evaluation error."})
                finally:
                    api_context.close()
            if completed:
                task.status = "completed"
                await db.commit()
                await emit(task_id, {"phase": "completed"})
            elif frozen_mode or (not incomplete and not (run.metrics_json or {}).get("scene_evidence")):
                task.status = (previous_status if not incomplete and
                               all((r.metrics_json or {}).get("scene_evidence") for r in runs)
                               else "unmeasurable")
                await db.commit()
    finally:
        _active.discard(task_id)
        claim.close()
