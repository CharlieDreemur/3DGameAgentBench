import asyncio
import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from app.database import get_db, async_session
from app.services.rubric_specification import specification_hash
from app.models import EvalTask, ModelRun, JudgeResult
from app.schemas import (
    EvalTaskResponse,
    EvalTaskListItem,
    ModelRunResult,
    JudgeResultSchema,
    CriterionSchema,
    RunMetrics,
)
from app.services.orchestrator import (
    get_event_queue,
    rejudge_scoring_mode,
    run_rejudge,
)
from app.config import settings
from app.services.folder_eval import entry_path

router = APIRouter(prefix="/api/eval", tags=["eval"])


async def _rejudge_in_background(task_id: str, *, allow_legacy: bool = False):
    await run_rejudge(task_id, async_session, allow_legacy=allow_legacy)


@router.get("", response_model=list[EvalTaskListItem])
async def list_evals(db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(
        select(
            EvalTask,
            func.count(ModelRun.id).label("run_count"),
            func.sum(case((ModelRun.status == "completed", 1), else_=0)).label("completed_count"),
        )
        .outerjoin(ModelRun, ModelRun.task_id == EvalTask.id)
        .group_by(EvalTask.id)
        .order_by(EvalTask.created_at.desc())
        .limit(50)
    )).all()

    return [
        EvalTaskListItem(
            id=task.id,
            prompt=task.prompt,
            display_title=task.display_title,
            status=task.status,
            created_at=task.created_at,
            run_count=run_count,
            completed_count=completed_count or 0,
        )
        for task, run_count, completed_count in rows
    ]


@router.get("/{task_id}", response_model=EvalTaskResponse)
async def get_eval(task_id: str, db: AsyncSession = Depends(get_db)):
    task = await db.get(EvalTask, task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    return await _task_to_response(task, db)


@router.get("/{task_id}/stream")
async def stream_eval(task_id: str):
    queue = get_event_queue(task_id)

    async def event_generator():
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                yield {"data": json.dumps(event)}
                if event.get("phase") in ("completed", "failed"):
                    break
            except asyncio.TimeoutError:
                yield {"data": json.dumps({"phase": "heartbeat"})}

    return EventSourceResponse(event_generator())


@router.post("/{task_id}/rejudge")
async def rejudge(task_id: str, bg: BackgroundTasks, db: AsyncSession = Depends(get_db),
                  scoring_mode: Literal["legacy"] | None = None):
    task = await db.get(EvalTask, task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    if not task.criteria_json:
        raise HTTPException(400, "No criteria to judge against")

    allow_legacy = scoring_mode == "legacy"
    runs = (await db.execute(select(ModelRun).where(ModelRun.task_id == task_id))).scalars().all()
    try:
        rejudge_scoring_mode(runs, allow_legacy=allow_legacy)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    bg.add_task(_rejudge_in_background, task_id, allow_legacy=allow_legacy)
    return {"status": "rejudging"}


async def _task_to_response(task: EvalTask, db: AsyncSession) -> EvalTaskResponse:
    runs = (await db.execute(
        select(ModelRun).where(ModelRun.task_id == task.id)
    )).scalars().all()

    judge_results_by_run: dict[str, list[JudgeResult]] = {run.id: [] for run in runs}
    if runs:
        judge_rows = (await db.execute(
            select(JudgeResult).where(JudgeResult.run_id.in_([run.id for run in runs]))
        )).scalars().all()
        for judge_result in judge_rows:
            judge_results_by_run[judge_result.run_id].append(judge_result)

    criteria_map = {c["id"]: c for c in (task.criteria_json or [])}
    run_results = []
    for run in runs:
        jrs = judge_results_by_run[run.id]

        judge_results = []
        for jr in jrs:
            desc = criteria_map.get(jr.criterion_id, {}).get("description", jr.criterion_id)
            fm = jr.fusion_metadata_json or {}
            judge_results.append(JudgeResultSchema(
                criterion_id=jr.criterion_id, criterion_description=desc,
                passed=jr.passed, confidence=jr.confidence,
                evidence_type=jr.evidence_type,
                evidence_text=jr.evidence_text, judge_reasoning=jr.judge_reasoning,
                disputed=fm.get("disputed"),
                deterministic_verdict=fm.get("deterministic_verdict"),
                fusion=jr.fusion_metadata_json,
                status=("unknown" if fm.get("scene_status") in {"UNKNOWN", "UNDISCOVER", "EVALUATION_BLOCKED", "SPEC_UNAVAILABLE"}
                        else fm["scene_status"].lower() if fm.get("scene_status") in {"PASS", "FAIL"} else None),
            ))

        metrics = RunMetrics(**run.metrics_json) if run.metrics_json else None
        generation_config = (run.metrics_json or {}).get("generation_config")

        run_results.append(ModelRunResult(
            entry_path=entry_path(run.generated_html_path, settings.sandbox_dir / task.id / run.id),
            imported=bool((run.metrics_json or {}).get("imported")),
            id=run.id, model=run.model, display_name=run.display_name,
            status=run.status, score=run.score,
            generation_time_ms=run.generation_time_ms, error=run.error,
            files_created=run.files_created, generation_config=generation_config, metrics=metrics,
            judge_results=judge_results,
        ))

    criteria = None
    if task.criteria_json:
        criteria = [CriterionSchema(**c) for c in task.criteria_json]

    return EvalTaskResponse(
        id=task.id, prompt=task.prompt, display_title=task.display_title,
        judge_model=task.judge_model,
        judge_harness=task.judge_harness or "qwencli+qwen3.7-plus",
        progress_harness=task.progress_harness,
        record_video=task.record_video,
        status=task.status, criteria=criteria, created_at=task.created_at,
        rubric_specification_sha256=(specification_hash(task.rubric_specification_json)
                                     if task.rubric_specification_json is not None else None),
        runs=run_results,
    )
