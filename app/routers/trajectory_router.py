"""Read-only reports created by scripts/run_folder_trajectory.py."""
import json
import re

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models import EvalTask, ModelRun
from app.routers.eval_router import _task_to_response
from app.services.trajectory_eval import RUBRIC_CP_PROTOCOL, summarize, invalidate_rubric_summary
from app.services.trajectory_evaluator import EVALUATOR_MISMATCH, EvaluatorMismatch, require_task_evaluator

router = APIRouter(prefix="/api/trajectories", tags=["trajectories"])


@router.get("")
async def listing():
    reports = []
    for path in sorted((settings.data_dir / "trajectories").glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            reports.append({"id": path.stem, "title": data["title"]})
        except (ValueError, KeyError):
            continue
    return reports


@router.get("/{report_id}")
async def report(report_id: str, db: AsyncSession = Depends(get_db)):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", report_id):
        raise HTTPException(400, "Invalid report ID")
    path = settings.data_dir / "trajectories" / f"{report_id}.json"
    if not path.is_file():
        raise HTTPException(404, "Report not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    integrity_error = "source_changed" if data.get("source_unchanged") is False else None
    for item in data["rounds"]:
        task = await db.get(EvalTask, item.get("task_id")) if item.get("task_id") else None
        if task:
            response = await _task_to_response(task, db)
            if (data.get("scoring_protocol") == RUBRIC_CP_PROTOCOL
                    and response.rubric_specification_sha256 != item.get("rubric_specification_sha256")):
                integrity_error = "specification_mismatch"
            item["task_status"] = response.status
            item["run"] = response.runs[0].model_dump() if response.runs else None
            if response.runs:
                run = await db.get(ModelRun, response.runs[0].id)
                item["recovery"] = (run.metrics_json or {}).get("verdict_recovery")
        if "evaluator_sha256" in data and item.get("task_id"):
            roles = {key: data[key] for key in ("judge_harness", "progress_harness")}
            try:
                require_task_evaluator(data["evaluator_sha256"], roles, response.model_dump() if task else {})
            except EvaluatorMismatch:
                integrity_error = EVALUATOR_MISMATCH
    summary = summarize(data["rounds"], final_checkpoint=data.get("final_checkpoint"),
                        scope=data.get("evaluation_scope"))
    if data.get("scoring_protocol") == RUBRIC_CP_PROTOCOL and integrity_error:
        invalidate_rubric_summary(summary, integrity_error)
    return {"id": report_id, "title": data["title"], "notes": data.get("notes", []),
            "judge_harness": data["judge_harness"], "record_video": data["record_video"],
            **summary}
