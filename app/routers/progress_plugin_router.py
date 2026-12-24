"""Standalone progress plugin API. Deliberately has no evaluation DB dependency."""
import asyncio
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.services import progress_build as build, scene_progress
from app.services.folder_eval import scan_folder

router = APIRouter(prefix="/api/progress-plugins", tags=["progress-plugins"])
jobs = set()


async def stop_all():
    active = list(jobs)
    for task in active:
        task.cancel()
    if active:
        await asyncio.gather(*active, return_exceptions=True)


class Scan(BaseModel):
    root: str


class Session(BaseModel):
    attempt: str = Field(pattern=r"^attempt-[123]$")
    scenario_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,60}$")
    mode: Literal["jump", "install", "uninstall"] = "jump"


@router.post("/scan")
async def scan(body: Scan):
    try:
        return await asyncio.to_thread(scan_folder, body.root)
    except (OSError, ValueError) as error:
        raise HTTPException(400, str(error)) from error


@router.post("")
async def create(body: build.BuildRequest):
    try:
        job_id = await asyncio.to_thread(build.create_job, body)
    except (OSError, ValueError) as error:
        raise HTTPException(400, str(error)) from error
    async def run():
        try:
            await build.run_job(job_id)
        except Exception:
            # run_job records the error in status.json, without creating game results.
            pass
    task = asyncio.create_task(run())
    jobs.add(task)
    task.add_done_callback(jobs.discard)
    return {"id": job_id}


@router.get("/{job_id}")
async def detail(job_id: str):
    try:
        return await asyncio.to_thread(build.read, build.job_path(job_id) / "status.json")
    except (OSError, ValueError) as error:
        raise HTTPException(404, str(error)) from error


@router.get("/{job_id}/catalog")
async def catalog(job_id: str):
    result = await detail(job_id)
    attempts = []
    for row in reversed(result["attempts"]):
        try:
            work, package = await asyncio.to_thread(build.artifact, job_id, row["id"])
        except (OSError, ValueError, KeyError):
            continue
        prefix = f"/api/progress-plugins/{job_id}/evidence/{row['id']}/"
        runtime = {c["id"]: c for c in row["controls"]}
        targets = {t["id"]: t["description"] for t in result.get("resolved_targets", result["request"]["targets"])}
        scenes = []
        for control in package["plan"]["controls"]:
            if control["id"] not in package["validated_controls"]:
                continue
            events = runtime[control["id"]]["events"]
            prepared = next(e for e in events if e["stage"] == "arrived")
            scenes.append({**control, "goal": targets[control["id"]], "forbidden": ["不得修复玩法、伪造输入状态或持续改写游戏循环"],
                           "screenshot_url": prefix + prepared["screenshot"], "prepared_state": prepared["state"]})
        attempts.append({"id": row["id"], "independent": True, "accepted": False,
                         "note": "独立插件验证，不是游戏评分。此前成功的版本保留可用。",
                         "scenes": scenes, "plan_url": prefix + "plan.json",
                         "plugin_url": f"/api/progress-plugins/{job_id}/plugin/{row['id']}"})
    return {"attempts": attempts}


@router.post("/{job_id}/session")
async def session(job_id: str, body: Session, request: Request):
    try:
        work, package = await asyncio.to_thread(build.artifact, job_id, body.attempt)
        return await asyncio.to_thread(scene_progress.create_package_session, work / "source", package,
             body.scenario_id, str(request.base_url).rstrip('/'), body.mode)
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(409, str(error)) from error


@router.get("/{job_id}/plugin/{attempt}")
async def download(job_id: str, attempt: str):
    try:
        _, package = await asyncio.to_thread(build.artifact, job_id, attempt)
        return JSONResponse(package, headers={"Content-Disposition": f'attachment; filename="progress-{package["plugin_id"][:12]}.json"'})
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(409, str(error)) from error


@router.get("/{job_id}/evidence/{attempt}/{file_path:path}")
async def evidence(job_id: str, attempt: str, file_path: str):
    try:
        if attempt not in {"attempt-1", "attempt-2", "attempt-3"}:
            raise ValueError("Invalid attempt")
        base = (build.job_path(job_id) / attempt).resolve()
        path = (base / file_path).resolve()
        # Do not serve generated executable HTML/JS on the control origin.
        allowed = file_path in {"plan.json", "runtime.json", "lifecycle.json", "review.json"} or (
            Path(file_path).parts[0] in {"screenshots", "videos"} and path.suffix in {".png", ".webm"})
        if not allowed or not path.is_relative_to(base) or not path.is_file():
            raise ValueError("Evidence not found")
        return FileResponse(path, headers={"Cache-Control": "no-store"})
    except (OSError, ValueError, IndexError) as error:
        raise HTTPException(404, str(error)) from error
