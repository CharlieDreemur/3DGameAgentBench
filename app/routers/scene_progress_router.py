import asyncio
import mimetypes
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import ModelRun
from app.services import scene_progress

router = APIRouter(prefix="/api", tags=["scene-progress"])
preview_router = APIRouter()


async def scene_run(task_id, run_id, db):
    run = await db.get(ModelRun, run_id)
    if not run or run.task_id != task_id:
        raise HTTPException(404, "Run not found")
    return run


class JumpRequest(BaseModel):
    attempt: str = Field(pattern=r"^attempt-[0-9]+-[a-f0-9]{8}$")
    scenario_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,60}$")
    mode: Literal["jump", "install", "uninstall"] = "jump"


@router.get("/eval/{task_id}/runs/{run_id}/scene-progress")
async def catalog(task_id: str, run_id: str, db: AsyncSession = Depends(get_db)):
    run = await scene_run(task_id, run_id, db)
    return await asyncio.to_thread(scene_progress.progress_catalog, task_id, run)


@router.post("/eval/{task_id}/runs/{run_id}/scene-progress")
async def jump(task_id: str, run_id: str, body: JumpRequest, request: Request,
               db: AsyncSession = Depends(get_db)):
    run = await scene_run(task_id, run_id, db)
    try:
        return await asyncio.to_thread(scene_progress.create_session, task_id, run,
                                       body.attempt, body.scenario_id, str(request.base_url).rstrip('/'), body.mode)
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(409, str(error)) from error


@router.get("/eval/{task_id}/runs/{run_id}/scene-progress/plugin/{attempt}")
async def plugin(task_id: str, run_id: str, attempt: str, db: AsyncSession = Depends(get_db)):
    run = await scene_run(task_id, run_id, db)
    try:
        package = await asyncio.to_thread(scene_progress.export_plugin, task_id, run, attempt)
        return JSONResponse(package, headers={"Content-Disposition":
            f'attachment; filename="progress-{package["plugin_id"][:12]}.json"', "Cache-Control": "no-store"})
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(409, str(error)) from error


@router.delete("/scene-progress/{session_id}")
async def close(session_id: str):
    scene_progress.sessions.pop(session_id, None)
    return {"closed": True}


@preview_router.get("/scene-preview/{session_id}/{file_path:path}")
async def preview(session_id: str, file_path: str):
    try:
        path, html = await asyncio.to_thread(scene_progress.preview_file, session_id, file_path)
    except (OSError, ValueError) as error:
        raise HTTPException(404, str(error)) from error
    headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
    if isinstance(html, str):
        return HTMLResponse(html, headers=headers)
    media = {".js": "text/javascript", ".mjs": "text/javascript"}.get(path.suffix.lower())
    return Response(html, media_type=media or mimetypes.guess_type(str(path))[0] or "application/octet-stream",
                    headers=headers)
