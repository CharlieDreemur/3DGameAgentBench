import asyncio
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models import EvalTask, ModelRun
from app.routers.eval_router import _task_to_response
from app.services.folder_eval import entry_path
from app.services.evidence_groups import annotate_screenshots
from app.services.replay import load_recording, sessions, start_replay

router = APIRouter(prefix="/api", tags=["replay"])


def video_evidence(judge_dir: Path, prefix: str, running: bool):
    """Only advertise the finalized video from this attempt, never a stale glob match."""
    metadata = judge_dir / "video.json"
    if not metadata.is_file():
        return {"status": "missing", "reason": "此历史评测未录制视频；开启录像后重新评测可生成。"}
    try:
        data = json.loads(metadata.read_text(encoding="utf-8"))
        status = data.get("status")
        if status == "disabled":
            return {"status": status, "reason": "本次评测已关闭视频录制，仍可查看截图和动作记录。"}
        # judge_attempts may still name the previous retry while a rejudge is running.
        # Do not present that old finalized file as evidence of the new execution.
        if status in {"recording", "available"} and running:
            return {"status": "recording", "reason": "正在准备或录制 Judge 视频，评测结束后可播放。"}
        if status == "available":
            path = judge_dir / data["path"]
            if (path.suffix.lower() == ".webm" and path.resolve().is_relative_to((judge_dir / "videos").resolve())
                    and path.resolve().is_relative_to(judge_dir.resolve()) and path.is_file() and path.stat().st_size):
                relative = path.relative_to(judge_dir).as_posix()
                return {"status": "available", "url": prefix + quote(relative, safe="/"),
                        "audio": False, "size_bytes": path.stat().st_size}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return {"status": "failed", "reason": "本次录像未完成或文件不可用；截图与 Judge 评价不受影响。"}


def _checkpoint_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def _checkpoint_group_hash(record):
    content = {key: value for key, value in record.items() if key != "content_sha256"}
    encoded = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _checkpoint_criteria_hash(group):
    encoded = json.dumps(group["criteria"], ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _checkpoint_file(base, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Invalid checkpoint evidence path")
    path = (base / relative).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("Checkpoint evidence file is missing or outside its attempt")
    return path


def _checkpoint_shots(work, judge_dir, group, prefix):
    shots = []
    model_id = judge_dir.name.removeprefix("judge_")
    candidates = [(work / "screenshots", f"{model_id}_*.png"), (judge_dir / "screenshots", "*.png")]
    for directory, pattern in candidates:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob(pattern)):
            resolved = path.resolve()
            if resolved.parent != directory.resolve() or not resolved.is_file():
                raise ValueError("Checkpoint screenshot is outside its group directory")
            relative = resolved.relative_to(work).as_posix()
            shots.append({"name": relative, "url": prefix + quote(relative, safe="/"),
                          "label": f"{group['key']} · {path.stem}", "criterion_ids": group["items"],
                          "association_source": "checkpoint_judge", "checkpoint_group": group["key"]})
    return shots


def checkpoint_evidence(task_id, run, task, verdicts):
    """Inspect only the frozen checkpoint attempt; never substitute a legacy HTML replay."""
    metrics = run.metrics_json or {}
    published = metrics.get("checkpoint_evidence")
    interrupted = metrics.get("evaluation_attempt") or {}
    metadata = published or interrupted
    try:
        if metadata.get("evaluator", "checkpoint_judge") != "checkpoint_judge":
            raise ValueError("Checkpoint evaluator identity does not match")
        directory = metadata["directory"]
        number = metadata["attempt"]
        if type(number) is not int or number < 1 or not isinstance(directory, str):
            raise ValueError("Invalid checkpoint attempt identity")
        base = (settings.sandbox_dir / task_id / f"judge_{run.id}" / "checkpoint-attempts").resolve()
        sandbox = settings.sandbox_dir.resolve()
        if not base.is_relative_to(sandbox):
            raise ValueError("Invalid checkpoint task path")
        work = (base / directory).resolve()
        if work.parent != base or not directory.startswith(f"attempt-{number}-") or not work.is_dir():
            raise ValueError("Checkpoint attempt directory does not match its identity")
        request = _checkpoint_json(_checkpoint_file(work, "request.json"))
        checkpoint = _checkpoint_json(_checkpoint_file(work, "checkpoint.json"))
        if (request.get("format") != "checkpoint-judge-request/1" or
                request.get("evaluator") != "checkpoint_judge" or checkpoint.get("format") != "checkpoint-judge/1" or
                checkpoint.get("attempt") != number or request.get("criteria") != (task.criteria_json or [])):
            raise ValueError("Checkpoint request, criteria or attempt format does not match")
        for name, key in (("request.json", "request_sha256"), ("start-binding.json", "start_binding_sha256"),
                          ("plugin.json", "plugin_sha256")):
            path = work / name
            digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            if digest != checkpoint.get(key):
                raise ValueError(f"Checkpoint {name} integrity check failed")
        groups = request.get("groups")
        if not isinstance(groups, list) or not groups:
            raise ValueError("Checkpoint request has no groups")
        items = [item for group in groups for item in group["items"]]
        criterion_ids = [criterion["id"] for criterion in request["criteria"]]
        if len(items) != len(set(items)) or set(items) != set(criterion_ids):
            raise ValueError("Checkpoint groups do not cover the criteria exactly once")
        result = None
        if published is not None:
            result = _checkpoint_json(_checkpoint_file(work, "result.json"))
            if (result.get("format") != "checkpoint-judge-result/1" or result.get("attempt") != number or
                    result.get("source_sha256") != checkpoint.get("source_sha256") or
                    result.get("plugin_game_sha256") != checkpoint.get("plugin_game_sha256")):
                raise ValueError("Checkpoint result identity or format does not match")
            for key in ("groups", "start_binding", "unknown_causes"):
                if published.get(key) != result.get(key):
                    raise ValueError(f"Published checkpoint {key} does not match the frozen result")
            result_ids = [row.get("criterion_id") for row in result.get("results", [])]
            if len(result_ids) != len(set(result_ids)) or set(result_ids) != set(criterion_ids):
                raise ValueError("Checkpoint results do not cover the criteria exactly once")
        elif interrupted.get("status") != "interrupted" or (work / "result.json").exists():
            raise ValueError("Checkpoint attempt is neither published nor resumably interrupted")
        prefix = f"/judge-evidence/{task_id}/{run.id}/checkpoint-attempts/{quote(directory)}/"
        response_groups, screenshots = [], []
        for group in groups:
            path = work / "groups" / f"{group['key']}.json"
            if not path.is_file():
                if published is not None:
                    raise ValueError(f"Published checkpoint group {group['key']} is missing")
                response_groups.append({"key": group["key"], "start": group["start"], "items": group["items"],
                                        "status": "pending", "results": [], "screenshots": []})
                continue
            record = _checkpoint_json(path)
            if (record.get("content_sha256") != _checkpoint_group_hash(record) or
                    record.get("format") != "checkpoint-group/1" or
                    (record.get("key"), record.get("start"), record.get("items")) !=
                    (group["key"], group["start"], group["items"]) or
                    record.get("criteria_sha256") != _checkpoint_criteria_hash(group) or
                    record.get("judge_harness") != request.get("judge_harness") or
                    record.get("status") not in {"judged", "jump_failed"}):
                raise ValueError(f"Checkpoint group {group['key']} identity or integrity check failed")
            judge_dir = (work / record.get("judge_dir", "")).resolve()
            if judge_dir.parent != work or not judge_dir.is_dir() or not judge_dir.name.startswith(f"judge_{group['key']}-"):
                raise ValueError(f"Checkpoint group {group['key']} has an invalid judge directory")
            rows = record.get("rows", [])
            if record["status"] == "judged":
                row_ids = [row.get("criterion_id") for row in rows]
                if len(row_ids) != len(set(row_ids)) or set(row_ids) != set(group["items"]):
                    raise ValueError(f"Checkpoint group {group['key']} rows do not match its items")
            elif len(record.get("failures", [])) != 2:
                raise ValueError(f"Checkpoint group {group['key']} jump failure record is incomplete")
            group_prefix = prefix + quote(judge_dir.name) + "/"
            group_shots = _checkpoint_shots(work, judge_dir, group, prefix)
            screenshots.extend(group_shots)
            results = ([row for row in result["results"] if row["criterion_id"] in group["items"]]
                       if result is not None else [])
            replay = judge_dir / "replay.jsonl"
            response_groups.append({**record, "results": results, "screenshots": group_shots,
                                    "video": video_evidence(judge_dir, group_prefix, False),
                                    "agent_recording_url": group_prefix + "replay.jsonl" if replay.is_file() else None})
        interrupt = _checkpoint_json(work / "interrupted.json") if (work / "interrupted.json").is_file() else None
        return {"scoring_mode": "checkpoint_judge", "criteria": request["criteria"], "verdicts": verdicts,
                "screenshots": screenshots, "attempt": number,
                "recording": {"available": False, "commands": [], "warnings": [],
                              "reason": "Checkpoint 证据按冻结起点分组展示；不使用原始 HTML 冒充 checkpoint 回放。"},
                "video": {"status": "missing", "reason": "请在各 checkpoint 分组中查看 Agent 录像。"},
                "checkpoint": {"directory": directory, "attempt": number, "groups": response_groups,
                               "start_binding": request.get("start_binding"),
                               "unknown_causes": (result or {}).get("unknown_causes"), "interrupt": interrupt,
                               "deprecated": True, "resumable": False,
                               "continuation_reason": "checkpoint_judge 已废弃；历史证据只读，新评测使用 scene_harness。"},
                "evaluation_attempt": interrupted}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Checkpoint 证据无效或不完整：{error}") from error


async def evidence(task_id, run_id, db):
    run = await db.get(ModelRun, run_id)
    task = await db.get(EvalTask, task_id)
    if not run or not task or run.task_id != task_id:
        raise HTTPException(404, "Run not found")
    metrics = run.metrics_json or {}
    if (metrics.get("scoring_mode") == "checkpoint_judge" or
            (metrics.get("checkpoint_evidence") or {}).get("evaluator") == "checkpoint_judge"):
        result = await _task_to_response(task, db)
        judged = next(r for r in result.runs if r.id == run_id)
        try:
            payload = checkpoint_evidence(task_id, run, task, [v.model_dump() for v in judged.judge_results])
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return run, payload["recording"], payload
    if metrics.get("scene_harness"):
        from app.services.scene_evidence import scene_evidence
        result = await _task_to_response(task, db)
        judged = next(r for r in result.runs if r.id == run_id)
        try:
            payload = scene_evidence(task_id, run, task.criteria_json or [],
                                     [v.model_dump() for v in judged.judge_results])
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return run, payload["recording"], payload
    base = (settings.sandbox_dir / task_id).resolve()
    if not base.is_relative_to(settings.sandbox_dir.resolve()):
        raise HTTPException(400, "Invalid task path")
    # The scoring metadata tells us which attempt supplied the verdict.
    attempts = ((run.metrics_json or {}).get("scoring") or {}).get("judge_attempts", 1)
    suffix = "_retry" if attempts > 1 else ""
    judge_dir = base / f"judge_{run_id}{suffix}"
    if not judge_dir.resolve().is_relative_to(base):
        raise HTTPException(400, "Invalid run path")
    if not judge_dir.exists():
        raise HTTPException(404, "尚无 Judge 证据。")
    html = Path(run.generated_html_path or "")
    if not run.generated_html_path or not html.resolve().is_relative_to(base / run_id):
        raise HTTPException(400, "Game snapshot is missing or outside the run directory")
    recording = await asyncio.to_thread(load_recording, judge_dir / "replay.jsonl", html)
    running = task.status not in {"completed", "failed", "unmeasurable"}
    if running:
        recording.update(available=False, reason="评测仍在运行，结束后再回放。")
    prefix = f"/judge-evidence/{task_id}/{run_id}{suffix}/"
    screenshots = [{"name": p.name, "url": prefix + "screenshots/" + quote(p.name, safe="")}
                   for p in sorted((judge_dir / "screenshots").glob("*.png"))
                   if p.is_file() and p.resolve().is_relative_to(judge_dir.resolve())]
    screenshots = annotate_screenshots(screenshots, recording["commands"], task.criteria_json or [])
    result = await _task_to_response(task, db)
    judged = next(r for r in result.runs if r.id == run_id)
    return run, recording, {"recording": {k: v for k, v in recording.items() if k not in {"inputs", "meta"}},
                            "screenshots": screenshots, "criteria": task.criteria_json or [],
                            "video": video_evidence(judge_dir, prefix, running),
                            "verdicts": [v.model_dump() for v in judged.judge_results], "attempt": attempts}


@router.get("/eval/{task_id}/runs/{run_id}/replay-evidence")
async def get_evidence(task_id: str, run_id: str, db: AsyncSession = Depends(get_db)):
    _, _, result = await evidence(task_id, run_id, db)
    return result


@router.post("/eval/{task_id}/runs/{run_id}/replay")
async def create_replay(task_id: str, run_id: str, db: AsyncSession = Depends(get_db)):
    run, recording, _ = await evidence(task_id, run_id, db)
    if not recording["available"]:
        raise HTTPException(409, recording["reason"])
    if (run.metrics_json or {}).get("scene_harness"):
        from app.services.scene_evidence import accepted_work, start_scene_replay
        try:
            return start_scene_replay(accepted_work(task_id, run), recording).response()
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
    origin = (settings.preview_origin or f"http://127.0.0.1:{settings.preview_port}").rstrip("/")
    entry = entry_path(run.generated_html_path, settings.sandbox_dir / task_id / run_id)
    try:
        return start_replay(f"{origin}/sandbox/{task_id}/{run_id}/{quote(entry, safe='/')}", recording).response()
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


def get_session(session_id):
    if session_id not in sessions:
        raise HTTPException(404, "回放会话已结束或服务已重启。")
    session = sessions[session_id]
    session.last_seen = time.monotonic()
    return session


@router.get("/replays/{session_id}")
async def replay_status(session_id: str):
    return get_session(session_id).response()


@router.get("/replays/{session_id}/frame")
async def replay_frame(session_id: str):
    frame = get_session(session_id).frame
    return Response(content=frame or b"", status_code=200 if frame else 204,
                    media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/replays/{session_id}")
async def stop_replay(session_id: str):
    session = get_session(session_id)
    if session.task and not session.task.done():
        session.task.cancel()
        await asyncio.gather(session.task, return_exceptions=True)
    session.status = "stopped"
    return session.response()
