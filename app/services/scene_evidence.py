"""Read accepted scene evidence and replay only its frozen, hash-checked plan."""
import asyncio
import hashlib
import json
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

from app.config import settings
from app.services.replay import ReplaySession, sessions
from app.services.scene_harness import Plan, digest_files, execute_plan, validate_captured_runtime
from app.services.rubric_specification import specification_hash


def accepted_work(task_id, run):
    metadata = (run.metrics_json or {}).get("scene_evidence")
    if not metadata:
        return None
    base = (settings.sandbox_dir / task_id / f"judge_{run.id}" / "scene-attempts").resolve()
    work = (base / metadata["directory"]).resolve()
    if not work.is_relative_to(base) or not (work / "result.json").is_file():
        raise ValueError("Accepted scene evidence is missing")
    if hashlib.sha256((work / "plan.json").read_bytes()).hexdigest() != metadata["plan_sha256"]:
        raise ValueError("Accepted adapter changed; replay disabled")
    if metadata.get("rubric_specification_sha256"):
        request = json.loads((work / "request.json").read_text(encoding="utf-8"))
        if specification_hash(request.get("rubric_specification")) != metadata["rubric_specification_sha256"]:
            raise ValueError("Accepted rubric specification changed; replay disabled")
    return work


def scene_evidence(task_id, run, criteria, verdicts):
    work = accepted_work(task_id, run)
    if work is None:
        raise ValueError("尚无有效场景评测结果；无效尝试不会更新结果。")
    prefix = f"/judge-evidence/{task_id}/{run.id}/scene-attempts/{quote(work.name)}/"
    runtime = json.loads((work / "runtime.json").read_text(encoding="utf-8"))
    result = json.loads((work / "result.json").read_text(encoding="utf-8"))
    commands, shots, scenarios = [], [], []
    for item in runtime:
        for event in item["events"]:
            index = len(commands)
            commands.append({"t_ms": event.get("t_ms", 0), "cmd": event["stage"],
                             "criteria": [item["criterion_id"]], "scenario_id": item["id"], **event})
            shots.append({"name": Path(event["screenshot"]).name, "url": prefix + event["screenshot"],
                          "label": item["id"] + " · " + {"original": "原始状态", "prepared": "准备完成", "action": "测试动作"}[event["stage"]],
                          "criterion_ids": [item["criterion_id"]], "association_source": "scene_harness",
                          "command_index": index, "t_ms": event.get("t_ms", 0)})
        scenarios.append({**item, "video_url": prefix + item["video"] if item.get("video") else None})
    return {"criteria": criteria, "verdicts": verdicts, "screenshots": shots,
            "atomic_results": result.get("results", []),
            "rubric_specification_sha256": run.metrics_json["scene_evidence"].get("rubric_specification_sha256"),
            "attempt": run.metrics_json["scene_evidence"]["attempt"], "scenarios": scenarios,
            "interventions": json.loads((work / "interventions.json").read_text(encoding="utf-8")),
            "plan_url": prefix + "plan.json", "review_url": prefix + "review.json",
            "recording": {"available": bool(shots), "commands": commands, "reason": "",
                          "warnings": ["回放会重新执行已审查的场景准备和固定动作，不调用 LLM，不更新评分。画面可能因帧率产生偏差。"],
                          "duration_ms": max([c["t_ms"] for c in commands] or [0])},
            "video": {"status": "missing", "reason": "每个局部场景独立录像；请在评分项下查看对应视频。"}}


def replay_plan(work, plan):
    """Replay the retained native trajectory, never ask the actor to explore again."""
    if not any(s.acquisition_mode == "adaptive" for s in plan.scenarios):
        return plan
    runtime = json.loads((work / "runtime.json").read_text(encoding="utf-8"))
    validate_captured_runtime(plan, runtime, work)
    rows = {row["id"]: row for row in runtime}
    raw = plan.model_dump(mode="json")
    for scenario in raw["scenarios"]:
        if scenario.get("acquisition_mode") == "adaptive":
            scenario.update(acquisition_mode="fixed", adaptive_policy=None,
                            actions=[row["action"] for row in rows[scenario["id"]]["actions"]])
    return Plan.model_validate(raw)


class SceneReplaySession(ReplaySession):
    async def _run_browser(self):
        work = Path(self.url)
        try:
            proof = json.loads((work / "result.json").read_text(encoding="utf-8"))
            if await asyncio.to_thread(digest_files, work / "game") != proof["game_sha256"]:
                raise ValueError("Frozen game changed; refusing replay")
            plan = Plan.model_validate_json((work / "plan.json").read_text(encoding="utf-8"))
            plan = replay_plan(work, plan)
            request = json.loads((work / "request.json").read_text(encoding="utf-8"))
            async def frame(image, elapsed):
                if self.stop_requested or time.monotonic() - self.last_seen > 90:
                    raise asyncio.CancelledError
                self.frame, self.position_ms, self.status = image, elapsed, "playing"
            with tempfile.TemporaryDirectory(prefix="arena-scene-replay-") as tmp:
                await execute_plan(work / "game", request["entry"], plan, Path(tmp),
                                   record_video=False, on_frame=frame)
            self.status = "stopped" if self.stop_requested else "completed"
        except asyncio.CancelledError:
            self.status = "stopped"
        except Exception as error:
            self.status, self.error = "failed", str(error)[:600]


def start_scene_replay(work, recording):
    for key, session in list(sessions.items()):
        if session.status in {"completed", "stopped", "failed"} and time.monotonic() - session.last_seen > 120:
            del sessions[key]
    if sum(s.status in {"starting", "playing"} for s in sessions.values()) >= 2 or len(sessions) >= 20:
        raise ValueError("请先停止其他回放，再重试。")
    session = SceneReplaySession(str(work), recording)
    sessions[session.id] = session
    session.task = asyncio.create_task(session.run())
    return session
