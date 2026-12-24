"""Standalone game -> progress plugin builds, independent of EvalTask/ModelRun/Judge."""
import asyncio
import json
import uuid
from pathlib import Path

from pydantic import Field

from app.config import get_harness_spec, settings
from app.services.folder_eval import folder_root, snapshot, web_files
from app.services.progress_contract import BUILD_PROMPT, REVIEW_PROMPT, ProgressPlan, Target
from app.services.progress_discovery import CheckpointMap, DISCOVER_PROMPT, DISCOVERY_REVIEW_PROMPT
from app.services.progress_plugin import fingerprint, package_controls
from app.services.progress_validation import validate_controls
from app.services.scene_harness import (
    CODEX_XHIGH_SUFFIX, StrictModel, digest_files, invoke_json, scene_codex_model, write_json,
)


class BuildRequest(StrictModel):
    root: str
    entry: str = "index.html"
    targets: list[Target] = Field(default_factory=list, max_length=40)
    progress_harness: str = "codex+gpt-5.6-sol"
    timeout: int = Field(default=900, ge=60, le=3600)
    attempts: int = Field(default=3, ge=1, le=3)


def job_path(job_id):
    if str(uuid.UUID(job_id)) != job_id:
        raise ValueError("Invalid plugin job ID")
    return settings.data_dir / "progress-plugins" / job_id


def read(path):
    # Playwright can return non-finite JS numbers (e.g. an uninitialized HUD).
    # Expose these as unknown/null, like JSON.stringify, never as zero or success.
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)


def status(work, **updates):
    path = work / "status.json"
    value = read(path) if path.exists() else {"id": work.name, "attempts": []}
    value.update(updates)
    value = json.loads(json.dumps(value), parse_constant=lambda _: None)
    temporary = work / "status.tmp"
    write_json(temporary, value)
    temporary.replace(path)
    return value


def create_job(body: BuildRequest):
    root = folder_root(body.root)
    entry = (root / body.entry).resolve()
    if not entry.is_relative_to(root) or not entry.is_file() or entry.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("请选择资源目录内的 HTML 入口")
    if len({t.id for t in body.targets}) != len(body.targets):
        raise ValueError("Duplicate target IDs")
    spec = get_harness_spec(body.progress_harness)
    api_model = body.progress_harness.startswith("deepseek-api+") and body.progress_harness.split("+", 1)[1].strip()
    xhigh_model = (body.progress_harness.endswith(CODEX_XHIGH_SUFFIX)
                   and scene_codex_model(body.progress_harness, allow_xhigh=True))
    if not api_model and not xhigh_model and (not spec or spec.binary != "codex"):
        raise ValueError("进度插件支持已有 Codex harness 预设或显式 deepseek-api+模型")
    files = web_files(root)
    work = job_path(str(uuid.uuid4()))
    work.mkdir(parents=True)
    snapshot(root, files, work / "source")
    request = body.model_dump()
    request["entry"] = entry.relative_to(root).as_posix()
    request["source_sha256"] = digest_files(work / "source")
    write_json(work / "request.json", request)
    status(work, state="queued", stage="等待生成", request=request,
           target_mode="manual" if body.targets else "automatic")
    return work.name


async def discover_targets(work, request, model_call):
    history, previous = [], None
    for number in range(1, request["attempts"] + 1):
        attempt = work / "discovery" / f"attempt-{number}"
        attempt.mkdir(parents=True)
        snapshot(work / "source", web_files(work / "source"), attempt / "source")
        write_json(attempt / "request.json", {**request, "previous": previous})
        write_json(attempt / "schema.json", CheckpointMap.model_json_schema())
        row = {"id": attempt.name, "state": "discovering"}
        history.append(row)
        status(work, state="running", stage=f"第 {number} 次自动发现阶段",
               discovery={"state": "discovering", "attempts": history})
        discovered, raw = None, None
        try:
            raw = await model_call(attempt, DISCOVER_PROMPT, "discover", request["progress_harness"], request["timeout"])
            discovered = CheckpointMap.model_validate(raw)
            discovered.check_source(attempt / "source", request["entry"])
            write_json(attempt / "discovery.json", discovered.model_dump())
            status(work, stage=f"第 {number} 次检查阶段覆盖和源码依据")
            review = await model_call(attempt, DISCOVERY_REVIEW_PROMPT, "discovery-review", request["progress_harness"], request["timeout"])
            write_json(attempt / "discovery-review.json", review)
            if review.get("approved") is not True:
                raise ValueError(f"阶段发现审查未通过: {review.get('issues', [])}")
            if digest_files(attempt / "source") != request["source_sha256"]:
                raise ValueError("阶段发现期间源快照发生变化")
            row["state"] = "reviewed"
            result = discovered.model_dump()
            write_json(work / "discovery.json", result)
            status(work, discovery={"state": "reviewed", "attempts": history, "map": result})
            return discovered.targets(), result
        except Exception as error:
            row.update(state="failed", error=str(error))
            previous = {"error": str(error), "map": discovered.model_dump() if discovered else raw}
            write_json(attempt / "invalid.json", previous)
            status(work, discovery={"state": "failed", "attempts": history})
    raise ValueError(f"自动发现阶段失败，未构建插件：{previous['error']}")


async def run_job(job_id, model_call=invoke_json, validator=validate_controls):
    work = job_path(job_id)
    request = read(work / "request.json")
    attempts, previous = [], None
    try:
        targets, discovered = request["targets"], None
        if not targets:
            targets, discovered = await discover_targets(work, request, model_call)
        write_json(work / "resolved-targets.json", targets)
        status(work, resolved_targets=targets)
        if not targets:
            status(work, state="no_checkpoints", stage="未发现可继续游玩的阶段；未生成插件，未评分")
            return
        if len(targets) > 40:
            raise ValueError(f"发现 {len(targets)} 个阶段，超过当前单包 40 项容量；保留完整发现结果，不抽样或截断")
        for number in range(1, request["attempts"] + 1):
            attempt = work / f"attempt-{number}"
            attempt.mkdir()
            snapshot(work / "source", web_files(work / "source"), attempt / "source")
            write_json(attempt / "request.json", {**request, "targets": targets, "previous": previous})
            if discovered is not None:
                write_json(attempt / "discovery.json", discovered)
            write_json(attempt / "schema.json", ProgressPlan.model_json_schema())
            row = {"id": attempt.name, "state": "building", "controls": []}
            attempts.append(row)
            status(work, state="running", stage=f"第 {number} 次生成", attempts=attempts)
            plan = None
            try:
                raw = await model_call(attempt, BUILD_PROMPT, "build", request["progress_harness"], request["timeout"])
                plan = ProgressPlan.model_validate(raw)
                plan.check_targets(targets)
                write_json(attempt / "plan.json", plan.model_dump())
                status(work, stage=f"第 {number} 次插件代码审查")
                review = await model_call(attempt, REVIEW_PROMPT, "review", request["progress_harness"], request["timeout"])
                write_json(attempt / "review.json", review)
                if review.get("approved") is not True:
                    raise ValueError(f"插件审查未通过: {review.get('issues', [])}")
                status(work, stage=f"第 {number} 次逐项验证跳转和输入")
                controls = await validator(attempt, plan, request["entry"])
                if digest_files(attempt / "source") != request["source_sha256"]:
                    raise ValueError("游戏版本与冻结输入不一致，插件作废")
                row["controls"] = controls
                valid = [c["id"] for c in controls if c["status"] == "validated"]
                if valid:
                    package = package_controls(attempt / "source", request["entry"], plan, valid)
                    write_json(attempt / "plugin.json", package)
                    write_json(attempt / "approval.json", {"plan_sha256": fingerprint(plan.model_dump()),
                                                           "plugin_id": package["plugin_id"]})
                row["state"] = "validated" if all(c["status"] == "validated" for c in controls) else "partial"
                previous = {"plan": plan.model_dump(), "controls": controls}
                status(work, attempts=attempts)
                if not any(c["status"] == "failed" for c in controls):
                    break
            except Exception as error:
                row.update(state="failed", error=str(error))
                previous = {"error": str(error), "plan": plan.model_dump() if plan else None}
                write_json(attempt / "invalid.json", previous)
                status(work, attempts=attempts)
        state = "validated" if attempts[-1]["state"] == "validated" else "partial" if any((work / a["id"] / "plugin.json").exists() for a in attempts) else "failed"
        status(work, state=state, stage="插件构建结束；未运行游戏评分", attempts=attempts)
    except BaseException as error:
        status(work, state="interrupted" if isinstance(error, asyncio.CancelledError) else "failed", stage="构建中断", error=str(error), attempts=attempts)
        raise


def artifact(job_id, attempt_id):
    if attempt_id not in {"attempt-1", "attempt-2", "attempt-3"}:
        raise ValueError("Invalid attempt")
    work = job_path(job_id) / attempt_id
    package = read(work / "plugin.json")
    proof = read(work / "approval.json")
    if (read(work / "review.json").get("approved") is not True or
            fingerprint(package["plan"]) != proof["plan_sha256"] or package["plugin_id"] != proof["plugin_id"] or
            package["plan"] != read(work / "plan.json")):
        raise ValueError("插件与审查记录不一致")
    # install_plugin additionally verifies all source and package bytes before serving.
    return work, package
