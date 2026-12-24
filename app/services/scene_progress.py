"""Read-only inspection of reviewed adapters, independent of score publication."""
import hashlib
import json
import secrets
import time
from pathlib import Path
from urllib.parse import quote

from app.config import settings
from app.services.scene_harness import Plan, digest_files
from app.services.progress_plugin import install_plugin, package_plugin, CONTROL_FORMAT
from app.services.progress_contract import Control, ProgressPlan


sessions = {}
TTL = 1800


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reviewed(work):
    """Bind approval to the exact plan actually sent to the reviewer, including old runs."""
    raw = read_json(work / "plan.json")
    if read_json(work / "review.json").get("approved") is not True:
        raise ValueError("此方案未通过审查，不能执行跳转。")
    prompt = read_json(work / "review-request.json")["prompt"]
    material = json.loads(prompt[prompt.index('{"request.json":'):])
    if material.get("plan.json") != raw:
        raise ValueError("方案已变更，与审查记录不一致。")
    plan = Plan.model_validate(raw)
    request = read_json(work / "request.json")
    plan.check_coverage(request["criteria"], request.get("rubric_specification"))
    return plan, request


def attempt_path(task_id, run_id, attempt):
    base = (settings.sandbox_dir / task_id / f"judge_{run_id}" / "scene-attempts").resolve()
    work = (base / attempt).resolve()
    if not work.is_relative_to(base) or work.parent != base:
        raise ValueError("Invalid attempt path")
    return work


def progress_catalog(task_id, run):
    base = attempt_path(task_id, run.id, "placeholder").parent
    accepted = ((run.metrics_json or {}).get("scene_evidence") or {}).get("directory")
    attempts = []
    for work in sorted(base.glob("attempt-*"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            plan, request = reviewed(work)
            runtime = {row["id"]: row for row in read_json(work / "runtime.json")}
            prefix = f"/judge-evidence/{task_id}/{run.id}/scene-attempts/{quote(work.name)}/"
            criteria = {c["id"]: c["description"] for c in request["criteria"]}
            scenes = []
            for scene in plan.scenarios:
                row = runtime.get(scene.id, {})
                if (scene.prepare_js.strip() in {"null", "undefined", "void 0"} or scene.missing_reason
                        or not row.get("preparation", {}).get("validated") or row.get("errors")):
                    continue
                prepared = next((e for e in row.get("events", []) if e["stage"] == "prepared"), None)
                if not prepared:
                    continue
                scenes.append({"id": scene.id, "criterion_id": scene.criterion_id,
                               "criterion": criteria[scene.criterion_id], "goal": scene.goal,
                               "prepare_js": scene.prepare_js, "ready_js": scene.ready_js,
                               "forbidden": scene.forbidden, "source_evidence": scene.source_evidence,
                               # The action after preparation: under a native prefix, action n.
                               "next_action": (scene.actions[scene.prepare_after_actions].model_dump()
                                               if len(scene.actions) > scene.prepare_after_actions else None),
                               "prepared_state": prepared["state"],
                               "screenshot_url": prefix + prepared["screenshot"]})
            if scenes:
                invalid = read_json(work / "invalid.json") if (work / "invalid.json").is_file() else {}
                attempts.append({"id": work.name, "accepted": work.name == accepted,
                                 "note": invalid.get("error", "未发布正式评测结果") if work.name != accepted else "正式评测使用的方案",
                                 "plan_url": prefix + "plan.json", "scenes": scenes,
                                 "plugin_url": f"/api/eval/{task_id}/runs/{run.id}/scene-progress/plugin/{work.name}"})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    attempts.sort(key=lambda item: not item["accepted"])
    return {"attempts": attempts}


def export_plugin(task_id, run, attempt):
    catalog = progress_catalog(task_id, run)
    selected = next((a for a in catalog["attempts"] if a["id"] == attempt), None)
    if not selected:
        raise ValueError("此插件没有通过审查及历史准备校验，不能应用。")
    work = attempt_path(task_id, run.id, attempt)
    plan, request = reviewed(work)
    game = (work / "game").resolve()
    # Reconstruct the expected file hashes from the immutable source and insertion audit.
    expected = digest_files((work / "source").resolve())
    audit = read_json(work / "interventions.json")
    if [{k: a[k] for k in ("path", "before", "code", "rationale")} for a in audit] != [e.model_dump() for e in plan.insertions]:
        raise ValueError("适配器插入记录与方案不一致。")
    if selected["accepted"]:
        # Early accepted adapters normalized CRLF in their insertion audit. Their
        # final result still records exact source/game byte hashes; use that proof.
        proof = read_json(work / "result.json")
        metadata = run.metrics_json["scene_evidence"]
        if (expected != proof["source_sha256"] or
                hashlib.sha256((work / "plan.json").read_bytes()).hexdigest() != metadata["plan_sha256"]):
            raise ValueError("正式评测的源文件或方案已变更。")
        expected = proof["game_sha256"]
    else:
        for edit in audit:
            if expected.get(edit["path"]) != edit["before_sha256"]:
                raise ValueError("源文件与插入记录不一致。")
            expected[edit["path"]] = edit["after_sha256"]
    if not expected or digest_files(game) != expected:
        raise ValueError("评测副本已变更，拒绝执行。")
    return package_plugin((work / "source").resolve(), request["entry"], plan,
                          [s["id"] for s in selected["scenes"]])


def create_session(task_id, run, attempt, scenario_id, parent_origin, mode="jump"):
    if mode not in {"jump", "install", "uninstall"}:
        raise ValueError("Invalid plugin mode")
    package = export_plugin(task_id, run, attempt)
    if scenario_id not in package["validated_scenarios"]:
        raise ValueError("该场景没有通过审查及历史准备校验，不能跳转。")
    source = (attempt_path(task_id, run.id, attempt) / "source").resolve()
    return create_package_session(source, package, scenario_id, parent_origin, mode)


def create_package_session(source, package, scenario_id, parent_origin, mode="jump"):
    source = source.resolve()
    if mode not in {"jump", "install", "uninstall"}:
        raise ValueError("Invalid plugin mode")
    independent = package["format"] == CONTROL_FORMAT
    if scenario_id not in package["validated_controls" if independent else "validated_scenarios"]:
        raise ValueError("控制项尚未验证通过，不能应用。")
    # Apply only to HTTP responses. Uninstall serves the exact pristine source bytes.
    overlay = install_plugin(source, package)
    if mode == "uninstall":
        overlay = {}
    entry = (source / package["entry"]).resolve()
    now = time.monotonic()
    for key in list(sessions):
        if now - sessions[key]["created"] > TTL:
            sessions.pop(key)
    if len(sessions) >= 32:
        raise ValueError("跳转预览过多，请先关闭其他面板。")
    sid = secrets.token_urlsafe(24)
    token = secrets.token_urlsafe(24)
    plan = (ProgressPlan if independent else Plan).model_validate(package["plan"])
    scene = next(s for s in (plan.controls if independent else plan.scenarios) if s.id == scenario_id)
    sessions[sid] = {"root": source, "entry": entry, "created": now, "token": token,
                     "parent_origin": parent_origin, "scene": scene,
                     "source_sha256": package["source_sha256"], "overlay": overlay, "mode": mode}
    return {"id": sid, "token": token, "mode": mode, "plugin_id": package["plugin_id"],
            "path": f"/scene-preview/{sid}/{quote(package['entry'], safe='/')}"}


def preview_file(session_id, file_path):
    session = sessions.get(session_id)
    if not session or time.monotonic() - session["created"] > TTL:
        sessions.pop(session_id, None)
        raise ValueError("预览已过期，请重新点击跳转。")
    path = (session["root"] / file_path).resolve()
    if not path.is_relative_to(session["root"]) or not path.is_file():
        raise ValueError("Preview file not found")
    raw = path.read_bytes()
    name = path.relative_to(session["root"]).as_posix()
    if hashlib.sha256(raw).hexdigest() != session["source_sha256"].get(name):
        raise ValueError("Game source changed")
    if session["mode"] == "uninstall":
        return path, raw
    raw = session["overlay"].get(name, raw)
    if path != session["entry"]:
        return path, raw
    scene = session["scene"]
    config = {"token": session["token"], "origin": session["parent_origin"], "scenario": scene.id,
              "boot": scene.boot_js, "prepare": scene.prepare_js,
              "ready": scene.ready_js, "observe": scene.observe_js,
              "auto_prepare": session["mode"] == "jump"}
    if isinstance(scene, Control):
        config.update(resume=scene.resume_js, running=scene.running_js,
                      pointer_lock_selector=scene.pointer_lock_selector)
    encoded = json.dumps(config, ensure_ascii=True).replace("<", "\\u003c")
    controller = (Path(__file__).parent.parent / "static" / "scene_progress_bridge.js").read_text(encoding="utf-8")
    # Response-only instrumentation. Never write the original, frozen game or evidence.
    html = raw.decode("utf-8") + f"\n<script>(()=>{{const config={encoded};\n{controller}\n}})();</script>"
    return path, html
