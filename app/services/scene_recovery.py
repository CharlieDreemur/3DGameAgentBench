"""Verify fully captured attempts interrupted by teardown or judgment capacity."""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path

from app.services.atomic_scene import atomic_cases
from app.services.rubric_specification import uses_advisory_scene_audit, specification_hash, validate_rubric_specification
from app.services.scene_harness import (
    InvalidAttempt, Plan, digest_files, insert_bytes, native_prefix_enabled, post_capture_timeouts_only,
    segmented_cases_policy, source_bundle, validate_captured_runtime, validate_plan_native_prefix,
    validate_plan_segments, write_json,
)


def _read(work, name):
    return json.loads((work / name).read_text(encoding="utf-8"))


def _file_hashes(root):
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)() or not path.resolve().is_relative_to(root):
            raise InvalidAttempt("recovery inputs must not contain links outside their frozen directory")
        if path.is_file():
            hashes[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _validate_capture(source_attempt: Path, *, source: Path, entry: str, criteria: list,
                      prompt: str, rubric_specification: dict, harness_id: str,
                      progress_harness: str | None = None, record_video=False,
                      interruption_record: Path | None = None, completed=False):
    """Read-only admission; require independently reviewed source and complete capture."""
    work, source = Path(source_attempt).resolve(), Path(source).resolve()
    if not work.is_dir() or not source.is_dir():
        raise InvalidAttempt("recovery source directory does not exist")
    if not completed and ((work / "judgment.json").exists() or (work / "result.json").exists()):
        raise InvalidAttempt("recovery accepts only captured evidence awaiting its first judgment")
    prior_result = None
    if completed:
        if interruption_record is not None or not all((work / name).is_file() for name in ('result.json', 'judgment.json')):
            raise InvalidAttempt('repeat judgment requires a completed captured attempt')
        prior_result = _read(work, 'result.json')
        if not isinstance(prior_result.get('results'), list) or not prior_result['results']:
            raise InvalidAttempt('repeat judgment requires an archived result, not an empty run')
    input_hashes = _file_hashes(work)
    spec = validate_rubric_specification(rubric_specification, criteria, prompt=prompt)
    request = _read(work, "request.json")
    expected = {"entry": entry, "criteria": criteria, "task_prompt": prompt,
                "rubric_specification": spec, "rubric_specification_sha256": specification_hash(spec),
                "judge_harness": harness_id, "progress_harness": progress_harness or harness_id,
                "atomic_cases": [{key: value for key, value in row.items() if key != "atom"}
                                 for row in atomic_cases(spec)]}
    if any(request.get(key) != value for key, value in expected.items()):
        raise InvalidAttempt("recovery request differs from current task/specification/harness")
    invalid = _read(work, "invalid.json") if (work / "invalid.json").is_file() else {}
    errors = (_read(work, "cleanup.json").get("cleanup_errors") if (work / "cleanup.json").is_file() else [])
    detail = invalid.get("error", "")
    teardown = (isinstance(detail, str) and detail.startswith("invalid_scene_attempt: browser cleanup failed:")
                and post_capture_timeouts_only(errors))
    character_budget = (isinstance(detail, str) and detail.startswith(
        "invalid_scene_attempt: source/evidence bundle exceeds the model input character budget"))
    image_budget = (isinstance(detail, str) and detail.startswith("invalid_scene_attempt: ")
                    and (detail.endswith(": one scenario exceeds the judgment image budget")
                         or detail.endswith(": more than 48 judgment images")))
    capacity = (character_budget or image_budget) and errors == []
    interrupted = False
    receipt = None
    if interruption_record is not None:
        receipt_path = Path(interruption_record).resolve()
        receipt_bytes = receipt_path.read_bytes()
        receipt = json.loads(receipt_bytes)
        interrupted = (not (work / "invalid.json").exists() and errors == []
                       and receipt.get("status") == "interrupted_during_judgment"
                       and receipt.get("worker_stopped") is True
                       and receipt.get("source_attempt") == str(work)
                       and receipt.get("source_file_sha256") == input_hashes
                       and isinstance(receipt.get("reason"), str) and bool(receipt["reason"].strip())
                       and (any(work.glob("judgment*-request.json"))
                            or any(work.glob("judgment-attempts/*/host-request.json"))))
        if not interrupted:
            raise InvalidAttempt("interrupted recovery requires a stopped worker receipt binding exact saved files")
    if completed and ((work / 'invalid.json').exists() or errors):
        raise InvalidAttempt('repeat judgment requires a completed capture without execution/cleanup errors')
    if not completed and not interrupted and (invalid.get("result_updated") is not False or not (teardown or capacity)):
        raise InvalidAttempt("recovery requires only post-capture browser/driver timeouts or judgment capacity failure")
    raw_plan, review = _read(work, "plan.json"), _read(work, "review.json")
    plan = Plan.model_validate(raw_plan)
    plan.check_coverage(criteria, spec)
    # A captured native prefix is admitted only under the policy its own frozen request carried.
    validate_plan_native_prefix(plan, native_prefix_enabled(request))
    validate_plan_segments(plan, *segmented_cases_policy(request))
    if uses_advisory_scene_audit(spec):
        from app.services.scene_advisory import adapter_findings, validate_scene_audit
        try:
            audit = validate_scene_audit(review, plan)
        except ValueError as error:
            raise InvalidAttempt(f'recovery advisory audit is invalid: {error}') from error
        # Retain specification/measurement findings without inventing an approval
        # vote. Recovery here requires a wholly safe, fully captured original plan.
        if adapter_findings(audit):
            raise InvalidAttempt('recovery advisory audit retains adapter or bridge defects')
        if (work / 'blocked-adapter.json').is_file() and _read(work, 'blocked-adapter.json').get('cases'):
            raise InvalidAttempt('recovery does not admit withheld adapter cases')
    elif review.get("approved") is not True or review.get("issues"):
        raise InvalidAttempt("recovery plan has no approved independent review")
    review_prompt = _read(work, "review-request.json").get("prompt", "")
    try:
        reviewed = json.loads(review_prompt[review_prompt.index('{"request.json":'):])
    except (ValueError, TypeError) as error:
        raise InvalidAttempt("recovery review request material is missing or malformed") from error
    sources, omitted = source_bundle(work / "source", entry)
    # Older reviews included verified engines before the transport allowlist
    # omitted them. Restore only an exact, fully reviewed engine for comparison;
    # every other omission and all source/request/plan bindings remain strict.
    reviewed_sources = reviewed.get("source_files")
    reviewed_omitted = reviewed.get("omitted_source_files")
    if isinstance(reviewed_sources, dict) and isinstance(reviewed_omitted, dict):
        for name, reason in list(omitted.items()):
            if reason == "engine_library" and name in reviewed_sources and name not in reviewed_omitted:
                content = reviewed_sources[name]
                if isinstance(content, str) and content.encode("utf-8") == (work / "source" / name).read_bytes():
                    sources[name] = content
                    del omitted[name]
    # Under the unset_omitted view the audit read source scenes without their host-verified unset
    # fields. That view is a fixed projection of the plan, so the same comparison binds the plan.
    shown_plan = raw_plan
    if request.get("evaluation_policy") is not None:
        from app.services.evaluation_policy import policy_settings
        from app.services.scene_source_acquisition import source_review_view
        if policy_settings(request["evaluation_policy"])["source_review_view"] == "unset_omitted":
            shown_plan = source_review_view(raw_plan)[0]
    if (reviewed.get("request.json") != request or reviewed.get("plan.json") != shown_plan
            or reviewed.get("source_files") != sources or reviewed.get("omitted_source_files") != omitted):
        raise InvalidAttempt("recovery request/plan/source differs from material actually reviewed")
    source_hashes = digest_files(source)
    if not source_hashes or digest_files(work / "source") != source_hashes:
        raise InvalidAttempt("recovery original source differs from the current game artifact")
    audit = _read(work, "interventions.json")
    if not isinstance(audit, list) or len(audit) != len(plan.insertions):
        raise InvalidAttempt("recovery insertion audit does not match the reviewed plan")
    expected_game, modified, context = dict(source_hashes), {}, None
    if (work / "atomic-start.json").is_file():
        from app.services.atomic_plugin import validate_atomic_binding
        from app.services.scene_harness import _atomic_plugin_material, _check_atomic_plugin_plan
        from app.services.progress_plugin import install_plugin
        saved = _read(work, "atomic-start.json")
        context = validate_atomic_binding(saved["atomic_start_binding"], spec, work / "source",
                                          entry, saved["atomic_start_policies"])
        _check_atomic_plugin_plan(context, plan)
        if request.get("atomic_plugin") != _atomic_plugin_material(context):
            raise InvalidAttempt("recovery plugin binding differs from the actual reviewed request")
        modified = install_plugin(work / "source", context.package) if context.package else {}
        expected_game.update({name: hashlib.sha256(body).hexdigest() for name, body in modified.items()})
        overlay = _read(work, "atomic-plugin-overlay.json")
        if overlay.get("binding") != context.metadata:
            raise InvalidAttempt("recovery plugin overlay does not bind the saved case policies")
        wanted = {row["path"]: row for row in overlay.get("files", [])}
        if set(wanted) != set(modified) or any(
                wanted[name].get("original_sha256") != source_hashes[name]
                or wanted[name].get("installed_sha256") != expected_game[name] for name in modified):
            raise InvalidAttempt("recovery plugin overlay bytes differ from the reviewed plugin")
    elif request.get("atomic_plugin") is not None:
        raise InvalidAttempt("recovery is missing its frozen atomic plugin binding")
    for edit, record in zip(plan.insertions, audit, strict=True):
        if any(record.get(key) != value for key, value in edit.model_dump().items()):
            raise InvalidAttempt("recovery insertion differs from reviewed plan")
        path = (work / "source" / edit.path).resolve()
        if not path.is_relative_to((work / "source").resolve()) or path.suffix.lower() not in {".html", ".js", ".mjs"}:
            raise InvalidAttempt("unsafe recovery insertion path")
        name = path.relative_to((work / "source").resolve()).as_posix()
        if name not in expected_game:
            raise InvalidAttempt("recovery insertion source file is missing")
        old = modified.get(name, path.read_bytes())
        if hashlib.sha256(old).hexdigest() != record.get("before_sha256"):
            raise InvalidAttempt("recovery insertion input hash differs from audit")
        new = insert_bytes(old, edit)
        expected_game[name] = hashlib.sha256(new).hexdigest()
        if expected_game[name] != record.get("after_sha256"):
            raise InvalidAttempt("recovery insertion output hash differs from audit")
        modified[name] = new
    if digest_files(work / "game") != expected_game:
        raise InvalidAttempt("recovery game differs from the audited additive insertions")
    if completed and any(prior_result.get(key) != value for key, value in {
            'source_sha256': source_hashes, 'game_sha256': expected_game,
            'rubric_specification_sha256': specification_hash(spec)}.items()):
        raise InvalidAttempt('archived result does not bind the captured source/game/specification')
    runtime = _read(work, "runtime.json")
    validate_captured_runtime(plan, runtime, work, record_video)
    if context is not None:
        from app.services.atomic_plugin_capture import validate_atomic_plugin_capture
        validate_atomic_plugin_capture(context, plan, runtime, work)
    runtime_errors = [error for row in runtime for error in row.get("cleanup_errors", [])]
    if runtime_errors != errors:
        raise InvalidAttempt("recovery cleanup diagnostics disagree with captured runtime")
    # Record exact bytes and refuse races while the admission checks were running.
    if _file_hashes(work) != input_hashes:
        raise InvalidAttempt("recovery inputs changed during validation")
    return plan, {"source_attempt": str(work), "source_file_sha256": input_hashes,
                  "source_sha256": source_hashes, "game_sha256": expected_game,
                  "rubric_specification_sha256": specification_hash(spec),
                  "reason": ("completed capture selected for independent repeated judgment; old verdict is not ground truth" if completed else
                             "complete capture; judging worker stopped before a final verdict" if interrupted else
                             "complete capture; judgment input exceeded the image budget" if image_budget else
                             "complete capture; judgment input exceeded the character budget" if character_budget else
                             "complete capture; only post-capture browser/driver cleanup timed out"),
                  **({"interruption_record": receipt, "interruption_record_path": str(receipt_path),
                      "interruption_record_sha256": hashlib.sha256(receipt_bytes).hexdigest()} if interrupted else {}),
                  "cleanup_errors": errors}


def validate_recovery(source_attempt: Path, **validation):
    """Admit only complete captures still awaiting their first judgment."""
    return _validate_capture(source_attempt, completed=False, **validation)


def validate_completed_capture(source_attempt: Path, **validation):
    """Verify completed evidence for repetition without treating old scores as truth."""
    return _validate_capture(source_attempt, completed=True, **validation)


def prepare_recovery(source_attempt: Path, *, destination: Path, **validation):
    """Copy validated inputs to a new attempt; never alter the rejected original."""
    plan, proof = validate_recovery(source_attempt, **validation)
    original = Path(proof["source_attempt"])
    destination = Path(destination).resolve()
    if destination.is_relative_to(original):
        raise InvalidAttempt("recovery destination must be outside the original attempt")
    destination.mkdir(parents=True, exist_ok=True)
    work = destination / f"attempt-recovery-{uuid.uuid4().hex[:8]}"
    shutil.copytree(original, work)
    if _file_hashes(work) != proof["source_file_sha256"] or _file_hashes(original) != proof["source_file_sha256"]:
        raise InvalidAttempt("recovery inputs changed while copying")
    def history_path(name):
        target = work / ("recovery-source-" + name)
        return target if not target.exists() else target.with_name(target.name + "-" + uuid.uuid4().hex[:8])

    # Repeated interruptions retain every old slot and recovery receipt. This
    # recovery performs two fresh judgments; history is never a new observation.
    for name in ("invalid.json", "judgment-attempts", "repeat-slots.json", "recovery.json"):
        if (work / name).exists():
            (work / name).rename(history_path(name))
    prior_judgment = [path for path in work.glob("judgment*") if path.is_file()]
    if prior_judgment:
        archive = history_path("judgment-files")
        archive.mkdir()
        for path in prior_judgment:
            path.rename(archive / path.name)
    write_json(work / "recovery.json", proof)
    return work, plan
