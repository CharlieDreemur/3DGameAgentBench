"""Judge the frozen evidence of one policy-bound attempt again under changed policy settings.

An experiment tool. Nothing is planned, reviewed, executed or captured again: the new judgment
reads exactly the plan, runtime and screenshots the original judgment read, through the same
judging routine (two independent judgments, the same repair budget), and differs only in the
policy settings named by the caller. The original attempt is never written to, and the output
is a comparison for people to read, not a score.

judgment_repeatability keeps its stricter admission (a wholly clean pre-policy capture); this
module admits what a policy-bound evaluation actually published, including attempts that ran
with some checks withheld.
"""
from __future__ import annotations

from fnmatch import fnmatch
import hashlib
import json
from pathlib import Path
import shutil

from app.services.evaluation_policy import policy_settings, validate_policy
from app.services.rubric_specification import specification_hash
from app.services.scene_harness import InvalidAttempt, Plan, _judge_scene_attempt, digest_files, invoke_json, write_json
from app.services.scene_recovery import _file_hashes

DECIDED = ("PASS", "FAIL")
# Top-level entries only: what an earlier judgment wrote, and bulky files no judgment reads.
# Everything below the top level is evidence (an adaptive capture keeps its own invocations).
NOT_COPIED = ("judgment*", "result.json", "repeat-slots.json", "invocations", "videos", "*.log")
REQUIRED = ("request.json", "plan.json", "runtime.json", "review.json", "result.json")


def judging_policy(request, overrides):
    """The capture's own evaluation policy with some settings replaced, for this experiment only.

    Everything the overrides do not name stays as captured, so the new judgment differs from the
    original one in exactly the named settings.
    """
    captured = request.get("evaluation_policy")
    if captured is None:
        raise ValueError("a new judgment under changed settings needs a capture bound to an evaluation policy")
    if not isinstance(overrides, dict) or not overrides:
        raise ValueError("policy overrides must name at least one setting")
    settings = policy_settings(captured)
    if set(overrides) - set(settings):
        raise ValueError(f"unknown evaluation policy settings: {sorted(set(overrides) - set(settings))}")
    changed = {name: value for name, value in overrides.items() if settings[name] != value}
    if not changed:
        raise ValueError("policy overrides equal the captured policy; nothing would differ")
    name = captured["name"] + "+" + ",".join(f"{key}={changed[key]}" for key in sorted(changed))
    return validate_policy({"schema": captured["schema"], "name": name, "settings": {**settings, **changed}})


def admit(attempt):
    """Read-only admission of a published attempt: its result must bind the files still on disk."""
    work = Path(attempt).resolve()
    if not work.is_dir() or (work / "invalid.json").exists() or not all((work / name).is_file() for name in REQUIRED):
        raise InvalidAttempt("a new judgment needs a completed, published attempt")
    request, prior = (json.loads((work / name).read_text(encoding="utf-8")) for name in ("request.json", "result.json"))
    spec = request.get("rubric_specification")
    if spec is None or request.get("evaluation_policy") is None:
        raise InvalidAttempt("a new judgment needs a frozen atomic specification and an evaluation policy")
    bound = {"rubric_specification_sha256": specification_hash(spec),
             "source_sha256": digest_files(work / "source"), "game_sha256": digest_files(work / "game"),
             "plan_sha256": hashlib.sha256((work / "plan.json").read_bytes()).hexdigest(),
             "evaluation_policy": request["evaluation_policy"]}
    if any(prior.get(key) != value for key, value in bound.items()):
        raise InvalidAttempt("the published result does not bind the source, game, plan, specification "
                             "and policy now in the attempt")
    if not isinstance(prior.get("results"), list) or not any(row.get("diagnostics") for row in prior["results"]):
        raise InvalidAttempt("the published result judged no atom")
    return work, request, prior, Plan.model_validate(json.loads((work / "plan.json").read_text(encoding="utf-8")))


def _statuses(results):
    rows = {}
    for parent in results:
        for row in parent.get("diagnostics") or []:
            key = (row["criterion_id"], row["atom_id"], row["case_id"])
            if key in rows:
                raise InvalidAttempt("duplicate atom case in a judgment result")
            rows[key] = row
    return rows


def _change(before, after):
    if before == after:
        return "same"
    if before in DECIDED and after in DECIDED:
        return "flipped"            # PASS <-> FAIL: the one change that must be read by a person
    if after in DECIDED:
        return "newly_decided"
    if before in DECIDED:
        return "no_longer_decided"
    return "other"                  # e.g. UNKNOWN <-> BLOCKED; neither side is a verdict


def compare(prior_results, new_results):
    """Per atom case: the published status and the new one. Never a score."""
    before, after = _statuses(prior_results), _statuses(new_results)
    if set(before) != set(after):
        raise InvalidAttempt("the new judgment covers different atom cases than the published one")
    cases = []
    for key in sorted(before):
        old, new = before[key], after[key]
        cases.append({"criterion_id": key[0], "atom_id": key[1], "case_id": key[2],
                      "before": old["status"], "after": new["status"],
                      "change": _change(old["status"], new["status"]),
                      "before_reasoning": old.get("reasoning"), "after_reasoning": new.get("reasoning"),
                      "before_unknown_reason": old.get("unknown_reason"),
                      "after_unknown_reason": new.get("unknown_reason")})
    parents = {}
    for name, results in (("before", prior_results), ("after", new_results)):
        for parent in results:
            if parent.get("diagnostics"):
                parents.setdefault(parent["criterion_id"], {})[name] = {
                    "scene_status": parent.get("scene_status"), "passed": parent.get("passed")}
    counts = {}
    for case in cases:
        counts[case["change"]] = counts.get(case["change"], 0) + 1
    return {"cases": cases, "parents": parents, "change_counts": counts,
            "flipped": [case["atom_id"] for case in cases if case["change"] == "flipped"]}


async def rejudge(attempt, destination, *, overrides, timeout=900, model_call=invoke_json):
    """Copy the evidence, judge it once more under the changed settings, write comparison.json."""
    work, request, prior, plan = admit(attempt)
    policy = judging_policy(request, overrides)
    destination = Path(destination).resolve()
    if destination.is_relative_to(work) or work.is_relative_to(destination):
        raise ValueError("the new judgment must be written outside the original attempt")
    frozen = _file_hashes(work)
    destination.mkdir(parents=True, exist_ok=False)
    copy = destination / "attempt"
    shutil.copytree(work, copy, ignore=lambda directory, names: [] if Path(directory) != work else [
        name for name in names if any(fnmatch(name, pattern) for pattern in NOT_COPIED)])
    write_json(destination / "experiment.json", {
        "mode": "fixed_evidence_new_judgment", "source_attempt": str(work),
        "source_file_sha256": frozen, "source_evaluation_policy": request["evaluation_policy"],
        "judging_evaluation_policy": policy, "overrides": overrides,
        "published_result_used_as_ground_truth": False, "score_use": "none"})

    async def emit(*args):
        pass

    results, metadata = await _judge_scene_attempt(
        work=copy, source=work / "source", plan=plan, criteria=request["criteria"],
        rubric_specification=request["rubric_specification"], source_hashes=prior["source_sha256"],
        game_hashes=prior["game_sha256"], harness_id=request["judge_harness"],
        progress_harness=request["progress_harness"], timeout=timeout, model_call=model_call,
        number=prior.get("attempt", 1), emit=emit, evaluation_policy=policy)
    if _file_hashes(work) != frozen:
        raise InvalidAttempt("the original attempt changed during the new judgment")
    report = {"source_attempt": str(work), "judging_evaluation_policy": policy,
              "base_judge_prompt_sha256": {"before": prior.get("base_judge_prompt_sha256"),
                                           "after": metadata.get("base_judge_prompt_sha256")},
              **compare(prior["results"], results)}
    write_json(destination / "comparison.json", report)
    return report
