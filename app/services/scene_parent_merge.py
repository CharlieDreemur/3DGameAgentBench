"""Combine parent-level scene evidence into one round record.

Recompute counts and repeat metrics across parents, check shared run
identities and keep parent-specific details under the corresponding entry.
Paths are relative to the scene-attempts directory.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json

from app.services.evidence_contract import CONTRACT_VERSION, PROTOCOL_VERSION, canonical_hash, evaluator_fingerprint
from app.services.judge_repeat_metrics import summarize_atoms
from app.services.rubric_specification import specification_hash
from app.services.scene_repeat import repeatability_verified as _parent_repeatability_verified

DIRECTORY = "parents"
STATUSES = {"completed", "failed", "skipped", "no_cases"}
# One evaluator, one judge configuration and one policy for the whole run.
SHARED = ("evidence_contract_version", "protocol_version", "evaluator_code_sha256", "evaluator_code_hashes",
          "judge_harness", "progress_harness", "evaluation_policy", "score_use", "formal_ranking")
# What one parent's evaluation measured; kept in its `parents` entry only.
PER_PARENT = ("attempt", "plan_sha256", "runtime_sha256", "spec_sha256", "base_judge_prompt_sha256",
              "independent_judgments", "judgment_attempts", "repeatability_verified", "judge_prompt_hash",
              "judge_model", "judge_transport", "reasoning_effort", "execution_status", "admission_status")
# Recomputed over all parents below (a parent's rubric_specification_sha256 is its view's spec_sha256).
MERGED = ("directory", "rubric_specification_sha256", "source_fingerprint_sha256", "repeat_slots",
          "repeat_summary", "judgment_archive_sha256", "evaluation_mode_counts", "reviewed_at")
# The parent's own resource index. The decorator of evaluate_scenes_by_parent indexes the whole
# destination, every parent's calls included, and sets the round's evaluation_record itself.
DROPPED = ("evaluation_record",)
KNOWN = set(SHARED) | set(PER_PARENT) | set(MERGED) | set(DROPPED)


def _common(parts, key):
    values = [evidence[key] for _, evidence in parts]
    if any(value != values[0] for value in values):
        raise ValueError(f"parent evaluations disagree on {key}; they are not one evaluation")
    return deepcopy(values[0])


def _judge_identity(judged):
    """judge_identity over the accepted judge processes of every parent, from each parent's result."""
    models = {model for _, evidence in judged if evidence["judge_model"] != "unspecified"
              for model in evidence["judge_model"].split("|")}
    transports = {transport for _, evidence in judged if evidence["judge_transport"]
                  for transport in evidence["judge_transport"].split("|")}
    # A parent that already reports "unspecified" saw zero or several efforts; either way the round has no single one.
    efforts = {evidence["reasoning_effort"] for _, evidence in judged}
    return {"judge_model": "|".join(sorted(models)) or "unspecified",
            "judge_transport": "|".join(sorted(transports)) or None,
            "reasoning_effort": efforts.pop() if len(efforts) == 1 else "unspecified"}


def merge_evidence(specification, parts, *, source_hashes, harness_id, progress_harness, evaluation_policy):
    order = [row["criterion_id"] for row in specification["detailed_rubrics"]["rubrics"]]
    by_id = {part["criterion_id"]: part for part in parts}
    if len(by_id) != len(parts) or sorted(by_id) != sorted(order):
        raise ValueError("per-parent results do not cover the specification's parents exactly once")
    parts = [by_id[criterion_id] for criterion_id in order]
    source_sha256 = canonical_hash(source_hashes)
    entries, done = [], []
    for part in parts:
        if part["status"] not in STATUSES or (part["status"] == "completed") != isinstance(part.get("evidence"), dict):
            raise ValueError(f"{part['criterion_id']}: invalid per-parent status or evidence")
        entry = {"criterion_id": part["criterion_id"], "directory": part["directory"], "status": part["status"],
                 "error": part["error"], "reused": part.get("reused", False), "attempt_directory": None}
        if part["status"] == "completed":
            evidence = part["evidence"]
            if evidence["source_fingerprint_sha256"] != source_sha256:
                raise ValueError(f"{part['criterion_id']}: evaluated a different original game")
            entry["attempt_directory"] = f"{part['directory']}/{evidence['directory']}"
            entry.update(deepcopy({key: evidence[key] for key in PER_PARENT}))
            unknown = {key: value for key, value in evidence.items() if key not in KNOWN}
            if unknown:
                # Not understood here, so not merged: recorded with the parent it describes.
                entry["unmerged"] = deepcopy(unknown)
            done.append((entry, evidence))
        if part.get("reacquisition") is not None:
            # Which of the parent's two evaluations is published here, and what the other one found.
            entry["reacquisition"] = deepcopy(part["reacquisition"])
        entries.append(entry)

    # Parents whose plan had no scene made no judge call, as in a round whose plan is empty.
    judged = [(entry, evidence) for entry, evidence in done if evidence["repeat_slots"]]
    independent = min((evidence["independent_judgments"] for _, evidence in judged), default=0)
    if not judged:
        repeat_summary = summarize_atoms([])
    else:
        if any(not isinstance(evidence["repeat_summary"], dict) or evidence["repeat_summary"].get("unit") != "atom_case"
               for _, evidence in judged):
            # None only comes from an external repeat driver, which never runs per parent.
            raise ValueError("a judged parent has no atom-case repeat summary")
        cases = [deepcopy(case) for _, evidence in judged for case in evidence["repeat_summary"]["cases"]]
        repeat_summary = {**summarize_atoms(cases), "unit": "atom_case",
                          "independent_judgments": independent, "cases": cases}
    slots = [{**deepcopy(slot), "criterion_id": entry["criterion_id"], "directory": entry["attempt_directory"]}
             for entry, evidence in done for slot in evidence["repeat_slots"]]
    mode_counts = {}
    for _, evidence in done:
        for mode, count in evidence["evaluation_mode_counts"].items():
            mode_counts[mode] = mode_counts.get(mode, 0) + count

    if done:
        shared = {key: _common(done, key) for key in SHARED}
        if shared["judge_harness"] != harness_id or shared["evaluation_policy"] != evaluation_policy:
            raise ValueError("parent evaluations used a different judge harness or evaluation policy")
        reviewed_at = max((evidence["reviewed_at"] for _, evidence in done), key=datetime.fromisoformat)
    else:
        from app.services import terra_judge
        from app.services.scene_harness import CODEX_XHIGH_SUFFIX
        code_hashes, code_sha256 = evaluator_fingerprint()
        shared = {"evidence_contract_version": CONTRACT_VERSION, "protocol_version": PROTOCOL_VERSION,
                  "evaluator_code_sha256": code_sha256, "evaluator_code_hashes": code_hashes,
                  "judge_harness": harness_id,
                  # The progress harness evaluate_scenes would have recorded for these arguments.
                  "progress_harness": progress_harness or (
                      harness_id if harness_id == terra_judge.HARNESS else harness_id.removesuffix(CODEX_XHIGH_SUFFIX)),
                  "evaluation_policy": deepcopy(evaluation_policy), "score_use": "diagnostic", "formal_ranking": False}
        reviewed_at = datetime.now(timezone.utc).isoformat()
    # A parent without atomic cases still publishes its unresolved requirements as not executed,
    # exactly as they make a round-level evaluation partial; failed and skipped parents ran nothing.
    complete = all(part["status"] == "completed" for part in parts)
    spec_sha256 = specification_hash(specification)
    prompt_hashes = {evidence["base_judge_prompt_sha256"] for _, evidence in done
                     if isinstance(evidence.get("base_judge_prompt_sha256"), str) and evidence["base_judge_prompt_sha256"]}
    merged_base_prompt_sha = (
        next(iter(prompt_hashes)) if len(prompt_hashes) == 1
        else canonical_hash({entry["criterion_id"]: entry["base_judge_prompt_sha256"] for entry, _ in done})
    )
    return {
        "directory": DIRECTORY,
        # One per-parent evaluation per call; each parent's own attempt number is in `parents`.
        "attempt": 1,
        "evidence_unit": "parent",
        "progress_harness": shared["progress_harness"],
        "judge_prompt_hash": hashlib.sha1(json.dumps([slot.get("prompt_sha256") for slot in slots]).encode()).hexdigest()[:12],
        "rubric_specification_sha256": spec_sha256,
        "evaluation_policy": shared["evaluation_policy"],
        "plan_sha256": canonical_hash({entry["criterion_id"]: entry["plan_sha256"] for entry, _ in done}),
        "independent_judgments": independent,
        "judgment_attempts": sum(evidence["judgment_attempts"] for _, evidence in done),
        "repeatability_verified": _parent_repeatability_verified(repeat_summary),
        "repeat_summary": repeat_summary,
        "repeat_slots": slots,
        "base_judge_prompt_sha256": merged_base_prompt_sha,
        "score_use": shared["score_use"],
        "formal_ranking": shared["formal_ranking"],
        "judgment_archive_sha256": {f"{entry['attempt_directory']}/{name}": digest for entry, evidence in done
                                    for name, digest in evidence["judgment_archive_sha256"].items()},
        "evidence_contract_version": shared["evidence_contract_version"],
        "protocol_version": shared["protocol_version"],
        **_judge_identity(judged),
        "judge_harness": shared["judge_harness"],
        "spec_sha256": spec_sha256,
        "source_fingerprint_sha256": source_sha256,
        "runtime_sha256": canonical_hash({entry["criterion_id"]: entry["runtime_sha256"] for entry, _ in done}),
        "evaluator_code_sha256": shared["evaluator_code_sha256"],
        "evaluator_code_hashes": shared["evaluator_code_hashes"],
        "reviewed_at": reviewed_at,
        "execution_status": "completed" if complete and all(
            evidence["execution_status"] == "completed" for _, evidence in done) else "partial",
        "admission_status": "accepted" if complete and all(
            evidence["admission_status"] == "accepted" for _, evidence in done) else "diagnostic",
        "evaluation_mode_counts": mode_counts,
        "parents": entries,
    }
