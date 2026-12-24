"""Scene evaluation with the parent rubric, not the round, as the unit of evidence.

The round-level loop (scene_harness.evaluate_scenes) plans, audits, captures and judges every
parent of a round as one plan with one shared adapter. One unsafe adapter or one unusable plan
then withholds every parent, and each repair rewrites the whole plan.

Here every parent runs that same `evaluate_scenes` on its own view of the frozen specification
(direct_calibration.select_parents), in its own worker process and its own directory. A parent
that cannot be evaluated is published as not executed (evaluator error), never as a game verdict,
and the other parents are unaffected. Prompts, review, judgment, aggregation and scoring are
untouched: every measured row is exactly the row `evaluate_scenes` returned for that parent.

With the policy setting `reacquisition: undecided`, a parent whose first evaluation was judged
but not decided gets one second, complete and independent evaluation that is told which evidence
the first one lacked. A decided parent is never evaluated again, and rows are never assembled
from two evaluations: the second row is published only when it decides the parent.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from app.services.atomic_scene import UNPLANNABLE_ROUTE_REASONS, aggregate_atomic, atomic_cases
from app.services.evaluation_policy import policy_settings, validate_policy
from app.services.evaluation_record import record_scene_evaluation
from app.services.evidence_contract import (
    REPOSITORY, attach_evidence_contracts, canonical_hash, evaluator_fingerprint,
)
from app.services.rubric_specification import uses_advisory_scene_audit, select_parents, specification_hash, validate_rubric_specification
from app.services.scene_harness import InvalidAttempt, digest_files, write_json
from app.services.scene_model_process import finish_cleanup, reap_model_process, start_model_process
from app.services.scene_parent_merge import merge_evidence
from app.services.scoring import JudgeUnmeasurable

try:
    import fcntl  # noqa: F401  (the worker's cross-process browser gate needs it)
    BROWSER_GATE = True
except ImportError:
    BROWSER_GATE = False

PARENTS = "parents"
REACQUIRE = "reacquire"
REQUEST_NAME = "parent-request.json"
OUTCOME_NAME = "parent-outcome.json"
LOG_NAME = "parent-worker.log"

# Model calls of different parents overlap; browser captures never do (see the worker's gate).
PARENT_CONCURRENCY = 3
# One task must finish inside three hours including specification freezing and reporting.
WALL_BUDGET_SECONDS = 165 * 60
# A parent started with less than this left would be stopped before it could be judged.
START_CUTOFF_SECONDS = 20 * 60
PARENT_TIMEOUT_SECONDS = 45 * 60
# A parent's model calls are far shorter than a whole round's. A hung call must leave the parent
# time for another attempt, so it may not use the round-level limit (an hour on HardBench).
CALL_TIMEOUT_SECONDS = 15 * 60
# Time a stopped worker gets to cancel its own model calls and close its browser.
STOP_GRACE_SECONDS = 30

REACQUISITION_NOTE = (
    "A first, independent evidence collection for this parent left the listed cases undecided. "
    "Each finding quotes why a judge could not decide, or why the adapter was withheld. The "
    "findings say which evidence was missing; they contain no verdict and no decided result. "
    "Collect fresh native evidence that closes these gaps, for every case of the parent.")


def unevaluated_rows(specification, criteria, reason):
    """Rows of parents none of whose cases ran, in the host's own withheld-case form.

    aggregate_atomic already defines how an unexecuted case is published (BLOCKED_ADAPTER with
    cause evaluator_error, never PASS or FAIL). Reusing it keeps a single definition of that row.
    A parent without atomic cases keeps its unresolved-requirement diagnostics unchanged.
    """
    blocked = [{"criterion_id": row["criterion_id"], "atom_id": row["atom_id"], "case_id": row["case_id"],
                "cause": "evaluator_error", "reason": reason} for row in atomic_cases(specification)]
    return aggregate_atomic(SimpleNamespace(scenarios=[], unplannable=[]),
                            {"valid": True, "issues": [], "scenarios": []},
                            criteria, specification, [], blocked_cases=blocked)


def attach_unevaluated_contracts(rows, folder, view, source_hashes, harness_id):
    """Give host-written rows the evidence contract evaluate_scenes gives an empty plan's rows."""
    work = folder / "unevaluated"
    work.mkdir(exist_ok=True)
    write_json(work / "plan.json", {"scenarios": [], "unplannable": []})
    write_json(work / "runtime.json", [])
    attach_evidence_contracts(rows, work=work, harness_id=harness_id, spec_sha256=specification_hash(view),
                              source_hashes=source_hashes, plan_path=work / "plan.json",
                              runtime_path=work / "runtime.json")
    return rows


def decided(row):
    return row.get("scene_status") in {"PASS", "FAIL"}


def case_statuses(row):
    return {part["id"]: part["status"] for part in row.get("diagnostics", []) if part.get("atom_id") is not None}


def undecided_findings(row):
    """Why each executable case of a parent was left undecided, for a second evidence collection.

    Only what was missing is passed on: the words of the judges who could not decide, and the
    audit's reason for withholding an adapter. Decided cases, the reasoning of a judge who did
    decide and the tally of a disagreement are left out, so the second collection is told what
    to observe and never what was concluded.
    """
    findings = []
    for part in row.get("diagnostics", []):
        if part.get("atom_id") is None or part.get("status") not in {"UNKNOWN", "BLOCKED_ADAPTER"}:
            continue
        if part["status"] == "BLOCKED_ADAPTER":
            route, reasons, codes = "evaluator_adapter", [part.get("reasoning")], []
        else:
            repeats = part.get("repeat_judgments") or []
            undecided = [repeat["raw_judgment"] for repeat in repeats
                         if repeat.get("verdict") == "UNKNOWN" and isinstance(repeat.get("raw_judgment"), dict)]
            reasons = [judgment.get("reasoning") for judgment in undecided]
            codes = {judgment.get("unknown_reason") for judgment in undecided}
            if not repeats:
                # Not judged at all (e.g. the builder declared no native route): the host's own words.
                reasons, codes = [part.get("reasoning")], {part.get("unknown_reason")}
            codes = sorted(code for code in codes if code)
            route = ("evaluator_route" if UNPLANNABLE_ROUTE_REASONS.intersection(codes)
                     else "evidence_or_contract_diagnosis")
        findings.append({"parent_id": row["criterion_id"], "atom_id": part["atom_id"], "case_id": part["case_id"],
                         "status": part["status"], "route": route, "unknown_reasons": codes,
                         "reasons": [reason for reason in reasons if reason],
                         "criterion_invalid_inferred": False})
    return findings


async def _stop_worker(tree):
    """SIGTERM lets the worker cancel its model calls and browser; then its group is reaped."""
    if os.name != "nt" and tree.process.returncode is None:
        try:
            tree.process.terminate()
            await asyncio.wait_for(tree.wait(), STOP_GRACE_SECONDS)
        except (ProcessLookupError, asyncio.TimeoutError):
            pass
    return await reap_model_process(tree)


async def run_worker(request, folder, timeout):
    """Evaluate one parent in its own process. Returns the worker's outcome document."""
    request_path, outcome_path = folder / REQUEST_NAME, folder / OUTCOME_NAME
    write_json(request_path, request)
    outcome_path.unlink(missing_ok=True)
    # The worker must import this checkout and the packages the Arena process itself resolved.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPOSITORY), *(p for p in sys.path if p)])}
    with (folder / LOG_NAME).open("ab") as log:
        tree = await start_model_process(
            sys.executable, "-m", "app.services.scene_parent_worker", str(request_path), str(outcome_path),
            cwd=str(REPOSITORY), env=env, stdin=asyncio.subprocess.DEVNULL, stdout=log,
            stderr=asyncio.subprocess.STDOUT)
        try:
            code = await asyncio.wait_for(tree.wait(), timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as error:
            await finish_cleanup(_stop_worker(tree))
            if isinstance(error, asyncio.CancelledError):
                raise
            return {"status": "failed", "kind": "parent_timeout", "infrastructure": False,
                    "error": f"parent evaluation exceeded {int(timeout)}s and was stopped"}
    try:
        outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
        if outcome.get("status") not in {"completed", "failed"}:
            raise ValueError("unknown outcome status")
        return outcome
    except (OSError, ValueError, AttributeError) as error:
        return {"status": "failed", "kind": "worker_lost", "infrastructure": False,
                "error": f"worker exited {code} without a readable outcome ({error}); see {LOG_NAME}"}


@record_scene_evaluation
async def evaluate_scenes_by_parent(*, source, entry, criteria, prompt, destination, harness_id,
                                    timeout=900, record_video=True, on_step=None, progress_harness=None,
                                    rubric_specification=None, evaluation_policy=None,
                                    recovery_from=None, atomic_start_binding=None, atomic_start_policies=None,
                                    evaluator_sha256=None, judge_api_sha256=None,
                                    browser_gate=None, run_parent=run_worker, concurrency=PARENT_CONCURRENCY,
                                    wall_budget=WALL_BUDGET_SECONDS, clock=time.monotonic):
    """Same contract as evaluate_scenes: (one row per criterion, evidence metadata), nothing published."""
    if rubric_specification is None or evaluation_policy is None:
        raise InvalidAttempt("per-parent evaluation requires a frozen specification and an evaluation policy")
    if recovery_from is not None or atomic_start_binding is not None or atomic_start_policies is not None:
        raise InvalidAttempt("per-parent evaluation supports neither evidence recovery nor atomic plugin starts")
    policy = validate_policy(evaluation_policy)
    settings = policy_settings(policy)
    if settings["evidence_unit"] != "parent":
        raise InvalidAttempt("evaluation policy does not select per-parent evidence")
    specification = validate_rubric_specification(rubric_specification, criteria, prompt=prompt)
    if not uses_advisory_scene_audit(specification):
        raise InvalidAttempt("per-parent evaluation requires an advisory-audit specification")
    source, destination = Path(source).resolve(), Path(destination).resolve()
    root = destination / PARENTS
    root.mkdir(parents=True, exist_ok=True)
    # The caller may share one gate between evaluations so that no two browsers of a host overlap.
    gate = str(browser_gate or root / ".browser.lock") if BROWSER_GATE else None
    call_timeout = min(timeout, CALL_TIMEOUT_SECONDS)
    # A parent keeps its directory across reruns: evaluate_scenes reads the rejected designs of
    # earlier attempts in that directory as repair feedback, which must stay within one parent.
    index = {f"{number:03d}": row["criterion_id"]
             for number, row in enumerate(specification["detailed_rubrics"]["rubrics"], 1)}
    index_path = root / "index.json"
    if index_path.is_file() and json.loads(index_path.read_text(encoding="utf-8")) != index:
        raise InvalidAttempt("per-parent directories belong to a different specification; use a new destination")
    write_json(index_path, index)
    source_hashes = await asyncio.to_thread(digest_files, source)
    by_id = {criterion["id"]: criterion for criterion in criteria}
    shared = {"source": source_hashes, "entry": entry, "criteria": canonical_hash(criteria),
              "prompt": hashlib.sha256(prompt.encode()).hexdigest(), "policy": policy,
              "evaluator_code": evaluator_fingerprint()[1], "evaluator_sha256": evaluator_sha256,
              "judge_harness": harness_id, "progress_harness": progress_harness,
              "judge_api_sha256": judge_api_sha256, "record_video": record_video, "timeout": call_timeout}
    if not BROWSER_GATE:
        concurrency = 1
    slots = asyncio.Semaphore(concurrency)
    deadline = clock() + wall_budget
    views = {}  # parent id -> (directory number, single-parent view, identity of its first evaluation)

    async def emit(detail, number):
        if on_step is None:
            return
        try:
            await on_step({"action": "scene_parent", "detail": detail, "scene_attempt": int(number)})
        except Exception:
            pass  # progress reporting never decides an evaluation

    def unevaluated(view, number, parent_id, part, status, error):
        reason = f"Parent {parent_id} was evaluated on its own and has no result: {error}"[:2000]
        rows = attach_unevaluated_contracts(unevaluated_rows(view, [by_id[parent_id]], reason),
                                            root / number, view, source_hashes, harness_id)
        return {**part, "status": status, "error": error, "result": rows[0], "evidence": None}

    async def evaluate(folder, view, parent_id, number, identity, label, feedback=None):
        """One evaluation of one parent: its saved result, a new worker run, or None when out of budget."""
        outcome_path = folder / OUTCOME_NAME
        try:
            saved = json.loads(outcome_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = None
        if isinstance(saved, dict) and saved.get("status") == "completed" and saved.get("identity") == identity:
            await emit(f"{parent_id}: reusing the completed {label} of this same evaluation", number)
            return {**saved, "reused": True}
        async with slots:
            remaining = deadline - clock()
            if remaining <= START_CUTOFF_SECONDS:
                await emit(f"{parent_id}: {label} not started, wall budget exhausted", number)
                return None
            await emit(f"{parent_id}: {label} started", number)
            request = {"parent_id": parent_id, "source": str(source), "entry": entry, "criteria": criteria,
                       "prompt": prompt, "destination": str(folder), "harness_id": harness_id,
                       "progress_harness": progress_harness, "timeout": call_timeout, "record_video": record_video,
                       "rubric_specification": view, "evaluation_policy": policy,
                       "evaluator_sha256": evaluator_sha256, "judge_api_sha256": judge_api_sha256,
                       "browser_gate": gate, **({"initial_repair_feedback": feedback} if feedback else {})}
            outcome = await run_parent(request, folder, min(PARENT_TIMEOUT_SECONDS, remaining))
        if outcome["status"] == "completed":
            write_json(outcome_path, {**outcome, "identity": identity})
            await emit(f"{parent_id}: {label} completed", number)
            return {**outcome, "reused": False}
        await emit(f"{parent_id}: {label} gave no result ({outcome.get('kind')})", number)
        if outcome.get("infrastructure"):
            # Credentials, quota or a changed evaluator fail every parent alike: stop the others
            # and publish nothing. Parents that already completed are reused by the next run.
            raise JudgeUnmeasurable(outcome.get("kind") or "infrastructure", outcome.get("error", ""))
        return {"status": "failed", "error": outcome.get("error") or "worker reported no error"}

    async def first(number, parent_id):
        view = select_parents(specification, [parent_id])
        folder = root / number
        folder.mkdir(exist_ok=True)
        part = {"criterion_id": parent_id, "directory": f"{PARENTS}/{number}"}
        if not atomic_cases(view):
            # Nothing to plan or judge; only unresolved-requirement diagnostics describe this parent.
            return unevaluated(view, number, parent_id, part, "no_cases", None)
        identity = canonical_hash({**shared, "specification": specification_hash(view)})
        views[parent_id] = (number, view, identity)
        outcome = await evaluate(folder, view, parent_id, number, identity, "evaluation")
        if outcome is None:
            return unevaluated(view, number, parent_id, part, "skipped",
                               f"not started: the {int(wall_budget)}s wall budget of this evaluation was exhausted")
        if outcome["status"] != "completed":
            return unevaluated(view, number, parent_id, part, "failed", outcome["error"])
        return {**part, "status": "completed", "error": None, "reused": outcome["reused"],
                "result": outcome["result"], "evidence": outcome["evidence"]}

    async def second(part):
        """One more complete evaluation of a judged but undecided parent, told what evidence was missing."""
        findings = undecided_findings(part["result"]) if part["status"] == "completed" else []
        if not findings or decided(part["result"]):
            return part
        parent_id = part["criterion_id"]
        number, view, identity = views[parent_id]
        feedback = [{"source": "first_evidence_collection", "policy": REACQUISITION_NOTE, "findings": findings}]
        folder = root / number / REACQUIRE
        folder.mkdir(exist_ok=True)
        record = {"directory": f"{PARENTS}/{number}/{REACQUIRE}", "adopted": False, "status": None, "error": None,
                  "reused": False, "decided": None,
                  "undecided_cases": [f"{finding['atom_id']}/{finding['case_id']}" for finding in findings],
                  "first_case_statuses": case_statuses(part["result"]),
                  "second_case_statuses": None, "conflicting_cases": [], "first_directory": None}
        outcome = await evaluate(folder, view, parent_id, number,
                                 canonical_hash({"first": identity, "feedback": feedback}),
                                 "second evidence collection", feedback)
        if outcome is None:
            return {**part, "reacquisition": {**record, "status": "skipped", "error": "wall budget exhausted"}}
        if outcome["status"] != "completed":
            return {**part, "reacquisition": {**record, "status": "failed", "error": outcome["error"]}}
        row = outcome["result"]
        statuses = case_statuses(row)
        record.update(status="completed", error=None, reused=outcome["reused"], decided=decided(row),
                      second_case_statuses=statuses,
                      # A case the first collection passed and the second failed: for manual review.
                      conflicting_cases=sorted(case for case, status in statuses.items() if {
                          status, record["first_case_statuses"].get(case)} == {"PASS", "FAIL"}))
        if not decided(row):
            # Still no conclusion: the first evaluation stays the published one.
            return {**part, "reacquisition": record}
        return {**part, "directory": record["directory"], "reused": outcome["reused"], "result": row,
                "evidence": outcome["evidence"],
                "reacquisition": {**record, "adopted": True, "first_directory": part["directory"]}}

    async def gather(jobs):
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(job) for job in jobs]
        except BaseExceptionGroup as stopped:
            # The first failure cancelled the other parents; report it as the single cause it is.
            raise stopped.exceptions[0] from None
        return [task.result() for task in tasks]

    parts = await gather([first(number, parent_id) for number, parent_id in index.items()])
    attempted = [part for part in parts if part["status"] != "no_cases"]
    if attempted and not any(part["status"] == "completed" for part in attempted):
        # As at round level: an evaluation that measured nothing fails and leaves any earlier
        # published result in place, instead of replacing it with rows that say nothing.
        raise InvalidAttempt("no parent could be evaluated; first cause: " + attempted[0]["error"])
    if settings["reacquisition"] == "undecided":
        # Only after every parent had its first evaluation, so that none loses it to the budget.
        parts = await gather([second(part) for part in parts])
    if await asyncio.to_thread(digest_files, source) != source_hashes:
        raise InvalidAttempt("original game changed during per-parent evaluation; no result published")
    rows = {part["criterion_id"]: part["result"] for part in parts}
    if len(rows) != len(criteria):
        # Criteria absent from the supplied specification: reported as specification unavailable.
        unpublished = unevaluated_rows(specification, criteria, "not evaluated")
        rows.update({row["criterion_id"]: row for row in unpublished if row["criterion_id"] not in rows})
    results = [rows[criterion["id"]] for criterion in criteria]
    evidence = merge_evidence(specification, [{key: value for key, value in part.items() if key != "result"}
                                              for part in parts],
                              source_hashes=source_hashes, harness_id=harness_id,
                              progress_harness=progress_harness, evaluation_policy=policy)
    write_json(root / "result.json", {"results": results, **evidence})
    return results, evidence
