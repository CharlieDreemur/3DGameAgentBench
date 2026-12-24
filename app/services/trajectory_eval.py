"""Metrics for frozen, imported checkpoint trajectories (no generation)."""
import copy
import math

from app.services.change_scoring import checkpoint_score, trajectory_score
from app.services.score_statistics import (atom_statistics, criterion_tracks, judge_diagnostics,
                                          score_tracks, summarize_round_scores)

RUBRIC_CP_PROTOCOL = "rubric_cp_v1"
FINAL_CHECKPOINT_SCOPE = "final_checkpoint"


def _criterion(criterion):
    """Copy only rubric fields; historical scores are never evaluation input."""
    text = criterion.get("description", criterion.get("text", ""))
    cid = criterion.get("id", "")
    if not isinstance(cid, str) or not cid.strip() or not isinstance(text, str) or not text.strip():
        raise ValueError("Each rubric needs a nonempty id and description/text")
    weight = criterion.get("weight")
    if isinstance(weight, bool):
        raise ValueError("Rubric weights must be finite and positive")
    weight = 1 if weight is None else float(weight)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("Rubric weights must be finite and positive")
    return {"id": cid, "description": text, "weight": weight,
            "check_type": criterion.get("check_type", criterion.get("evidence_channel", "interaction")),
            "verification_hint": criterion.get("verification_hint", ""),
            **({"rubric_track": criterion["rubric_track"]} if "rubric_track" in criterion else {})}


def compile_rubric_rounds(manifest):
    """History explains a checkpoint but never adds criteria to its scoring table."""
    rounds, prior = [], []
    final_checkpoint = manifest.get("final_checkpoint")
    if final_checkpoint is not None and (type(final_checkpoint) is not int or final_checkpoint < 1):
        raise ValueError("final_checkpoint must be a positive integer")
    for number, item in enumerate(manifest["rounds"], 1):
        if item.get("checkpoint") != number:
            raise ValueError("rubric_cp_v1 checkpoints must be consecutive, starting at 1")
        criteria = [_criterion(c) for c in item["criteria"]]
        if not criteria or len({c["id"] for c in criteria}) != len(criteria):
            raise ValueError(f"cp{number}: criteria must be nonempty with unique IDs")
        criterion_tracks(criteria, item.get("rubric_specification"))
        if final_checkpoint is not None and number > final_checkpoint:
            raise ValueError("checkpoint exceeds declared final checkpoint")
        prompt = item["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"cp{number}: prompt must be nonempty")
        request = {"checkpoint": number, "task_prompt": prompt,
                   "rubrics": [{"id": c["id"], "text": c["description"], "weight": raw.get("weight")}
                               for c, raw in zip(criteria, item["criteria"])],
                   "history": item.get("history", list(prior))}
        rounds.append({"scoring_protocol": RUBRIC_CP_PROTOCOL, "round": number, "checkpoint": number,
                       "entry": item["entry"], "prompt": prompt, "criteria": criteria,
                       "final_checkpoint": final_checkpoint,
                       "frozen_rubric_input": request,
                       **({"rubric_specification": item["rubric_specification"]}
                          if "rubric_specification" in item else {})})
        prior.append({key: request[key] for key in ("checkpoint", "task_prompt", "rubrics")})
    if not rounds:
        raise ValueError("rubric_cp_v1 requires at least one checkpoint")
    return rounds


def compile_rounds(manifest):
    if manifest.get("scoring_protocol") == RUBRIC_CP_PROTOCOL:
        return compile_rubric_rounds(manifest)
    if manifest.get("scoring_protocol") not in (None, "change_v1"):
        raise ValueError("Unknown scoring_protocol")
    active, seen, absence = {}, set(), {}
    rounds = []
    for number, change in enumerate(manifest["rounds"], 1):
        for cid in change.get("retire", []):
            if cid not in active:
                raise ValueError(f"cp{number}: cannot retire inactive {cid}")
            del active[cid]
        introduced = change["introduce"]
        new_ids = []
        for criterion in introduced:
            cid = criterion["id"]
            if cid in seen:
                raise ValueError(f"Use a new version ID for replaced criterion: {cid}")
            seen.add(cid)
            active[cid] = criterion
            new_ids.append(cid)
        for criterion in change.get("absence", []):
            cid = criterion["id"]
            if cid in seen or criterion.get("level") not in ("field", "behavior"):
                raise ValueError(f"Invalid absence criterion: {cid}")
            seen.add(cid)
            absence[cid] = criterion
        criteria = [dict(c, check_type=c.get("check_type", "interaction"),
                         verification_hint=c.get("verification_hint", manifest.get("verification_hint", "")))
                    for c in [*active.values(), *absence.values()]]
        if not criteria:
            raise ValueError("Each round needs active criteria")
        rounds.append({"round": number, "entry": change["entry"], "criteria": criteria,
                       "new_ids": new_ids, "regression_ids": [c for c in active if c not in new_ids],
                       "absence_ids": {cid: c["level"] for cid, c in absence.items()},
                       "touched_ids": change.get("touched_ids")})
    return rounds


def _count(rows, ids):
    measured = [rows[c] for c in ids if c in rows]
    passed = sum(r["passed"] is True for r in measured)
    return {"passed": passed, "evaluated": len(measured), "total": len(ids),
            "rate": passed / len(measured) if measured else None}


def summarize(rounds, *, final_checkpoint=None, scope=None):
    """Explicit LLM FAIL remains FAIL. Missing/infra judgments remain unmeasured."""
    if any(r.get("scoring_protocol") == RUBRIC_CP_PROTOCOL for r in rounds):
        if not all(r.get("scoring_protocol") == RUBRIC_CP_PROTOCOL for r in rounds):
            raise ValueError("Cannot mix checkpoint scoring protocols")
        return summarize_rubric_rounds(rounds, final_checkpoint=final_checkpoint, scope=scope)
    if scope is not None:
        raise ValueError("evaluation scope requires rubric_cp_v1")
    report, history, events = [], [], []
    for item in rounds:
        run = item.get("run") or {}
        valid = item.get("task_status") == "completed" and run.get("status") == "completed" and run.get("score") is not None
        rows = {}
        if valid:
            for row in run.get("judge_results", []):
                if row.get("evidence_type") not in {"not_evaluated", "undiscover", "spec_unavailable", "adapter_withheld"}:
                    rows.setdefault(row["criterion_id"], row)
        groups = {"new": item["new_ids"], "reg": item["regression_ids"],
                  "rem": list(item["absence_ids"])}
        absences = [
            {"assertion_id": cid, "verdict": ("PASS" if rows[cid]["passed"] else "FAIL") if cid in rows else "UNVERIFIED"}
            for cid in groups["rem"]
        ]
        score = checkpoint_score(list(rows.values()), groups["new"], groups["reg"], absences)
        counts = {key: _count(rows, ids) for key, ids in groups.items()}
        counts.update({f"rem_{level}": _count(rows, [c for c, value in item["absence_ids"].items() if value == level])
                       for level in ("field", "behavior")})
        active_ids = set(groups["new"] + groups["reg"])
        if history:
            previous = history[-1]["rows"]
            for cid in groups["reg"]:
                if cid in rows and cid in previous and previous[cid]["passed"] and not rows[cid]["passed"]:
                    touched = item.get("touched_ids")
                    events.append({"round": item["round"], "criterion_id": cid,
                                   "touched": None if touched is None else cid in touched})
        history.append({"rows": rows, "active": active_ids})
        report.append({"round": item["round"], "entry": item["entry"], "task_id": item.get("task_id"),
                       "run_id": run.get("id"), "status": item.get("task_status", "queued"),
                       "run_status": run.get("status"), "recovery": item.get("recovery"), "counts": counts, **score})
    survival = []
    for k, item in enumerate(rounds):
        cohort = [c for c in item["new_ids"] if history[k]["rows"].get(c, {}).get("passed")]
        for n in range(k, len(rounds)):
            eligible = [c for c in cohort if c in history[n]["active"]]
            count = _count(history[n]["rows"], eligible)
            # Do not shrink the survival denominator around missing verdicts.
            if count["evaluated"] != count["total"]:
                count["rate"] = None
            survival.append({"introduced": k + 1, "round": n + 1, "cohort": len(cohort),
                             "retired": len(cohort) - len(eligible), **count})
    missing_rounds = [r["round"] for r in report if r.get("score") is None]
    complete = (
        bool(rounds)
        and not missing_rounds
        and all(r["status"] == "completed" for r in report)
    )
    traj = trajectory_score(report)
    if missing_rounds:
        traj["trajectory"] = None
    return {"rounds": report, "survival": survival, "regression_events": events,
            "complete": complete, "missing_checkpoints": missing_rounds,
            **traj, "tax": None, "pass_n": None}


def _judgments_completed(row, verdict):
    """Read native sibling completion before turning a settled parent into a score."""
    if not row or row.get("evidence_type") in {"spec_unavailable", "adapter_withheld"}:
        return False
    fusion = row.get("fusion") if isinstance(row.get("fusion"), dict) else {}

    def _field(name):
        return row[name] if name in row else fusion.get(name)

    def _has(name):
        return name in row or name in fusion

    diagnostics = judge_diagnostics(row)
    unresolved_count = _field("unresolved_requirement_count")
    if (_field("decided_by_required_failure") and verdict == "FAIL"
            and not unresolved_count
            and not any(
                part.get("unknown_reason") == "unresolved_specification"
                or part.get("score_status", part.get("status")) == "BLOCKED_ADAPTER"
                for part in diagnostics
            )):
        # A failed required condition settles the clause; missing siblings cannot restore it.
        return True
    if _has("required_case_count") or _has("completed_case_count"):
        required, completed = _field("required_case_count"), _field("completed_case_count")
        if not (type(required) is int and type(completed) is int and required > 0
                and completed == required):
            return False
    if (unresolved_count
            or any(part.get("unknown_reason") == "unresolved_specification" for part in diagnostics)):
        return False
    cases = [part for part in diagnostics if part.get("atom_id")]
    if (_field("missing_case_ids") or _field("judgments_completed") is False
            or any(part.get("judgment_completed") is False for part in cases)):
        return False
    if _field("judgments_completed") is True:
        return True
    if cases:
        return all(part.get("judgment_completed") is True for part in cases)
    # Historical rows have no case ledger; their decisive parent judgment is kept
    # diagnostic. An old UNKNOWN does not prove that required children were judged.
    return verdict in {"PASS", "FAIL"}


def summarize_rubric_rounds(rounds, *, final_checkpoint=None, scope=None):
    if scope not in (None, FINAL_CHECKPOINT_SCOPE):
        raise ValueError("Unknown evaluation scope")
    declared_finals = {item["final_checkpoint"] for item in rounds if item.get("final_checkpoint") is not None}
    if final_checkpoint is not None:
        declared_finals.add(final_checkpoint)
    if len(declared_finals) > 1:
        raise ValueError("conflicting final_checkpoint declarations")
    final_checkpoint = next(iter(declared_finals), None)
    report = []
    for item in rounds:
        run = item.get("run") or {}
        # An incomplete sibling can make the run unmeasurable while leaving valid
        # diagnostic parent verdicts. Preserve them without declaring completion.
        valid = (item.get("task_status") == run.get("status")
                 and run.get("status") in {"completed", "unmeasurable"})
        rows, duplicates = {}, set()
        if valid:
            for row in run.get("judge_results", []):
                cid = row["criterion_id"]
                if cid in rows:
                    duplicates.add(cid)
                rows[cid] = row
        tracks = criterion_tracks(item["criteria"], item.get("rubric_specification"))
        outcomes, parents, atom_inputs = [], [], []
        for criterion in item["criteria"]:
            cid = criterion["id"]
            row = rows.get(cid, {}) if cid not in duplicates else {}
            spec_unavailable = row.get("evidence_type") == "spec_unavailable"
            withheld = row.get("evidence_type") == "adapter_withheld"
            unknown = (row.get("evidence_type") in {"not_evaluated", "undiscover", "unknown"}
                       or spec_unavailable or withheld or row.get("status") in {"unknown", "UNKNOWN"})
            verdict = "UNKNOWN" if unknown or type(row.get("passed")) is not bool else (
                "PASS" if row["passed"] else "FAIL")
            completed = _judgments_completed(row, verdict)
            weight = _criterion(criterion)["weight"]
            parent = {"criterion_id": cid, "weight": weight,
                      "rubric_track": tracks[cid], "verdict": verdict,
                      "judgments_completed": completed, "processing_completed": completed,
                      "score_eligible": row.get("score_eligible", True)}
            parents.append(parent)
            atom_inputs.append({"weight": weight, "diagnostics": judge_diagnostics(row)})
            outcomes.append({**parent, "status": verdict.lower(),
                             "cause": row["evidence_type"] if spec_unavailable or withheld else None,
                             "reason": row.get("judge_reasoning") or row.get("evidence_text") or
                             ("Duplicate parent judgments" if cid in duplicates else
                              (run.get("error") or "Evaluation incomplete") if not valid else
                              ("No verdict returned" if not row else None))})
        scores = score_tracks(parents)
        combined = scores["combined"]
        measured = [r for r in outcomes if r["status"] != "unknown"]
        spec_missing = [r for r in outcomes if r.get("cause") == "spec_unavailable"]
        denominator = sum(r["weight"] for r in measured)
        total_weight = combined["total_weight"]
        spec_weight = total_weight - sum(r["weight"] for r in spec_missing)
        coverage = len(measured) / len(outcomes) if outcomes else 0
        report.append({"round": item["round"], "checkpoint": item["checkpoint"], "entry": item["entry"],
                       "task_id": item.get("task_id"), "run_id": run.get("id"),
                       "status": item.get("task_status", "queued"), "run_status": run.get("status"),
                       "score": combined["score"], "score_lower": combined["score_lower"],
                       "score_upper": combined["score_upper"], "score_exact": combined["score_exact"],
                       "score_available": combined["score_available"], "grading_policy": combined["grading_policy"],
                       "measured_score": combined["measured_score"], "score_tracks": scores,
                       "evaluation_completed": combined["processing_completed"], "coverage": coverage,
                       "weighted_coverage": denominator / total_weight if total_weight else 0,
                       "spec_coverage": spec_weight / total_weight if total_weight else 0,
                       "judged_coverage": denominator / spec_weight if spec_weight else None,
                       "end_to_end_coverage": denominator / total_weight if total_weight else 0,
                       "unknown_weight": spec_weight - denominator,
                       "spec_unavailable_weight": total_weight - spec_weight,
                       "counts": {"passed": combined["passed"], "failed": combined["failed"],
                                  "unknown": combined["unknown"], "spec_unavailable": len(spec_missing),
                                  "adapter_withheld": sum(r["cause"] == "adapter_withheld" for r in outcomes),
                                  "evaluated": len(measured), "total": len(outcomes)}, "rubrics": outcomes,
                       "atom_statistics": atom_statistics(atom_inputs)})
    summary = summarize_round_scores(report, final_checkpoint)
    if scope == FINAL_CHECKPOINT_SCOPE:
        if final_checkpoint is None or [r["checkpoint"] for r in report] != [final_checkpoint]:
            raise ValueError("final_checkpoint scope evaluates exactly the declared final checkpoint")
        # Earlier checkpoints are outside the scope, not missing; one round defines no trajectory score.
        summary.update(rounds=summary["rounds"][-1:], missing_checkpoints=[], trajectory_scores=None)
    # Keep placeholders displayable by the same frontend as completed checkpoints.
    for row in summary["rounds"]:
        if row["score_tracks"] is None:
            row.update(round=row["checkpoint"], status="missing", score=None, coverage=0,
                       counts={"passed": 0, "failed": 0, "unknown": 0, "evaluated": 0, "total": 0},
                       rubrics=[])
    finished = (bool(report) and all(r["status"] in {"completed", "failed", "cancelled", "unmeasurable"} for r in report))
    def _avg(field):
        vals = [r[field] for r in report if r.get(field) is not None]
        return sum(vals) / len(vals) if vals else None
    final = summary["final_scores"]
    selected = final["combined"] if scope else summary["trajectory_scores"]["combined"]
    return {**summary, "scoring_protocol": RUBRIC_CP_PROTOCOL,
            **({"evaluation_scope": scope, "evaluated_checkpoints": [final_checkpoint]} if scope else {}),
            "complete": selected["score_available"],
            "grading_policy": selected["grading_policy"],
            "finished": finished, "trajectory": None if scope else selected["score"],
            "final": final["combined"]["score"] if final else None,
            "per_checkpoint": [r["score"] for r in summary["rounds"]],
            "coverage": _avg("coverage") or 0,
            "spec_coverage": _avg("spec_coverage"), "judged_coverage": _avg("judged_coverage"),
            "end_to_end_coverage": _avg("end_to_end_coverage"),
            "spec_unavailable_weight": sum(r["spec_unavailable_weight"] for r in report),
            # Atom-level counts of the last evaluated checkpoint; parents keep their scores.
            "atom_statistics": report[-1]["atom_statistics"] if report else None,
            "missing_checkpoints": sorted(set(summary["missing_checkpoints"]) | {
                r["checkpoint"] for r in report if not r["score_available"]}),
            "score_use": "diagnostic", "formal_ranking": False}


def invalidate_rubric_summary(summary, reason):
    """Withdraw aggregate scores while retaining explicitly invalid diagnostics."""
    summary.update(complete=False, trajectory=None, final=None, integrity_error=reason,
                   provenance_valid=False, score_use="invalid_provenance", formal_ranking=False)
    for field in ("final_scores", "trajectory_scores"):
        # final_scores aliases the final round's statistics; copying keeps the
        # original per-round diagnostic values available for audit.
        tracks = copy.deepcopy(summary.get(field))
        if tracks is not None:
            for score in tracks.values():
                for key in ("score", "score_lower", "score_upper", "measured_score"):
                    if key in score:
                        score[key] = None
                if "score_bounds" in score:
                    score["score_bounds"] = {"lower": None, "upper": None}
                score.update(score_exact=False, score_available=False, provenance_valid=False, integrity_error=reason)
        summary[field] = tracks
    for row in summary["rounds"]:
        row.update(provenance_valid=False, integrity_error=reason,
                   score_use="invalid_provenance_diagnostic", formal_ranking=False)
    return summary
