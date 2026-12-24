"""Fuse independently validated scene judgments without combining their evidence."""
from __future__ import annotations

from copy import deepcopy

from app.services.atomic_scene import _UNJUDGED_GAP_REASONS
from app.services.judge_repeat_metrics import summarize_atoms, summarize_repeats


def _checks(verdict, atomic):
    if verdict is None:
        return {}
    return {
        (scenario["id"], check["atom_id"], check["case_id"]): check
        for scenario in verdict["scenarios"] for check in scenario["checks"]
    } if atomic else {(scenario["id"], None, None): scenario for scenario in verdict["scenarios"]}


def _is_completed_check(check) -> bool:
    if check is None:
        return False
    if check.get("judgment_completed") is False:
        return False
    if check.get("unknown_reason") == "host_validation_rejected":
        return False
    return True


def _repeat_rows(checks, attempts):
    rows = []
    for index, (check, attempt) in enumerate(zip(checks, attempts, strict=True), 1):
        status = check["status"] if check is not None else "UNKNOWN"
        status = "UNKNOWN" if status == "UNDISCOVER" else status
        completed = _is_completed_check(check)
        row = {"repeat_index": index, "verdict": status, "judgment_completed": completed,
               "raw_judgment": deepcopy(check), "accepted_attempt": attempt.get("accepted_attempt")}
        if "first_valid" in attempt:
            valid = attempt["first_valid"]
            if type(valid) is not bool:
                raise ValueError("first_valid must be a boolean")
            # When isolate_check_failures=True isolates a single malformed check on attempt 1
            # into UNKNOWN/host_validation_rejected (judgment_completed=False), the slot as a
            # whole still completed on accepted_attempt=1 with first_valid=True, but this
            # specific check was NOT valid on the first attempt. Downgrade the per-check
            # first_attempt flag instead of crashing fusion for all healthy sibling checks.
            if valid and check is not None and check.get("unknown_reason") == "host_validation_rejected":
                valid = False
            if valid and (not completed or attempt.get("accepted_attempt") != 1):
                raise ValueError("a valid first judgment must be the first accepted attempt")
            row["first_attempt"] = {"valid": valid, **({"verdict": status} if valid else {})}
        rows.append(row)
    return rows


def _majority(rows):
    """Return the status that a strict majority of planned slots agreed on, else None.

    Only explicit statuses from completed judgments count; an incomplete or host-rejected slot
    contributes nothing, while the denominator remains all planned slots (`len(rows)`) so missing
    or host-rejected slots cannot silently lower the quorum required for consensus. A tie or
    sub-quorum split (e.g. PASS/FAIL with a lost third slot, or PASS/PASS/FAIL/None) returns None.
    """
    values = [row.get("status") for row in rows if _is_completed_check(row)]
    for status in ("PASS", "FAIL", "UNKNOWN"):
        if values.count(status) * 2 > len(rows) and values.count(status) > len(values) - values.count(status):
            return status
    return None


def repeatability_verified(repeat_summary: dict | None) -> bool:
    """True when every judged case completed its planned quorum unanimously OR via 3-slot majority arbitration."""
    if not isinstance(repeat_summary, dict):
        return False
    if repeat_summary.get("all_state_agreement"):
        return True
    cases = repeat_summary.get("cases")
    if not cases:
        return False
    return all(
        isinstance(c, dict)
        and c.get("judgments_completed") is True
        and (c.get("all_state_agreement") is True or c.get("majority") in {"PASS", "FAIL", "UNKNOWN"})
        for c in cases
    )


def fusion_repeat_judgments(plan, accepted, criteria, specification, runtime, work=None, *,
                           blocked_cases=None, attempts=None, arbitrate=None):
    """Return results, a host-derived verdict and per-case repeat metrics.

    Each slot is a complete validated verdict or None. Repairs belong to their
    original slot, and attempts optionally records accepted_attempt and first_valid.
    Raw judgments remain untouched. This helper does not establish provider
    identity, independent invocations or permission for formal ranking.

    arbitrate: optional callable(criteria, disagreement) -> extra accepted verdict, used
    when the first two judgments disagree. Its verdict is a third independent slot and
    the final per-check decision is the majority; without it (or when the majority is
    still not reached) the check stays UNKNOWN with repeat_disagreement.

    The segments of a segmented case (policy segmented_cases) are fused within each
    slot first; the slots are then compared, and a majority taken, on that case verdict.
    """
    from app.services.atomic_scene import aggregate_atomic, fuse_segment_statuses
    from app.services.scene_harness import InvalidAttempt, aggregate

    if len(accepted) < 2:
        raise ValueError("scene consensus requires at least two independent slots")
    if attempts is None:
        attempts = [{} for _ in accepted]
    if len(attempts) != len(accepted) or any(not isinstance(attempt, dict) for attempt in attempts):
        raise ValueError("attempts must describe every independent slot")
    atomic = specification is not None

    def aggregate_verdict(verdict):
        from app.config import settings
        return (aggregate_atomic(plan, verdict, criteria, specification, runtime, work,
                                 blocked_cases=blocked_cases,
                                 isolate_check_failures=bool(getattr(settings, "isolate_check_failures", True)))
                if atomic else aggregate(plan, verdict, criteria))

    valid = [verdict for verdict in accepted if verdict is not None]
    if not valid:
        raise InvalidAttempt("neither independent scene judgment completed")
    # Run host validation/isolation on each slot BEFORE majority voting so an invalid check
    # (isolated to UNKNOWN/host_validation_rejected) can never be picked as the consensus winner
    # over a valid sibling slot.
    isolated_by_slot: list[dict[tuple, dict]] = []
    for verdict in accepted:
        if verdict is None:
            isolated_by_slot.append({})
            continue
        slot_results = aggregate_verdict(verdict)
        slot_map: dict[tuple, dict] = {}
        for parent in slot_results or []:
            for diag in parent.get("diagnostics") or []:
                if atomic and diag.get("atom_id") is not None:
                    dkey = (diag.get("scenario_id"), diag.get("atom_id"), diag.get("case_id"))
                    slot_map[dkey] = diag
                    for seg in diag.get("segments") or []:
                        if isinstance(seg, dict) and seg.get("scenario_id"):
                            skey = (seg["scenario_id"], diag.get("atom_id"), diag.get("case_id"))
                            slot_map[skey] = {
                                **seg,
                                "status": seg.get("status") or seg.get("verdict"),
                            }
        isolated_by_slot.append(slot_map)
    indexed = [_checks(verdict, atomic) for verdict in accepted]
    if atomic:
        for slot_idx, checks in enumerate(indexed):
            slot_diags = isolated_by_slot[slot_idx]
            for key, raw_check in list(checks.items()):
                diag = slot_diags.get(key)
                if (diag is not None and diag.get("status") == "UNKNOWN"
                        and diag.get("unknown_reason") == "host_validation_rejected"):
                    checks[key] = {
                        "atom_id": key[1],
                        "case_id": key[2],
                        "status": "UNKNOWN",
                        "judgment_completed": False,
                        "unknown_reason": "host_validation_rejected",
                        "reasoning": diag.get("reasoning") or "Host validation rejected this judgment.",
                        "evidence_refs": [],
                    }
    merged = deepcopy(valid[0])
    expected = len(accepted)
    merged["host_fusion"] = {"policy": "majority_of_independent_judgments" if expected > 2 else "two_independent_judgments",
                             "expected_repeats": expected}
    metrics, records = {}, {}
    segments = {}   # segmented (atom_id, case_id) -> the scenes holding its segments, in plan order
    for plan_scenario in plan.scenarios if atomic else []:
        for binding in plan_scenario.atomic_checks:
            if getattr(binding, "segment", None) is not None:
                segments.setdefault((binding.atom_id, binding.case_id), []).append(plan_scenario.id)

    def replacement_for(summary):
        reason = "missing_judgment" if not summary["judgments_completed"] else "repeat_disagreement"
        return {
            "status": "UNKNOWN" if atomic else "UNDISCOVER",
            "unknown_reason": reason,
            "reasoning": ("Independent judgment is missing; the retained judgment cannot establish consensus."
                          if reason == "missing_judgment" else
                          "Independent judgments disagree: " + ", ".join(summary["verdicts"]) + "."),
            "evidence_refs": [],
        }

    for scenario in merged["scenarios"]:
        targets = scenario["checks"] if atomic else [scenario]
        for position, check in enumerate(targets):
            key = (scenario["id"], check["atom_id"], check["case_id"]) if atomic else (scenario["id"], None, None)
            if atomic and key[1:] in segments:
                continue
            raw = [checks.get(key) for checks in indexed]
            rows = _repeat_rows(raw, attempts)
            summary = summarize_repeats(rows, expected_repeats=expected)
            majority = _majority(raw)
            summary["majority"] = majority
            metrics[key], records[key] = summary, rows
            if majority is not None:
                # A strict majority of independent judgments agrees: use its evidence.
                winner = next(row for row in raw if _is_completed_check(row) and row.get("status") == majority)
                if atomic:
                    targets[position] = deepcopy(winner)
                else:
                    scenario.update(deepcopy(winner))
            elif not summary["all_state_agreement"] or not summary["judgments_completed"]:
                replacement = replacement_for(summary)
                if atomic:
                    targets[position] = {"atom_id": key[1], "case_id": key[2], **replacement}
                else:
                    scenario.update(replacement)
            if not atomic:
                # Dependency score states are host-derived from the fused predecessors.
                scenario.pop("score_status", None)
                scenario.pop("dependency_policy", None)
    for (atom_id, case_id), scenes in segments.items():
        # The case's one diagnostic carries its first segment's scenario_id (aggregate_atomic).
        key = (scenes[0], atom_id, case_id)
        raw = []
        for checks in indexed:
            parts = [checks.get((sid, atom_id, case_id)) for sid in scenes]
            raw.append(None if any(part is None for part in parts) else {
                "atom_id": atom_id, "case_id": case_id,
                "status": fuse_segment_statuses(part["status"] for part in parts),
                "judgment_completed": all(_is_completed_check(part) for part in parts),
                **({"unknown_reason": "host_validation_rejected"}
                   if any(part.get("unknown_reason") == "host_validation_rejected" for part in parts) else {}),
                "segments": [{"scenario_id": sid, **deepcopy(part)} for sid, part in zip(scenes, parts)]})
        rows = _repeat_rows(raw, attempts)
        summary = summarize_repeats(rows, expected_repeats=expected)
        majority = _majority(raw)
        summary["majority"] = majority
        metrics[key], records[key] = summary, rows
        if majority is not None:
            # Arbitration acts on the fused case verdict: the winning slot's segments replace
            # the retained ones together, so one case never mixes segments of different slots.
            winner = indexed[next(index for index, row in enumerate(raw)
                                  if _is_completed_check(row) and row.get("status") == majority)]
            for scenario in merged["scenarios"]:
                if scenario["id"] in scenes:
                    scenario["checks"] = [
                        deepcopy(winner[(scenario["id"], atom_id, case_id)])
                        if (check["atom_id"], check["case_id"]) == (atom_id, case_id) else check
                        for check in scenario["checks"]]
        elif not summary["all_state_agreement"] or not summary["judgments_completed"]:
            replacement = replacement_for(summary)
            for scenario in merged["scenarios"]:
                if scenario["id"] in scenes:
                    scenario["checks"] = [
                        {"atom_id": atom_id, "case_id": case_id, **replacement}
                        if (check["atom_id"], check["case_id"]) == (atom_id, case_id) else check
                        for check in scenario["checks"]]
    results = aggregate_verdict(merged)
    case_summaries = []
    for parent in results:
        for diagnostic in parent["diagnostics"]:
            key = ((diagnostic.get("scenario_id"), diagnostic.get("atom_id"), diagnostic.get("case_id"))
                   if atomic else (diagnostic["id"], None, None))
            if key not in metrics:
                continue
            summary = metrics[key]
            diagnostic["judgment_completed"] = summary["judgments_completed"]
            diagnostic["repeat_judgments"] = records[key]
            diagnostic["repeat_summary"] = summary
            case_summaries.append({
                "criterion_id": parent["criterion_id"], "scenario_id": key[0],
                "atom_id": key[1], "case_id": key[2], **summary})
        required = [part for part in parent["diagnostics"] if not atomic or part.get("atom_id") is not None]
        incomplete = [part.get("id") for part in required if not part.get("judgment_completed")]
        parent.update(
            required_case_count=len(required), completed_case_count=len(required) - len(incomplete),
            missing_case_ids=incomplete, judgments_completed=(
                bool(required) and not incomplete and not parent.get("unresolved_requirement_count")),
            # Fusion may replace a FAIL with UNKNOWN, so re-read the fused statuses here.
            # A sibling that was never testable (unplannable route, unresolved spec, missing
            # capability) is a test-design gap, not an unjudged case: the run stays incomplete.
            decided_by_required_failure=(
                any(part.get("score_status", part.get("status")) == "FAIL" for part in required)
                and not parent.get("unresolved_requirement_count")
                and not any(part.get("unknown_reason") in _UNJUDGED_GAP_REASONS for part in required)))
    repeat_summary = {
        # Compatibility keys from summarize_atoms (atom_count, *_atoms, etc.)
        # count executed atom/case pairs here, not distinct rubric atoms. In the
        # legacy path they count scenarios; "unit" declares that denominator.
        **summarize_atoms(case_summaries),
        "unit": "atom_case" if atomic else "scenario",
        "independent_judgments": len(valid) if plan.scenarios else 0,
        "cases": case_summaries,
    }
    return results, merged, repeat_summary
