"""Parent-weighted public, hidden and combined statistics; never an evidence validator."""
from __future__ import annotations

import math

TRACKS = ("public", "hidden", "combined")
GRADING_POLICY = "pass_only_unknown_zero"
# Enhanced Plan B unified formal ranking gate (PR #208 §3.2):
# A run with completed UNKNOWNs may enter formal ranking under the conservative lower-bound
# contract ONLY when decisive (PASS/FAIL) parent weight covers at least 80% of total weight.
# Below this floor (or on any incomplete/unmeasurable/blocked evaluation), the result stays
# diagnostic-only (formal_ranking=False) so high-UNKNOWN noise never corrupts rankings.
FORMAL_RANKING_MIN_COVERAGE = 0.80


def _is_finite_unit(value) -> bool:
    import math
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def scene_ranking_eligibility(
    scoring: dict | None,
    *,
    min_coverage: float = FORMAL_RANKING_MIN_COVERAGE,
) -> tuple[bool, str | None, dict]:
    """Unified Enhanced Plan B eligibility check shared by App leaderboard and Release gates.

    Returns ``(eligible, rejection_reason, bounds_info)``.
    """
    scoring = scoring or {}
    if scoring.get("score_scope") != "original_parent_rubrics":
        return False, "legacy_or_missing_scope", {}
    if scoring.get("evaluation_completed") is not True:
        return False, "evaluation_incomplete", {}
    exact = scoring.get("score_exact") is True
    explicit_available = scoring.get("score_available")
    available = (explicit_available is True) or (exact and explicit_available is not False)
    lower = scoring.get("score_lower")
    upper = scoring.get("score_upper")
    if lower is None and exact:
        lower = scoring.get("score")
    if upper is None and exact:
        upper = scoring.get("score")
    raw_score = scoring.get("score")
    if raw_score is not None and not _is_finite_unit(raw_score):
        return False, "invalid_score_bounds", {}
    if lower is not None and not _is_finite_unit(lower):
        return False, "invalid_score_bounds", {}
    if upper is not None and not _is_finite_unit(upper):
        return False, "invalid_score_bounds", {}
    if lower is not None and upper is not None and float(lower) > float(upper) + 1e-9:
        return False, "invalid_score_bounds", {}
    combined_track = (scoring.get("score_tracks") or {}).get("combined") or {}
    if "weight_coverage" in combined_track and combined_track["weight_coverage"] is not None:
        raw_cov = combined_track["weight_coverage"]
        if not _is_finite_unit(raw_cov):
            return False, "invalid_score_bounds", {}
        weight_cov = float(raw_cov)
    elif lower is not None and upper is not None:
        weight_cov = max(0.0, min(1.0, 1.0 - max(0.0, float(upper) - float(lower))))
    elif exact:
        weight_cov = 1.0
    else:
        weight_cov = 0.0
    unknown_ratio = max(0.0, min(1.0, 1.0 - weight_cov))
    info = {
        "score_lower": float(lower) if lower is not None else None,
        "score_upper": float(upper) if upper is not None else None,
        "score_exact": exact,
        "weight_coverage": round(weight_cov, 6),
        "unknown_weight_ratio": round(unknown_ratio, 6),
        "min_coverage": min_coverage,
    }
    if not available:
        return False, "score_unavailable", info
    if exact:
        bounds_inconsistent = (
            lower is not None and upper is not None
            and abs(float(upper) - float(lower)) > 1e-9
        )
        if bounds_inconsistent or weight_cov + 1e-9 < min_coverage:
            return False, "inconsistent_exact_score", info
        return True, None, info
    if weight_cov + 1e-9 < min_coverage:
        return False, "below_formal_coverage_threshold", info
    return True, None, info


def criterion_tracks(criteria, specification=None):
    """Use explicit frozen metadata; untagged historical criteria default to public."""
    specification = specification or {}
    default = specification.get("rubric_track", "public")
    if default not in {"public", "hidden"}:
        raise ValueError("rubric_track must be public or hidden")
    declared = {row["id"] for row in criteria}
    if len(declared) != len(criteria):
        raise ValueError("duplicate declared parent IDs")
    mapping = specification.get("parent_tracks")
    if mapping is not None and (not isinstance(mapping, dict) or set(mapping) != declared):
        raise ValueError("parent_tracks must cover exactly the declared original parents")
    tracks = {}
    origins = {row["criterion_id"]: row["origin"]
               for row in (specification.get("detailed_rubrics") or {}).get("rubrics", [])
               if row.get("origin") in {"original", "hidden"}}
    for row in criteria:
        frozen = mapping[row["id"]] if mapping is not None else default
        if row["id"] in origins:
            legacy = "hidden" if origins[row["id"]] == "hidden" else "public"
            if (mapping is not None or "rubric_track" in specification) and legacy != frozen:
                raise ValueError("legacy origin differs from frozen track metadata")
            frozen = legacy
        value = row.get("rubric_track", frozen)
        if value not in {"public", "hidden"}:
            raise ValueError("rubric_track must be public or hidden")
        if ("rubric_track" in specification or mapping is not None or row["id"] in origins) and value != frozen:
            raise ValueError("criterion track differs from frozen specification")
        tracks[row["id"]] = value
    return tracks


def judged_only_track(parents):
    """The same parents scored with undecided verdicts excluded instead of counted as zero.

    Reports what the judged atoms say, plus the coverage that statement rests on. Never a
    substitute for the strict track: it exists so a parent that is 90% decided is not forced to
    read as "no result", and so the denominator is always visible next to the number.
    """
    parents = list(parents)
    result = {}
    for name in ("public", "hidden", "combined"):
        selected = [row for row in parents
                    if name == "combined" or row.get("rubric_track", "public") == name]
        decided = [row for row in selected if row.get("judged_only_status") in {"PASS", "FAIL"}]
        total = math.fsum(row.get("weight", 1) for row in selected)
        earned = math.fsum(row.get("weight", 1) for row in decided if row["judged_only_status"] == "PASS")
        measured = math.fsum(row.get("weight", 1) for row in decided)
        result[name] = {
            "applicable": bool(selected), "grading_policy": "judged_only_unknown_excluded",
            "score": earned / measured if measured else None,
            "declared": len(selected), "decided": len(decided),
            "passed": sum(row["judged_only_status"] == "PASS" for row in decided),
            "failed": sum(row["judged_only_status"] == "FAIL" for row in decided),
            "coverage": measured / total if total else 0,
            "score_bounds": (
                {"lower": earned / total, "upper": (earned + (total - measured)) / total}
                if total else {"lower": None, "upper": None}
            ),
            "undecided_atom_cases": sum(row.get("undecided_atom_cases", 0) for row in selected),
            "judged_atom_cases": sum(row.get("judged_atom_cases", 0) for row in selected),
            "not_decided": [row["criterion_id"] for row in selected
                            if row.get("judged_only_status") not in {"PASS", "FAIL"}],
            "note": ("Parents are decided from their judged atoms only; the score is over parents "
                     "with at least one judged atom, so read it with the coverage column."),
        }
    return result


def score_tracks(parents):
    """Score declared parent rows without dropping UNKNOWN or skipping siblings.

    Callers establish verdict provenance and processing/completion. A processed
    capability gap can coexist with a decisive sibling FAIL; absent judgments
    alone do not establish that processing is complete. Eligible, completed
    UNKNOWN judgments earn zero without changing verdicts or evidence bounds.
    """
    parents = list(parents)
    ids = [row["criterion_id"] for row in parents]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scored parent IDs")
    for row in parents:
        if row.get("verdict") not in {"PASS", "FAIL", "UNKNOWN"}:
            raise ValueError("parent verdict must be PASS, FAIL or UNKNOWN")
        weight = row.get("weight", 1)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("parent weights must be finite and positive")
        if row.get("rubric_track", "public") not in {"public", "hidden"}:
            raise ValueError("rubric_track must be public or hidden")
    result = {}
    for name in TRACKS:
        selected = [row for row in parents if name == "combined" or row.get("rubric_track", "public") == name]
        total = math.fsum(row.get("weight", 1) for row in selected)
        earned = math.fsum(row.get("weight", 1) for row in selected if row["verdict"] == "PASS")
        undecided = [row for row in selected if row["verdict"] == "UNKNOWN"]
        unknown = math.fsum(row.get("weight", 1) for row in undecided)
        measured = math.fsum(row.get("weight", 1) for row in selected if row["verdict"] != "UNKNOWN")
        processed = bool(selected) and all(row.get("processing_completed") is True for row in selected)
        judged = bool(selected) and all(row.get("judgments_completed") is True for row in selected)
        passes_valid = all(
            row.get("judgments_completed", True) is True and row.get("score_eligible", True) is True
            for row in selected if row["verdict"] == "PASS"
        )
        exact = processed and not undecided and passes_valid
        available = (
            processed
            and passes_valid
            and all(row.get("judgments_completed") is True
                    and row.get("score_eligible", True) is True for row in undecided)
        )
        lower, upper = (earned / total, (earned + unknown) / total) if total else (None, None)
        weight_cov = (measured / total) if total else 0.0
        unknown_ratio = (unknown / total) if total else 0.0
        meets_formal_cov = bool(exact or (available and weight_cov + 1e-9 >= FORMAL_RANKING_MIN_COVERAGE))
        result[name] = {
            "applicable": bool(selected), "score": lower if available else None,
            "score_lower": lower, "score_upper": upper, "score_exact": exact,
            "score_available": available, "grading_policy": GRADING_POLICY,
            "score_bounds": {"lower": lower, "upper": upper},
            "measured_score": earned / measured if measured else None,
            "declared": len(selected), "passed": sum(row["verdict"] == "PASS" for row in selected),
            "failed": sum(row["verdict"] == "FAIL" for row in selected), "unknown": len(undecided),
            "judged": len(selected) - len(undecided),
            "coverage": (len(selected) - len(undecided)) / len(selected) if selected else 0,
            "weight_coverage": weight_cov,
            "unknown_weight_ratio": unknown_ratio,
            "formal_coverage_threshold": FORMAL_RANKING_MIN_COVERAGE,
            "meets_formal_coverage": meets_formal_cov,
            "not_evaluated": [row["criterion_id"] for row in undecided],
            "total_weight": total, "earned_weight": earned, "unknown_weight": unknown,
            "processing_completed": processed, "judgments_completed": judged,
            "criterion_ids": [row["criterion_id"] for row in selected],
        }
    return result


ATOM_STATES = ("PASS", "FAIL", "BLOCKED_ADAPTER", "UNKNOWN")


def judge_diagnostics(row):
    """One judge row's atom diagnostics, from either shape it is stored in.

    Live rows carry the list at `diagnostics`; saved reports write that key as null and keep
    the list under `fusion`, so `row.get("diagnostics", fallback)` stops at the null.
    """
    if not isinstance(row, dict):
        return []
    fusion = row.get("fusion")
    return row.get("diagnostics") or (fusion.get("diagnostics") if isinstance(fusion, dict) else None) or []


def _atom_state(cases, state_of):
    """One status for an atom's cases: its worst one, a withheld case being an evaluator error."""
    states = {state_of(case) for case in cases}
    for state in ("FAIL", "BLOCKED_ADAPTER", "UNKNOWN"):
        if state in states:
            return state
    return "PASS" if states == {"PASS"} else "UNKNOWN"


def atom_statistics(parents):
    """Atom-level outcome counts beside the parent scores; they never change a parent score.

    A parent is all-or-nothing, so an atom that passed inside a parent that did not earn no credit.
    Each atom is counted twice: by its own evidence, and after an unmet prerequisite excludes its
    score effect. A withheld atom is an evaluator error, not a game failure, and is counted apart.
    """
    own_evidence = dict.fromkeys(ATOM_STATES, 0)
    after_prerequisites = dict.fromkeys(ATOM_STATES, 0)
    reasons, counted_parents = {}, 0
    any_repeat_pass = repeat_atoms = 0
    weight_sum = weighted_pass = 0.0
    unresolved = 0
    for parent in parents:
        parts = [part for part in parent.get("diagnostics") or [] if isinstance(part, dict)]
        unresolved += sum(1 for part in parts if part.get("atom_id") is None)
        atoms = {}
        for part in parts:
            if part.get("atom_id") is not None:
                atoms.setdefault(part["atom_id"], []).append(part)
        if not atoms:
            continue
        passed_own = 0
        for cases in atoms.values():
            state = _atom_state(cases, lambda case: case.get("status"))
            own_evidence[state] += 1
            after_prerequisites[_atom_state(cases, lambda case: case.get("score_status", case.get("status")))] += 1
            passed_own += state == "PASS"
            if state == "UNKNOWN":
                reason = next((case.get("unknown_reason") for case in cases
                               if case.get("status") == "UNKNOWN" and case.get("unknown_reason")), "unspecified")
                reasons[reason] = reasons.get(reason, 0) + 1
            repeats = [case.get("repeat_judgments") for case in cases]
            if all(isinstance(repeat, list) and repeat for repeat in repeats):
                repeat_atoms += 1
                any_repeat_pass += all(any(row.get("verdict") == "PASS" for row in repeat) for repeat in repeats)
        counted_parents += 1
        weight = parent.get("weight", 1)
        weight_sum += weight
        weighted_pass += weight * passed_own / len(atoms)
    total = sum(own_evidence.values())
    decisive = own_evidence["PASS"] + own_evidence["FAIL"]

    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "unit": "atom", "score_use": "diagnostic",
        "note": "How much of each parent was observed to hold. Parents remain all-or-nothing and keep their scores.",
        "parents": counted_parents, "total": total,
        "own_evidence": own_evidence, "after_prerequisites": after_prerequisites,
        "unknown_reasons": reasons, "unresolved_requirements": unresolved,
        "pass_rate_all": rate(own_evidence["PASS"], total),
        "pass_rate_decisive": rate(own_evidence["PASS"], decisive),
        "withheld_rate": rate(own_evidence["BLOCKED_ADAPTER"], total),
        "any_repeat_pass": {"atoms": any_repeat_pass, "of": repeat_atoms} if repeat_atoms else None,
        "parent_weighted_pass_rate": rate(weighted_pass, weight_sum),
    }


def summarize_round_scores(rounds, final_checkpoint):
    """Select the declared final round, and average applicable rounds separately.

    A missing final declaration never means 'the highest available result'.
    Empty hidden tables are N/A; missing rounds are gaps, not empty tables.
    """
    indexed = {}
    for row in rounds:
        cp = row["checkpoint"]
        if type(cp) is not int or cp < 1 or cp in indexed:
            raise ValueError("checkpoints must be distinct positive integers")
        if set(row["score_tracks"]) != set(TRACKS):
            raise ValueError("each checkpoint requires public, hidden and combined statistics")
        indexed[cp] = row
    if final_checkpoint is not None and (type(final_checkpoint) is not int or final_checkpoint < 1):
        raise ValueError("final_checkpoint must be a positive integer")
    if final_checkpoint is not None and any(cp > final_checkpoint for cp in indexed):
        raise ValueError("scored checkpoint exceeds declared final checkpoint")
    checkpoints = list(range(1, final_checkpoint + 1)) if final_checkpoint is not None else sorted(indexed)
    missing = [cp for cp in checkpoints if cp not in indexed]
    final = indexed.get(final_checkpoint)
    trajectories = {}
    for name in TRACKS:
        values = [indexed[cp]["score_tracks"][name] for cp in checkpoints if cp in indexed]
        applicable = [row for row in values if row["applicable"]]
        covered = final_checkpoint is not None and not missing
        exact = covered and bool(applicable) and all(row["score_exact"] for row in applicable)
        available = covered and bool(applicable) and all(
            row.get("score_available", row["score_exact"]) is True for row in applicable)
        trajectories[name] = {
            "applicable_rounds": len(applicable), "score_exact": exact,
            "score_available": available, "grading_policy": GRADING_POLICY,
            "score": math.fsum(row["score"] for row in applicable) / len(applicable) if available else None,
            "score_lower": math.fsum(row["score_lower"] for row in applicable) / len(applicable)
                           if covered and applicable else None,
            "score_upper": math.fsum(row["score_upper"] for row in applicable) / len(applicable)
                           if covered and applicable else None,
        }
    return {
        "rounds": [indexed.get(cp, {"checkpoint": cp, "score_tracks": None, "status": "MISSING"})
                   for cp in checkpoints],
        "final_checkpoint": final_checkpoint,
        "final_scores": final["score_tracks"] if final else None,
        "trajectory_scores": trajectories, "missing_checkpoints": missing,
        "final_checkpoint_declared": final_checkpoint is not None,
    }
