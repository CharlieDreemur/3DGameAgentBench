"""Advisory quality statistics, never an automatic release gate.

Callers must first verify original judge receipts and freeze the full planned
scope. This module does not authenticate supplied observations or reference
labels. Supply at least one row for every planned (variant, case_id, atom_id)
group, including groups with no completed call. An absent repeat is counted as
missing; an entirely omitted group cannot be inferred from the observations.

Each group has exactly two independent planned repeats. ``reviewed_expected``
is an optional group-level reference, not a judge input or an absolute truth.
It may appear on either repeat; conflicting references are rejected. Statistics
describe these supplied observations, including repairs if the caller supplies
accepted repairs. They do not certify population accuracy or initial-call
stability.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

VERDICTS = frozenset({"PASS", "FAIL", "UNKNOWN"})
DECISIVE = frozenset({"PASS", "FAIL"})
REPEATS = (1, 2)


def _metric(numerator, denominator):
    rate = numerator / denominator if denominator else None
    return {"numerator": numerator, "denominator": denominator, "rate": rate,
            "percent": rate * 100 if rate is not None else None}


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _and_status(statuses):
    return "FAIL" if "FAIL" in statuses else "PASS" if all(
        status == "PASS" for status in statuses) else "UNKNOWN"


def _groups(slots):
    grouped = defaultdict(dict)
    references = {}
    for row in slots:
        if not isinstance(row, dict):
            raise ValueError("each planned slot must be an object")
        key = (_text(row.get("variant", "candidate"), "variant"),
               _text(row.get("case_id", "default"), "case_id"),
               _text(row.get("atom_id"), "atom_id"))
        repeat = row.get("repeat")
        if type(repeat) is not int or repeat not in REPEATS:
            raise ValueError("repeat must be 1 or 2")
        if repeat in grouped[key]:
            raise ValueError(f"duplicate planned slot: {key}, repeat {repeat}")
        completed = row.get("judgment_completed")
        if type(completed) is not bool:
            raise ValueError("judgment_completed must be a boolean")
        verdict = row.get("verdict")
        if completed and (not isinstance(verdict, str) or verdict not in VERDICTS):
            raise ValueError("completed judgment requires PASS, FAIL or UNKNOWN")
        if not completed and verdict not in (None, "UNKNOWN"):
            raise ValueError("incomplete judgment cannot carry a decisive verdict")
        expected = row.get("reviewed_expected")
        if expected is not None:
            if not isinstance(expected, str) or expected not in VERDICTS:
                raise ValueError("reviewed_expected must be PASS, FAIL or UNKNOWN")
            if key in references and references[key] != expected:
                raise ValueError("conflicting reviewed_expected within one repeat group")
            references[key] = expected
        # A legacy fallback UNKNOWN is missing, never a valid abstention.
        grouped[key][repeat] = verdict if completed else None
    groups = []
    for (variant, case_id, atom_id), observations in sorted(grouped.items()):
        values = [observations.get(repeat) for repeat in REPEATS]
        complete = None not in values
        stable = complete and values[0] == values[1]
        groups.append({"variant": variant, "case_id": case_id, "atom_id": atom_id,
                       "verdicts": values, "judgment_completed": complete,
                       "stable": stable, "verdict": values[0] if stable else "UNKNOWN",
                       "reviewed_expected": references.get((variant, case_id, atom_id))})
    return groups


def _reference_report(groups):
    reviewed = [group for group in groups if group["reviewed_expected"] is not None]
    binary = [(group["reviewed_expected"], verdict) for group in reviewed
              if group["reviewed_expected"] in DECISIVE for verdict in group["verdicts"]]
    decisive = [(expected, verdict) for expected, verdict in binary if verdict in DECISIVE]
    errors = {}
    for name, expected, wrong in (("false_pass", "FAIL", "PASS"),
                                  ("false_fail", "PASS", "FAIL")):
        values = [verdict for reference, verdict in binary if reference == expected]
        wrong_count = values.count(wrong)
        errors[name] = {
            "reference": expected, "observed_error": wrong,
            "over_all_reviewed_slots": _metric(wrong_count, len(values)),
            "among_decisive_slots": _metric(wrong_count, sum(v in DECISIVE for v in values)),
            "unknown_slots": values.count("UNKNOWN"), "missing_slots": values.count(None)}
    return {
        "reviewed_groups": len(reviewed),
        "reference_coverage": _metric(len(reviewed) * 2, len(groups) * 2),
        "binary_reference_slots": len(binary),
        "binary_reference_decision_coverage": _metric(len(decisive), len(binary)),
        "binary_accuracy": _metric(sum(expected == verdict for expected, verdict in decisive),
                                   len(decisive)),
        "true_error_detection": _metric(
            sum(expected == verdict == "FAIL" for expected, verdict in binary),
            sum(expected == "FAIL" for expected, _ in binary)),
        "normal_implementation_pass": _metric(
            sum(expected == verdict == "PASS" for expected, verdict in binary),
            sum(expected == "PASS" for expected, _ in binary)),
        "binary_reference_unknown_slots": sum(verdict == "UNKNOWN" for _, verdict in binary),
        "binary_reference_missing_slots": sum(verdict is None for _, verdict in binary),
        "unknown_reference_slots": sum(group["reviewed_expected"] == "UNKNOWN"
                                       for group in reviewed) * 2,
        "all_reference_matches": _metric(
            sum(verdict == group["reviewed_expected"] for group in reviewed
                for verdict in group["verdicts"]), len(reviewed) * 2),
        **errors,
    }


def _parent_report(groups, parents):
    if parents is None:
        return {}
    if not isinstance(parents, list) or not parents:
        raise ValueError("parents must be a nonempty list when supplied")
    mapped, parent_ids = set(), set()
    normalized = []
    for parent in parents:
        if not isinstance(parent, dict):
            raise ValueError("each parent must be an object")
        parent_id = _text(parent.get("parent_id"), "parent_id")
        children = parent.get("atom_ids")
        weight = parent.get("weight", 1)
        if parent_id in parent_ids:
            raise ValueError("duplicate parent_id")
        if (not isinstance(children, list) or not children
                or any(not isinstance(aid, str) or not aid.strip() for aid in children)
                or len(set(children)) != len(children) or mapped.intersection(children)):
            raise ValueError("parent atom_ids must be nonempty, unique and belong to one parent")
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight <= 0):
            raise ValueError("parent weight must be positive and finite")
        parent_ids.add(parent_id)
        mapped.update(children)
        normalized.append((parent_id, weight, children))
    by_variant = defaultdict(lambda: defaultdict(list))
    for group in groups:
        by_variant[group["variant"]][group["atom_id"]].append(group)
    if not by_variant or any(set(atoms) != mapped for atoms in by_variant.values()):
        raise ValueError("parent mapping must cover exactly the planned atoms in every variant")
    report = {}
    total_weight = sum(weight for _, weight, _ in normalized)
    for variant, atoms in sorted(by_variant.items()):
        rows = []
        for parent_id, weight, children in normalized:
            relevant = [group for aid in children for group in atoms[aid]]
            statuses = [_and_status([group["verdict"] for group in atoms[aid]]) for aid in children]
            status = _and_status(statuses)
            completed = sum(verdict is not None for group in relevant for verdict in group["verdicts"])
            rows.append({"parent_id": parent_id, "weight": weight, "atom_ids": children,
                         "verdict": status, "score_lower": int(status == "PASS"),
                         "score_upper": int(status != "FAIL"),
                         "score": 1 if status == "PASS" else 0 if status == "FAIL" else None,
                         "judgment_completed": all(group["judgment_completed"] for group in relevant),
                         "completion": _metric(completed, len(relevant) * 2),
                         "unknown_atom_ids": [aid for aid, state in zip(children, statuses)
                                              if state == "UNKNOWN"]})
        lower = sum(row["weight"] * row["score_lower"] for row in rows) / total_weight
        upper = sum(row["weight"] * row["score_upper"] for row in rows) / total_weight
        report[variant] = {
            "parents": rows, "score_lower": lower, "score_upper": upper,
            "score": lower if lower == upper else None,
            "judgment_completed": all(row["judgment_completed"] for row in rows),
            "parent_decision_coverage": _metric(
                sum(row["weight"] for row in rows if row["verdict"] in DECISIVE), total_weight)}
    return report


def assess_quality(slots, *, parents=None):
    """Return a scorecard for verified observations, without a release decision.

    Rows use atom_id, repeat, judgment_completed, verdict and optional variant
    (default candidate), case_id (default default), reviewed_expected. Parents,
    when supplied, are {parent_id, atom_ids, weight=1} and must map the full atom
    set in each variant. All cases of each atom participate in its AND result.
    Missing rows within a repeat pair remain planned missing slots. Callers must
    explicitly include a placeholder for a group whose two calls are absent.
    """
    groups = _groups(slots)
    values = [verdict for group in groups for verdict in group["verdicts"]]
    counts = Counter(values)
    complete = [group for group in groups if group["judgment_completed"]]
    decisive = [group for group in complete if all(v in DECISIVE for v in group["verdicts"])]
    stable = sum(group["stable"] for group in complete)
    completed = len(values) - counts[None]
    return {
        "schema": "evaluation-quality-report/v1",
        "advisory_only": True,
        "population_accuracy_certified": False,
        "planned_slots": len(values), "completed_slots": completed,
        "missing_slots": counts[None], "completion": _metric(completed, len(values)),
        "outcomes": {verdict: counts[verdict] for verdict in sorted(VERDICTS)},
        "abstention_among_completed": _metric(counts["UNKNOWN"], completed),
        "repeatability": {
            "planned_groups": len(groups), "complete_groups": len(complete),
            "stable_groups": stable, "unstable_groups": len(complete) - stable,
            "stable_unknown_groups": sum(group["stable"] and group["verdict"] == "UNKNOWN"
                                         for group in complete),
            "three_state_agreement": _metric(stable, len(complete)),
            "all_planned_stable": _metric(stable, len(groups)),
            "decisive_agreement": _metric(sum(group["stable"] for group in decisive), len(decisive)),
        },
        "reference": _reference_report(groups),
        "parent_scores": _parent_report(groups, parents),
        "groups": groups,
    }
