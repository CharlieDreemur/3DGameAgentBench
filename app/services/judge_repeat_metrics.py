"""Repeat quality metrics with separate initial and repair-assisted observations."""
from __future__ import annotations

VERDICTS = frozenset({"PASS", "FAIL", "UNKNOWN"})
DECISIVE = frozenset({"PASS", "FAIL"})


def summarize_repeats(rows, expected_repeats=None):
    """Summarize one atom without treating missing/failed UNKNOWNs as observations.

    Rows contain verdict/judgment_completed, and may contain accepted_attempt and
    first_attempt={valid, verdict}. Missing first-attempt metadata stays unknown;
    it is never inferred from an accepted repair or from a legacy cache.
    """
    rows = list(rows)
    expected = len(rows) if expected_repeats is None else expected_repeats
    if type(expected) is not int or expected < 2 or len(rows) > expected:
        raise ValueError("expected_repeats must cover the rows and be an integer >= 2")
    rows += [None] * (expected - len(rows))
    values, first_values = [], []
    completed = first_valid = first_recorded = repaired = 0
    for row in rows:
        row = row or {}
        verdict = row.get("verdict", "UNKNOWN")
        if verdict not in VERDICTS:
            raise ValueError("invalid repeat verdict")
        valid = row.get("judgment_completed") is True
        values.append(verdict)
        completed += valid
        attempt = row.get("accepted_attempt")
        if attempt is not None and (type(attempt) is not int or attempt < 1):
            raise ValueError("accepted_attempt must be a positive integer")
        repaired += valid and attempt is not None and attempt > 1
        first = row.get("first_attempt")
        if first is None:
            first_values.append(None)
            continue
        if not isinstance(first, dict) or type(first.get("valid")) is not bool:
            raise ValueError("first_attempt requires a boolean valid field")
        first_recorded += 1
        if first["valid"]:
            if first.get("verdict") not in VERDICTS:
                raise ValueError("valid first attempt requires its original verdict")
            first_valid += 1
            first_values.append(first["verdict"])
        else:
            first_values.append(None)
    complete = completed == expected
    first_complete = first_valid == expected
    return {
        "expected_repeats": expected,
        "verdicts": values,
        "completed_repeats": completed,
        "judgments_completed": complete,
        "missing_judgments": expected - completed,
        "all_state_agreement": complete and len(set(values)) == 1,
        "definitive_repeat_sample": complete and all(value in DECISIVE for value in values),
        "first_attempt_verdicts": first_values,
        "first_attempt_recorded_repeats": first_recorded,
        "first_attempt_valid_repeats": first_valid,
        "first_attempt_validity_rate": first_valid / expected if first_recorded == expected else None,
        "first_attempt_judgments_completed": first_complete,
        "first_attempt_all_state_agreement": first_complete and len(set(first_values)) == 1,
        "repair_assisted_repeats": repaired,
    }


def summarize_atoms(atoms):
    """Aggregate summarize_repeats rows using the planned sample denominators."""
    atoms = list(atoms)
    expected = sum(row["expected_repeats"] for row in atoms)
    successful = sum(row["completed_repeats"] for row in atoms)
    completed = sum(row["judgments_completed"] for row in atoms)
    stable = sum(row["all_state_agreement"] for row in atoms)
    decisive = sum(row["definitive_repeat_sample"] for row in atoms)
    stable_decisive = sum(row["definitive_repeat_sample"] and row["all_state_agreement"] for row in atoms)
    first_recorded = sum(row["first_attempt_recorded_repeats"] for row in atoms)
    first_valid = sum(row["first_attempt_valid_repeats"] for row in atoms)
    first_complete = sum(row["first_attempt_judgments_completed"] for row in atoms)
    first_stable = sum(row["first_attempt_all_state_agreement"] for row in atoms)
    final_stability = stable / completed if completed else None
    return {
        "atom_count": len(atoms),
        "expected_judgments": expected,
        "successful_judgments": successful,
        "missing_judgments": expected - successful,
        "missing_judgment_rate": (expected - successful) / expected if expected else None,
        "fully_judged_atoms": completed,
        "stable_atom_count": stable,
        "stability": final_stability,
        "final_stability": final_stability,
        "all_state_agreement": bool(atoms) and completed == len(atoms) and stable == len(atoms),
        "all_planned_stable_rate": stable / len(atoms) if atoms else None,
        "definitive_repeat_atoms": decisive,
        "definitive_stability": stable_decisive / decisive if decisive else None,
        "first_attempt_recorded_judgments": first_recorded,
        "first_attempt_valid_judgments": first_valid,
        "first_attempt_validity_rate": first_valid / expected if expected and first_recorded == expected else None,
        "first_attempt_fully_judged_atoms": first_complete,
        "first_attempt_stable_atoms": first_stable,
        "first_attempt_stability": first_stable / first_complete if first_complete else None,
        "first_attempt_pair_completion_rate": first_complete / len(atoms) if atoms else None,
        "repair_assisted_repeats": sum(row["repair_assisted_repeats"] for row in atoms),
        "repair_assisted_atoms": sum(row["repair_assisted_repeats"] > 0 for row in atoms),
    }


def first_attempt_for_atom(work, atom_id):
    """Read the earliest retained invocation; accepted repair metadata is not a baseline."""
    from app.services.judge_provenance import read_first_invocation

    first = read_first_invocation(work)
    if first is None:
        return None
    if first["process"].get("status") != "completed":
        return {"valid": False}
    validation = first.get("host_validation")
    if validation is None:
        return None
    if validation.get("valid") is not True:
        return {"valid": False}
    normalized = validation.get("normalized")
    parsed = first.get("parsed")
    if isinstance(parsed, dict) and {"atom_id", "case_id", "status"} <= set(parsed):
        if (not isinstance(normalized, dict) or parsed["atom_id"] != atom_id
                or any(normalized.get(key) != parsed[key] for key in ("atom_id", "case_id", "status"))
                or parsed["status"] not in VERDICTS):
            raise ValueError("first atomic invocation differs from host validation")
        return {"valid": True, "verdict": parsed["status"]}
    rows = normalized if isinstance(normalized, list) else (
        normalized.get("verdicts", [normalized] if "atom_id" in normalized else list(normalized.values()))
        if isinstance(normalized, dict) else [])
    matches = [row for row in rows if row.get("atom_id") == atom_id]
    if len(matches) != 1 or matches[0].get("verdict") not in VERDICTS:
        raise ValueError("first invocation host validation has no unique atom verdict")
    return {"valid": True, "verdict": matches[0]["verdict"]}
