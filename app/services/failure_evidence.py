"""Shared structural floor for point counterexamples; not a semantic truth oracle."""


def counterexample_gap(atom, proof):
    if not isinstance(proof, dict) or proof.get("basis") != "observed_counterexample":
        return "FAIL requires failure_evidence with an observed_counterexample; finite absence alone is UNKNOWN."
    for field in ("contract_quote", "observed_violation", "preconditions", "why_not_pending"):
        if not isinstance(proof.get(field), str) or not proof[field].strip():
            return f"FAIL failure_evidence requires {field}."
    if proof["contract_quote"] not in str((atom.get("contract") or {}).get("expected") or ""):
        return "FAIL contract_quote must be an exact excerpt of the frozen expected obligation."
    return None
