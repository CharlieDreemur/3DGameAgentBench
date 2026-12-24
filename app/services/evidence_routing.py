"""Route evidence conjunctions and alternatives without using semantic labels as capabilities."""
from __future__ import annotations

import re

RUNTIME_KINDS = {"state", "image", "hud", "console", "event"}
UNSUPPORTED_RUNTIME_KINDS = {"geometry", "video", "audio"}
CODE_KINDS = {"code", "source"}
KNOWN_KINDS = RUNTIME_KINDS | UNSUPPORTED_RUNTIME_KINDS | CODE_KINDS

# DataSet rubric-decomposition/v1 `event` evidence means quantifiable, reproducible runtime
# events and their order. Converters encode it as these two sufficient evidence_any_of routes.
# The exact texts are protocol: the host applies a structural floor to the state route.
NATIVE_EVENT_LOG_REQUIREMENT = (
    "An actual native game event record covering the declared events and their order: an "
    "original game event/history log returned by observe_js under events or native_history. "
    "Driver input receipts and host diagnostic records are not game events.")
STATE_TRANSITION_EVENT_REQUIREMENT = (
    "Timed actual state observations (action-boundary reads or intermediate samples), at "
    "least two at distinct times, before and after each declared event; their transitions "
    "must establish its occurrence, count and order. Gaps that leave the occurrence, count "
    "or order unresolved are UNKNOWN.")

__all__ = [
    "RUNTIME_KINDS",
    "UNSUPPORTED_RUNTIME_KINDS",
    "CODE_KINDS",
    "KNOWN_KINDS",
    "NATIVE_EVENT_LOG_REQUIREMENT",
    "STATE_TRANSITION_EVENT_REQUIREMENT",
    "unresolved_reason",
    "common_evidence",
    "alternative_evidence",
    "selected_obligations",
    "selected_evidence_requirements",
    "evidence_selection",
    "atom_route",
    "needs_static_code",
    "route_counts",
]


def unresolved_reason(atom):
    """Only explicit legacy placeholders are isolated; arbitrary kinds still fail validation."""
    contract = atom.get("contract") or {}
    if isinstance(contract.get("unresolved_reason"), str) and contract["unresolved_reason"].strip():
        return contract["unresolved_reason"].strip()
    if (re.search(r"(?:^|[.:_-])unresolved(?:[-_:]|$)", str(atom.get("id") or ""), re.IGNORECASE)
            and any(isinstance(entry, dict) and entry.get("kind") == "other"
                    for entry in contract.get("evidence", []))):
        return "legacy_unresolved_evidence_placeholder"
    return None


def _kinds(entries, *, unresolved=False):
    if not isinstance(entries, list):
        raise ValueError("evidence must be a list")
    kinds = set()
    for entry in entries:
        if unresolved and isinstance(entry, dict) and entry.get("kind") == "other":
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("kind"), str) or entry["kind"] not in KNOWN_KINDS:
            raise ValueError("unknown or missing evidence kind")
        role = entry.get("temporal_role")
        if role is not None and (entry["kind"] != "image" or not isinstance(role, str)
                                 or role not in {"proof", "context"}):
            raise ValueError("temporal_role must be proof/context on image evidence only")
        kinds.add(entry["kind"])
    return kinds


def common_evidence(atom):
    return _kinds((atom.get("contract") or {}).get("evidence", []), unresolved=bool(unresolved_reason(atom)))


def alternative_evidence(atom):
    alternatives = (atom.get("contract") or {}).get("evidence_any_of", [])
    if not isinstance(alternatives, list):
        raise ValueError("evidence_any_of must be a list")
    routes = [_kinds(route) for route in alternatives]
    if any(not route for route in routes):
        raise ValueError("empty evidence alternative")
    return routes


_UNSET = object()


def selected_obligations(atom, selected_evidence_route=None):
    """Resolve a frozen branch, retaining every common AND obligation."""
    common, alternatives = common_evidence(atom), alternative_evidence(atom)
    if alternatives:
        if type(selected_evidence_route) is not int or not 0 <= selected_evidence_route < len(alternatives):
            raise ValueError("evidence alternatives require an explicit valid selected_evidence_route")
        return common | alternatives[selected_evidence_route]
    if selected_evidence_route is not None:
        raise ValueError("the evidence contract has no alternative evidence routes")
    return common


def selected_evidence_requirements(atom, selected_evidence_route=None):
    """Keep each selected requirement, including common/branch roles on the same kind."""
    required = selected_obligations(atom, selected_evidence_route)
    contract = atom.get("contract") or {}
    entries = list(contract.get("evidence", []))
    if selected_evidence_route is not None:
        entries.extend(contract["evidence_any_of"][selected_evidence_route])
    return [entry for entry in entries if entry["kind"] in required]


def evidence_selection(atom, preferred_route=None, *, selected_evidence_route=_UNSET):
    """Select a branch once; explicit branch identities are never silently replaced."""
    common, alternatives = common_evidence(atom), alternative_evidence(atom)
    if selected_evidence_route is _UNSET:
        choices = list(enumerate(alternatives)) if alternatives else [(None, set())]
    else:
        required = selected_obligations(atom, selected_evidence_route)
        choices = [(selected_evidence_route, required - common)]
    candidates = []
    for index, branch in choices:
        required = common | branch
        observed = required - CODE_KINDS
        route = ("runtime_unsupported" if not required or required & UNSUPPORTED_RUNTIME_KINDS
                 or unresolved_reason(atom) else "static_source" if not observed
                 else "native_visual" if observed == {"image"} else "runtime_state")
        candidates.append((route, required, index))
    if preferred_route not in (None, "runtime_unsupported"):
        candidates = [choice for choice in candidates if choice[0] == preferred_route]
        if not candidates:
            raise ValueError("planned route cannot satisfy the complete evidence contract and selected branch")
    order = {"static_source": 0, "native_visual": 1, "runtime_state": 2, "runtime_unsupported": 3}
    route, required, index = min(candidates, key=lambda choice: (order[choice[0]], len(choice[1])))
    if preferred_route == "runtime_unsupported":
        route = preferred_route
    return {"route": route, "common_evidence": sorted(common),
            "selected_evidence_route": index, "selected_evidence": sorted(required),
            "static_code_required": route != "runtime_unsupported" and bool(required & CODE_KINDS)}


def atom_route(atom):
    return evidence_selection(atom)["route"]


def needs_static_code(atom, selection=None):
    if selection is None:
        selection = evidence_selection(atom)
    else:
        selection = evidence_selection(atom, selection.get("route"),
                                       selected_evidence_route=selection.get("selected_evidence_route"))
    return selection["static_code_required"]


def route_counts(spec):
    from collections import Counter
    return dict(Counter(atom_route(atom)
                        for parent in spec["detailed_rubrics"]["rubrics"]
                        for atom in parent["atoms"]))
