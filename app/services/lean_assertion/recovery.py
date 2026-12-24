"""Retry unresolved atoms with channels selected by evidence type and failure reason.

Only a decisive result supported by the frozen contract can replace an
existing diagnostic. Recompute parent status after merging those results.
"""
from __future__ import annotations

import json
import re
from copy import deepcopy

# Reasons whose atom the state-assertion channel may be able to decide after all: the builder
# declined the route, but a scripted plan under the stepped clock may still reach it.
STATE_ROUTE_REASONS = frozenset({"unplannable_adapter_route", "unplannable_capacity",
                                 "insufficient_evidence", "state_field_missing"})

# An unplanned BLOCKED_ADAPTER case can also be eligible for recovery.


def _is_unplanned_by_builder(part) -> bool:
    """A BLOCKED_ADAPTER this package may retry, as opposed to a host-withheld adapter defect.

    Only the case whose own diagnostic says the builder never planned it qualifies. An adapter the
    host refused for safety keeps its row and is not handed to a channel unless native-only
    BLOCKED_ADAPTER recovery is explicitly enabled.
    """
    return part.get("unknown_reason") == "unplanned_by_builder"


def _is_recoverable_blocked_adapter(part, *, allow_blocked_adapter: bool = False) -> bool:
    """Whether a BLOCKED_ADAPTER row may be evaluated on the unmodified original game copy.

    Advisory review withholds builder insertions / prepare_js when a patch is unsafe or invalid.
    Lean channels never apply builder insertions or prepare_js: they run on the original unmodified
    game with native inputs and read-only state/screenshot inspection, and still enforce host
    predicates or independent dual visual judgment.
    """
    if part.get("status") != "BLOCKED_ADAPTER":
        return False
    if _is_unplanned_by_builder(part):
        return True
    if not allow_blocked_adapter:
        return False
    reason = part.get("unknown_reason")
    cause = part.get("cause")
    reasoning = str(part.get("reasoning") or "")
    # Never bypass prerequisite withholding: if a check was blocked because its
    # prerequisite scenario/check was withheld, recovering it independently would
    # bypass the prerequisite gate.
    if reason == "blocked_prerequisite" or "Necessary adapter prerequisite was withheld" in reasoning:
        return False
    # Only recover host-withheld evaluator adapter errors (not unrelated custom refusal codes).
    return cause in {None, "evaluator_error"} and reason in {None, ""}


def _reason_head(part) -> str:
    """Return the normalized prefix of ``unknown_reason`` before any ': explanation' suffix.

    Use the same prefix as the router when a judge includes a longer explanation.
    """
    raw = str(part.get("unknown_reason") or "").strip()
    return raw.split(":", 1)[0].strip() if raw else ""


def channel_eligible(part, *, allow_blocked_adapter: bool = False) -> bool:
    """Whether a lean channel may try to decide this atom case at all."""
    status = part.get("status")
    if status == "UNKNOWN":
        return True
    return _is_recoverable_blocked_adapter(part, allow_blocked_adapter=allow_blocked_adapter)


def _has_unmet_prerequisite(part: dict) -> bool:
    """True only when a prerequisite actually failed/blocked (or lacks PASS proof), not merely because one exists."""
    if not isinstance(part, dict):
        return False
    if part.get("score_exclusion_reason") == "unmet_prerequisite":
        return True
    for key in ("prerequisite_cases", "prerequisite_scenarios"):
        for dep in part.get(key) or []:
            if isinstance(dep, dict):
                if dep.get("status") != "PASS":
                    return True
            else:
                # Non-dict prerequisite reference has no PASS status proof -> fail closed.
                return True
    return False


def _mergeable_atom_ids(results, *, allow_blocked_adapter: bool = False) -> set[str]:
    """Atoms that legacy single-key ``merge()`` would actually accept if a lean channel decides them.

    Checking this BEFORE running browser/LLM loops prevents wasting 12-14 turns on multi-case
    atoms (len(cases) > 1), partially decided atoms, or prerequisite-excluded atoms that
    legacy single-key ``merge()`` unconditionally refuses.
    """
    mergeable: set[str] = set()
    for row in results:
        by_atom: dict[str, list[dict]] = {}
        for part in row.get("diagnostics") or []:
            atom_id = part.get("atom_id")
            if atom_id is not None:
                by_atom.setdefault(atom_id, []).append(part)
        for atom_id, cases in by_atom.items():
            if len(cases) != 1:
                continue
            if not all(channel_eligible(c, allow_blocked_adapter=allow_blocked_adapter) for c in cases):
                continue
            if any(_has_unmet_prerequisite(c) for c in cases):
                continue
            mergeable.add(atom_id)
    return mergeable


def _mergeable_case_keys(results, *, allow_blocked_adapter: bool = False) -> set[tuple[str, str | None]]:
    """Per-case ``(atom_id, case_id)`` keys that dual-key ``merge()`` will accept.

    Unlike ``_mergeable_atom_ids``, this permits individual eligible cases of multi-case atoms
    while still enforcing ``channel_eligible`` and ``not _has_unmet_prerequisite`` per case.
    """
    mergeable: set[tuple[str, str | None]] = set()
    for row in results:
        for part in row.get("diagnostics") or []:
            atom_id = part.get("atom_id")
            if atom_id is None:
                continue
            if not channel_eligible(part, allow_blocked_adapter=allow_blocked_adapter):
                continue
            if _has_unmet_prerequisite(part):
                continue
            mergeable.add((atom_id, part.get("case_id")))
    return mergeable


def _is_case_key(key) -> bool:
    return isinstance(key, tuple) and len(key) == 2


def _format_case_key(key) -> str:
    if _is_case_key(key):
        atom_id, case_id = key
        return f"{atom_id}/{case_id}"
    return str(key)


def _with_case_text(base_check: str, case_id, case_text) -> str:
    """Append case-specific text to an atom's check when it isn't already present."""
    base = (base_check or "").strip()
    text = str(case_text or "").strip()
    if not text or text in base:
        return base
    label = f"Case {case_id}: {text}" if case_id else f"Case: {text}"
    return f"{base} [{label}]" if base else label


def _case_shot_dir(shot_root, atom_id: str, case_id):
    """Isolate screenshot directories by ``(atom_id, case_id)`` with safe path sanitization."""
    raw = f"{atom_id}__{case_id}" if case_id else str(atom_id)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    while ".." in slug:
        slug = slug.replace("..", "_")
    slug = slug.lstrip(".") or "atom"
    return shot_root / slug


def _is_excluded_case(excluded: set, atom_id: str, case_id) -> bool:
    """Support ``exclude_atoms`` containing either ``atom_id`` strings or ``(atom_id, case_id)`` tuples."""
    if not excluded:
        return False
    return atom_id in excluded or (atom_id, case_id) in excluded


def candidates(results, *, reasons=STATE_ROUTE_REASONS, allow_blocked_adapter: bool = False):
    """Atom cases in ``results`` that a lean channel could still decide.

    Returns ``[(criterion_id, atom_id, case_id, diagnostic, route)]``. Only cases the host
    actually failed to judge are considered; a decisive case is never re-run.
    """
    from app.services.lean_assertion.router import NOT_A_CHANNEL_GAP, route_for

    mergeable = _mergeable_atom_ids(results, allow_blocked_adapter=allow_blocked_adapter)
    out, seen = [], set()
    for row in results:
        for part in row.get("diagnostics") or []:
            atom_id, case_id = part.get("atom_id"), part.get("case_id")
            if atom_id is None or atom_id not in mergeable:
                continue
            if (atom_id, case_id) in seen:
                continue
            reason = part.get("unknown_reason") or ""
            reason_head = _reason_head(part)
            if reason_head in NOT_A_CHANNEL_GAP:
                continue  # a judging outcome; a channel has nothing to add
            blocked_ok = _is_recoverable_blocked_adapter(part, allow_blocked_adapter=allow_blocked_adapter)
            if blocked_ok:
                # No route was executed (unplanned or adapter-withheld), so there is no
                # infeasibility reason to route on: ask the router what the CONTRACT needs.
                route = route_for({"feasible": False, "infeasible_reason": "unplannable_adapter_route"})
            else:
                route = route_for({"feasible": False, "infeasible_reason": reason})
            if not route["available"]:
                continue
            # The state channel is what this pass runs; a reason that routes anywhere else is
            # reported in the summary instead of being run through the wrong channel.
            if route["channel"] != "F1_state_assertion":
                continue
            if reasons is not None and reason_head not in reasons and not blocked_ok:
                continue
            seen.add((atom_id, case_id))
            out.append((row["criterion_id"], atom_id, case_id, part, route))
    return out


def atoms_for(specification, wanted):
    """The frozen atom dicts (parent_id, check, expect, parent_text included) for ``wanted``."""
    from app.services.lean_assertion import atom_text

    by_id = {}
    for parent in specification["detailed_rubrics"]["rubrics"]:
        parent_text = (parent.get("original_text") or "")[:800]
        for atom in parent.get("atoms") or []:
            contract = atom.get("contract") or {}
            by_id[atom["id"]] = {**atom, "atom_id": atom["id"],
                                 "parent_id": parent["criterion_id"],
                                 "check": atom.get("check") or atom_text(atom),
                                 "expect": atom.get("expect") or contract.get("expected") or "",
                                 "parent_text": atom.get("parent_text") or parent_text}
    unique = list(dict.fromkeys(wanted))
    missing = [atom_id for atom_id in unique if atom_id not in by_id]
    if missing:
        raise ValueError("atom ids are not in the frozen specification: " + ", ".join(sorted(set(missing))[:5]))
    return [by_id[atom_id] for atom_id in unique]


def contract_covered(atom: dict, part: dict) -> str | None:
    """Return a coverage error when the diagnostic cannot satisfy the frozen contract.

    Check common obligations and the selected evidence alternative before
    merging, so an incomplete atom can keep its original diagnostic.
    """
    contract = (atom or {}).get("contract") or {}
    alternatives = contract.get("evidence_any_of") or []
    from app.services.lean_assertion.agent_loop import LEDGER_KIND, _kind
    common_required = {LEDGER_KIND.get(_kind(entry), _kind(entry))
                       for entry in (contract.get("evidence") or []) if _kind(entry)}
    if alternatives:
        if part.get("evidence_route") is not None:
            return None
        return ("the lean channel cannot evidence this contract's common evidence"
                + (f" ({', '.join(sorted(common_required))})" if common_required else ""))
    # Conjunctive multi-modal contract (no evidence_any_of): when a contract requires BOTH
    # state and visual evidence, PASS must carry both kinds so neither half is silently skipped.
    if len(common_required) >= 2 and part.get("status") == "PASS":
        refs = part.get("evidence_refs")
        if isinstance(refs, list):
            observed_ref_kinds = {
                LEDGER_KIND.get(str(r.get("kind") or ""), str(r.get("kind") or ""))
                for r in refs if isinstance(r, dict) and r.get("kind")
            }
            ref_to_ledger = {"state": "read", "image": "screenshot", "source": "source"}
            mapped_observed = {ref_to_ledger.get(k, k) for k in observed_ref_kinds} | observed_ref_kinds
            missing = {k for k in common_required if k not in mapped_observed}
            if missing:
                return f"the lean channel omitted required evidence ({', '.join(sorted(missing))})"
    return None


def merge(results, decided, *, criteria, specification=None, allow_blocked_adapter: bool = False):
    """Replace the diagnostics of atoms/cases the lean pass decided, then re-aggregate their parents.

    ``decided`` maps either:
    * legacy ``str`` ``atom_id`` -> lean diagnostic (only replaces single-case atoms whose sole case
      is eligible; multi-case atoms are refused so siblings are never collapsed), or
    * tuple ``(atom_id, case_id)`` -> lean diagnostic (replaces ONLY that exact case while leaving
      all sibling cases untouched and preserving ``required_case_count``).

    Two rules keep this from masking a result the pipeline already produced:

    * only PASS/FAIL replace anything -- an UNKNOWN from a channel is a named gap, not progress
      over the gap the pipeline already named, so the original diagnostic stands;
    * already-decided cases (PASS/FAIL) and prerequisite-blocked cases are never overwritten.
    """
    from app.services.atomic_scene import parent_row

    by_criterion = {row["id"]: row for row in criteria}
    wanted_atoms: dict[str, dict] = {}
    wanted_cases: dict[tuple[str, str | None], dict] = {}
    for key, part in (decided or {}).items():
        if not isinstance(part, dict) or part.get("status") not in {"PASS", "FAIL"}:
            continue
        if _is_case_key(key):
            wanted_cases[(key[0], key[1])] = part
        else:
            wanted_atoms[str(key)] = part
    if not wanted_atoms and not wanted_cases:
        return results, {}
    all_wanted_atom_ids = sorted(set(wanted_atoms) | {aid for aid, _ in wanted_cases})
    frozen = ({atom["atom_id"]: atom for atom in atoms_for(specification, all_wanted_atom_ids)}
              if specification else {})
    out, notes, refused, blocked_reason = [], {}, set(), {}
    for row in results:
        criterion_id = row["criterion_id"]
        parts = row.get("diagnostics") or []
        if not any(
            part.get("atom_id") in wanted_atoms
            or (part.get("atom_id"), part.get("case_id")) in wanted_cases
            for part in parts
        ):
            out.append(row)
            continue
        # Legacy str-key path: an atom is replaceable only when EVERY case of it was eligible and
        # len(cases) == 1 (so multi-case atoms are never collapsed into one verdict).
        by_atom: dict[str, list[dict]] = {}
        by_case: dict[tuple[str, str | None], list[dict]] = {}
        for part in parts:
            atom_id = part.get("atom_id")
            if atom_id is None:
                continue
            by_atom.setdefault(atom_id, []).append(part)
            by_case.setdefault((atom_id, part.get("case_id")), []).append(part)
        replaceable_atoms: set[str] = set()
        for atom_id, decided_part in wanted_atoms.items():
            cases = by_atom.get(atom_id)
            if not cases:
                continue
            if not all(channel_eligible(part, allow_blocked_adapter=allow_blocked_adapter) for part in cases):
                blocked_reason[atom_id] = "a case of this atom is already decided or withheld"
            elif len(cases) > 1:
                blocked_reason[atom_id] = f"{len(cases)} frozen cases; the channel decides one"
            elif any(_has_unmet_prerequisite(part) for part in cases):
                blocked_reason[atom_id] = "the atom is UNKNOWN only because a prerequisite failed"
            elif (gap := contract_covered(frozen.get(atom_id) or cases[0], decided_part)):
                blocked_reason[atom_id] = gap
            else:
                replaceable_atoms.add(atom_id)
        # Dual-key (atom_id, case_id) path: per-case eligibility, prerequisite, and contract check.
        replaceable_cases: set[tuple[str, str | None]] = set()
        for case_key, decided_part in wanted_cases.items():
            atom_id, case_id = case_key
            matching = by_case.get(case_key)
            if not matching:
                continue
            label = _format_case_key(case_key)
            if not all(channel_eligible(part, allow_blocked_adapter=allow_blocked_adapter) for part in matching):
                blocked_reason[label] = "this case is already decided or withheld"
            elif any(_has_unmet_prerequisite(part) for part in matching):
                blocked_reason[label] = "the case is UNKNOWN only because a prerequisite failed"
            elif (gap := contract_covered(frozen.get(atom_id) or matching[0], decided_part)):
                blocked_reason[label] = gap
            else:
                replaceable_cases.add(case_key)
        refused |= set(blocked_reason)
        if not replaceable_atoms and not replaceable_cases:
            out.append(row)
            continue
        merged = []
        replaced_case_keys: set[tuple[str, str | None]] = set()
        for part in parts:
            atom_id = part.get("atom_id")
            case_id = part.get("case_id")
            case_key = (atom_id, case_id)
            if case_key in replaceable_cases:
                if case_key not in replaced_case_keys:
                    replaced_case_keys.add(case_key)
                    meta = {key: part.get(key) for key in ("dimension", "category", "role")}
                    if part.get("case_text"):
                        meta["case_text"] = part["case_text"]
                    contract_data = part.get("contract") or (frozen.get(atom_id) or {}).get("contract")
                    if contract_data:
                        meta["contract"] = deepcopy(contract_data)
                    frozen_id = part.get("id") or f"{atom_id}/{case_id or 'unknown'}"
                    replacement = {
                        **wanted_cases[case_key],
                        **meta,
                        "id": frozen_id,
                        "atom_id": atom_id,
                        "case_id": case_id,
                        "criterion_id": criterion_id,
                    }
                    for key in ("id", "atom_id", "case_id", "status", "judgment_completed"):
                        if key not in replacement:
                            replacement[key] = (f"{atom_id}/{replacement.get('case_id') or 'unknown'}"
                                                if key == "id" else None)
                    merged.append(replacement)
                    notes.setdefault(criterion_id, []).append(frozen_id)
            elif atom_id in replaceable_atoms:
                # Each replaced atom contributes exactly one lean case, once. The frozen
                # dimension/category/role come from the specification's diagnostic, not from the
                # channel: a channel that names its own metadata could relabel the atom.
                if not any(m.get("atom_id") == atom_id for m in merged if isinstance(m, dict)):
                    meta = {key: part.get(key) for key in ("dimension", "category", "role")}
                    if part.get("case_text"):
                        meta["case_text"] = part["case_text"]
                    contract_data = part.get("contract") or (frozen.get(atom_id) or {}).get("contract")
                    if contract_data:
                        meta["contract"] = deepcopy(contract_data)
                    frozen_case_id = part.get("case_id")
                    frozen_id = part.get("id") or f"{atom_id}/{frozen_case_id or 'unknown'}"
                    replacement = {
                        **wanted_atoms[atom_id],
                        **meta,
                        "id": frozen_id,
                        "atom_id": atom_id,
                        **({"case_id": frozen_case_id} if frozen_case_id is not None else {}),
                        "criterion_id": criterion_id,
                    }
                    for key in ("id", "atom_id", "case_id", "status", "judgment_completed"):
                        if key not in replacement:
                            replacement[key] = (f"{atom_id}/{replacement.get('case_id') or 'unknown'}"
                                                if key == "id" else None)
                    merged.append(replacement)
                    notes.setdefault(criterion_id, []).append(atom_id)
            else:
                merged.append(part)
        try:
            rebuilt = parent_row(by_criterion[criterion_id], merged)
            orig_required = row.get("required_case_count")
            if isinstance(orig_required, int) and orig_required > rebuilt.get("required_case_count", 0):
                rebuilt["required_case_count"] = orig_required
                rebuilt["judgments_completed"] = False
                if rebuilt.get("scene_status") == "PASS":
                    rebuilt["scene_status"] = "UNKNOWN"
                    rebuilt["passed"] = False
                    rebuilt["evidence_type"] = "undiscover"
            out.append(rebuilt)
        except Exception as error:  # noqa: BLE001 - one parent must not discard the others
            notes.setdefault("parent_merge_failed", {})[criterion_id] = (
                f"{type(error).__name__}: {error}"[:300])
            out.append(row)
    if refused:
        notes["not_replaced"] = sorted(refused)
    if blocked_reason:
        notes["not_replaced_reasons"] = blocked_reason
    return out, notes


def recovery_summary(before, after, decided):
    """What the pass changed, in the terms the coverage report uses.

    ``routed`` is the part that matters for the next round: atoms the channel itself declined,
    carrying the channel that owns them and the reason, so a gap is never just "UNKNOWN" again.
    """
    from app.services.lean_assertion.router import route_for

    def decided_parents(rows):
        return sum(1 for row in rows if row.get("scene_status") in {"PASS", "FAIL"})

    routed = {}
    for key, part in decided.items():
        if part.get("status") in {"PASS", "FAIL"}:
            continue
        reason = (part.get("unknown_reason") or part.get("not_planned_reason") or "unclear")
        route = route_for({"feasible": False, "infeasible_reason": reason})
        if route["channel"] in {"F1_state_assertion", "unclassified"}:
            continue  # it already had its turn, or nothing owns it
        routed.setdefault(route["channel"], []).append(_format_case_key(key))
    return {
        "attempted": len(decided),
        "decisive": sum(1 for part in decided.values() if part.get("status") in {"PASS", "FAIL"}),
        "unavailable": sum(1 for part in decided.values() if part.get("status") not in {"PASS", "FAIL"}),
        "parents_decided_before": decided_parents(before),
        "parents_decided_after": decided_parents(after),
        "by_status": {status: sum(1 for part in decided.values() if part.get("status") == status)
                      for status in ("PASS", "FAIL", "UNKNOWN", "NOT_PLANNED")},
        "routed": {channel: sorted(atom_ids) for channel, atom_ids in sorted(routed.items())},
    }


async def recover(*, results, specification, criteria, source, entry, task_prompt, model_call,
                  harness_id, timeout=600, batch_size=14, reasons=STATE_ROUTE_REASONS,
                  allow_blocked_adapter: bool = False):
    """Run the state-assertion channel over the recoverable UNKNOWN cases, then re-aggregate.

    Returns ``(results, summary)``. Callers should publish the leaned results only when the
    summary says something was actually decided; otherwise the input is returned unchanged.
    """
    from app.services.lean_assertion.state_pass import evaluate_lean_atoms

    todo = candidates(results, reasons=reasons, allow_blocked_adapter=allow_blocked_adapter)
    if not todo:
        return results, recovery_summary(results, results, {})
    atoms = atoms_for(specification, [atom_id for _, atom_id, _, _, _ in todo])
    try:
        outcome = await evaluate_lean_atoms(
            source=source, entry=entry, atoms=atoms, task_prompt=task_prompt,
            model_call=model_call, harness_id=harness_id, timeout=timeout, batch_size=batch_size)
    except Exception as error:  # noqa: BLE001 - a broken recovery must not void a valid judgment
        return results, {**recovery_summary(results, results, {}),
                         "error": f"{type(error).__name__}: {error}"[:2000]}
    decided = {row.get("atom_id"): row for row in outcome.get("diagnostics") or []
               if row.get("atom_id")}
    merged, _ = merge(results, decided, criteria=criteria, specification=specification,
                      allow_blocked_adapter=allow_blocked_adapter)
    summary = recovery_summary(results, merged, decided)
    summary["channel_stats"] = outcome.get("stats") or {}
    return merged, summary


# Arrival controllers use state feedback to reach a required precondition.
ARRIVAL_REASONS = frozenset({"unmet_completion_precondition", "precondition_unreachable",
                             "unreachable_target", "unreached_target", "unmet_native_precondition",
                             "target_state_not_reached"})


def arrival_candidates(results, *, reasons=ARRIVAL_REASONS, allow_blocked_adapter: bool = False):
    """Atom cases whose reachability gap the arrival channel can address."""
    from app.services.lean_assertion.router import NOT_A_CHANNEL_GAP, route_for

    mergeable = _mergeable_atom_ids(results, allow_blocked_adapter=allow_blocked_adapter)
    out, seen = [], set()
    for row in results:
        for part in row.get("diagnostics") or []:
            atom_id, case_id = part.get("atom_id"), part.get("case_id")
            if atom_id is None or atom_id not in mergeable:
                continue
            if (atom_id, case_id) in seen:
                continue
            reason = part.get("unknown_reason") or ""
            reason_head = _reason_head(part)
            reason_parts = [p.strip() for p in reason_head.split("_and_") if p.strip()]
            blocked_ok = _is_recoverable_blocked_adapter(part, allow_blocked_adapter=allow_blocked_adapter)
            matches_reason = (reason_head in reasons) or any(p in reasons for p in reason_parts)
            if reason_head in NOT_A_CHANNEL_GAP or (not matches_reason and not blocked_ok):
                continue
            route = route_for({"feasible": False, "infeasible_reason": reason})
            if not blocked_ok and (route["channel"] != "arrival" or not route["available"]):
                if any(p in reasons for p in reason_parts):
                    route = {"channel": "arrival", "available": True, "reason": reason}
                else:
                    continue
            if blocked_ok and (route["channel"] != "arrival" or not route["available"]):
                route = {"channel": "arrival", "available": True, "reason": reason or "blocked_adapter"}
            seen.add((atom_id, case_id))
            out.append((row["criterion_id"], atom_id, case_id, part, route))
    return out



def _plan_failure(error):
    """Distinguish unavailable judge capacity from invalid plans."""
    from app.services.scoring import JudgeUnmeasurable
    if isinstance(error, JudgeUnmeasurable) and error.kind in JudgeUnmeasurable.NON_RETRYABLE:
        return "UNAVAILABLE", f"{error.kind}: {error}"[:400]
    return "PLAN_ERROR", f"{type(error).__name__}: {error}"[:400]


async def recover_arrival(*, results, specification, criteria, source, entry, task_prompt,
                          model_call, harness_id, timeout=600, shot_root=None,
                          max_atoms=None, reasons=ARRIVAL_REASONS,
                          allow_blocked_adapter: bool = False):
    """Drive each unreached atom to its pre-state, then assert from there.

    Two model calls per atom: one writes the controller + the assertion, one is not needed for
    the assertion because the controller plan carries its own `state_assert_js`.

    Discipline, the same as the state channel:
      * a controller that never arrives produces NOTHING -- the original diagnostic stands;
      * an unprojectable / missing-field predicate is refused before the browser runs;
      * a crash leaves the judgment untouched and is reported in the summary.
    """
    import tempfile
    from pathlib import Path

    from app.services.lean_assertion.combined import (arrival_fields_missing, arrival_usable,
                                                     combined_prompt, run_combined,
                                                     verdict_from_shots)

    todo = arrival_candidates(results, reasons=reasons, allow_blocked_adapter=allow_blocked_adapter)
    if max_atoms is not None:
        todo = todo[:max_atoms]
    if not todo:
        return results, {**recovery_summary(results, results, {}), "arrival_attempted": 0}
    atoms = atoms_for(specification, [atom_id for _, atom_id, _, _, _ in todo])
    by_id = {atom["atom_id"]: atom for atom in atoms}
    decided, reports = {}, []
    shot_root = Path(shot_root) if shot_root else Path(tempfile.mkdtemp(prefix="lean-arrival-"))
    # Share one initial snapshot of exported field names across this batch.
    snapshots = None
    try:
        snapshot = await probe_state(Path(source) / entry)
        if isinstance(snapshot, dict) and snapshot:
            snapshots = {"initial": snapshot}
    except Exception as error:  # noqa: BLE001 - a failed probe only costs field names
        reports.append({"atom_id": None, "status": "PROBE_FAILED",
                        "error": f"{type(error).__name__}: {error}"[:300]})
    try:
        for criterion_id, atom_id, case_id, part, route in todo:
            atom = by_id[atom_id]
            try:
                plan = await _plan_arrival(atom, task_prompt, model_call, harness_id, timeout,
                                           snapshots=snapshots)
            except Exception as error:  # noqa: BLE001
                status, detail = _plan_failure(error)
                reports.append({"atom_id": atom_id, "status": status, "error": detail})
                continue
            if not arrival_usable(plan):
                reports.append({"atom_id": atom_id, "status": "FEASIBLE_FALSE",
                                "reason": plan.get("infeasible_reason") or "no controller returned"})
                continue
            if not plan.get("state_assert_js"):
                # Arriving is only half the job. recover_arrival passes {} as VLM answers to
                # verdict_from_shots, so a plan without state_assert_js would always resolve to
                # UNKNOWN after paying for the whole browser run.
                reports.append({"atom_id": atom_id, "status": "NO_ASSERTION",
                                "reason": "the arrival plan lacks state_assert_js, so arriving would decide nothing"})
                continue
            record = await run_combined(entry=Path(source) / entry, plan=plan,
                                        shot_dir=shot_root / atom_id.replace("/", "_"),
                                        arrival=plan)
            arrival = record.get("arrival") or {}
            if not arrival.get("reached"):
                reports.append({"atom_id": atom_id, "status": "NOT_REACHED",
                                "frames_used": arrival.get("frames_used"),
                                "end_phase": arrival.get("end_phase"),
                                "stalled_frames": arrival.get("stalled_frames"),
                                "fields_missing": arrival.get("fields_missing"),
                                "controller_error": arrival.get("error")})
                continue
            # Arrived: the assertion now runs on the state the atom actually names.
            verdict = verdict_from_shots(plan, record, {})
            reports.append({"atom_id": atom_id, "status": verdict["status"],
                            "reasoning": str(verdict.get("reasoning"))[:300],
                            "frames_used": arrival.get("frames_used")})
            if verdict["status"] in {"PASS", "FAIL"}:
                from app.services.lean_assertion.agent_loop import route_index_for
                decided[atom_id] = {
                    "evidence_route": route_index_for(atom, {"read"}),
                    "id": f"{atom_id}/arrival", "scenario_id": "lean_arrival",
                    "criterion_id": criterion_id, "atom_id": atom_id, "case_id": "arrival",
                    "case_text": atom.get("check"), "status": verdict["status"],
                    "reasoning": str(verdict.get("reasoning"))[:1000],
                    "judgment_completed": True, "unknown_reason": None,
                    "evidence_refs": [{"scenario_id": "lean_arrival", "kind": "state",
                                       "record": "lean-arrival-trace"}],
                    "evaluator_route": "lean_state_assertion",
                    "arrival": {"reached": True, "frames_used": arrival.get("frames_used")},
                }
    finally:
        pass
    merged, _ = merge(results, decided, criteria=criteria, specification=specification,
                      allow_blocked_adapter=allow_blocked_adapter)
    summary = {**recovery_summary(results, merged, decided),
               "arrival_attempted": len(todo),
               "arrival_reports": reports}
    return merged, summary


async def _plan_arrival(atom, task_prompt, model_call, harness_id, timeout, snapshots=None):
    """Plan the controller and assertion using the observed state schema."""
    from app.services.lean_assertion import parse_model_json
    from app.services.lean_assertion.combined import arrival_prompt

    prompt = arrival_prompt(atom, task_prompt, schema_snapshots=snapshots)
    reply = await model_call({"messages": [{"role": "user", "content": prompt}]}, harness_id, timeout)
    plan = parse_model_json(reply, "arrival plan")
    return normalize_assertion(plan)


async def probe_state(entry, *, steps: int = 20):
    """One shallow browser visit that returns the artifact's exported state.

    Separate from the driving run because the planner call happens before any controller exists,
    and the planner cannot name fields it has not seen.
    """
    from pathlib import Path as _Path

    from playwright.async_api import async_playwright

    from app.config import browser_launch_args
    from app.services.lean_assertion import STEPPED_CLOCK_JS
    from app.services.lean_assertion.state_pass import SNAPSHOT_JS, _serve, settle

    import asyncio

    server, url = _serve(_Path(entry).resolve())
    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
            try:
                context = await browser.new_context(viewport={"width": 1280, "height": 720})
                await context.add_init_script(STEPPED_CLOCK_JS)
                page = await context.new_page()
                await page.goto(url, wait_until="load", timeout=30000)
                await settle(page)
                await page.evaluate(f"window.__step({int(steps)})")
                return await page.evaluate(SNAPSHOT_JS)
            finally:
                try:
                    await asyncio.wait_for(browser.close(), timeout=10)
                except Exception:  # noqa: BLE001
                    pass
    finally:
        try:
            await asyncio.wait_for(asyncio.to_thread(server.shutdown), timeout=5)
        except Exception:  # noqa: BLE001
            pass
        server.server_close()


def normalize_assertion(plan: dict) -> dict:
    """Wrap a bare state expression in a function with ``S`` and ``trace`` in scope."""
    if not isinstance(plan, dict):
        return plan
    expression = plan.get("state_assert_js")
    if not isinstance(expression, str) or not expression.strip():
        return plan
    body = expression.strip()
    if re.match(r"^(function\b|\(?\s*[\w$,\s\[\]{}]*\)?\s*=>)", body):
        return plan  # already a function
    plan = dict(plan)
    plan["state_assert_js"] = ("function check(S, trace) { return (" + body + "); }")
    plan["assertion_wrapped"] = True
    return plan


__all__ = ["STATE_ROUTE_REASONS", "ARRIVAL_REASONS", "candidates", "arrival_candidates",
           "atoms_for", "merge", "normalize_assertion", "recover", "recover_arrival",
           "recovery_summary"]


# The combined channel records state and screenshots from the same run.
VISUAL_REASONS = frozenset({"needs_visual", "insufficient_evidence", "unplannable_adapter_route",
                            "unplannable_capacity", "missing_judgment",
                            "target_state_not_reached", "unmet_completion_precondition",
                            "unreachable_target", "unreached_target", "unmet_native_precondition",
                            "host_validation_rejected"})


def _contract_requires_source(contract: dict) -> bool:
    """True when EVERY valid route in the contract requires static source/code evidence."""
    source_kinds = {"source", "code"}
    common = {
        str(e.get("kind")).strip().lower()
        for e in (contract.get("evidence") or [])
        if isinstance(e, dict) and e.get("kind")
    }
    if common & source_kinds:
        return True
    routes = contract.get("evidence_any_of") or []
    return bool(routes) and all(
        bool(
            {str(e.get("kind")).strip().lower() for e in (r or []) if isinstance(e, dict) and e.get("kind")}
            & source_kinds
        )
        for r in routes
    )


def _visual_contract_atom_ids(specification) -> set[str]:
    """Atom IDs whose frozen contract asks for visual evidence without unsolvable geometry/audio."""
    visual_kinds = {"image", "video", "hud"}
    unsupported_kinds = {"geometry", "audio"}
    wanted: set[str] = set()
    for parent in (specification or {}).get("detailed_rubrics", {}).get("rubrics", []):
        for atom in parent.get("atoms") or []:
            contract = atom.get("contract") or {}
            # Skip atoms whose every valid route requires static source/code evidence: the visual
            # recovery agent cannot verify source claims and would otherwise waste 14 browser turns
            # + dual VLM calls only to discard PASS as `unverified_source_half`.
            if _contract_requires_source(contract):
                continue
            common = {e.get("kind") for e in (contract.get("evidence") or []) if isinstance(e, dict)}
            if common & unsupported_kinds:
                continue
            routes = [
                {e.get("kind") for e in (route or []) if isinstance(e, dict)}
                for route in (contract.get("evidence_any_of") or [])
            ]
            if routes:
                feasible = any(
                    bool((common | alt) & visual_kinds) and not ((common | alt) & unsupported_kinds)
                    for alt in routes
                )
                if feasible:
                    wanted.add(atom["id"])
            elif common & visual_kinds:
                wanted.add(atom["id"])
    return wanted


def visual_candidates(results, *, reasons=VISUAL_REASONS, allow_blocked_adapter: bool = False,
                      specification=None, exclude_atoms=None, allow_multi_case: bool = False):
    """Atom cases whose evidence demand includes a rendered frame."""
    mergeable_atoms = None if allow_multi_case else _mergeable_atom_ids(
        results, allow_blocked_adapter=allow_blocked_adapter
    )
    mergeable_cases = _mergeable_case_keys(
        results, allow_blocked_adapter=allow_blocked_adapter
    ) if allow_multi_case else None
    # Check whether the contract actually asks for visual evidence (skip pure state/source/geometry).
    # If the atom explicitly carries ``unknown_reason == "needs_visual"``, keep it eligible even
    # when a minimal fixture omits an explicit visual evidence entry.
    visual_ids = _visual_contract_atom_ids(specification) if specification is not None else None
    excluded = set(exclude_atoms or ())
    out, seen = [], set()
    for row in results:
        for part in row.get("diagnostics") or []:
            atom_id, case_id = part.get("atom_id"), part.get("case_id")
            if atom_id is None or _is_excluded_case(excluded, atom_id, case_id):
                continue
            if allow_multi_case:
                if (atom_id, case_id) not in mergeable_cases:
                    continue
            elif atom_id not in mergeable_atoms:
                continue
            reason_head = _reason_head(part)
            if visual_ids is not None and atom_id not in visual_ids and reason_head != "needs_visual":
                continue
            if (atom_id, case_id) in seen:
                continue
            blocked_ok = _is_recoverable_blocked_adapter(part, allow_blocked_adapter=allow_blocked_adapter)
            if reason_head and reason_head not in reasons and not blocked_ok:
                continue
            out.append((row["criterion_id"], atom_id, case_id, part))
            seen.add((atom_id, case_id))
    return out



EMPTY_PLAN_REMINDER = (
    "\n\n=== YOUR PREVIOUS ANSWER NAMED NOTHING TO CHECK ===\n"
    "A plan whose shot_checks and state_assert_js are both empty decides nothing. Answer again "
    "with at least one concrete shot_check (what the frame must show) or a state_assert_js "
    "predicate over the exported fields. If neither is possible, set feasible=false and say why."
)

async def recover_visual(*, results, specification, criteria, source, entry, task_prompt,
                         model_call, harness_id, timeout=600, shot_root=None,
                         max_atoms=None, reasons=VISUAL_REASONS,
                         judge_harness_id=None, independent_repeats=2,
                         arbitration_repeats=0, allow_blocked_adapter: bool = False,
                         exclude_atoms=None):
    """Drive once per atom, capture the screenshot it names, and judge state + frame together.

    Discipline, unchanged from the other two channels:
      * a missing screenshot is ``capture_failed`` and decides nothing;
      * an "unknown" VLM answer decides nothing, and is never outvoted by a good state half;
      * a crash leaves the judgment untouched and is reported.
    """
    import tempfile
    from pathlib import Path

    from app.services.lean_assertion.combined import (combined_prompt, run_combined,
                                                     shot_prompt, verdict_from_shots)
    from app.services.lean_assertion.visual import verdict_from_answer

    todo = visual_candidates(results, reasons=reasons, allow_blocked_adapter=allow_blocked_adapter,
                             specification=specification, exclude_atoms=exclude_atoms)
    if max_atoms is not None:
        todo = todo[:max_atoms]
    if not todo:
        return results, {**recovery_summary(results, results, {}), "visual_attempted": 0}
    atoms = atoms_for(specification, [atom_id for _, atom_id, _, _ in todo])
    by_id = {atom["atom_id"]: atom for atom in atoms}
    shot_root = Path(shot_root) if shot_root else Path(tempfile.mkdtemp(prefix="lean-visual-"))
    # Share one visit to discover the exported fields for this batch.
    fields, probe_report = None, None
    try:
        snapshot = await probe_state(Path(source) / entry)
        if isinstance(snapshot, dict) and snapshot:
            fields = sorted(str(key) for key in snapshot)
    except Exception as error:  # noqa: BLE001 - a failed probe only costs field names
        probe_report = {"atom_id": None, "status": "PROBE_FAILED",
                        "error": f"{type(error).__name__}: {error}"[:300]}
    decided, reports = {}, ([probe_report] if probe_report else [])
    for criterion_id, atom_id, case_id, part in todo:
        atom = by_id[atom_id]
        try:
            prompt = combined_prompt(atom, task_prompt, fields=fields)
            reply = await model_call({"messages": [{"role": "user", "content": prompt}]},
                                     harness_id, timeout)
            plan = reply if isinstance(reply, dict) else _json_loads(reply, "visual plan")
        except Exception as error:  # noqa: BLE001
            status, detail = _plan_failure(error)
            reports.append({"atom_id": atom_id, "status": status, "error": detail})
            continue
        if plan.get("feasible") is False:
            reports.append({"atom_id": atom_id, "status": "NOT_FEASIBLE",
                            "reason": plan.get("infeasible_reason")})
            continue
        if not (plan.get("shot_checks") or plan.get("state_assert_js")):
            # Retry once when the plan contains no checks.
            try:
                reply = await model_call(
                    {"messages": [{"role": "user",
                                   "content": prompt + EMPTY_PLAN_REMINDER}]},
                    harness_id, timeout)
                retried = reply if isinstance(reply, dict) else _json_loads(reply, "visual plan")
            except Exception as error:  # noqa: BLE001
                status, detail = _plan_failure(error)
                reports.append({"atom_id": atom_id, "status": status, "error": detail})
                continue
            if retried.get("feasible") is False:
                reports.append({"atom_id": atom_id, "status": "NOT_FEASIBLE",
                                "reason": retried.get("infeasible_reason")})
                continue
            if retried.get("shot_checks") or retried.get("state_assert_js"):
                plan = retried
                reports.append({"atom_id": atom_id, "status": "PLAN_RETRIED",
                                "reason": "the first plan named nothing to check"})
            else:
                reports.append({"atom_id": atom_id, "status": "NO_ASSERTION",
                                "reason": "the plan neither screenshots nor asserts"})
                continue
        try:
            record = await run_combined(entry=Path(source) / entry, plan=plan,
                                        shot_dir=shot_root / atom_id.replace("/", "_"),
                                        image_format="png")
        except Exception as error:  # noqa: BLE001
            reports.append({"atom_id": atom_id, "status": "RUN_ERROR",
                            "error": f"{type(error).__name__}: {error}"[:400]})
            continue
        if record.get("capture_failed"):
            reports.append({"atom_id": atom_id, "status": "CAPTURE_FAILED",
                            "failures": record["capture_failed"][:3]})
            continue
        # Two independent VLM judgments per planned screenshot; disagreement downgrades to UNKNOWN.
        answers = {}
        dual_slots = {}
        for spec in plan.get("shot_checks") or []:
            label = spec.get("shot")
            image = (record.get("shots") or {}).get(label)
            if not image:
                answers[label] = None
                continue
            from app.services.lean_assertion.visual import dual_judge_visual
            judged = await dual_judge_visual(
                model_call=model_call,
                harness_id=judge_harness_id or harness_id,
                timeout=timeout,
                images=[image],
                check=spec.get("check") or "",
                parent_text=atom.get("parent_text") or "",
                expect=atom.get("expect") or "",
                atom_says_present=spec.get("present", True),
                repeats=independent_repeats,
                arbitration_repeats=arbitration_repeats,
            )
            dual_slots[label] = judged["slots"]
            if judged["status"] in {"PASS", "FAIL"}:
                want_yes = (judged["status"] == "PASS") == bool(spec.get("present", True))
                answers[label] = {
                    "answer": "yes" if want_yes else "no",
                    "what_is_visible": judged["reasoning"],
                    "confidence": (judged["slots"][0].get("confidence") if judged["slots"] else "medium"),
                }
            else:
                answers[label] = {
                    "answer": "unknown",
                    "missing": judged["reasoning"],
                    "unknown_reason": judged.get("unknown_reason"),
                }
        verdict = verdict_from_shots(plan, record, answers)
        reports.append({"atom_id": atom_id, "status": verdict["status"],
                        "reasoning": str(verdict.get("reasoning"))[:300],
                        "dual_judge_slots": dual_slots})
        if verdict["status"] in {"PASS", "FAIL"}:
            from app.services.lean_assertion.agent_loop import route_index_for
            has_shots = bool(verdict.get("shots"))
            has_state = verdict.get("state_half") is not None
            refs = []
            observed_ledger_kinds = set()
            if has_shots:
                refs.append({"scenario_id": "lean_visual", "kind": "image", "record": "combined-log"})
                observed_ledger_kinds.add("screenshot")
            if has_state:
                refs.append({"scenario_id": "lean_visual", "kind": "state", "record": "combined-log"})
                observed_ledger_kinds.add("read")
            if not refs:
                continue
            decided[atom_id] = {
                "evidence_route": route_index_for(atom, observed_ledger_kinds),
                "id": f"{atom_id}/visual", "scenario_id": "lean_visual",
                "criterion_id": criterion_id, "atom_id": atom_id, "case_id": "visual",
                "case_text": atom.get("check"), "status": verdict["status"],
                "reasoning": str(verdict.get("reasoning"))[:1000],
                "judgment_completed": True, "unknown_reason": None,
                "evidence_refs": refs,
                "evaluator_route": "lean_state_assertion",
                "visual": {"shots": sorted((record.get("shots") or {})),
                           "state_half": verdict.get("state_half"),
                           "independent_judgments": independent_repeats,
                           "judge_harness": judge_harness_id or harness_id,
                           "dual_judge_slots": dual_slots},
            }
    merged, _ = merge(results, decided, criteria=criteria, specification=specification,
                      allow_blocked_adapter=allow_blocked_adapter)
    summary = {**recovery_summary(results, merged, decided),
               "visual_attempted": len(todo), "visual_reports": reports}
    return merged, summary


def _json_loads(reply, what):
    from app.services.lean_assertion import parse_model_json

    if isinstance(reply, str) and not reply.strip():
        raise ValueError(f"the {what} call returned an empty reply; a truncated output budget "
                         f"(reasoning_tokens == max_tokens) is the usual cause")
    return parse_model_json(reply, what)


__all__ = [name for name in __all__ if name not in ("__all__",)] + ["VISUAL_REASONS",
                                                                   "visual_candidates",
                                                                   "recover_visual"]

# The visual agent chooses capture moments as it observes the game.
def _cited_screenshot_paths(ledger: dict, cites: list) -> list[str]:
    """Return existing screenshot paths from the host ledger referenced by ``cites``."""
    from pathlib import Path as _Path

    wanted = {str(c.get("id") if isinstance(c, dict) else c) for c in (cites or [])}
    paths: list[str] = []
    for entry in (ledger or {}).get("entries") or []:
        if entry.get("kind") != "screenshot" or str(entry.get("id")) not in wanted:
            continue
        payload = entry.get("payload")
        raw = payload.get("path") if isinstance(payload, dict) else payload
        if raw and _Path(str(raw)).is_file():
            paths.append(str(raw))
    return paths


def _contract_requires_state(contract: dict) -> bool:
    kinds = {e.get("kind") for e in (contract.get("evidence") or []) if isinstance(e, dict)}
    if "state" in kinds:
        return True
    routes = contract.get("evidence_any_of") or []
    return bool(routes) and all(
        "state" in {e.get("kind") for e in (route or []) if isinstance(e, dict)}
        for route in routes
    )


async def _run_atoms_bounded(items, worker, *, concurrency: int = 1):
    """Run per-atom coroutines with bounded concurrency while preserving input order.

    Modeled after GameGen-Verifier's isolated parallel keypoint workers: each atom owns its own
    shot directory and browser context, so bounded parallelism cuts wall time without cross-talk.
    """
    import asyncio
    limit = max(1, int(concurrency or 1))
    if limit == 1 or len(items) <= 1:
        return [await worker(item) for item in items]
    sem = asyncio.Semaphore(limit)

    async def _guarded(item):
        async with sem:
            return await worker(item)

    return list(await asyncio.gather(*(_guarded(item) for item in items)))


def _contract_always_requires_visual(contract: dict) -> bool:
    """True when EVERY valid route in the contract requires visual evidence (no non-visual alternative)."""
    visual_kinds = {"image", "video", "hud"}
    common = {str(e.get("kind")).strip().lower() for e in (contract.get("evidence") or [])
              if isinstance(e, dict) and e.get("kind")}
    if common & visual_kinds:
        return True
    routes = contract.get("evidence_any_of") or []
    return bool(routes) and all(
        bool({str(e.get("kind")).strip().lower() for e in (r or []) if isinstance(e, dict) and e.get("kind")} & visual_kinds)
        for r in routes
    )


async def recover_visual_agent(*, results, specification, criteria, source, entry, task_prompt,
                               model_call, harness_id, timeout=600, shot_root=None,
                               max_atoms=None, turns=14, max_wall_seconds=300,
                               reasons=VISUAL_REASONS, judge_harness_id=None,
                               independent_repeats=2, arbitration_repeats=0,
                               concurrency=1, allow_blocked_adapter: bool = False,
                               exclude_atoms=None, browser_pool=None,
                               allow_multi_case: bool = True):
    """Recover UNKNOWN visual atoms with an observing agent plus independent dual visual judgment.

    The observing agent only explores and captures frozen screenshots into the host ledger.
    Visual PASS/FAIL requires ``independent_repeats`` (default 2) independent judgments over the
    cited frozen screenshots to agree; any disagreement stays UNKNOWN (unless optional 3rd-slot
    arbitration reaches a high-confidence 2/3 majority).
    """
    import os as _os
    import tempfile
    from pathlib import Path as _Path

    from app.services.lean_assertion.agent_loop import LeanBrowserPool, run_agent
    from app.services.lean_assertion.visual import dual_judge_visual

    todo = visual_candidates(results, reasons=reasons, allow_blocked_adapter=allow_blocked_adapter,
                             specification=specification, exclude_atoms=exclude_atoms,
                             allow_multi_case=allow_multi_case)
    if max_atoms is not None:
        todo = todo[:max_atoms]
    if not todo:
        return results, {**recovery_summary(results, results, {}), "visual_agent_attempted": 0}
    atoms = atoms_for(specification, [atom_id for _, atom_id, _, _ in todo])
    by_id = {atom["atom_id"]: atom for atom in atoms}
    shot_root = _Path(shot_root) if shot_root else _Path(tempfile.mkdtemp(prefix="lean-visual-agent-"))
    use_pool = _os.environ.get("ARENA_LEAN_SHARED_BROWSER_POOL", "true").strip().lower() not in {
        "0", "false", "no", "off",
    }
    owns_pool = browser_pool is None and use_pool
    shared_pool = browser_pool if browser_pool is not None else (
        LeanBrowserPool(_Path(source) / entry) if use_pool else None
    )

    async def _one(item):
        criterion_id, atom_id, case_id, part = item
        atom = by_id[atom_id]
        contract = atom.get("contract") or {}
        case_check = _with_case_text(atom.get("check") or "", case_id, part.get("case_text"))
        target = (contract.get("expected") or atom.get("expect") or "")[:400]
        atom_for_case = {
            "atom_id": atom_id,
            "check": case_check,
            "expect": contract.get("expected") or "",
            "input_or_trigger": contract.get("input_or_trigger") or "",
            "contract": contract,
        }
        try:
            outcome = await run_agent(
                entry=_Path(source) / entry,
                atom=atom_for_case,
                target=target, model_call=model_call, harness_id=harness_id, timeout=timeout,
                shot_dir=_case_shot_dir(shot_root, atom_id, case_id),
                budget={"max_turns": turns, "max_frames": 3000, "max_screenshots": 6,
                        "max_wall_seconds": max_wall_seconds},
                skip_submission_audit=True,
                browser_pool=shared_pool,
                audit_harness_id=judge_harness_id or harness_id)
        except Exception as error:  # noqa: BLE001 - one atom must not stop the pass
            return None, {"atom_id": atom_id, "case_id": case_id, "status": "RUN_ERROR",
                          "error": f"{type(error).__name__}: {error}"[:400]}
        from app.services.lean_assertion.agent_loop import route_index_for, trigger_is_required
        cites = outcome.get("cites") or []
        ledger_dict = outcome.get("ledger") or {}
        cited_shots = _cited_screenshot_paths(ledger_dict, cites)
        dual = None
        final_status = "UNKNOWN"
        final_reasoning = outcome["claim"][:1000]
        final_reason = outcome.get("unsubstantiated_because")
        explorer_ok = outcome.get("explorer_completed", True) and not outcome.get("error")
        trigger_boot_blocked = (
            trigger_is_required(atom_for_case)
            and (outcome.get("cited_only_boot") is True or outcome.get("input_performed") is False)
        )
        # Build objective host-recorded action/state timeline for dual_judge_visual, and
        # never send unreached-precondition screenshots when the explorer itself returned UNKNOWN.
        _ledger_entries = ledger_dict.get("entries") if isinstance(ledger_dict, dict) else (ledger_dict if isinstance(ledger_dict, list) else [])
        _action_lines: list[str] = []
        for _le in _ledger_entries:
            if not isinstance(_le, dict):
                continue
            _k = _le.get("kind")
            _f = _le.get("frame")
            _p = _le.get("payload")
            if _k == "action" and isinstance(_p, dict):
                _action_lines.append(f"frame {_f}: action {json.dumps(_p, ensure_ascii=False)[:140]}")
            elif _k == "read" and isinstance(_p, dict):
                _snap = {rk: rv for rk, rv in _p.items() if rk in {"phase", "mode", "mission", "relayActive", "ringsVisible", "clock", "day", "paused", "ceremonyActive"}}
                if _snap:
                    _action_lines.append(f"frame {_f}: state {json.dumps(_snap, ensure_ascii=False)[:160]}")
            elif _k == "screenshot" and isinstance(_p, dict):
                _sp = _p.get("path") or ""
                if _sp in cited_shots:
                    _action_lines.append(f"frame {_f}: screenshot {_Path(_sp).name}")
        _action_log = "\n".join(_action_lines[-12:])
        if trigger_boot_blocked:
            final_reason = "boot_frame_cannot_evidence_triggered_atom"
        elif not explorer_ok:
            final_reason = final_reason or "explorer_did_not_complete"
        elif outcome["substantiated"] and cited_shots and str(outcome.get("status") or "").upper() != "UNKNOWN":
            dual = await dual_judge_visual(
                model_call=model_call,
                harness_id=judge_harness_id or harness_id,
                timeout=timeout,
                images=cited_shots,
                check=case_check,
                parent_text=atom.get("parent_text") or "",
                expect=contract.get("expected") or atom.get("expect") or "",
                repeats=independent_repeats,
                arbitration_repeats=arbitration_repeats,
                action_log=_action_log,
            )
            cited_kinds = {k for cid in cites if (k := _LedgerView(ledger_dict).kind_of(cid))}
            if "assert_verified" in cited_kinds:
                cited_kinds.add("read")
            selected_route_idx = route_index_for(atom_for_case, cited_kinds or {"screenshot"})
            common_kinds = {
                str(e.get("kind")).strip().lower()
                for e in (contract.get("evidence") or [])
                if isinstance(e, dict) and e.get("kind")
            }
            alt_routes = [
                {str(e.get("kind")).strip().lower() for e in (r or []) if isinstance(e, dict) and e.get("kind")}
                for r in (contract.get("evidence_any_of") or [])
            ]
            if selected_route_idx is not None and 0 <= selected_route_idx < len(alt_routes):
                selected_kinds = common_kinds | alt_routes[selected_route_idx]
                requires_state = "state" in selected_kinds
                requires_source = bool(selected_kinds & {"source", "code"})
                missing_branch_req = False
            else:
                requires_state = _contract_requires_state(contract)
                requires_source = _contract_requires_source(contract)
                # If alternatives exist and EVERY branch needs state or source (no pure-visual route),
                # never allow falling into the pure-visual branch with an unmatched route.
                missing_branch_req = bool(alt_routes) and all(
                    bool((common_kinds | alt) & {"state", "source", "code"}) for alt in alt_routes
                )
            if dual["agreed"] and dual["status"] in {"PASS", "FAIL"}:
                if requires_state:
                    if not outcome.get("mechanized"):
                        # Visual FAIL alone falsifies a conjunctive state+image requirement ONLY
                        # when visual is mandatory across every route (never when a non-visual
                        # alternative route exists); PASS always demands mechanized state.
                        if dual["status"] == "FAIL" and _contract_always_requires_visual(contract):
                            final_status = "FAIL"
                            final_reasoning = dual["reasoning"][:1000]
                            final_reason = None
                        else:
                            final_reason = "unmechanized_state_half"
                    else:
                        state_status = outcome.get("state_status") or outcome["status"]
                        if state_status in {"PASS", "FAIL"}:
                            if state_status == "PASS" and dual["status"] == "PASS":
                                if requires_source:
                                    final_reason = "unverified_source_half"
                                else:
                                    final_status = "PASS"
                                    final_reasoning = dual["reasoning"][:1000]
                                    final_reason = None
                            else:
                                final_status = "FAIL"
                                final_reasoning = (
                                    f"[state={state_status}, visual={dual['status']}] "
                                    f"state: {outcome.get('claim', '')[:400]} | visual: {dual['reasoning'][:500]}"
                                )[:1000]
                                final_reason = None
                        else:
                            final_reason = "repeat_disagreement"
                elif missing_branch_req:
                    if dual["status"] == "FAIL" and _contract_always_requires_visual(contract):
                        final_status = "FAIL"
                        final_reasoning = dual["reasoning"][:1000]
                        final_reason = None
                    else:
                        final_reason = "unmechanized_state_or_source_half"
                else:
                    if dual["status"] == "PASS" and requires_source:
                        final_reason = "unverified_source_half"
                    elif dual["status"] == "FAIL" and not _contract_always_requires_visual(contract):
                        final_reason = "visual_fail_with_non_visual_alternative"
                    else:
                        final_status = dual["status"]
                        final_reasoning = dual["reasoning"][:1000]
                        final_reason = None
            else:
                final_reason = dual.get("unknown_reason") or "repeat_disagreement"
        report = {"atom_id": atom_id, "case_id": case_id, "status": final_status,
                  "agent_status": outcome["status"],
                  "substantiated": outcome["substantiated"],
                  "turns": outcome["turns"],
                  "wall_budget_exceeded": bool(outcome.get("wall_budget_exceeded")),
                  "dual_judge_agreed": bool(dual and dual.get("agreed")),
                  "dual_judge_slots": (dual or {}).get("slots", []),
                  "reason": final_reason,
                  "claim": final_reasoning[:200]}
        decided_row = None
        if final_status in {"PASS", "FAIL"}:
            from app.services.lean_assertion.agent_loop import route_index_for
            cited_kinds = {k for cid in cites if (k := _LedgerView(outcome.get("ledger") or {}).kind_of(cid))}
            if "assert_verified" in cited_kinds:
                cited_kinds.add("read")
            refs = [{"scenario_id": "lean_visual_agent", "kind": "image", "record": "combined-log"}]
            if "read" in cited_kinds:
                refs.append({"scenario_id": "lean_visual_agent", "kind": "state", "record": "combined-log"})
            used_hook = bool(outcome.get("used_hook") or outcome.get("injected"))
            decided_row = ((atom_id, case_id), {
                "evidence_route": route_index_for(atom, cited_kinds or {"screenshot"}),
                "id": part.get("id") or f"{atom_id}/{case_id or 'visual-agent'}",
                "scenario_id": "lean_visual_agent",
                "criterion_id": criterion_id, "atom_id": atom_id,
                "case_id": case_id or "visual-agent",
                "case_text": part.get("case_text") or atom.get("check"), "status": final_status,
                "reasoning": final_reasoning,
                "judgment_completed": True, "unknown_reason": None,
                "evidence_refs": refs,
                "evaluator_route": "lean_state_assertion",
                **({"injected": True} if used_hook else {}),
                "agent": {"turns": outcome["turns"], "cites": cites,
                          "explorer_harness": harness_id,
                          "judge_harness": judge_harness_id or harness_id,
                          "independent_judgments": independent_repeats,
                          "dual_judge_slots": (dual or {}).get("slots", []),
                          "used_hook": used_hook,
                          "ledger": len((outcome.get("ledger") or {}).get("entries") or [])},
            })
        return decided_row, report

    try:
        pairs = await _run_atoms_bounded(todo, _one, concurrency=concurrency)
    finally:
        if owns_pool and shared_pool is not None:
            await shared_pool.aclose()
    decided = {k: v for row, _ in pairs if row is not None for k, v in (row,)}
    reports = [rep for _, rep in pairs]
    merged, _ = merge(results, decided, criteria=criteria, specification=specification,
                      allow_blocked_adapter=allow_blocked_adapter)
    summary = {**recovery_summary(results, merged, decided),
               "visual_agent_attempted": len(todo), "visual_agent_reports": reports}
    return merged, summary


__all__ = [name for name in __all__ if name != "__all__"] + ["recover_visual_agent"]

# The host evaluates the state agent's predicate to determine the verdict.
STATE_AGENT_REASONS = frozenset({
    "unplannable_adapter_route", "unplannable_capacity", "insufficient_evidence",
    "state_field_missing", "unclear", "precondition_unreachable",
    "target_state_not_reached", "unmet_completion_precondition", "unclassified",
    "unreachable_target", "unreached_target", "unmet_native_precondition",
    "host_validation_rejected", "missing_judgment",
})


def state_agent_candidates(specification, results, *, reasons=STATE_AGENT_REASONS,
                           allow_blocked_adapter: bool = False, exclude_atoms=None,
                           allow_multi_case: bool = False):
    """UNKNOWN atom cases whose contract asks for exported state and nothing a read cannot give."""
    wanted = {}
    for parent in specification["detailed_rubrics"]["rubrics"]:
        for atom in parent.get("atoms") or []:
            contract = atom.get("contract") or {}
            kinds = {e.get("kind") for e in (contract.get("evidence") or [])
                     if isinstance(e, dict) and e.get("kind")}
            routes = contract.get("evidence_any_of") or []
            per_route = [{e.get("kind") for e in (r or []) if isinstance(e, dict) and e.get("kind")}
                         for r in routes]
            # Apply the channel's state-only requirement before running the agent.
            from app.services.lean_assertion.agent_loop import _is_state_only
            if not _is_state_only({"contract": contract}, None):
                continue
            from app.services.lean_assertion import atom_text
            wanted[atom["id"]] = {"atom_id": atom["id"],
                                  "parent_id": parent["criterion_id"],
                                  "check": atom_text(atom),
                                  "expect": contract.get("expected") or "",
                                  "input_or_trigger": contract.get("input_or_trigger") or "",
                                  "contract": contract,
                                  "parent_text": (parent.get("original_text") or "")[:600]}
    mergeable_atoms = None if allow_multi_case else _mergeable_atom_ids(
        results, allow_blocked_adapter=allow_blocked_adapter
    )
    mergeable_cases = _mergeable_case_keys(
        results, allow_blocked_adapter=allow_blocked_adapter
    ) if allow_multi_case else None
    excluded = set(exclude_atoms or ())
    out, seen = [], set()
    for row in results:
        for part in row.get("diagnostics") or []:
            atom_id, case_id = part.get("atom_id"), part.get("case_id")
            if atom_id is None or atom_id not in wanted or _is_excluded_case(excluded, atom_id, case_id):
                continue
            if allow_multi_case:
                if (atom_id, case_id) not in mergeable_cases:
                    continue
            elif atom_id not in mergeable_atoms:
                continue
            if (atom_id, case_id) in seen:
                continue
            reason_head = _reason_head(part)
            blocked_ok = _is_recoverable_blocked_adapter(part, allow_blocked_adapter=allow_blocked_adapter)
            if reason_head and reason_head not in reasons and not blocked_ok:
                continue
            seen.add((atom_id, case_id))
            out.append((row["criterion_id"], atom_id, case_id, part, wanted[atom_id]))
    return out


async def recover_state_agent(*, results, specification, criteria, source, entry, task_prompt,
                              model_call, harness_id, timeout=600, shot_root=None,
                              max_atoms=None, turns=14, max_wall_seconds=300,
                              reasons=STATE_AGENT_REASONS, concurrency=1,
                              allow_blocked_adapter: bool = False, browser_pool=None,
                              judge_harness_id: str | None = None,
                              exclude_atoms=None, allow_multi_case: bool = True):
    """Decide state atoms with a host-evaluated predicate, refusing an unmechanized verdict."""
    import os as _os
    import tempfile
    from pathlib import Path as _Path

    from app.services.lean_assertion.agent_loop import LeanBrowserPool, run_agent

    todo = state_agent_candidates(specification, results, reasons=reasons,
                                  allow_blocked_adapter=allow_blocked_adapter,
                                  exclude_atoms=exclude_atoms,
                                  allow_multi_case=allow_multi_case)
    if max_atoms is not None:
        todo = todo[:max_atoms]
    if not todo:
        return results, {**recovery_summary(results, results, {}), "state_agent_attempted": 0}
    shot_root = _Path(shot_root) if shot_root else _Path(tempfile.mkdtemp(prefix="lean-state-agent-"))
    use_pool = _os.environ.get("ARENA_LEAN_SHARED_BROWSER_POOL", "true").strip().lower() not in {
        "0", "false", "no", "off",
    }
    owns_pool = browser_pool is None and use_pool
    shared_pool = browser_pool if browser_pool is not None else (
        LeanBrowserPool(_Path(source) / entry) if use_pool else None
    )

    async def _one(item):
        criterion_id, atom_id, case_id, part, atom = item
        contract = atom.get("contract") or {}
        case_check = _with_case_text(atom.get("check") or "", case_id, part.get("case_text"))
        try:
            outcome = await run_agent(
                entry=_Path(source) / entry,
                atom={"atom_id": atom_id, "check": case_check,
                      "expect": atom.get("expect") or "",
                      "input_or_trigger": atom.get("input_or_trigger") or "",
                      "contract": contract},
                target="", model_call=model_call, harness_id=harness_id, timeout=timeout,
                shot_dir=_case_shot_dir(shot_root, atom_id, case_id),
                budget={"max_turns": turns, "max_frames": 3000, "max_screenshots": 4,
                        "max_wall_seconds": max_wall_seconds},
                browser_pool=shared_pool,
                audit_harness_id=judge_harness_id or harness_id)
        except Exception as error:  # noqa: BLE001 - one atom must not stop the pass
            return None, {"atom_id": atom_id, "case_id": case_id, "status": "RUN_ERROR",
                          "error": f"{type(error).__name__}: {error}"[:400]}
        mechanized = bool(outcome.get("mechanized"))
        report = {"atom_id": atom_id, "case_id": case_id, "status": outcome["status"],
                  "substantiated": outcome["substantiated"], "mechanized": mechanized,
                  "turns": outcome["turns"],
                  "reason": outcome.get("unsubstantiated_because"),
                  "predicate_status": (outcome.get("predicate") or {}).get("status"),
                  "predicate_reason": (outcome.get("predicate") or {}).get("unknown_reason"),
                  "claim": outcome["claim"][:200]}
        decided_row = None
        if outcome["status"] in {"PASS", "FAIL"} and outcome["substantiated"] and mechanized:
            from app.services.lean_assertion.agent_loop import route_index_for
            predicate = outcome.get("predicate") or {}
            used_hook = bool(outcome.get("used_hook") or outcome.get("injected"))
            decided_row = ((atom_id, case_id), {
                "evidence_route": route_index_for(atom, {"read"}),
                "id": part.get("id") or f"{atom_id}/{case_id or 'state-agent'}",
                "scenario_id": "lean_state_agent",
                "criterion_id": criterion_id, "atom_id": atom_id,
                "case_id": case_id or "state-agent",
                "case_text": part.get("case_text") or atom.get("check"), "status": outcome["status"],
                "reasoning": (str(predicate.get("predicate") or "")[:300] + " -> "
                              + str((predicate.get("evaluated") or {}).get("raw"))[:200]),
                "judgment_completed": True, "unknown_reason": None,
                "evidence_refs": [{"scenario_id": "lean_state_agent", "kind": "state",
                                   "record": "lean-assertion-trace"}],
                "evaluator_route": "lean_state_assertion",
                **({"injected": True} if used_hook else {}),
                "agent": {"turns": outcome["turns"], "cites": outcome["cites"],
                          "used_hook": used_hook,
                          "ledger": len((outcome.get("ledger") or {}).get("entries") or []),
                          "predicate": predicate},
            })
        return decided_row, report

    try:
        pairs = await _run_atoms_bounded(todo, _one, concurrency=concurrency)
    finally:
        if owns_pool and shared_pool is not None:
            await shared_pool.aclose()
    decided = {k: v for row, _ in pairs if row is not None for k, v in (row,)}
    reports = [rep for _, rep in pairs]
    merged, _ = merge(results, decided, criteria=criteria, specification=specification,
                      allow_blocked_adapter=allow_blocked_adapter)
    summary = {**recovery_summary(results, merged, decided),
               "state_agent_attempted": len(todo), "state_agent_reports": reports}
    return merged, summary


__all__ = [name for name in __all__ if name != "__all__"] + ["recover_state_agent",
                                                             "state_agent_candidates",
                                                             "STATE_AGENT_REASONS"]

# F3 checks require only rendered frames.
F3_REASONS = frozenset({"needs_visual", "insufficient_evidence", "capture_failed",
                        "screenshot_of_required_state_missing", "unclear",
                        "unplannable_adapter_route", "unplannable_capacity",
                        "missing_judgment", "host_validation_rejected"})


def f3_candidates(specification, results, *, reasons=F3_REASONS, allow_blocked_adapter: bool = False,
                  exclude_atoms=None, allow_multi_case: bool = False):
    """UNKNOWN atom cases whose frozen contract can be fully satisfied by rendered frames alone."""
    pure_visual_kinds = {"image", "video", "hud"}
    wanted = {}
    for parent in specification["detailed_rubrics"]["rubrics"]:
        for atom in parent.get("atoms") or []:
            contract = atom.get("contract") or {}
            common = {e.get("kind") for e in (contract.get("evidence") or []) if isinstance(e, dict) and e.get("kind")}
            routes = [
                {e.get("kind") for e in (route or []) if isinstance(e, dict) and e.get("kind")}
                for route in (contract.get("evidence_any_of") or [])
            ]
            if common <= pure_visual_kinds:
                has_pure_visual_route = (
                    (bool(common & pure_visual_kinds) and not routes)
                    or (bool(routes) and any(
                        bool((common | alt) & pure_visual_kinds) and (common | alt) <= pure_visual_kinds
                        for alt in routes
                    ))
                )
            else:
                has_pure_visual_route = False
            if has_pure_visual_route:
                # A frozen v5 atom has no `check`: the same information lives in the contract.
                from app.services.lean_assertion import atom_text
                wanted[atom["id"]] = {"atom_id": atom["id"],
                                      "parent_id": parent["criterion_id"],
                                      "check": atom_text(atom),
                                      "expect": contract.get("expected") or "",
                                      "input_or_trigger": contract.get("input_or_trigger") or "",
                                      "contract": contract,
                                      "parent_text": (parent.get("original_text") or "")[:600]}
    mergeable_atoms = None if allow_multi_case else _mergeable_atom_ids(
        results, allow_blocked_adapter=allow_blocked_adapter
    )
    mergeable_cases = _mergeable_case_keys(
        results, allow_blocked_adapter=allow_blocked_adapter
    ) if allow_multi_case else None
    excluded = set(exclude_atoms or ())
    out, seen = [], set()
    for row in results:
        for part in row.get("diagnostics") or []:
            atom_id, case_id = part.get("atom_id"), part.get("case_id")
            if atom_id is None or atom_id not in wanted or _is_excluded_case(excluded, atom_id, case_id):
                continue
            if allow_multi_case:
                if (atom_id, case_id) not in mergeable_cases:
                    continue
            elif atom_id not in mergeable_atoms:
                continue
            if (atom_id, case_id) in seen:
                continue
            reason_head = _reason_head(part)
            blocked_ok = _is_recoverable_blocked_adapter(part, allow_blocked_adapter=allow_blocked_adapter)
            if reason_head and reason_head not in reasons and not blocked_ok:
                continue
            seen.add((atom_id, case_id))
            out.append((row["criterion_id"], atom_id, case_id, part, wanted[atom_id]))
    return out


async def recover_f3(*, results, specification, criteria, source, entry, task_prompt,
                     model_call, harness_id, timeout=600, shot_root=None, max_atoms=None,
                     turns=12, max_wall_seconds=300, reasons=F3_REASONS,
                     judge_harness_id=None, independent_repeats=2, arbitration_repeats=0,
                     concurrency=1, allow_blocked_adapter: bool = False, browser_pool=None,
                     exclude_atoms=None, allow_multi_case: bool = True):
    """Capture a frame that answers a purely visual atom, then dual-judge it independently.

    The agent only drives the browser and captures frozen PNGs into the host ledger; its own
    PASS/FAIL opinion never enters scoring. Two independent judgments over the cited frozen
    screenshot(s) must agree to publish PASS or FAIL; any split stays UNKNOWN (unless optional
    3rd-slot arbitration reaches a high-confidence 2/3 majority).
    """
    import os as _os
    import tempfile
    from pathlib import Path as _Path

    from app.services.lean_assertion.agent_loop import LeanBrowserPool, run_agent
    from app.services.lean_assertion.visual import dual_judge_visual

    todo = f3_candidates(specification, results, reasons=reasons,
                         allow_blocked_adapter=allow_blocked_adapter,
                         exclude_atoms=exclude_atoms,
                         allow_multi_case=allow_multi_case)
    if max_atoms is not None:
        todo = todo[:max_atoms]
    if not todo:
        return results, {**recovery_summary(results, results, {}), "f3_attempted": 0}
    shot_root = _Path(shot_root) if shot_root else _Path(tempfile.mkdtemp(prefix="lean-f3-"))
    use_pool = _os.environ.get("ARENA_LEAN_SHARED_BROWSER_POOL", "true").strip().lower() not in {
        "0", "false", "no", "off",
    }
    owns_pool = browser_pool is None and use_pool
    shared_pool = browser_pool if browser_pool is not None else (
        LeanBrowserPool(_Path(source) / entry) if use_pool else None
    )

    async def _one(item):
        criterion_id, atom_id, case_id, part, atom = item
        case_check = _with_case_text(atom.get("check") or "", case_id, part.get("case_text"))
        atom_for_case = {**atom, "check": case_check}
        target = (atom["expect"] or case_check)[:400]
        try:
            outcome = await run_agent(
                entry=_Path(source) / entry, atom=atom_for_case, target=target,
                model_call=model_call, harness_id=harness_id, timeout=timeout,
                shot_dir=_case_shot_dir(shot_root, atom_id, case_id),
                budget={"max_turns": turns, "max_frames": 2400, "max_screenshots": 6,
                        "max_wall_seconds": max_wall_seconds},
                required_kinds=[e.get("kind") for e in
                                (atom["contract"].get("evidence") or []) if isinstance(e, dict)],
                skip_submission_audit=True,
                browser_pool=shared_pool,
                audit_harness_id=judge_harness_id or harness_id)
        except Exception as error:  # noqa: BLE001
            return None, {"atom_id": atom_id, "case_id": case_id, "status": "RUN_ERROR",
                          "error": f"{type(error).__name__}: {error}"[:400]}
        from app.services.lean_assertion.agent_loop import trigger_is_required
        cites = outcome.get("cites") or []
        ledger_dict = outcome.get("ledger") or {}
        ledger = _LedgerView(ledger_dict)
        has_shot = any(ledger.kind_of(cid) == "screenshot" for cid in cites)
        cited_shots = _cited_screenshot_paths(ledger_dict, cites)
        dual = None
        final_status = "UNKNOWN"
        final_reasoning = outcome["claim"][:1000]
        final_reason = outcome.get("unsubstantiated_because")
        explorer_ok = outcome.get("explorer_completed", True) and not outcome.get("error")
        trigger_boot_blocked = (
            trigger_is_required(atom_for_case)
            and (outcome.get("cited_only_boot") is True or outcome.get("input_performed") is False)
        )
        if trigger_boot_blocked:
            final_reason = "boot_frame_cannot_evidence_triggered_atom"
        elif not explorer_ok:
            final_reason = final_reason or "explorer_did_not_complete"
        elif outcome["substantiated"] and has_shot and cited_shots:
            dual = await dual_judge_visual(
                model_call=model_call,
                harness_id=judge_harness_id or harness_id,
                timeout=timeout,
                images=cited_shots,
                check=case_check,
                parent_text=atom.get("parent_text") or "",
                expect=atom.get("expect") or "",
                repeats=independent_repeats,
                arbitration_repeats=arbitration_repeats,
            )
            if dual["agreed"] and dual["status"] in {"PASS", "FAIL"}:
                if dual["status"] == "PASS" and _contract_requires_source(atom.get("contract") or {}):
                    final_reason = "unverified_source_half"
                else:
                    final_status = dual["status"]
                    final_reasoning = dual["reasoning"][:1000]
                    final_reason = None
            else:
                final_reason = dual.get("unknown_reason") or "repeat_disagreement"
        report = {"atom_id": atom_id, "case_id": case_id, "status": final_status,
                  "agent_status": outcome["status"],
                  "substantiated": outcome["substantiated"], "turns": outcome["turns"],
                  "wall_budget_exceeded": bool(outcome.get("wall_budget_exceeded")),
                  "screenshot_cited": has_shot,
                  "dual_judge_agreed": bool(dual and dual.get("agreed")),
                  "dual_judge_slots": (dual or {}).get("slots", []),
                  "claim": final_reasoning[:200],
                  "reason": final_reason}
        decided_row = None
        if final_status in {"PASS", "FAIL"}:
            from app.services.lean_assertion.agent_loop import route_index_for
            cited_kinds = {k for cid in cites if (k := ledger.kind_of(cid))}
            used_hook = bool(outcome.get("used_hook") or outcome.get("injected"))
            decided_row = ((atom_id, case_id), {
                "evidence_route": route_index_for(atom, cited_kinds or {"screenshot"}),
                "id": part.get("id") or f"{atom_id}/{case_id or 'f3'}",
                "scenario_id": "lean_f3_visual",
                "criterion_id": criterion_id, "atom_id": atom_id,
                "case_id": case_id or "f3-visual",
                "case_text": part.get("case_text") or atom.get("check"), "status": final_status,
                "reasoning": final_reasoning, "judgment_completed": True,
                "unknown_reason": None,
                "evidence_refs": [{"scenario_id": "lean_f3_visual", "kind": "image",
                                   "record": "combined-log"}],
                "evaluator_route": "lean_state_assertion",
                **({"injected": True} if used_hook else {}),
                "f3": {"turns": outcome["turns"], "cites": cites,
                       "used_hook": used_hook,
                       "explorer_harness": harness_id,
                       "judge_harness": judge_harness_id or harness_id,
                       "independent_judgments": independent_repeats,
                       "dual_judge_slots": (dual or {}).get("slots", [])},
            })
        return decided_row, report

    try:
        pairs = await _run_atoms_bounded(todo, _one, concurrency=concurrency)
    finally:
        if owns_pool and shared_pool is not None:
            await shared_pool.aclose()
    decided = {k: v for row, _ in pairs if row is not None for k, v in (row,)}
    reports = [rep for _, rep in pairs]
    merged, _ = merge(results, decided, criteria=criteria, specification=specification,
                      allow_blocked_adapter=allow_blocked_adapter)
    summary = {**recovery_summary(results, merged, decided),
               "f3_attempted": len(todo), "f3_reports": reports}
    return merged, summary


class _LedgerView:
    """Read kinds out of a serialised ledger without rebuilding the whole class."""

    def __init__(self, ledger: dict):
        self.kinds = {entry.get("id"): entry.get("kind")
                      for entry in (ledger.get("entries") or [])}

    def kind_of(self, entry_id):
        if isinstance(entry_id, dict):
            entry_id = entry_id.get("id")
        return self.kinds.get(str(entry_id))


__all__ = [name for name in __all__ if name != "__all__"] + ["F3_REASONS", "f3_candidates",
                                                              "recover_f3"]
