"""Create a reviewable per-atom evaluation plan before any scoring starts."""
from __future__ import annotations

from collections import Counter
import hashlib
import json

from app.services.evidence_routing import (
    CODE_KINDS,
    RUNTIME_KINDS,
    alternative_evidence,
    common_evidence,
    evidence_selection,
    unresolved_reason,
)
from app.services.rubric_semantics import declared_claim_type, evidence_semantics_gap

SCHEMA = "atom-evaluation-plan/v2"

__all__ = [
    "SCHEMA",
    "classify_claim",
    "atom_plan",
    "plan_specification",
    "verified_plan_rows",
    "preserve_reviewed_overrides",
]


def classify_claim(atom):
    """Compatibility name: read the frozen declaration, never guess from words."""
    return declared_claim_type(atom)


def atom_plan(parent, atom, *, selection=None):
    contract = atom.get("contract") or {}
    common = common_evidence(atom)
    alternatives = alternative_evidence(atom)
    if selection is None:
        selection = evidence_selection(atom)
    route = selection["route"]
    unresolved = unresolved_reason(atom)
    errors, warnings, risks = [], [], []
    if not str(contract.get("expected") or "").strip():
        errors.append("missing_expected")
    if not str(contract.get("input_or_trigger") or "").strip():
        errors.append("missing_input_or_trigger")
    if not contract.get("conditions"):
        warnings.append("missing_conditions")
    if not atom.get("source_refs"):
        warnings.append("missing_source_refs")
    if unresolved:
        warnings.append("legacy_unresolved_requires_rubric_review")
    if not common and not alternatives and not unresolved:
        errors.append("missing_evidence_contract")
    if route == "runtime_unsupported":
        warnings.append("capability_gap_runtime_channel_not_captured")
    if parent.get("unresolved"):
        warnings.append("parent_has_unresolved_requirements")
    template = atom.get("template") or {}
    observation = contract.get("observation") or {}
    if template.get("throughout") or template.get("temporal_mode"):
        risks.append("temporal_coverage")
    if template.get("numeric_mode") or "geometry" in selection["selected_evidence"]:
        risks.append("quantitative_measurement")
    if len(common & (RUNTIME_KINDS | CODE_KINDS)) >= 3 and not alternatives:
        warnings.append("review_minimal_evidence")
    claim_type = classify_claim(atom)
    suggested_route = route
    if claim_type == "declared_evidence":
        warnings.append("claim_type_unspecified")
    semantic_gap = evidence_semantics_gap(atom, selection["selected_evidence"])
    if semantic_gap:
        errors.append("semantic_evidence_mismatch")
    if claim_type == "static_fact" and route != "static_source":
        warnings.append("static_fact_declares_runtime_evidence")
    rationale = {
        "native_visual": "The selected evidence branch requires rendered screenshots.",
        "static_source": "The contract declares only code/source evidence.",
        "runtime_state": "The selected evidence branch requires observed state/event evidence.",
        "runtime_unsupported": "The contract requires evidence outside the available static/native capture channels.",
    }[route]
    shared_execution = atom.get("shared_execution_id")
    grouping_basis = shared_execution or json.dumps(
        [parent["criterion_id"], contract.get("input_or_trigger") or "",
         contract.get("conditions") or [], observation], ensure_ascii=False, sort_keys=True)
    group_eligible = False  # Shared execution does not authorize grouped judgments.
    group_key = (hashlib.sha256(grouping_basis.encode("utf-8")).hexdigest()[:16]
                 if group_eligible else atom["id"])
    grouping = {"eligible": group_eligible, "group_key": group_key,
                "max_group_size": 1, "shared_execution_key": hashlib.sha256(grouping_basis.encode("utf-8")).hexdigest()[:16],
                "basis": ("shared_execution_id" if shared_execution else
                          "same_parent_trigger_window" if group_eligible else "single_atom")}
    return {"atom_id": atom["id"], "criterion_id": parent["criterion_id"],
            "dimension": atom.get("dimension"), "claim_type": claim_type,
            "claim_type_source": "specification" if atom.get("claim_type") is not None else "unspecified",
            "route": route, "suggested_route": suggested_route, "grouping": grouping,
            "required_evidence": sorted(common), "alternative_evidence": [sorted(route) for route in alternatives],
            "common_evidence": selection["common_evidence"],
            "selected_evidence_route": selection["selected_evidence_route"],
            "selected_evidence": selection["selected_evidence"],
            "static_code_required": route != "runtime_unsupported" and selection["static_code_required"],
            "unresolved_reason": unresolved, "rationale": rationale,
            "risks": risks, "warnings": warnings, "errors": errors,
            "semantic_evidence_gap": semantic_gap}


def _plan_summary(parents, atoms):
    empty_parent_ids = [parent["criterion_id"] for parent in parents if not parent["atoms"]]
    ids = [atom["atom_id"] for atom in atoms]
    duplicates = sorted(atom_id for atom_id, count in Counter(ids).items() if count > 1)
    errors = [{"atom_id": atom["atom_id"], "errors": atom["errors"]} for atom in atoms if atom["errors"]]
    warnings = [{"atom_id": atom["atom_id"], "warnings": atom["warnings"]} for atom in atoms if atom["warnings"]]
    return {"route_counts": dict(Counter(atom["route"] for atom in atoms)), "atom_count": len(atoms),
            "empty_parent_ids": empty_parent_ids,
            "duplicate_atom_ids": duplicates, "atoms_with_errors": errors,
            "atoms_with_warnings": warnings,
            "ready_for_evaluation": bool(atoms) and not empty_parent_ids and not duplicates and not errors
                                    and all(row["route"] != "runtime_unsupported" for row in atoms)}


def plan_specification(spec, spec_sha256):
    parents = spec["detailed_rubrics"]["rubrics"]
    atoms = [atom_plan(parent, atom) for parent in parents
             for atom in parent["atoms"]]
    task = checkpoint = None
    if atoms:
        parts = atoms[0]["atom_id"].split(".")
        if len(parts) >= 2 and parts[1].startswith("cp"):
            task, checkpoint = parts[0], int(parts[1][2:])
    return {"schema": SCHEMA, "spec_sha256": spec_sha256, "task": task, "checkpoint": checkpoint,
            "formal_ranking": False,
            **_plan_summary(parents, atoms),
            "grouping_policy": {"default": "single_atom", "optional_max_group_size": 1, "shared_execution_only": True,
                                "requires_same_route_trigger_window": True,
                                "temporal_or_quantitative_atoms_stay_single": True},
            "atoms": atoms}


def verified_plan_rows(spec, plan):
    generated_rows = plan_specification(spec, "")["atoms"]
    generated = {row["atom_id"]: row for row in generated_rows}
    supplied_rows = plan.get("atoms", [])
    supplied = {row["atom_id"]: row for row in supplied_rows}
    if (len(generated) != len(generated_rows) or len(supplied) != len(supplied_rows)
            or set(generated) != set(supplied)):
        raise ValueError("evaluation plan atom IDs differ from the frozen specification or contain duplicates")
    contexts = {atom["id"]: (parent, atom) for parent in spec["detailed_rubrics"]["rubrics"]
                for atom in parent["atoms"]}
    verified = {}
    for atom_id, row in supplied.items():
        route = row.get("route")
        if route not in {"native_visual", "static_source", "runtime_state", "runtime_unsupported"}:
            raise ValueError(f"invalid planned route for {atom_id}")
        original = generated[atom_id]
        if original["route"] == "runtime_unsupported" and route != original["route"]:
            raise ValueError(f"route override cannot bypass unsupported evidence for {atom_id}; repair the specification")
        if route != original["route"] and not (str(row.get("override_reason") or "").strip() and str(row.get("reviewed_by") or "").strip()):
            raise ValueError(f"route override for {atom_id} requires override_reason and reviewed_by")
        branch_supplied = "selected_evidence_route" in row
        branch = row.get("selected_evidence_route")
        # Legacy plans without branch identity can retain their reviewed route. New
        # plans must name a branch; a route alone cannot distinguish two state routes.
        parent, atom = contexts[atom_id]
        selection = (evidence_selection(atom, route, selected_evidence_route=branch)
                     if branch_supplied else evidence_selection(atom, route))
        changed = (route != original["route"] or
                   selection["selected_evidence_route"] != original["selected_evidence_route"])
        if changed:
            if not (str(row.get("override_reason") or "").strip() and str(row.get("reviewed_by") or "").strip()):
                raise ValueError(f"route override for {atom_id} requires override_reason and reviewed_by")
            if original["route"] == "runtime_unsupported":
                raise ValueError(f"route override cannot bypass unsupported evidence for {atom_id}; repair the specification")
        if "selected_evidence" in row and set(row["selected_evidence"]) != set(selection["selected_evidence"]):
            raise ValueError(f"selected_evidence differs from selected_evidence_route for {atom_id}")
        # A supplied evidence list is descriptive, never a way to change the branch.
        # Recompute all derived metadata from the verified branch, retaining review provenance.
        verified[atom_id] = {**row, **atom_plan(parent, atom, selection=selection)}

    return verified


def preserve_reviewed_overrides(plan, output):
    if not output.exists():
        return
    previous = json.loads(output.read_text(encoding="utf-8-sig"))
    previous_atoms = {row["atom_id"]: row for row in previous.get("atoms", [])}
    reviewed = {atom_id: row for atom_id, row in previous_atoms.items()
                if row.get("override_reason") and row.get("reviewed_by")}
    if previous.get("spec_sha256") != plan.get("spec_sha256"):
        if reviewed:
            raise ValueError(f"specification changed; reviewed route overrides in {output} need a fresh review")
        return
    preserved = []
    for row in plan["atoms"]:
        old = reviewed.get(row["atom_id"])
        if old and (old.get("route") != row["route"] or
                    old.get("selected_evidence_route") != row.get("selected_evidence_route")):
            row.update(route=old["route"], override_reason=old["override_reason"],
                       reviewed_by=old["reviewed_by"])
            if "selected_evidence" in old:
                row["selected_evidence"] = old["selected_evidence"]
            if "selected_evidence_route" in old:
                row["selected_evidence_route"] = old["selected_evidence_route"]
            else:
                row.pop("selected_evidence_route", None)
            preserved.append(row["atom_id"])
    if preserved:
        plan["preserved_overrides"] = preserved
