"""Partition frozen atoms by evidence requirements before planning.

Separate source-only and visual cases to support specialized channels
while preserving each case and its contract.
"""
from __future__ import annotations

from typing import Any

SOURCE_ONLY_KINDS = frozenset({"source", "code"})
PURE_VISUAL_KINDS = frozenset({"image", "video", "hud"})
GEOMETRY_KINDS = frozenset({"geometry"})


def _evidence_kinds(contract: dict[str, Any]) -> set[str]:
    return {
        str(entry.get("kind")).strip().lower()
        for entry in (contract.get("evidence") or [])
        if isinstance(entry, dict) and entry.get("kind")
    }


def _alternative_kind_sets(contract: dict[str, Any]) -> list[set[str]]:
    out = []
    for route in contract.get("evidence_any_of") or []:
        if not isinstance(route, list):
            continue
        kinds = {
            str(entry.get("kind")).strip().lower()
            for entry in route
            if isinstance(entry, dict) and entry.get("kind")
        }
        if kinds:
            out.append(kinds)
    return out


def classify_atom_route(atom: dict[str, Any]) -> str:
    """Return the pre-build route bucket for one frozen atom.

    Buckets:
      * ``source_only``   -- contract requires only source/code evidence (no browser needed).
      * ``pure_visual``   -- contract requires rendered frames and NO state/geometry/audio/event
                             (route directly to observing agent + independent dual visual judge).
      * ``geometry``      -- contract explicitly requires 3D scene-graph geometry.
      * ``general_scene`` -- state/event/timing/hybrid contracts (stay on batch scene pipeline).
    """
    contract = (atom or {}).get("contract") or {}
    common = _evidence_kinds(contract)
    alts = _alternative_kind_sets(contract)
    all_kinds = set(common)
    for alt in alts:
        all_kinds |= alt

    if not all_kinds:
        return "general_scene"

    # Pure source/code: every required kind (and at least one alternative if any) is source/code.
    if common <= SOURCE_ONLY_KINDS:
        if not alts and common:
            return "source_only"
        if alts and any(alt <= SOURCE_ONLY_KINDS for alt in alts):
            return "source_only"

    # Geometry: any required kind is geometry (unless a non-geometry alternative exists).
    if common & GEOMETRY_KINDS:
        return "geometry"
    if alts and all(alt & GEOMETRY_KINDS for alt in alts):
        return "geometry"

    # Pure visual: demands rendered frames, never demands state/geometry/audio/event, and NEVER
    # requires source/code alongside image (since pure-visual lean channels judge only rendered
    # screenshots and would silently drop a mandatory source half).
    if common <= PURE_VISUAL_KINDS:
        has_pure_visual_route = (
            (bool(common & PURE_VISUAL_KINDS) and not alts)
            or (bool(alts) and any(
                bool((common | alt) & PURE_VISUAL_KINDS) and (common | alt) <= PURE_VISUAL_KINDS
                for alt in alts
            ))
        )
        if has_pure_visual_route:
            return "pure_visual"

    return "general_scene"


def partition_specification_atoms(specification: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Partition every atom in a frozen rubric specification into pre-build route buckets."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "source_only": [],
        "pure_visual": [],
        "geometry": [],
        "general_scene": [],
    }
    detailed = (specification or {}).get("detailed_rubrics") or {}
    for parent in detailed.get("rubrics") or []:
        cid = parent.get("criterion_id")
        for atom in parent.get("atoms") or []:
            bucket = classify_atom_route(atom)
            buckets[bucket].append({
                "criterion_id": cid,
                "atom_id": atom.get("id"),
                "bucket": bucket,
                "atom": atom,
            })
    return buckets


def presplit_summary(specification: dict[str, Any]) -> dict[str, Any]:
    """Compact routing counts and atom IDs per bucket for telemetry and build prompts."""
    buckets = partition_specification_atoms(specification)
    return {
        "counts": {name: len(rows) for name, rows in buckets.items()},
        "source_only_atoms": [r["atom_id"] for r in buckets["source_only"]],
        "pure_visual_atoms": [r["atom_id"] for r in buckets["pure_visual"]],
        "geometry_atoms": [r["atom_id"] for r in buckets["geometry"]],
    }


def is_all_pure_visual(specification: dict[str, Any]) -> bool:
    """True when the specification has >=1 executable atom and EVERY atom is single-case pure_visual.

    Excludes multi-case atoms (len(cases) > 1) because lean recovery currently merges per atom_id,
    and excludes video/throughout/temporal_mode atoms that require multi-frame temporal contracts.
    """
    buckets = partition_specification_atoms(specification)
    total = sum(len(rows) for rows in buckets.values())
    if total <= 0 or len(buckets["pure_visual"]) != total:
        return False
    for row in buckets["pure_visual"]:
        atom = row.get("atom") or {}
        template = atom.get("template") or {}
        if template.get("throughout") or template.get("temporal_mode") is not None:
            return False
        contract = atom.get("contract") or {}
        kinds = {e.get("kind") for e in (contract.get("evidence") or []) if isinstance(e, dict)}
        for route in contract.get("evidence_any_of") or []:
            kinds |= {e.get("kind") for e in (route or []) if isinstance(e, dict)}
        if "video" in kinds:
            return False
    from app.services.atomic_scene import atomic_cases
    cases_by_atom: dict[str, int] = {}
    for row in atomic_cases(specification):
        aid = str(row.get("atom_id") or "")
        cases_by_atom[aid] = cases_by_atom.get(aid, 0) + 1
    if any(count != 1 for count in cases_by_atom.values()):
        return False
    return True


def presplit_direct_visual_plan(specification: dict[str, Any]) -> dict[str, Any] | None:
    """Return a zero-scenario plan declaring all pure_visual cases for direct native visual loop.

    Returns None unless every executable atom in ``specification`` is ``pure_visual``. Each case
    is declared in ``unplannable`` with ``cause="infeasible"`` so the host skips fixed-plan build,
    review, and blind capture and immediately hands every case to ``recover_f3`` /
    ``recover_visual_agent`` (observing agent + independent dual visual judgment).
    """
    if not is_all_pure_visual(specification):
        return None
    from app.services.atomic_scene import atomic_cases

    cases = atomic_cases(specification)
    if not cases:
        return None
    return {
        "version": 1,
        "summary": "Pre-split direct visual route: all atoms are pure_visual; routing straight to observing agent + independent dual visual judgment",
        "scenarios": [],
        "unplannable": [
            {
                "atom_id": row["atom_id"],
                "case_id": row["case_id"],
                "cause": "infeasible",
                "reason": "presplit_pure_visual: routed directly to native visual agent + dual visual judgment",
            }
            for row in cases
        ],
    }


def is_all_source_only(specification: dict[str, Any]) -> bool:
    """True when >=1 executable atom exists and EVERY atom satisfies a complete static_source route.

    Uses the exact deterministic contract check enforced by ``validate_source_scenario``
    (``evidence_selection(..., preferred_route="static_source")`` + ``evidence_semantics_gap``),
    so any atom whose contract actually requires runtime behavior stays on the general pipeline.
    """
    buckets = partition_specification_atoms(specification)
    total = sum(len(rows) for rows in buckets.values())
    if total <= 0 or len(buckets["source_only"]) != total:
        return False
    from app.services.rubric_semantics import evidence_semantics_gap
    from app.services.evidence_routing import evidence_selection

    for row in buckets["source_only"]:
        atom = row.get("atom") or {}
        try:
            selection = evidence_selection(atom, preferred_route="static_source")
        except ValueError:
            return False
        if evidence_semantics_gap(atom, selection["selected_evidence"]):
            return False
    return True


def presplit_direct_source_plan(specification: dict[str, Any]) -> dict[str, Any] | None:
    """Return a deterministic zero-LLM acquisition_mode="source" Plan when every atom is source_only.

    Eliminates unnecessary build LLM, review LLM, and Chromium launches on static-source parents
    while keeping full hash-verified original-source independent dual judgment unchanged.
    """
    if not is_all_source_only(specification):
        return None
    from app.services.atomic_scene import atomic_cases

    cases = atomic_cases(specification)
    if not cases:
        return None
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for row in cases:
        cid = str(row.get("criterion_id") or "")
        by_parent.setdefault(cid, []).append(row)
    scenarios = []
    for idx, (cid, p_cases) in enumerate(by_parent.items(), 1):
        test_desc = "; ".join(str(c.get("case_text") or c.get("atom_id") or "") for c in p_cases if c)[:500]
        scenarios.append({
            "id": f"source_direct_{idx}",
            "criterion_id": cid,
            "goal": "Verify frozen static-source contract directly against hash-verified original source files",
            "tests": test_desc or "Static source contract verification",
            "forbidden": ["Runtime browser execution or source modification"],
            "source_evidence": ["Original source files supplied in judgment bundle (host hash-verified)"],
            "dimension": "static_source",
            "acquisition_mode": "source",
            "boot_js": "true",
            "ready_js": "true",
            "prepare_js": "null",
            "observe_js": "null",
            "actions": [],
            "sample_interval_ms": 0,
            "frame_state_paths": [],
            "atomic_checks": [
                {
                    "atom_id": str(c["atom_id"]),
                    "case_id": str(c["case_id"]),
                    "criterion_id": str(c["criterion_id"]),
                }
                for c in p_cases
            ],
        })
    return {
        "version": 1,
        "summary": "Pre-split deterministic source-only plan: all atoms satisfy static_source contract without browser capture",
        "insertions": [],
        "scenarios": scenarios,
        "unplannable": [],
    }


__all__ = [
    "classify_atom_route",
    "partition_specification_atoms",
    "presplit_summary",
    "is_all_pure_visual",
    "presplit_direct_visual_plan",
    "is_all_source_only",
    "presplit_direct_source_plan",
]
