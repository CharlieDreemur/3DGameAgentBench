"""Code4Scene-inspired zero-LLM physical safety checks over Three.js Box3 measurements.

Code4Scene (`code4scene/evaluation/verifiers/floating.py` & `physical_safety`) measures
floating gaps and solid-body interpenetration directly from world-space axis-aligned bounding
boxes (AABB / THREE.Box3). This module ports those two deterministic checks to our
`geometry.py` scene-graph measurement output so geometry atoms asking about floating, ground
contact, or mesh overlap can be decided at zero LLM cost whenever the build exposes a
`THREE.Scene`.

Discipline (matching `geometry.py`):
- If no scene or no measurable objects are returned, report `UNKNOWN (geometry_unavailable)`
  rather than fabricating PASS/FAIL.
- Every finding records exact object names/paths and measured values (gap / overlap depth) so
  verdicts are fully auditable and reproducible.
"""
from __future__ import annotations

from typing import Any


def world_aabb(obj: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    """Compute world-space [min_x, min_y, min_z], [max_x, max_y, max_z] from a probe object row."""
    if not isinstance(obj, dict) or obj.get("visible") is False:
        return None
    for box_key in ("world_box", "box"):
        wb = obj.get(box_key)
        if (isinstance(wb, dict)
                and isinstance(wb.get("min"), list) and len(wb["min"]) == 3
                and isinstance(wb.get("max"), list) and len(wb["max"]) == 3):
            return [float(v) for v in wb["min"]], [float(v) for v in wb["max"]]
    pos = obj.get("position")
    size = obj.get("size")
    if (isinstance(pos, list) and len(pos) == 3
            and isinstance(size, list) and len(size) == 3):
        half = [abs(float(s)) / 2.0 for s in size]
        if any(h > 0 for h in half):
            mn = [round(float(pos[i]) - half[i], 4) for i in range(3)]
            mx = [round(float(pos[i]) + half[i], 4) for i in range(3)]
            return mn, mx
    return None


def _box_intersection(a: tuple[list[float], list[float]],
                      b: tuple[list[float], list[float]],
                      eps: float = 1e-4) -> dict[str, Any] | None:
    """Return overlap extents and minimum penetration depth if two AABBs intersect past ``eps``."""
    a_min, a_max = a
    b_min, b_max = b
    overlaps = [min(a_max[i], b_max[i]) - max(a_min[i], b_min[i]) for i in range(3)]
    if all(o > eps for o in overlaps):
        return {
            "overlap_xyz": [round(o, 4) for o in overlaps],
            "min_penetration": round(min(overlaps), 4),
            "overlap_volume": round(overlaps[0] * overlaps[1] * overlaps[2], 6),
        }
    return None


def _xz_overlaps(a: tuple[list[float], list[float]],
                 b: tuple[list[float], list[float]],
                 eps: float = 1e-4) -> bool:
    a_min, a_max = a
    b_min, b_max = b
    return (min(a_max[0], b_max[0]) - max(a_min[0], b_min[0]) > eps
            and min(a_max[2], b_max[2]) - max(a_min[2], b_min[2]) > eps)


def _select_objects(measurement: dict[str, Any], target_substrings: list[str] | None = None) -> list[dict[str, Any]]:
    objects = [o for o in (measurement.get("objects") or []) if world_aabb(o) is not None]
    if not target_substrings:
        return objects
    needles = [s.lower() for s in target_substrings if s]
    out = []
    for obj in objects:
        hay = f"{obj.get('path', '')} {obj.get('name', '')} {obj.get('type', '')}".lower()
        if any(n in hay for n in needles):
            out.append(obj)
    return out


def check_floating(
    measurement: dict[str, Any],
    *,
    ground_y: float = 0.0,
    max_gap: float = 0.05,
    target_substrings: list[str] | None = None,
    support_substrings: list[str] | None = None,
) -> dict[str, Any]:
    """Check whether selected objects rest on the ground plane or a supporting AABB within ``max_gap``.

    Mirrors Code4Scene's 5 cm (`max_gap=0.05`) support rule: an object is supported if its
    bottom `min_y` is within `max_gap` of `ground_y` OR within `max_gap` of the top `max_y`
    of another visible object whose XZ footprint overlaps it.
    """
    if not isinstance(measurement, dict) or measurement.get("error"):
        return {"status": "UNKNOWN", "unknown_reason": "geometry_unavailable",
                "floating": [], "checked_count": 0,
                "reasoning": "scene probe unavailable: " + str((measurement or {}).get("error"))[:200]}
    all_objs = _select_objects(measurement)
    if not all_objs:
        return {"status": "UNKNOWN", "unknown_reason": "geometry_unavailable",
                "floating": [], "checked_count": 0,
                "reasoning": "no visible objects with measurable bounding boxes"}
    targets = _select_objects(measurement, target_substrings)
    if target_substrings and not targets:
        return {"status": "UNKNOWN", "unknown_reason": "object_not_found",
                "floating": [], "checked_count": 0,
                "reasoning": f"no scene object matched {target_substrings[:5]}"}
    supports = _select_objects(measurement, support_substrings) if support_substrings else all_objs

    floating_issues = []
    for obj in targets:
        box = world_aabb(obj)
        assert box is not None
        min_y = box[0][1]
        gap_to_ground = min_y - ground_y
        if gap_to_ground <= max_gap:
            continue
        supported = False
        best_gap = gap_to_ground
        for sup in supports:
            if sup is obj:
                continue
            sup_box = world_aabb(sup)
            if sup_box is None or not _xz_overlaps(box, sup_box):
                continue
            sup_gap = min_y - sup_box[1][1]
            if -max_gap <= sup_gap <= max_gap:
                supported = True
                break
            if sup_gap > 0 and sup_gap < best_gap:
                best_gap = sup_gap
        if not supported:
            floating_issues.append({
                "name": obj.get("name") or obj.get("path"),
                "path": obj.get("path"),
                "min_y": round(min_y, 4),
                "gap": round(best_gap, 4),
            })

    passed = len(floating_issues) == 0
    return {
        "status": "PASS" if passed else "FAIL",
        "unknown_reason": None,
        "checked_count": len(targets),
        "floating_count": len(floating_issues),
        "floating_rate": round(len(floating_issues) / max(1, len(targets)), 4),
        "floating": floating_issues[:20],
        "reasoning": ("all checked objects are supported within tolerance"
                      if passed else f"{len(floating_issues)}/{len(targets)} object(s) floating > {max_gap}m"),
    }


def check_interpenetration(
    measurement: dict[str, Any],
    *,
    min_penetration: float = 0.02,
    group_a_substrings: list[str] | None = None,
    group_b_substrings: list[str] | None = None,
) -> dict[str, Any]:
    """Detect solid AABB interpenetration deeper than ``min_penetration`` between object groups."""
    if not isinstance(measurement, dict) or measurement.get("error"):
        return {"status": "UNKNOWN", "unknown_reason": "geometry_unavailable",
                "intersections": [], "pairs_checked": 0,
                "reasoning": "scene probe unavailable: " + str((measurement or {}).get("error"))[:200]}
    group_a = _select_objects(measurement, group_a_substrings)
    if group_b_substrings:
        group_b = _select_objects(measurement, group_b_substrings)
    elif group_a_substrings and len(group_a) <= 1:
        # Single target object: compare against all other visible scene objects rather than itself.
        group_b = _select_objects(measurement, None)
    else:
        group_b = group_a
    if (group_a_substrings and not group_a) or (group_b_substrings and not group_b):
        return {"status": "UNKNOWN", "unknown_reason": "object_not_found",
                "intersections": [], "pairs_checked": 0,
                "reasoning": "required object group not found in scene measurement"}
    if not group_a or not group_b:
        return {"status": "UNKNOWN", "unknown_reason": "geometry_unavailable",
                "intersections": [], "pairs_checked": 0,
                "reasoning": "no visible objects with measurable bounding boxes"}

    seen_pairs: set[tuple[int, int]] = set()
    intersections = []
    pairs_checked = 0
    for a in group_a:
        box_a = world_aabb(a)
        if box_a is None:
            continue
        for b in group_b:
            if a is b:
                continue
            pair_key = (min(id(a), id(b)), max(id(a), id(b)))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            box_b = world_aabb(b)
            if box_b is None:
                continue
            pairs_checked += 1
            hit = _box_intersection(box_a, box_b, eps=min_penetration)
            if hit is not None:
                intersections.append({
                    "a": a.get("name") or a.get("path"),
                    "b": b.get("name") or b.get("path"),
                    **hit,
                })

    if pairs_checked == 0:
        return {
            "status": "UNKNOWN",
            "unknown_reason": "insufficient_objects",
            "pairs_checked": 0,
            "intersection_count": 0,
            "intersections": [],
            "reasoning": "no distinct measurable object pairs available to check interpenetration",
        }
    passed = len(intersections) == 0
    return {
        "status": "PASS" if passed else "FAIL",
        "unknown_reason": None,
        "pairs_checked": pairs_checked,
        "intersection_count": len(intersections),
        "intersections": intersections[:20],
        "reasoning": ("no solid interpenetration detected"
                      if passed else f"{len(intersections)} interpenetrating pair(s) > {min_penetration}m"),
    }


def physical_safety_report(
    measurement: dict[str, Any],
    *,
    ground_y: float = 0.0,
    max_gap: float = 0.05,
    min_penetration: float = 0.02,
    target_substrings: list[str] | None = None,
) -> dict[str, Any]:
    """Combined zero-LLM physical safety check (floating + interpenetration)."""
    floating = check_floating(
        measurement, ground_y=ground_y, max_gap=max_gap, target_substrings=target_substrings)
    penetration = check_interpenetration(
        measurement, min_penetration=min_penetration, group_a_substrings=target_substrings)
    statuses = {floating["status"], penetration["status"]}
    if "FAIL" in statuses:
        status = "FAIL"
    elif statuses == {"PASS"}:
        status = "PASS"
    else:
        status = "UNKNOWN"
    return {
        "status": status,
        "floating": floating,
        "interpenetration": penetration,
    }


__all__ = [
    "world_aabb",
    "check_floating",
    "check_interpenetration",
    "physical_safety_report",
]
