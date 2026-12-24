"""Map unresolved evidence requirements to evaluation channels.

Accept both planner ``infeasible_reason`` values and the ``unknown_reason``
diagnostics returned by the scene pipeline.
"""
from __future__ import annotations

# reason prefix -> (channel, what that channel must provide)
ROUTES = {
    # Planner vocabulary (LeanAssertionPlan.infeasible_reason).
    "needs_visual": ("F3_visual", "a screenshot taken at the moment the atom names"),
    "needs_geometry": ("geometry", "a scene-graph measurement, or exported numbers that stand in for it"),
    "needs_source": ("F6_static", "the source text plus a literal search"),
    "needs_many_trials": ("F5_statistical", "N scripted runs under the stepped clock"),
    "precondition_unreachable": ("arrival", "a controller that drives the game into the required state"),
    "needs_fixture": ("artifact_gap", "the atom requires state injection the harness does not authorize"),
    "unclear": ("rubric_gap", "the atom text does not pin down a checkable outcome"),
    # Pipeline vocabulary (diagnostic.unknown_reason of a case the general flow withheld).
    # The builder declined its own native-input route; the stepped-clock state route is another
    # way to write one, so it is worth trying before the case is written off.
    "unplannable_adapter_route": ("F1_state_assertion",
                                  "a keyboard script under the stepped clock that reaches the state"),
    "unplannable_capacity": ("F1_state_assertion",
                             "a longer script: the declared route exceeded the plan's capacity"),
    # The samples were too sparse or too short to prove it. A stepped-frame trace has no such
    # gap: it reads every Nth frame, including velocity history.
    "insufficient_evidence": ("F1_state_assertion", "a stepped-frame trace, not sparse timed samples"),
    # Use feedback from exported state to reach missing preconditions.
    "unmet_completion_precondition": ("arrival", "a controller that reaches the required pre-state"),
    "unreachable_target": ("arrival", "a controller that reaches the required target state"),
    "unreached_target": ("arrival", "a controller that reaches the required target state"),
    "unmet_native_precondition": ("arrival", "a controller that reaches the required native pre-state"),
    "target_state_not_reached": ("arrival", "a controller that reaches the required target state"),
    "host_validation_rejected": ("F1_state_assertion", "host-evaluated stepped-clock state assertion"),
    # Two independent judgments disagreed and the third slot could not break the tie. Re-running
    # a channel cannot settle it; this needs a third independent judgment, which the repeat
    # fusion already buys (scene_repeat._majority). Listed so it is not mistaken for a channel gap.
    "repeat_disagreement": ("judging", "a third independent judgment; not an evidence-channel gap"),
    # Not an evaluator problem in either vocabulary: the artifact must export the quantity.
    "state_field_missing": ("artifact_gap", "the product must export this field; not an evaluator problem"),
}

# Reasons that are a judging outcome, not a reachable-evidence gap: no channel should claim them.
NOT_A_CHANNEL_GAP = frozenset({"repeat_disagreement", "missing_judgment"})

# Which channels are actually implemented today, so a route can be marked actionable or not.
AVAILABLE = {"F1_state_assertion", "F3_visual", "F6_static", "F5_statistical", "geometry", "arrival"}


def route_for(plan: dict) -> dict:
    """Return the channel that should own an atom the state route declined.

    A judge may publish a CONJUNCTION of reasons ("unmet_completion_precondition_and_ambiguous_
    specification"), because one atom can be blocked for more than one cause. Splitting on
    "_and_" and routing each part reports every channel that could help, instead of falling to
    "unclassified" -- which is what happens when only the whole string is looked up.
    """
    if plan.get("feasible"):
        return {"channel": "F1_state_assertion", "available": True, "reason": "planned feasible"}
    reason = plan.get("infeasible_reason") or "unclear: not planned"
    head = reason.split(":", 1)[0].strip()
    parts = [part.strip() for part in head.split("_and_") if part.strip()]
    channels = []
    channel_entries = []
    for part in parts:
        ch, ch_need = ROUTES.get(part, (None, None))
        if ch and ch not in channels:
            channels.append(ch)
            channel_entries.append((ch, ch_need))
    if not channels:
        channels = ["unclassified"]
        channel_entries = [("unclassified", reason[:120])]
    channel, need = ROUTES.get(head) or channel_entries[0]
    return {"channel": channel, "available": channel in AVAILABLE, "reason": reason,
            "channel_needs": need,
            # Every channel a compound reason names, so a report never hides the second cause.
            "channels": [{"channel": name, "available": name in AVAILABLE,
                          "needs": item_need} for name, item_need in channel_entries]}


def route_summary(plans: list) -> dict:
    """Aggregate routing over a batch: how many atoms each channel should take."""
    from collections import Counter
    counts = Counter()
    for plan in plans:
        counts[route_for(plan)["channel"]] += 1
    return dict(counts.most_common())


__all__ = ["ROUTES", "AVAILABLE", "NOT_A_CHANNEL_GAP", "route_for", "route_summary"]
