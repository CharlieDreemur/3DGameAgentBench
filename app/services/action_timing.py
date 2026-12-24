"""Narrow, reviewed state deadlines after a native input; no judge-supplied clock.

The caller resolves evidence references against the immutable archive first.
Source references below must therefore have passed original-file hash/quote
validation. Source semantics and the deadline's meaning remain plan-review duties.
This module never treats a late first success as a lower bound on completion.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from math import isfinite
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

from app.services.evidence_routing import selected_evidence_requirements
from app.services.input_timing import frozen_duration_matches
from app.services.atomic_plugin_capture import plugin_may_have_prepared


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


StatePath = Annotated[str, Field(strict=True, pattern=r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")]


class StatePredicate(_Strict):
    path: StatePath
    value: StrictStr | StrictBool | StrictInt | StrictFloat | None


class TimingSourceRef(_Strict):
    kind: Literal["source"] = "source"
    path: str = Field(min_length=1, strict=True)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$", strict=True)
    quote: str = Field(min_length=1, strict=True)


class PendingSnapshotBinding(_Strict):
    """Optional FAIL route: pending is irreversible until completion, then absent."""
    pending: StatePredicate
    tick_path: StatePath
    monotonicity_reviewed: bool = Field(strict=True)
    snapshot_freshness_reviewed: bool = Field(strict=True)
    monotonicity_source_refs: list[TimingSourceRef] = Field(min_length=1)
    snapshot_source_refs: list[TimingSourceRef] = Field(min_length=1)

    @model_validator(mode="after")
    def reviewed(self):
        if not self.monotonicity_reviewed or not self.snapshot_freshness_reviewed:
            raise ValueError("pending timing requires reviewed monotonic completion and snapshot freshness")
        return self


class ActionResponse(_Strict):
    deadline_ms: float = Field(strict=True, gt=0, allow_inf_nan=False)
    contract_quote: str = Field(min_length=1, strict=True)
    action_index: int = Field(ge=0, strict=True)
    input_edge_index: int = Field(ge=0, strict=True)
    completion: StatePredicate
    pending_snapshot: PendingSnapshotBinding | None = None

    @model_validator(mode="after")
    def meaningful(self):
        if not self.contract_quote.strip():
            raise ValueError("deadline needs a nonblank exact contract quote")
        if (self.pending_snapshot is not None
                and self.pending_snapshot.pending == self.completion):
            raise ValueError("pending and completion cannot be the same predicate")
        return self


class ActionTimingEvidenceError(ValueError):
    """Invalid binding/context; the caller may repair the verdict or use UNKNOWN."""


_MISSING = object()
_QUANTIZATION = Decimal("0.001")


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _interval(value):
    if not isinstance(value, dict) or any(not isinstance(value.get(key), dict)
                                         for key in ("host_start", "host_end")):
        raise ActionTimingEvidenceError("Action timing has missing or invalid host observation/input bounds.")
    start = value.get("host_start", {}).get("monotonic_ms")
    end = value.get("host_end", {}).get("monotonic_ms")
    if not all(_number(v) for v in (start, end)) or not 0 <= start <= end:
        raise ActionTimingEvidenceError("Action timing has missing or invalid host observation/input bounds.")
    return start, end


def _value(state, path):
    for part in path.split("."):
        if not isinstance(state, dict) or part not in state:
            return _MISSING
        state = state[part]
    return state


def _matches(state, predicate):
    value = _value(state, predicate.path)
    # JSON booleans must not alias the numbers 0/1.
    if type(value) is bool or type(predicate.value) is bool:
        return type(value) is type(predicate.value) and value == predicate.value
    return value is not _MISSING and value == predicate.value


def _difference(end, start, outward):
    # Each recorded endpoint is rounded to .001 ms. Widen their difference by
    # .001 ms, rather than granting a tolerance to the original requirement.
    return float(Decimal(str(end)) - Decimal(str(start)) + outward * _QUANTIZATION)


def _document(event, origin, earliest):
    capture = event.get("capture", {}).get("screenshot", {})
    clocks = [capture.get(name, {}) for name in ("page_clock_before", "page_clock_after")]
    if (any(clock.get("time_origin_ms") != origin or not _number(clock.get("now_ms")) for clock in clocks)
            or not earliest <= clocks[0]["now_ms"] <= clocks[1]["now_ms"]):
        raise ActionTimingEvidenceError("Action timing evidence crosses or lacks the original document clock.")


def action_response_contract_gap(binding, atom):
    """Check the frozen specification without inspecting execution evidence."""
    if binding is None:
        return None
    try:
        if not isinstance(binding, ActionResponse):
            binding = ActionResponse.model_validate(binding)
    except ValueError as error:
        return str(error)
    if (atom.get("template", {}).get("temporal_mode") != "response_delay"
            or binding.contract_quote not in atom.get("contract", {}).get("expected", "")):
        return "Action timing requires a reviewed response_delay and exact frozen contract quote."
    if not frozen_duration_matches(binding.deadline_ms, binding.contract_quote):
        return "Action timing deadline_ms must match the single explicit duration in contract_quote."
    contract = atom.get("contract", {})
    kinds = {e["kind"] for e in contract.get("evidence", [])}
    kinds.update(e["kind"] for route in contract.get("evidence_any_of", []) for e in route)
    if not {"state", "event"} <= kinds:
        return "Action timing requires contract-authorized native state and input event evidence."
    if binding.pending_snapshot is not None and "source" not in kinds:
        return "Pending-state timing requires source evidence authorized by the frozen contract."
    return None


def _context(binding, atom, resolved, runtime):
    gap = action_response_contract_gap(binding, atom)
    if gap:
        raise ActionTimingEvidenceError(gap)
    preparation = runtime.get("preparation") or {}
    if (preparation.get("validated") is not True or preparation.get("expression") != "null"
            or plugin_may_have_prepared(runtime)):
        raise ActionTimingEvidenceError("Action timing requires an unprepared original page without a plugin start.")
    navigation = runtime.get("navigation", {})
    clock = navigation.get("page_clock", {})
    origin, earliest = clock.get("time_origin_ms"), clock.get("now_ms")
    nav_end = navigation.get("host_after", {}).get("monotonic_ms")
    if not all(_number(v) for v in (origin, earliest, nav_end)) or min(earliest, nav_end) < 0:
        raise ActionTimingEvidenceError("Action timing requires the original navigation and host clocks.")
    actions, events = runtime.get("actions", []), runtime.get("events", [])
    if not 0 <= binding.action_index < len(actions):
        raise ActionTimingEvidenceError("Action timing trigger action is missing.")
    owners = {}
    previous = nav_end
    for index, action in enumerate(actions):
        start, end = _interval(action)
        kind = action.get("action", {}).get("kind")
        if action.get("action_index") != index or start < previous or kind == "reload":
            raise ActionTimingEvidenceError("Action timing action history is unordered, incomplete, or reloads the document.")
        if index > binding.action_index and (kind != "wait" or action.get("input_edges") != []):
            raise ActionTimingEvidenceError("Action timing permits only waits after its bound input action.")
        previous = end
        matching = [(i, e) for i, e in enumerate(events)
                    if e.get("stage") == "action" and e.get("action_index") == index]
        if len(matching) != 1 or matching[0][1].get("action") != action.get("action"):
            raise ActionTimingEvidenceError("Action timing needs exactly one matching event for each recorded action.")
        _document(matching[0][1], origin, earliest)
        owners[index] = matching[0]
    action = actions[binding.action_index]
    kind = action["action"]["kind"]
    expected_edges = (["key_down", "key_up"] if kind == "hold" else
                      ["move", kind] if kind in {"mouse_down", "mouse_up"} else [kind])
    edges = action.get("input_edges", [])
    if (kind not in {"press", "hold", "click", "key_down", "key_up", "mouse_down", "mouse_up", "wheel"}
            or [edge.get("kind") for edge in edges] != expected_edges
            or not 0 <= binding.input_edge_index < len(edges)
            or edges[binding.input_edge_index].get("kind") == "move"):
        raise ActionTimingEvidenceError("Action timing must bind an actual native input edge, not a wait or inferred action time.")
    previous, end = _interval(action)
    for edge in edges:
        edge_start, edge_end = _interval(edge)
        if (not previous <= edge_start <= edge_end <= end
                or edge.get("key") != action["action"].get("key")
                or edge.get("button") != action["action"].get("button")):
            raise ActionTimingEvidenceError("Action timing input edge disagrees with its recorded native action.")
        previous = edge_end
    index, event = owners[binding.action_index]
    trigger_ref = {"kind": "event", "event_index": index}
    if not any(ref == trigger_ref and value == event for ref, value in resolved):
        raise ActionTimingEvidenceError("Action timing needs a cited event for its frozen trigger action.")
    return actions, events, owners, origin, earliest, _interval(edges[binding.input_edge_index]), trigger_ref


def _observation(ref, event, runtime, context):
    actions, events, owners, origin, earliest, _, _ = context
    if ref.get("kind") != "state":
        return None
    if "event_index" in ref:
        index = ref["event_index"]
        if type(index) is not int or not 0 <= index < len(events) or events[index] != event:
            raise ActionTimingEvidenceError("Action timing state ref does not match this scenario's event archive.")
        _document(event, origin, earliest)
    elif "sample_index" in ref:
        samples = runtime.get("samples", [])
        index = ref["sample_index"]
        if type(index) is not int or not 0 <= index < len(samples) or samples[index] != event:
            raise ActionTimingEvidenceError("Action timing state ref does not match this scenario's sample archive.")
        if (event.get("source") == "page_raf_readonly_data_v1" or event.get("coverage_scope") == "render_frame"
                or event.get("capture", {}).get("host_bounds_scope") == "whole_collection_not_individual_frame"):
            raise ActionTimingEvidenceError("Action timing cannot use whole-collection host bounds as per-frame observation times.")
        owner = event.get("action_index")
        if type(owner) is not int or owner not in owners:
            raise ActionTimingEvidenceError("Action timing sample lacks its native action/document binding.")
        if event.get("page_clock", {}).get("time_origin_ms", origin) != origin:
            raise ActionTimingEvidenceError("Action timing sample crosses the original document.")
    else:
        raise ActionTimingEvidenceError("Action timing state requires an event_index or sample_index.")
    start, end = _interval(event.get("capture", {}).get("observation", {}))
    action_index = event.get("action_index")
    if event.get("stage") == "sample":
        before, after = _interval(actions[action_index])
        if not before <= start <= end <= after:
            raise ActionTimingEvidenceError("Action timing sample lies outside its actual native action.")
    elif event.get("stage") == "action":
        if (type(action_index) is not int or action_index not in owners
                or start < _interval(actions[action_index])[1]):
            raise ActionTimingEvidenceError("Action timing event observation precedes its own native action.")
    elif event.get("stage") not in {"original", "prepared"}:
        raise ActionTimingEvidenceError("Action timing state is not a native observation.")
    return {"ref": ref, "event": event, "start": start, "end": end}


def _pending_lower_bound(binding, atom, resolved, observations, trigger, evidence_route):
    pending = binding.pending_snapshot
    if pending is None:
        return None, [], "No reviewed fresh, monotonic pending-state route is frozen."
    kinds = {entry["kind"] for entry in selected_evidence_requirements(atom, evidence_route)}
    if "source" not in kinds:
        return None, [], "Pending-state timing requires source evidence in the selected frozen evidence route."
    for source in pending.monotonicity_source_refs + pending.snapshot_source_refs:
        expected = source.model_dump()
        if not any(ref == expected and event.get("stage") == "source"
                   and event.get("source_quote") == source.quote for ref, event in resolved):
            return None, [], "Pending-state timing needs every frozen exact source reference in this check."
    cited = [row for row in observations if row["cited"] and row["start"] >= trigger[1]
             and _matches(row["event"].get("state"), pending.pending)]
    prior_tick, completed = None, False
    for row in sorted(observations, key=lambda item: (item["start"], item["end"])):
        if row["end"] < trigger[0]:
            continue
        state = row["event"].get("state")
        is_pending, is_complete = _matches(state, pending.pending), _matches(state, binding.completion)
        tick = _value(state, pending.tick_path)
        if is_pending and (is_complete or completed):
            return None, [], "Complete runtime contradicts the reviewed monotonic pending/completion path."
        completed = completed or is_complete
        if _number(tick):
            if tick < 0 or (prior_tick is not None and tick < prior_tick):
                return None, [], "Complete runtime shows a reversed/reset snapshot tick."
            prior_tick = tick
        elif is_pending or is_complete:
            return None, [], "Pending/completion observations lack the reviewed snapshot tick."
    best, refs = None, []
    for first in cited:
        first_tick = _value(first["event"].get("state"), pending.tick_path)
        for second in cited:
            second_tick = _value(second["event"].get("state"), pending.tick_path)
            if (first["end"] <= second["start"] and _number(first_tick) and _number(second_tick)
                    and first_tick < second_tick):
                lower = _difference(first["start"], trigger[1], -1)
                if best is None or lower > best:
                    best, refs = max(0, lower), [first["ref"], second["ref"]]
    return best, refs, None if best is not None else "Two cited pending snapshots with strictly increasing ticks are required."


def derive_action_timing_bounds(binding, atom, resolved, runtime, *, evidence_route=None):
    """Derive host bounds, or raise ActionTimingEvidenceError for invalid context.

    Insufficient upper/lower evidence is recorded as None with a gap. Passing None
    as the binding returns None and leaves ordinary checks entirely unchanged.
    This diagnostic can be archived separately; no judge-supplied number is used.
    """
    if binding is None:
        return None
    if not isinstance(binding, ActionResponse):
        binding = ActionResponse.model_validate(binding)
    context = _context(binding, atom, resolved, runtime)
    requirements = selected_evidence_requirements(atom, evidence_route)
    kinds = {entry["kind"] for entry in requirements}
    if not {"state", "event"} <= kinds:
        raise ActionTimingEvidenceError("Action timing needs state and event evidence in the selected frozen route.")
    if any(entry["kind"] == "video" or (entry["kind"] == "image" and entry.get("temporal_role") != "context")
           for entry in requirements):
        raise ActionTimingEvidenceError(
            "A state action-response binding cannot prove a rendered deadline; only context images may accompany this route.")
    trigger, trigger_ref = context[-2:]
    # Resolve every observation, including uncited records, to prevent selecting
    # only the pending fragments of a completed or reversed trajectory.
    cited_refs = [ref for ref, _ in resolved if ref.get("kind") == "state"]
    observations = []
    for collection, key in (("events", "event_index"), ("samples", "sample_index")):
        for index, event in enumerate(runtime.get(collection, [])):
            if event.get("state") in (None, {}, [], ""):
                continue
            ref = {"kind": "state", key: index}
            row = _observation(ref, event, runtime, context)
            row["cited"] = ref in cited_refs
            observations.append(row)
    # Also reject a forged/cross-scenario resolved pointer, even if its index
    # happens to match a genuine archive record included above.
    for ref, event in resolved:
        if ref.get("kind") == "state":
            _observation(ref, event, runtime, context)
    complete = [row for row in observations if _matches(row["event"].get("state"), binding.completion)]
    if any(row["end"] <= trigger[0] for row in complete):
        raise ActionTimingEvidenceError("Completion was already observed before this input; it is not a bound response.")
    eligible = [row for row in complete if row["cited"] and row["start"] >= trigger[1]]
    upper_row = min(eligible, key=lambda row: row["end"], default=None)
    upper = _difference(upper_row["end"], trigger[0], 1) if upper_row else None
    lower, lower_refs, lower_gap = _pending_lower_bound(
        binding, atom, resolved, observations, trigger, evidence_route)
    return {
        "basis": "host_action_response_bounds", "clock": "host_monotonic_ms",
        "timestamp_quantization_ms": float(_QUANTIZATION),
        "deadline_ms": binding.deadline_ms, "action_index": binding.action_index,
        "input_edge_index": binding.input_edge_index, "trigger_ref": deepcopy(trigger_ref),
        "trigger_interval_ms": list(trigger),
        "upper_bound_ms": upper, "completion_ref": deepcopy(upper_row["ref"]) if upper_row else None,
        "lower_bound_ms": lower, "pending_refs": deepcopy(lower_refs), "lower_bound_gap": lower_gap,
    }


def action_response_gap(binding, atom, resolved, runtime, status, *, evidence_route=None):
    """Return a verdict gap or None; UNKNOWN makes no timing claim to validate."""
    if binding is None or status == "UNKNOWN":
        return None
    try:
        bounds = derive_action_timing_bounds(binding, atom, resolved, runtime, evidence_route=evidence_route)
    except (ActionTimingEvidenceError, ValueError) as error:
        return str(error)
    except (AttributeError, KeyError, TypeError):
        return "Action timing requires well-formed native runtime records."
    if status == "PASS":
        if bounds["upper_bound_ms"] is None:
            return "Action deadline PASS needs a cited completed native state after the frozen input edge."
        if bounds["upper_bound_ms"] > bounds["deadline_ms"]:
            return "The observed response upper bound exceeds the deadline; obtain earlier evidence or use UNKNOWN."
    elif status == "FAIL":
        if bounds["lower_bound_ms"] is None:
            return ("A late first success is only an upper bound, not proof of timeout. "
                    + bounds["lower_bound_gap"])
        if bounds["lower_bound_ms"] <= bounds["deadline_ms"]:
            return "The response lower bound does not exceed the deadline; the timing violation is unproven."
    else:
        return "Unsupported action timing verdict status."
    return None
