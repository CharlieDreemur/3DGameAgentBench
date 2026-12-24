"""A reviewed short-hold prerequisite, measured from native dispatch intervals."""
from math import isfinite
from decimal import Decimal
import re

from pydantic import BaseModel, ConfigDict, Field


class InputDuration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_index: int = Field(ge=0, strict=True)
    maximum_ms: float = Field(gt=0, strict=True, allow_inf_nan=False)
    contract_quote: str = Field(min_length=1, strict=True)


def frozen_duration_matches(value, quote):
    """Bind one explicit duration, not a natural-language interpretation of it."""
    quantities = re.findall(
        r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)(?:`)?\s*(milliseconds?|ms|毫秒|seconds?|secs?|s|秒)(?![A-Za-z])",
        quote, flags=re.IGNORECASE)
    durations = {Decimal(number) * (1 if unit.lower() in {
        "ms", "millisecond", "milliseconds", "毫秒"} else 1000)
        for number, unit in quantities}
    return durations == {Decimal(str(value))}


def input_duration_contract_gap(binding, atom):
    contract = atom["contract"]
    text = [contract.get("input_or_trigger", ""), contract.get("expected", ""),
            *contract.get("conditions", []), *contract.get("cases", [])]
    if not any(binding.contract_quote in value for value in text if isinstance(value, str)):
        return "input_duration.contract_quote must quote the frozen input/condition/obligation."
    if not frozen_duration_matches(binding.maximum_ms, binding.contract_quote):
        return "input_duration maximum_ms must match the single explicit duration in contract_quote."
    return None


def input_duration_bounds(binding, runtime):
    """Subtract outer endpoints; account for two clocks rounded to 0.001 ms."""
    actions = runtime.get("actions", [])
    if binding.action_index >= len(actions):
        return None
    # A repeated key-down does not start a new hold. Require all earlier explicit
    # key-down actions to be paired, rather than guessing physical-key aliases.
    held = set()
    for previous in actions[:binding.action_index]:
        action = previous.get("action", {})
        kind, key = action.get("kind"), action.get("key")
        if kind == "key_down":
            held.add(key)
        elif kind in {"key_up", "hold", "press"}:
            held.discard(key)
        elif kind == "blur" and key in held:
            # The driver records this dispatch only after releasing the key off-page.
            edges = previous.get("input_edges")
            if (isinstance(edges, list) and len(edges) == 1 and isinstance(edges[0], dict)
                    and edges[0].get("kind") == "blur" and edges[0].get("key") == key):
                held.discard(key)
    if held:
        return None
    record = actions[binding.action_index]
    edges = record.get("input_edges", [])
    action = record.get("action", {})
    if (record.get("action_index") != binding.action_index or action.get("kind") != "hold"
            or len(edges) != 2 or [edge.get("kind") for edge in edges] != ["key_down", "key_up"]
            or not action.get("key") or any(edge.get("key") != action["key"] for edge in edges)):
        return None
    stamps = [edge.get(name, {}).get("monotonic_ms") for edge in edges
              for name in ("host_start", "host_end")]
    if (any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in stamps)
            or stamps != sorted(stamps)):
        return None
    down_start, down_end, up_start, up_end = stamps
    return [round(max(0, up_start - down_end - .001), 6),
            round(up_end - down_start + .001, 6)]


def input_duration_gap(binding, atom, resolved, runtime):
    gap = input_duration_contract_gap(binding, atom)
    if gap:
        return gap
    bounds = input_duration_bounds(binding, runtime)
    if bounds is None:
        return ("Input duration needs a fresh native hold, all earlier explicit key-down actions released, "
                "and complete ordered key-down/up dispatch intervals; use UNKNOWN.")
    record = runtime["actions"][binding.action_index]
    if not any(ref["kind"] == "event" and "event_index" in ref
               and event.get("stage") == "action"
               and event.get("action_index") == binding.action_index
               and event.get("action") == record["action"] for ref, event in resolved):
        return "Input duration needs a cited event for the frozen native hold action; use UNKNOWN."
    if bounds[1] > binding.maximum_ms:
        return (f"Input duration [{bounds[0]}, {bounds[1]}] ms does not establish the frozen "
                f"maximum {binding.maximum_ms} ms prerequisite; use UNKNOWN and acquire a shorter input.")
    return None
