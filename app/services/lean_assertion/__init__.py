"""Plan and execute assertions on exported game state.

A model plans keyboard inputs and read-only predicates for a group of atoms.
The host steps through the plan and evaluates the predicates against
``window.__arena_state`` or a trace. Other channels handle atoms that
require additional evidence.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL_EXPR_JS = (HERE / "eval_expr.js").read_text(encoding="utf-8")
STEPPED_CLOCK_JS = (HERE / "stepped_clock.js").read_text(encoding="utf-8")

# Reasons a plan can be infeasible; each maps to a different evaluator.
INFEASIBLE_ROUTES = {
    "needs_visual": "route to the screenshot/VLM pass",
    "needs_geometry": "route to the scene-graph geometry probe",
    "needs_source": "route to the static source pass",
    "needs_many_trials": "route to the repeated-trial statistics pass",
    "state_field_missing": "the game does not export the needed field; record the gap",
    "precondition_unreachable": "needs a deeper arrival (closed-loop controller) or a longer script",
    "needs_fixture": "the atom requires state injection the harness does not authorize",
    "unclear": "the atom text does not pin down a checkable outcome",
}

VERDICT_DECISIVE = ("PASS", "FAIL")


def plan_prompt(*, task_prompt: str, schema_snapshots: dict, atoms: list[dict]) -> str:
    """The single LLM instruction for turning atoms into keyboard scripts plus state assertions.

    Kept as one exported function so the caller can reuse its own task prompt and the artifact's
    real state snapshots; the code book is deliberately explicit about what is forbidden.
    """
    lines = [
        "You write state assertions for a browser game evaluation. You may ONLY send keyboard events",
        "and read window.__arena_state. You may not modify state, call game functions, read the DOM,",
        "take screenshots, or read source code. If an atom needs any of those, mark it infeasible.",
        "",
        "The game clock is stepped by the host one frame at a time (1/60 s), so input timing is exact.",
        "",
        "MANDATORY: the very first step must start the game from its ready screen",
        '  ({"press": "Enter", "hold_frames": 2} for most games; check the task prompt for the key).',
        "Verify that the running or playing phase was reached before checking its preconditions.",
        "If a precondition requires a deeper state (a score, a level, an enemy phase), say so in",
        '  "infeasible_reason": "precondition_unreachable: ..." instead of promising a state the',
        "  scripted steps cannot reach.",
        "Available steps:",
        '  {"press": "<Key>", "hold_frames": 2}   press, step N frames, release',
        '  {"hold": ["<Key>", ...], "hold_frames": 30}   hold several keys, step, release',
        '  {"wait": 60}   step 60 frames with no input',
        '  {"trace": 120, "every": 2, "assert_trace_js": "frames => ..."}   step 120 frames, sampling',
        "    every 2 frames; frames is [{t, S}] where S is the exported state at that frame.",
        "BUDGET: all steps of one plan together may step at most 9000 frames and sample at most 240",
        "  of them. The host truncates plans that exceed either limit and reports the truncation.",
        "  Reach a deep state with a reactive script, not by waiting: if 9000 frames cannot get",
        "  there, say precondition_unreachable instead of asking for more time.",
        "",
        "Keys use KeyboardEvent.code spellings (Enter, Space, KeyW, ArrowUp, ShiftLeft, Digit1...).",
        "Read the task prompt to learn this game's actual bindings; do not guess.",
        "",
        "precondition_js and assert_js are JS expressions over S (= window.__arena_state). They must",
        "return true or false and must be falsifiable: a game that lacks the feature returns false,",
        "it must not throw. Reference only fields that appear in the snapshots below, using their",
        "observed types.",
        "",
        "Every feasible plan MUST also declare assertion_kind, because a false assertion means",
        "different things and only you know which one you wrote:",
        '  "stillness"    the world must stay put. False = it moved. (positive control applies)',
        '  "invariance"   a quantity must not change across samples. False = it drifted. (same)',
        '  "reachability" a LATER state must be reached (night 2, a score, a phase). False most',
        "                 often means your steps never got there, which is not a game failure, so",
        "                 the host reports UNKNOWN instead of FAIL. Use this whenever the assertion",
        "                 names a state that is not already true at the start.",
        '  "final_state"  the end state is wrong. False = FAIL.',
        "",
        "Reply with JSON only:",
        '{"plans": [{"atom_id": "...", "feasible": true, "assertion_kind": "final_state",',
        '            "steps": [...], "precondition_js": "...", "assert_js": "...",',
        '            "record": ["field.path"], "note": "one sentence"},',
        '           {"atom_id": "...", "feasible": false, "infeasible_reason": "needs_visual: ..."}]}',
        "Exactly one entry per input atom. feasible=false must start its reason with one of: "
        + ", ".join(sorted(INFEASIBLE_ROUTES)) + ".",
        "",
        "=== TASK PROMPT ===",
        task_prompt,
        "",
        "=== REAL EXPORTED-STATE SNAPSHOTS (this artifact) ===",
    ]
    for name, snapshot in schema_snapshots.items():
        lines.append(f"{name}: " + json.dumps(snapshot, ensure_ascii=False)[:6000])
    lines += ["", "=== ATOMS ==="]
    for index, atom in enumerate(atoms, 1):
        lines.append(json.dumps(_prompt_atom(index, atom), ensure_ascii=False))
    return "\n".join(lines)


def _prompt_atom(index: int, atom: dict) -> dict:
    """Prepare planner fields and label values supplied by the frozen contract."""
    contract = atom.get("contract") or {}
    tolerance = contract.get("tolerance") or {}
    conditions = contract.get("conditions") or []
    target = contract.get("target") or {}

    def pick(name, fallback):
        value = atom.get(name)
        return value if value not in (None, "", []) else fallback

    facts = {
        "check": pick("check", target.get("identity_rule") or (atom.get("template") or {}).get("observable")),
        "when": pick("when", "; ".join(str(c) for c in conditions) or
                     (contract.get("observation") or {}).get("start")),
        "do": pick("do", contract.get("input_or_trigger")),
        "expect": pick("expect", contract.get("expected")),
        "tolerance": pick("tolerance", tolerance.get("basis") if isinstance(tolerance, dict)
                          else tolerance),
    }
    from_contract = sorted(name for name in facts if atom.get(name) in (None, "", []))
    return {
        "i": index, "atom_id": atom.get("atom_id"), "track": atom.get("track"),
        "parent_id": atom.get("parent_id"), "parent_name": atom.get("parent_name"),
        "parent_text": (atom.get("parent_text") or "")[:600],
        **{name: (value if not isinstance(value, str) else value[:300]) for name, value in facts.items()},
        "fields_from_contract": from_contract,
    }


def parse_model_json(reply, what: str = "model reply"):
    """Accept a mapping or JSON text and identify empty or malformed replies."""
    import json

    if isinstance(reply, dict):
        return reply
    text = reply if isinstance(reply, str) else ("" if reply is None else str(reply))
    if not text.strip():
        raise ValueError(f"the {what} was empty; a truncated output budget "
                         f"(reasoning_tokens == max_tokens) is the usual cause")
    try:
        return json.loads(text)
    except ValueError as error:
        raise ValueError(f"the {what} was not JSON: {text[:200]!r}") from error

def atom_text(atom: dict) -> str:
    """Read the check from a direct field, frozen contract or template."""
    direct = atom.get("check")
    if direct:
        return str(direct)
    contract = atom.get("contract") or {}
    target = contract.get("target") or {}
    return str(target.get("identity_rule")
               or (atom.get("template") or {}).get("observable")
               or contract.get("expected") or "")


def infeasible_route(reason: str) -> str:
    """Map an infeasible reason prefix to the evaluator that should own the atom."""
    head = (reason or "").split(":", 1)[0].strip()
    return INFEASIBLE_ROUTES.get(head, "unclassified")


def classify_result(verdict: str, *, feasible: bool, precondition_met: bool) -> dict:
    """Turn a raw execution outcome into (covered?, decisive?, reason for the report)."""
    if not feasible:
        return {"covered": False, "decisive": False, "reason": "not_plannable_for_state_route"}
    if verdict in VERDICT_DECISIVE:
        return {"covered": True, "decisive": True, "reason": "state_assertion"}
    if verdict == "PRECONDITION_UNMET":
        return {"covered": False, "decisive": False, "reason": "precondition_not_reached"}
    if verdict == "TARGET_NOT_REACHED":
        # The scripted run never arrived at the state the assertion names. The game may be fine;
        # the plan gave up. This is the arrival channel's problem, not a violation.
        return {"covered": False, "decisive": False, "reason": "target_state_not_reached"}
    if verdict == "NO_SAMPLES":
        # The window was empty, so the predicate was evaluated against nothing. `frames.every(...)`
        # is true for an empty array, which is how a budget-truncated trace published PASS.
        return {"covered": False, "decisive": False, "reason": "trace_window_empty"}
    if verdict == "ASSERT_ERROR":
        return {"covered": False, "decisive": False, "reason": "assertion_error"}
    if verdict == "RUNTIME_ERROR":
        return {"covered": False, "decisive": False, "reason": "runtime_error"}
    if verdict == "PLAN_DISAGREEMENT":
        # Two independent plans read the same run differently: the atom is not decidable this way.
        return {"covered": False, "decisive": False, "reason": "plan_disagreement"}
    return {"covered": True, "decisive": False, "reason": verdict.lower()}


__all__ = ["EVAL_EXPR_JS", "STEPPED_CLOCK_JS", "INFEASIBLE_ROUTES", "plan_prompt",
           "atom_text", "parse_model_json",
           "infeasible_route", "classify_result"]
