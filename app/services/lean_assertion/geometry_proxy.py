"""Evaluate geometric relationships when the scene graph is inaccessible.

Use exported numbers for numeric comparisons or a rendered frame for
visible relations. When neither provides the required measurement,
return UNKNOWN with ``needs_geometry_export``.
"""
from __future__ import annotations

PROXY_PROMPT = """You decide whether a geometry requirement can be answered WITHOUT the scene graph.

The host cannot read the Three.js scene in this build, so you must work from what is available:
- the exported state (numeric fields the game publishes), and/or
- one rendered screenshot.

Classify the atom into exactly one route:
  "state"      the numbers the atom compares are exported (name the fields)
  "visual"     the relation is visible in a single frame (standing on, overlapping, inside, outside)
  "unavailable" neither; the atom needs a measurement nobody publishes

Reply with JSON only:
{"route": "state" | "visual" | "unavailable",
 "fields": ["exported.field.path", ...],
 "visual_question": "one yes/no question phrasing the atom exactly (only for route=visual)",
 "visual_present": true | false,
 "tolerance": "how close counts as equal, quoted from the atom or 'not specified'",
 "reason": "one sentence"}
For "unavailable", explain which quantity is missing."""

STATE_GEOMETRY_JS = """function check(S) {
  // Placeholder replaced by the LLM-written predicate; kept here to document the shape.
  return false;
}"""


def proxy_prompt(atom: dict, exported_snapshot: dict) -> str:
    import json
    return (PROXY_PROMPT + "\n\n=== ATOM ===\n" + json.dumps(atom, ensure_ascii=False) +
            "\n\n=== EXPORTED STATE (real fields, truncated) ===\n" +
            json.dumps(exported_snapshot, ensure_ascii=False)[:6000])


def judge_from_state(fields: list, state: dict, predicate_js: str = None) -> dict:
    """Answer from exported numbers only; refuse when a named field is absent."""
    def lookup(path):
        node = state
        for part in str(path).split("."):
            if not isinstance(node, dict) or part not in node:
                return None, False
            node = node[part]
        return node, True

    missing = [f for f in fields or [] if not lookup(f)[1]]
    if missing:
        return {"status": "UNKNOWN", "unknown_reason": "state_field_missing",
                "reasoning": "the atom needs exported field(s) this build does not publish: " +
                             ", ".join(missing[:5])}
    if not predicate_js:
        return {"status": "UNKNOWN", "unknown_reason": "unclear",
                "reasoning": "fields exist but no comparison predicate was supplied"}
    from app.services.lean_assertion.repeated import _run_node_predicate
    result = _run_node_predicate("run", predicate_js, S=state, trace=[])
    if not result.get("ok"):
        return {"status": "UNKNOWN", "unknown_reason": "assertion_error",
                "reasoning": str(result.get("err"))[:200]}
    return {"status": "PASS" if result["value"] else "FAIL",
            "reasoning": "computed from exported fields: " + ", ".join(fields[:5])}


def judge_from_visual(question: str, answer: dict, present: bool = True) -> dict:
    """Answer from a rendered frame via the visual module's polarity-safe mapping."""
    from app.services.lean_assertion.visual import verdict_from_answer
    verdict = verdict_from_answer(answer, atom_says_present=present)
    if verdict["status"] == "UNKNOWN":
        return {"status": "UNKNOWN", "unknown_reason": "geometry_needs_export",
                "reasoning": "a single frame cannot establish this relation: " + verdict["reasoning"][:160]}
    return verdict


def diagnostic_for(atom: dict, outcome: dict) -> dict:
    status = outcome["status"]
    return {
        "id": f"{atom.get('atom_id')}/geometry-proxy",
        "scenario_id": "geometry_proxy",
        "criterion_id": atom.get("parent_id"),
        "atom_id": atom.get("atom_id"),
        "case_id": "geometry-proxy",
        "case_text": atom.get("check"),
        "status": status,
        "reasoning": outcome.get("reasoning", ""),
        "judgment_completed": status in ("PASS", "FAIL"),
        "unknown_reason": outcome.get("unknown_reason"),
        "evidence_refs": ([{"scenario_id": "geometry_proxy", "kind": "state", "record": "proxy-log"}]
                          if status in ("PASS", "FAIL") else []),
        "geometry_proxy": {k: v for k, v in outcome.items() if k != "reasoning"},
    }


__all__ = ["proxy_prompt", "judge_from_state", "judge_from_visual", "diagnostic_for"]
