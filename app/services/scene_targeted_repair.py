"""Repair scenes flagged by an advisory audit.

Preserve accepted scenes and their insertions, merge the builder's patch
for flagged cases, then re-audit repaired scenes and all insertions.
If the repair budget runs out, withhold scenes that still have defects.
These functions operate on JSON-compatible data in memory.
"""
from __future__ import annotations

import copy
import json
import re

TARGETED_BUILD_RULES = """
TARGETED REPAIR (request.targeted_repair is present): an independent audit already accepted the
carried_forward scenarios together with the first frozen_insertion_count insertions of
request.previous_candidate. Repair ONLY request.targeted_repair.flagged_scenario_ids, using
repair_feedback. Return a PATCH in the same schema:
- insertions: ONLY new insertions. The host keeps every frozen insertion verbatim and first. Never
  repeat, edit, redefine, overwrite, wrap or mutate anything a frozen insertion defines; put new
  or corrected adapter code under new, unique names. For example, keep window.__evalHarness as it
  is and add window.__evalRepair1 holding only the corrected helpers, then point the repaired
  scenario at it. (If you do replace a frozen definition anyway, every accepted scenario that uses
  it loses its acceptance and is audited again.)
- scenarios: ONLY corrected scenarios replacing the flagged ones. A flagged scenario may be split
  into several with new unique ids, but every id in keep_flagged_ids must still be returned (a
  carried_forward scenario depends on it), and every case in keep_flagged_cases must be covered by
  one of your scenarios, never declared unplannable (an accepted check uses it as a prerequisite). Never return or change a carried_forward scenario; a
  repaired scenario may name one in depends_on.
- unplannable: only flagged_cases (or open_unplannable_cases) that genuinely have no safe
  feasible native route.
Every flagged case must be covered exactly once, by your scenarios or by unplannable. A case in
open_unplannable_cases (an earlier unplannable declaration the audit may dispute) may instead be
covered by one of your scenarios; its declaration is then dropped. Do not cover any other case.
"""

TARGETED_REVIEW_RULES = """
TARGETED RE-AUDIT (request.targeted_repair is present): audit EVERY scenario in plan.json and list
exactly those in checked_scenario_ids. plan.json holds the repaired scenarios, any accepted
scenario that uses a definition the repair changed, every insertion, and the unplannable
declarations for flagged cases. The host states below which insertions are frozen and which
accepted scenarios are in scope. Accepted scenarios that are not in plan.json were audited with the
frozen insertions and are out of scope. Audit the NEW insertions for bridge safety. A new insertion
may redefine or extend a definition from a frozen insertion: the host has then put every accepted
scenario that uses it into plan.json, so audit those scenarios against the code as it now runs.
Report as an adapter issue with empty scenario_ids only an unsafe or active-on-load effect, or a
defect the new insertions cause in an accepted scenario that is NOT in plan.json.
"""


def targeted_review_scope(plan, scope_ids, frozen_count, rescoped_ids):
    """Host facts for the scoped re-audit, appended to its prompt (request.json is frozen earlier)."""
    return ("\nHOST SCOPE FOR THIS RE-AUDIT: plan.json insertions 0.." + str(frozen_count - 1)
            + " are frozen (already audited); insertions " + str(frozen_count) + " and later are new. "
            if frozen_count else "\nHOST SCOPE FOR THIS RE-AUDIT: every insertion in plan.json is new. ") + (
            "Scenarios to audit: " + json.dumps([s["id"] for s in plan["scenarios"] if s["id"] in scope_ids])
            + ". Of these, previously accepted scenarios re-audited because the repair changed a "
              "definition they use" + (", or because they hold a segment of a re-audited segmented case"
                                       if any(c.get("segment") is not None for s in plan["scenarios"]
                                              for c in s.get("atomic_checks") or []) else "")
            + ": " + json.dumps(list(rescoped_ids)) + ".\n")


def case_key(row):
    return row["atom_id"], row["case_id"]


def scenario_cases(scenario):
    return [{"atom_id": c["atom_id"], "case_id": c["case_id"],
             "criterion_id": c.get("criterion_id") or scenario["criterion_id"]}
            for c in scenario.get("atomic_checks") or []]


def segment_scenes(plan, scenario_ids):
    """`scenario_ids` and every scene of `plan` holding a segment of a case one of them segments.

    A segmented case (policy segmented_cases) is flagged, rescoped and re-planned as a whole, so a
    carried scene never holds a segment of a flagged case. Transitive: such a scene may segment
    another case.
    """
    groups = {}
    for scene in plan["scenarios"]:
        for check in scene.get("atomic_checks") or []:
            if check.get("segment") is not None:
                groups.setdefault(case_key(check), set()).add(scene["id"])
    closed = set(scenario_ids)
    while True:
        grown = closed.union(*(ids for ids in groups.values() if ids & closed))
        if grown == closed:
            return closed
        closed = grown


def audit_partition(plan, audit, scope_ids, *, allow_uncertain_bridge: bool = False):
    """Split the in-scope scenes of an audited plan into (clean, flagged) and report global issues.

    A global issue is an unsafe bridge (or uncertain when not downgraded) or an adapter finding with
    no scenario scope. A flagged scene flags every scene holding a segment of a case it segments
    (segment_scenes).
    """
    bridge_bad = audit["bridge_safety"] == "unsafe" or (
        audit["bridge_safety"] == "uncertain" and not allow_uncertain_bridge
    )
    global_issue = bridge_bad or any(
        issue["kind"] == "adapter" and not issue["scenario_ids"] for issue in audit["issues"])
    flagged = segment_scenes(plan, {sid for issue in audit["issues"] if issue["kind"] == "adapter"
                                    for sid in issue["scenario_ids"]})
    scope = [s["id"] for s in plan["scenarios"] if s["id"] in scope_ids]
    return ([sid for sid in scope if sid not in flagged],
            [sid for sid in scope if sid in flagged], global_issue)


def _non_adapter_findings(audit, keep_ids):
    """Measurement/specification findings that stay attached to accepted scenes (or are global)."""
    kept = []
    for issue in audit["issues"]:
        if issue["kind"] == "adapter":
            continue
        ids = [sid for sid in issue["scenario_ids"] if sid in keep_ids]
        if issue["scenario_ids"] and not ids:
            continue
        kept.append({**copy.deepcopy(issue), "scenario_ids": ids})
    return kept


def combine_audit(findings, plan, audit):
    """One audit covering every scene of `plan`: carried findings plus the latest scoped audit."""
    ids = [s["id"] for s in plan["scenarios"]]
    present = set(ids)
    issues = []
    for issue in list(findings) + list(audit["issues"]):
        sids = [sid for sid in issue["scenario_ids"] if sid in present]
        if issue["scenario_ids"] and not sids:
            continue
        issues.append({**copy.deepcopy(issue), "scenario_ids": sids})
    return {"checked_scenario_ids": ids, "bridge_safety": audit["bridge_safety"],
            "bridge_reason": audit["bridge_reason"], "issues": issues}


def _state(plan, audit, carried_ids, flagged_ids, findings):
    by_id = {s["id"]: s for s in plan["scenarios"]}
    # A flagged scene holding a segment that no scene-level finding names (only expanded to, or named
    # for some checks only) still ran its other checks in this plan: a later audit that names it is a
    # regression, as for a carried scene.
    scene_level = {sid for issue in audit["issues"] if issue["kind"] == "adapter" and not issue.get("affected_checks")
                   for sid in issue["scenario_ids"]}
    holds_segment = {s["id"] for s in plan["scenarios"]
                     if any(c.get("segment") is not None for c in s.get("atomic_checks") or [])}
    siblings = [sid for sid in flagged_ids if sid in holds_segment and sid not in scene_level]
    return {
        "carried": [copy.deepcopy(by_id[sid]) for sid in (s["id"] for s in plan["scenarios"])
                    if sid in carried_ids],
        "flagged": [copy.deepcopy(by_id[sid]) for sid in flagged_ids],
        # Insertions are frozen only to protect accepted scenes; with none, the patch may replace them.
        "frozen_insertions": copy.deepcopy(plan.get("insertions") or []) if carried_ids else [],
        "unplannable": copy.deepcopy(plan.get("unplannable") or []),
        "findings": findings,
        # The last audited plan and its complete audit: the fallback if a later repair fails.
        "plan": copy.deepcopy(plan),
        "audit": copy.deepcopy(audit),
        **({"segment_siblings": siblings} if siblings else {}),
    }


def findings_outside(state, scope_ids):
    """Carried findings for the scenes a scoped re-audit did not cover (rescoped ones lose theirs)."""
    return _non_adapter_findings({"issues": state["findings"]},
                                 {s["id"] for s in state["carried"]} - set(scope_ids))


def start_state(plan, audit, *, allow_uncertain_bridge: bool = False):
    """State after auditing a complete plan whose adapter findings are all scene-scoped."""
    clean, flagged, global_issue = audit_partition(
        plan, audit, {s["id"] for s in plan["scenarios"]},
        allow_uncertain_bridge=allow_uncertain_bridge,
    )
    if global_issue:
        raise ValueError("a global adapter finding cannot start a targeted repair")
    return _state(plan, audit, set(clean), flagged, _non_adapter_findings(audit, set(clean)))


def advance_state(state, merged, scoped_audit, scope_ids, *, allow_uncertain_bridge: bool = False):
    """State after auditing a merged plan: accepted repaired scenes join the carried ones."""
    clean, flagged, global_issue = audit_partition(
        merged, scoped_audit, scope_ids, allow_uncertain_bridge=allow_uncertain_bridge
    )
    if global_issue:
        raise ValueError("a global adapter finding cannot advance a targeted repair")
    still_carried = {s["id"] for s in state["carried"]} - set(scope_ids)
    old = findings_outside(state, scope_ids)
    findings = old + _non_adapter_findings(scoped_audit, set(clean))
    return _state(merged, combine_audit(old, merged, scoped_audit),
                  still_carried | set(clean), flagged, findings)


def capture_failure_state(plan, audit, scenario_id, *, allow_uncertain_bridge: bool = False):
    """State after the scene `scenario_id` of an accepted plan failed host acquisition."""
    ids = [s["id"] for s in plan["scenarios"]]
    if scenario_id not in ids:
        raise ValueError("capture failure names an unknown scenario")
    audit = withhold(audit, scenario_id)
    flagged = segment_scenes(plan, {scenario_id})   # the scene and its segments' sibling scenes
    carried = {sid for sid in ids if sid not in flagged}
    clean, _, global_issue = audit_partition(
        plan, audit, carried, allow_uncertain_bridge=allow_uncertain_bridge
    )
    if global_issue or set(clean) != carried:
        raise ValueError("only a plan whose other scenes were all accepted can repair one capture")
    return _state(plan, audit, carried, [sid for sid in ids if sid in flagged],
                  _non_adapter_findings(audit, carried))


WITHHELD_CAPTURE_REASON = ("Host acquisition failure in an earlier execution of this accepted scene; "
                           "withheld as an evaluator error (not an audit finding and not a game verdict). "
                           "The diagnostic is kept in host-only files.")


WITHHELD_OVERSIZE_REASON = ("The captured evidence of this accepted scene exceeded the judgment input budget "
                            "in an earlier execution; withheld as an evaluator error (not an audit finding and "
                            "not a game verdict). The size measurement is kept in host-only files.")


def withhold(audit, scenario_id, reason=WITHHELD_CAPTURE_REASON):
    """Audit copy that withholds one scene as an evaluator error (host-observed, not audited).

    The reason is fixed text: the judge reads this audit, and runtime diagnostics from an earlier
    execution must not reach it.
    """
    audit = copy.deepcopy(audit)
    audit["issues"].append({"kind": "adapter", "scenario_ids": [scenario_id], "reason": reason})
    return audit


def required_flagged_cases(state):
    """Flagged cases an accepted scene names as a check prerequisite: they must stay planned."""
    flagged = {case_key(c) for s in state["flagged"] for c in scenario_cases(s)}
    return sorted({case_key(p) for s in state["carried"] for c in s.get("atomic_checks") or []
                   for p in c.get("prerequisites") or []} & flagged)


def targeted_request(state):
    """The request.targeted_repair block for a patch build and its scoped re-audit."""
    flagged_ids = [s["id"] for s in state["flagged"]]
    needed = {dep for s in state["carried"] for dep in s.get("depends_on") or []}
    return {
        "flagged_scenario_ids": flagged_ids,
        "keep_flagged_ids": [sid for sid in flagged_ids if sid in needed],
        "keep_flagged_cases": [{"atom_id": key[0], "case_id": key[1]} for key in required_flagged_cases(state)],
        # Once per case: the segments of a segmented case are flagged together.
        "flagged_cases": list({case_key(case): case for s in state["flagged"]
                               for case in scenario_cases(s)}.values()),
        "open_unplannable_cases": [{"atom_id": u["atom_id"], "case_id": u["case_id"]}
                                   for u in state["unplannable"]],
        "carried_forward_scenario_ids": [s["id"] for s in state["carried"]],
        "carried_forward_scenarios": copy.deepcopy(state["carried"]),
        "frozen_insertion_count": len(state["frozen_insertions"]),
    }


_NAME = r"[A-Za-z_$][\w$]*"
_GLOBAL = r"\b(?:window|globalThis|self)"
# Any assignment operator (=, +=, ||=, ??=, **=, >>>=, ...), never ==, === or =>.
_ASSIGN = r"\s*(?:\*\*|<<|>>>?|&&|\|\||\?\?|[-+*/%&|^])?=(?![=>])"
_GLOBAL_DEFINITIONS = [
    re.compile(_GLOBAL + r"\s*\.\s*(" + _NAME + r")" + _ASSIGN),
    re.compile(_GLOBAL + r"\s*\[\s*['\"`](" + _NAME + r")['\"`]\s*\]" + _ASSIGN),
    re.compile(r"\bObject\s*\.\s*defineProperty\s*\(\s*" + _GLOBAL + r"\s*,\s*['\"`](" + _NAME + r")['\"`]"),
]
_DECLARATION = re.compile(r"(?<![\w$.])(?:var|let|const|function\*?|class)\s+(" + _NAME + r")")


def _top_level(code):
    """The code with every brace-nested region blanked, so only <script>-level text remains.

    String and comment contents never count as braces. This is a lexical approximation, enough
    to tell a script-level `var X` (a global) from a local inside a function or IIFE.
    """
    out, depth, index, size = [], 0, 0, len(code)
    while index < size:
        char = code[index]
        if char in "'\"`":
            end = index + 1
            while end < size and code[end] != char:
                end += 2 if code[end] == "\\" else 1
            out.append(" " * (end + 1 - index))
            index = end + 1
            continue
        if code.startswith("//", index) or code.startswith("/*", index):
            end = code.find("\n" if code[index + 1] == "/" else "*/", index + 2)
            end = size if end < 0 else end + (0 if code[index + 1] == "/" else 2)
            out.append(" " * (end - index))
            index = end
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        out.append(char if depth == 0 and char not in "{}" else " ")
        index += 1
    return "".join(out)


def global_definitions(code):
    """Names an insertion defines on the global object: window/globalThis/self.NAME assignments
    anywhere, and script-level var/let/const/function/class declarations."""
    code = code or ""
    names = set().union(*(set(pattern.findall(code)) for pattern in _GLOBAL_DEFINITIONS))
    for block in re.split(r"<\s*/?\s*script\b[^>]*>", code, flags=re.IGNORECASE):
        names |= set(_DECLARATION.findall(_top_level(block)))
    return names


def _word(name):
    return r"(?<![\w$])" + re.escape(name) + r"(?![\w$])"


def mutated_globals(code, names):
    """Of `names`, those the code redefines or mutates (NAME.x = ..., delete NAME.x, Object.assign(NAME))."""
    code = code or ""
    touched = global_definitions(code) & set(names)
    for name in names:
        word = _word(name)
        prefix = r"(?:" + _GLOBAL + r"\s*\.\s*)?"
        member = r"\s*(?:\.\s*[\w$]+|\[[^\]]*\])+"
        if (re.search(prefix + word + member + _ASSIGN, code)
                or re.search(r"\bdelete\s+" + prefix + word, code)
                or re.search(r"\bObject\s*\.\s*(?:assign|defineProperty|defineProperties|setPrototypeOf)"
                             r"\s*\(\s*" + prefix + word, code)):
            touched.add(name)
    return touched


def _scene_code(value):
    """Every JavaScript string of a scenario (boot_js, prepare_js, observe_js, actions[].until_js, ...)."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith("_js") and isinstance(item, str):
                yield item
            else:
                yield from _scene_code(item)
    elif isinstance(value, list):
        for item in value:
            yield from _scene_code(item)


def scene_uses(scene, names):
    """Of `names`, the globals the scenario's own JavaScript references (not prose, not .properties)."""
    code = "\n".join(_scene_code(scene))
    used = set()
    for name in names:
        bare = r"(?<![\w$.])" + re.escape(name) + r"(?![\w$])"
        qualified = (_GLOBAL + r"\s*(?:\.\s*" + re.escape(name) + r"(?![\w$])|\[\s*['\"`]"
                     + re.escape(name) + r"['\"`]\s*\])")
        if re.search(bare, code) or re.search(qualified, code):
            used.add(name)
    return used


def _prerequisite_scenes(scenario, owners):
    """Scenes this scene must follow: depends_on plus owners of its checks' prerequisite cases."""
    needed = set(scenario.get("depends_on") or [])
    for check in scenario.get("atomic_checks") or []:
        for prerequisite in check.get("prerequisites") or []:
            needed.update(owner for owner in owners.get(case_key(prerequisite), ())
                          if owner != scenario["id"])
    return needed


def _dependency_order(scenarios):
    """Stable topological order: a scene comes after every present scene it depends on."""
    owners = {}   # case -> its scenes: several only for a segmented case
    for s in scenarios:
        for c in s.get("atomic_checks") or []:
            owners.setdefault(case_key(c), []).append(s["id"])
    present = {s["id"] for s in scenarios}
    needs = {s["id"]: _prerequisite_scenes(s, owners) & present for s in scenarios}
    done, ordered, pending = set(), [], list(scenarios)
    while pending:
        for index, scenario in enumerate(pending):
            if needs[scenario["id"]] <= done:
                ordered.append(scenario)
                done.add(scenario["id"])
                del pending[index]
                break
        else:  # A cycle: keep the remainder; coverage validation reports it.
            ordered.extend(pending)
            break
    return ordered


def merge_patch(state, patch):
    """Merge a builder patch into the carried plan.

    Returns (merged_plan, review_scope_ids, record). The scope is the repaired scenes plus any
    accepted scene that uses a global definition the patch redefines or mutates. Carried scenes and
    frozen insertions are restored verbatim even if the builder returned (or changed) them; the
    record lists every such decision.
    """
    carried = {s["id"]: s for s in state["carried"]}
    flagged_keys = {case_key(c) for s in state["flagged"] for c in scenario_cases(s)}
    open_keys = {case_key(u) for u in state["unplannable"]}
    frozen = state["frozen_insertions"]
    returned = patch.get("scenarios") or []
    repaired = [copy.deepcopy(s) for s in returned if s["id"] not in carried]
    duplicates = sorted({s["id"] for s in repaired if [r["id"] for r in repaired].count(s["id"]) > 1})
    if duplicates:
        raise ValueError(f"targeted repair returned duplicate scenario ids: {duplicates}")
    builder_copies = [{"scenario_id": s["id"], "identical": s == carried[s["id"]]}
                      for s in returned if s["id"] in carried]

    def code_identity(insertion):  # A reworded rationale does not change what runs.
        return insertion["path"], insertion["before"], insertion["code"]
    frozen_code = {code_identity(i) for i in frozen}
    new_insertions = [copy.deepcopy(i) for i in patch.get("insertions") or []
                      if code_identity(i) not in frozen_code]
    # Frozen insertions always stay, first and verbatim; new code runs after them. A builder that
    # redefines or mutates a frozen definition instead of adding new names (observed: it re-emitted
    # the whole window.__evalHarness bridge) changes what accepted scenes run, so every accepted
    # scene that uses such a definition is audited again. Detection over-approximates: a false
    # positive costs one extra audit, a miss is backstopped by the re-audit's global finding.
    frozen_defs = [global_definitions(i["code"]) for i in frozen]
    frozen_names = set().union(*frozen_defs) if frozen else set()
    affected = set().union(*(mutated_globals(i["code"], frozen_names) for i in new_insertions)) \
        if new_insertions else set()
    # Transitive: a frozen definition whose code uses a changed one now behaves differently too.
    while True:
        wrappers = set().union(*(names for names, insertion in zip(frozen_defs, frozen)
                                 if not names <= affected and scene_uses({"code_js": insertion["code"]}, affected))) \
            if frozen else set()
        if wrappers <= affected:
            break
        affected |= wrappers
    # The re-audit sees a segmented case whole: a rescoped segment rescopes its sibling scenes.
    rescoped = segment_scenes({"scenarios": state["carried"]},
                              {sid for sid, scene in carried.items() if scene_uses(scene, affected)})
    rescoped = [sid for sid in carried if sid in rescoped]
    carried = {sid: scene for sid, scene in carried.items() if sid not in rescoped}
    rescoped_scenes = {sid: copy.deepcopy(s) for s in state["carried"] if (sid := s["id"]) in rescoped}
    patchable = flagged_keys | open_keys
    repaired_keys = {case_key(c) for s in repaired for c in scenario_cases(s)}
    patch_unplannable = patch.get("unplannable") or []
    added = [copy.deepcopy(u) for u in patch_unplannable
             if case_key(u) in patchable and case_key(u) not in repaired_keys]
    ignored_unplannable = [copy.deepcopy(u) for u in patch_unplannable if case_key(u) not in patchable]
    missing = [key for key in required_flagged_cases(state) if key not in repaired_keys]
    if missing:
        raise ValueError(f"targeted repair must keep prerequisite cases of accepted scenes planned: {missing}")
    replaced = flagged_keys | repaired_keys | {case_key(u) for u in added}
    kept_unplannable = [u for u in state["unplannable"] if case_key(u) not in replaced]
    repaired_by_id = {s["id"]: s for s in repaired}
    ordered, placed = [], set()
    for sid in (s["id"] for s in state["plan"]["scenarios"]):
        scene = carried.get(sid) or rescoped_scenes.get(sid) or repaired_by_id.get(sid)
        if scene is not None and sid not in placed:
            ordered.append(copy.deepcopy(scene))
            placed.add(sid)
    ordered.extend(s for s in repaired if s["id"] not in placed)
    merged = {
        "version": state["plan"].get("version", 1),
        "summary": patch.get("summary") or state["plan"].get("summary") or "",
        "insertions": copy.deepcopy(frozen) + new_insertions,
        "scenarios": _dependency_order(ordered),
        "unplannable": copy.deepcopy(kept_unplannable) + added,
    }
    record = {
        "schema": "scene-targeted-repair-merge/v1",
        "flagged_scenario_ids": [s["id"] for s in state["flagged"]],
        "carried_scenario_ids": list(carried),
        "repaired_scenario_ids": [s["id"] for s in repaired],
        "frozen_insertion_count": len(frozen),
        "new_insertion_count": len(new_insertions),
        "changed_global_definitions": sorted(affected),
        "rescoped_accepted_scenario_ids": rescoped,
        "builder_copies_of_carried_scenarios": builder_copies,
        "ignored_unplannable_outside_flagged_cases": ignored_unplannable,
        "patched_unplannable_cases": [list(case_key(u)) for u in added],
        "dropped_unplannable_also_covered": [copy.deepcopy(u) for u in patch_unplannable
                                             if case_key(u) in patchable and case_key(u) in repaired_keys],
        "covered_formerly_unplannable_cases": sorted(list(k) for k in open_keys & repaired_keys),
    }
    return merged, [s["id"] for s in repaired] + rescoped, record


def scope_plan(merged, scope_ids, audited_keys):
    """The part of a merged plan the scoped re-audit sees: repaired scenes and new declarations."""
    return {**copy.deepcopy(merged),
            "scenarios": [copy.deepcopy(s) for s in merged["scenarios"] if s["id"] in scope_ids],
            "unplannable": [copy.deepcopy(u) for u in merged.get("unplannable") or []
                            if case_key(u) in audited_keys]}


def scope_audit(raw, carried_ids):
    """Remove out-of-scope carried scenes from a scoped audit; other unknown ids stay for validation.

    Returns (audit, out_of_scope_issues). A measurement/specification issue naming only carried
    scenes is dropped (they keep the audit that accepted them). An ADAPTER issue naming a carried
    scene means the repair broke an accepted scene, so it becomes a global adapter issue: the patch
    is then rejected as a whole and the last accepted plan stays the fallback.
    """
    if not isinstance(raw, dict):
        return raw, []
    raw = copy.deepcopy(raw)
    if isinstance(raw.get("checked_scenario_ids"), list):
        raw["checked_scenario_ids"] = [sid for sid in raw["checked_scenario_ids"]
                                       if not (isinstance(sid, str) and sid in carried_ids)]
    if not isinstance(raw.get("issues"), list):
        return raw, []  # Leave a malformed audit for validation to reject.
    issues, dropped = [], []
    for issue in raw["issues"]:
        ids = issue.get("scenario_ids") if isinstance(issue, dict) else None
        if isinstance(ids, list) and ids and all(isinstance(sid, str) for sid in ids):
            outside = [sid for sid in ids if sid in carried_ids]
            kept = [sid for sid in ids if sid not in carried_ids]
            if outside:
                dropped.append(issue)
                if issue.get("kind") == "adapter":
                    issues.append({**issue, "scenario_ids": [], "reason":
                                   f"Adapter finding on accepted scenes outside the repair scope {outside}: "
                                   f"{issue.get('reason', '')}"})
            if not kept:
                continue
            issue = {**issue, "scenario_ids": kept}
        issues.append(issue)
    raw["issues"] = issues
    return raw, dropped


def capture_failure_scenario(error, scenario_ids):
    """The scene a host acquisition failure names ("<scenario id>: ..."), if any."""
    text = str(getattr(error, "detail", None) or error)
    head = text.split(":", 1)[0].strip()
    return head if head in set(scenario_ids) else None
