"""Check diagnostic observation claims against available native evidence.

This verifies references and capture capabilities, not the semantic truth of a
model's description. Independent review remains necessary for accuracy claims.
"""
from __future__ import annotations

import math
import re

from app.services.failure_evidence import counterexample_gap
from app.services.plan_visual_actions import (NAMED_KEY_ALIASES, NEGATIVE_RE, WAIT_RE,
                                              _key_mentions, plan_visual_actions)


COVERAGE_PROMPT = """Also return coverage: {"trigger":"observed|not_required|missing", "branch":"observed|missing", "window":"complete|partial|not_required", "witness":"observed_fact|observed_counterexample|complete_absence", "input_indices":[], "snapshot_labels":[], "missing":[]}. Input indices are zero-based entries in evidence.inputs; cite every actual required input, preserving its order, key, duration and repetitions. Do not cite unrelated inputs. The host compares these records with input_or_trigger; unparsed/unsupported triggers cannot receive PASS/FAIL. not_required is only for an observation needing no interaction or no observation window. For PASS/FAIL, use the host-supplied required_native_inputs to select coverage.trigger: when required_native_inputs is [], coverage.trigger MUST be not_required and coverage.input_indices MUST be []; do not mark incidental navigation or unrelated inputs as required triggers. When required_native_inputs is nonempty, coverage.trigger MUST be observed and coverage.input_indices MUST cite the exact required recorded input sequence in order, preserving keys, durations and repetitions. If that sequence is unavailable, return UNKNOWN. All branch, window, witness and evidence-reference checks still apply. For matching required_native_inputs to evidence.inputs, the existing host comparator normalizes single-letter key labels to uppercase: required key R and recorded key r identify the same physical key. Do not reject an otherwise matching input solely because its single-letter key label differs in case. This rule applies only to key labels in the supported press/hold protocol; it does not describe text-entry case and does not add, infer, or change modifiers. Continue to match action kind, sequence, duration and repetitions exactly. For PASS/FAIL the trigger and branch must be established, missing must be empty, and snapshot_labels must cite the decisive evidence. For EVERY input-triggered atom, including appearance checks rather than only before/after comparisons, coverage.snapshot_labels MUST contain only observations after the COMPLETE required input sequence: every cited snapshot must have after_input_index >= the last cited required input index. Earlier baseline or supporting screenshots belong in evidence_snapshots, never in coverage.snapshot_labels. Keep those baseline screenshots available; do not remove them to satisfy this rule. A short or sparse capture cannot prove a throughout/absence claim. PASS uses observed_fact. FAIL uses observed_counterexample for an actual contradiction or complete_absence when an expected event never occurred in a fully observed window. A PASS claiming an event never occurs also requires a complete observation window. One witnessed occurrence can prove an at-least-once claim; a short no-event capture cannot disprove it. UNKNOWN may omit coverage. For console/event obligations, also supply coverage.record_indices with console or events indices into the corresponding evidence arrays. Do not invent state, event or console records. """

COVERAGE_PROMPT += """For FAIL with witness=observed_counterexample also return failure_evidence:
{"basis":"observed_counterexample","contract_quote":"exact excerpt of contract.expected",
"observed_violation":"specific contradictory value or forbidden event in the cited snapshots",
"preconditions":"native evidence for the applicable condition and trigger",
"why_not_pending":"why this is a contradiction rather than an expected event not seen yet"}.
A still-pending response in a short window is UNKNOWN when no deadline is specified.
The current diagnostic capture protocol does not verify a complete required absence window;
complete_absence cannot yield FAIL yet, even if continuous capture is self-declared.
Self-declared continuous_visual/continuous_state flags cannot establish continuous coverage
from sparse screenshots or state snapshots. Referenced console/event records for an input
trigger must fall between the required input sequence's start and the cited observation;
events emitted synchronously during a required input are valid. Explain which required
input produced each cited event; temporal membership alone does not prove causality.
These fields describe actual cited evidence; they do not authorize inventing a deadline or a counterexample. """

MISSING_COVERAGE = re.compile(
    r"never (?:actually )?(?:satisfied|entered|captured|pressed|issued|fired|executed)|"
    r"not (?:captured|exercised|covered|executed)|uncovered|unverified|"
    r"evidence (?:is|was) insufficient|cannot be confirmed|required (?:trigger|branch)[^.]{0,100}"
    r"(?:never|not|missing|absent)|"
    r"未(?:被)?(?:触发|覆盖|执行|采集|捕获|观察)|没有(?:按|触发|覆盖|执行)|"
    r"证据不足|无法确认|缺少(?:前置|分支|触发|证据)", re.IGNORECASE)

MISSING_INPUT = re.compile(r"\bno [a-z0-9_-]+ (?:keypress|press|input)s?\b", re.IGNORECASE)


UNSUPPORTED_TRIGGER = re.compile(
    r"点击|单击|双击|拖动|拖拽|滚动|滑动|触摸|鼠标|击败|完成.*后|到达|抵达|"
    r"\b(?:click|drag|scroll|swipe|touch|mouse|defeat|reach|finish|complete|reload|refresh)\b|"
    r"重新加载|重载|刷新", re.IGNORECASE)
NAVIGATION_TRIGGER = re.compile(
    r"(?:打开|加载)(?:页面|网页|\s*index\.html)|\b(?:open|load)\s+(?:the\s+)?(?:page|game|index\.html)\b|"
    r"\bnavigate\b", re.IGNORECASE)
PASSIVE_TRIGGER = re.compile(
    r"观察|查看|检查|截图|读取|核对|比较|\b(?:observe|inspect|capture|read|check|compare|screenshot)\b", re.IGNORECASE)
UNMAPPED_MOVEMENT_TRIGGER = re.compile(
    r"(?:原生|手动)(?:移动|转向)|(?:并|再|然后)(?:移动|转向)|^(?:移动|转向)|"
    r"\b(?:move|turn)\s+(?:the\s+)?player\b", re.IGNORECASE)
NEGATIVE_PRESENCE = re.compile(
    r"从不|未(?:曾)?出现|不(?:会)?出现|没有.*(?:发生|出现|报错)|无(?:错误|报错|异常)|"
    r"\bnever\b|\b(?:does|do|must|should|will)\s+not\s+(?:appear|occur|happen|show|emit|crash|error)\b|"
    r"\bno\s+(?:errors?|crashes?|exceptions?)\b|\bno\b.{0,60}\b(?:appears?|occurs?|happens?)\b", re.IGNORECASE)


def required_native_inputs(atom, trigger_mapping=None):
    """Use a spec-bound reviewed mapping only when the trigger cannot be compiled."""
    try:
        required = _compile_native_inputs(atom)
    except ValueError:
        if trigger_mapping is None:
            raise
        text = (atom.get("contract") or {}).get("input_or_trigger")
        if (not isinstance(text, str) or not text.strip() or NEGATIVE_RE.search(text)
                or _key_mentions(text) or WAIT_RE.search(text) or NAVIGATION_TRIGGER.search(text)):
            raise ValueError("trigger mapping cannot replace explicit native inputs; return UNKNOWN")
        return _mapped_native_inputs(atom, trigger_mapping)
    if trigger_mapping is not None:
        raise ValueError("trigger mapping is only allowed for an unmapped trigger, not compiled or passive inputs")
    return required


def _compile_native_inputs(atom):
    """Compile supported trigger primitives; unknown acquisition instructions stay UNKNOWN."""
    text = (atom.get("contract") or {}).get("input_or_trigger")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("trigger mapping unavailable: missing input_or_trigger; return UNKNOWN")
    if UNSUPPORTED_TRIGGER.search(text) or NEGATIVE_RE.search(text):
        raise ValueError("trigger mapping unavailable: unsupported action or input precondition; return UNKNOWN")
    value = {**atom, "id": atom.get("id") or "coverage-atom"}
    plan = plan_visual_actions({"detailed_rubrics": {"rubrics": [{"criterion_id": "coverage", "atoms": [value]}]}})
    row = plan["atom_coverage"][0]
    if plan["truncated"] or row.get("reason") not in (None, "wait_only", "no_explicit_native_key"):
        raise ValueError("trigger mapping unavailable: " + str(row.get("reason") or "actions_truncated") + "; return UNKNOWN")
    required = [{key: value for key, value in action.items() if key in {"kind", "key", "ms"}}
                for action in plan["actions"]]
    navigation = list(NAVIGATION_TRIGGER.finditer(text))
    if navigation:
        positions = [position for position, _ in _key_mentions(text)] + [m.start() for m in WAIT_RE.finditer(text)]
        if len(navigation) != 1 or positions and navigation[0].start() > min(positions):
            raise ValueError("trigger mapping unavailable: navigation ordering requires an explicit plan; return UNKNOWN")
        required = [{"kind": "navigation"}, *required]
    if not required and not PASSIVE_TRIGGER.search(text):
        raise ValueError("trigger mapping unavailable: no supported action or explicit passive observation; return UNKNOWN")
    if UNMAPPED_MOVEMENT_TRIGGER.search(text):
        raise ValueError("trigger mapping unavailable: movement needs a reviewed native action mapping; return UNKNOWN")
    return required


def _mapped_native_inputs(atom, mapping):
    text = (atom.get("contract") or {}).get("input_or_trigger")
    if not isinstance(mapping, dict) or mapping.get("input_or_trigger") != text:
        raise ValueError("trigger mapping must bind the exact input_or_trigger")
    actions = mapping.get("actions")
    if not isinstance(actions, list) or not actions:
        raise ValueError("trigger mapping requires a nonempty native action sequence")
    required = []
    for action in actions:
        if (not isinstance(action, dict) or not isinstance(action.get("kind"), str)
                or action["kind"] not in {"navigation", "press", "hold", "wait", "wheel"}):
            raise ValueError("trigger mapping has an unsupported native action")
        kind = action["kind"]
        row = {"kind": kind}
        if kind in {"press", "hold"}:
            key = action.get("key")
            if not isinstance(key, str) or not key.strip():
                raise ValueError("trigger mapping key must be a nonempty string")
            row["key"] = key
        if kind in {"hold", "wait"}:
            value = action.get("ms")
            if not _finite_timestamp(value) or kind == "hold" and value == 0:
                raise ValueError("trigger mapping duration must be finite and nonnegative (positive for hold)")
            row["ms"] = value
        if kind == "wheel":
            for field in ("x", "y", "delta_x", "delta_y"):
                value = action.get(field)
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"trigger mapping wheel requires finite {field}")
                row[field] = value
        required.append(row)
    return required


def _key_identity(value):
    text = str(value)
    return NAMED_KEY_ALIASES.get(text.lower(), text.upper() if len(text) == 1 else text)


def _matches_input(required, actual):
    if not isinstance(actual, dict) or required["kind"] != actual.get("kind"):
        return False
    if "key" in required and _key_identity(required["key"]) != _key_identity(actual.get("key")):
        return False
    if "ms" in required and (type(actual.get("ms")) not in (int, float) or actual["ms"] != required["ms"]):
        return False
    for field in ("x", "y", "delta_x", "delta_y"):
        if field in required and (type(actual.get(field)) not in (int, float) or actual[field] != required[field]):
            return False
    return True


def _validate_trigger(atom, coverage, inputs, snapshots, refs, trigger_mapping=None):
    required = required_native_inputs(atom, trigger_mapping)
    indices = coverage["input_indices"]
    if not required:
        if coverage["trigger"] != "not_required" or indices:
            raise ValueError("passive observation requires not_required and empty input_indices")
        return
    if coverage["trigger"] != "observed":
        raise ValueError("explicit trigger cannot be declared not_required; return UNKNOWN")
    if len(indices) != len(required) or any(not _matches_input(expected, inputs[index])
                                           for expected, index in zip(required, indices)):
        raise ValueError("recorded inputs do not match the required trigger order, keys, durations and repetitions; return UNKNOWN")
    after = [snapshots[label].get("after_input_index") for label in refs]
    if any(type(index) is not int or not 0 <= index < len(inputs) for index in after):
        raise ValueError("decisive snapshot lacks valid input order metadata; return UNKNOWN")
    if any(index < indices[-1] for index in after):
        raise ValueError("decisive snapshot precedes the complete required trigger; return UNKNOWN")
    # An omitted reset/extra press between required actions or before the cited
    # outcome can change the branch. Passive acquisition waits do not add key edges.
    cited = set(indices)
    if any(index not in cited and inputs[index].get("kind") != "wait"
           for index in range(indices[0], max(after) + 1)):
        raise ValueError("uncited intervening input changes the required trigger sequence; return UNKNOWN")


def _negative_presence(expected):
    # A displayed quoted string such as "No errors" is a positive text observation.
    unquoted = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'|“[^”\n]*”|「[^」\n]*」', "", expected)
    return bool(NEGATIVE_PRESENCE.search(unquoted))

def validate_coverage(atom, result, evidence, selected_evidence, risks=(), *, trigger_mapping=None):
    """Reject unsupported decisive answers; UNKNOWN remains a valid judgment."""
    if result["verdict"] == "UNKNOWN":
        return
    reasoning = str(result.get("reasoning") or "")
    if (MISSING_COVERAGE.search(reasoning)
            or MISSING_INPUT.search(reasoning) and required_native_inputs(atom, trigger_mapping)):
        raise ValueError("decisive verdict has an untriggered or uncovered branch; return UNKNOWN")
    coverage = result.get("coverage")
    if not isinstance(coverage, dict):
        raise ValueError("decisive verdict requires structured coverage")
    if coverage.get("trigger") not in {"observed", "not_required"} or coverage.get("branch") != "observed":
        raise ValueError("required trigger and branch must be observed; return UNKNOWN")
    if coverage.get("window") not in {"complete", "partial", "not_required"} or coverage.get("missing") != []:
        raise ValueError("coverage must explicitly report the window and all missing evidence")
    witnesses = {"observed_fact"} if result["verdict"] == "PASS" else {"observed_counterexample", "complete_absence"}
    if coverage.get("witness") not in witnesses:
        raise ValueError("coverage must identify an observed fact, counterexample, or complete absence")
    if result["verdict"] == "FAIL" and coverage["witness"] == "observed_counterexample":
        gap = counterexample_gap(atom, result.get("failure_evidence"))
        if gap:
            raise ValueError(gap)
    refs = coverage.get("snapshot_labels")
    if not isinstance(refs, list) or not refs or any(not isinstance(x, str) for x in refs):
        raise ValueError("coverage requires decisive snapshot labels")
    if not set(refs) <= set(result.get("evidence_snapshots") or []):
        raise ValueError("coverage references differ from decisive evidence")
    indices = coverage.get("input_indices")
    if not isinstance(indices, list) or any(type(x) is not int or x < 0 for x in indices):
        raise ValueError("coverage input_indices must be nonnegative integers")
    if indices != sorted(set(indices)):
        raise ValueError("coverage input_indices must preserve actual input order without duplicates")
    if coverage["trigger"] == "observed" and not indices:
        raise ValueError("observed trigger requires recorded input references")
    if evidence is None:
        raise ValueError("decisive coverage requires the native evidence bundle")
    inputs = evidence.get("inputs") or []
    if any(index >= len(inputs) for index in indices):
        raise ValueError("coverage references an input that was not recorded")
    snapshot_rows = evidence.get("snapshots", [])
    snapshots = {row["label"]: row for row in snapshot_rows}
    if len(snapshots) != len(snapshot_rows):
        raise ValueError("duplicate snapshot label makes evidence references ambiguous")
    if not set(refs) <= set(snapshots):
        raise ValueError("coverage references an absent snapshot")
    if indices and any(type(snapshots[label].get("after_input_index")) is int
                       and snapshots[label]["after_input_index"] < max(indices) for label in refs):
        raise ValueError("decisive snapshot precedes the claimed trigger")
    _validate_trigger(atom, coverage, inputs, snapshots, refs, trigger_mapping)
    selected = set(selected_evidence) - {"source", "code"}
    for kind in selected:
        if kind == "image":
            available = all(snapshots[label].get("path") for label in refs)
        elif kind == "state":
            available = all(isinstance(snapshots[label].get("state"), dict) and bool(snapshots[label]["state"])
                            for label in refs)
        elif kind == "console":
            available = _record_refs(coverage, evidence, "console")
        elif kind == "event":
            # Keyboard inputs and page errors are not game events.
            available = _record_refs(coverage, evidence, "events")
        elif kind == "hud":
            available = all(snapshots[label].get("hud") is not None for label in refs)
        else:
            available = False
        if not available:
            raise ValueError(f"selected {kind} evidence was not captured; return UNKNOWN")
    expected = str((atom.get("contract") or {}).get("expected") or "")
    existential = bool(re.search(r"至少(?:出现|发生)?一次|at\s+least\s+once", expected, re.IGNORECASE))
    negative_presence = _negative_presence(expected)
    if negative_presence and result["verdict"] == "FAIL" and coverage["witness"] == "complete_absence":
        raise ValueError("absence cannot falsify a negative-existence claim; cite an actual counterexample or return UNKNOWN")
    continuous = bool((atom.get("template") or {}).get("throughout"))
    window_risk = bool(set(risks) & {"temporal_coverage", "universal_claim", "window_coverage"})
    window_required = (coverage["witness"] == "complete_absence"
                       or existential and result["verdict"] == "FAIL"
                       or result["verdict"] == "PASS" and (negative_presence or continuous or window_risk and not existential))
    if window_required:
        if coverage["window"] != "complete":
            raise ValueError("this verdict requires the complete required observation window")
        if coverage["witness"] == "complete_absence":
            raise ValueError("complete_absence needs a verified required window, not self-declared capture capabilities; return UNKNOWN")
        # The pilot records discrete endpoints. A self-reported complete window
        # cannot upgrade those into a continuous observation or a universal proof.
        if "image" in selected:
            raise ValueError("sparse screenshots cannot establish continuous/window visual coverage")
        if "state" in selected:
            raise ValueError("sparse state snapshots cannot establish continuous/window state coverage")


def _record_refs(coverage, evidence, field):
    indices = (coverage.get("record_indices") or {}).get(field)
    records = evidence.get(field) or []
    if not (isinstance(indices, list) and bool(indices)
            and all(type(i) is int and 0 <= i < len(records) for i in indices)):
        return False
    required_indices = coverage["input_indices"]
    if not required_indices:
        return True
    inputs = evidence["inputs"]
    # A sequence may require events from several actions. Preserve its whole
    # interval, including synchronous events and events before a trailing wait;
    # the judge still has to establish each record's semantic relevance.
    start = inputs[required_indices[0]].get("start_ms")
    snapshots = {row["label"]: row for row in evidence.get("snapshots", [])}
    ends = [snapshots[label].get(key) for label in coverage["snapshot_labels"]
            for key in ("image_end_ms", "state_end_ms")]
    ends = [value for value in ends if _finite_timestamp(value)]
    if not _finite_timestamp(start) or not ends or max(ends) < start:
        raise ValueError(f"referenced {field} records need comparable trigger/observation timestamps; return UNKNOWN")
    for index in indices:
        at = records[index].get("at_ms") if isinstance(records[index], dict) else None
        if not _finite_timestamp(at):
            raise ValueError(f"referenced {field} record lacks a comparable timestamp; return UNKNOWN")
        if not start <= at <= max(ends):
            raise ValueError(f"referenced {field} record is outside the required trigger/observation window; return UNKNOWN")
    return True


def _finite_timestamp(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0
