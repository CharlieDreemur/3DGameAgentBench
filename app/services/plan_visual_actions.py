"""Build a deterministic native-key action plan from frozen rubric atoms."""
from __future__ import annotations

import hashlib
import json
import re

SCHEMA = "visual-action-plan/v1"
MAX_ACTIONS = 12
DEFAULT_HOLD_MS = 600

NAMED_KEY_ALIASES = {
    "enter": "Enter", "return": "Enter", "回车": "Enter",
    "space": "Space", "spacebar": "Space", "空格": "Space", "空格键": "Space",
    "shift": "Shift", "tab": "Tab", "escape": "Escape", "esc": "Escape",
    "control": "Control", "ctrl": "Control", "alt": "Alt",
    "backspace": "Backspace", "delete": "Delete",
    "arrowup": "ArrowUp", "arrowdown": "ArrowDown",
    "arrowleft": "ArrowLeft", "arrowright": "ArrowRight",
}
ARROW_ALIASES = {"上": "ArrowUp", "下": "ArrowDown", "左": "ArrowLeft", "右": "ArrowRight",
                 "↑": "ArrowUp", "↓": "ArrowDown", "←": "ArrowLeft", "→": "ArrowRight"}
NAMED_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:Enter|Return|Spacebar|Space|Shift|Tab|Escape|Esc|Control|Ctrl|Alt|"
    r"Backspace|Delete|ArrowUp|ArrowDown|ArrowLeft|ArrowRight)(?![A-Za-z0-9_])|回车|空格(?:键)?",
    re.IGNORECASE)
WASD_RE = re.compile(r"(?<![A-Za-z0-9_])WASD(?![A-Za-z0-9_])", re.IGNORECASE)
SINGLE_KEY_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z])(?![A-Za-z0-9_])")
SINGLE_KEY_PREFIX_RE = re.compile(
    r"(?:按(?:下|住)?|长按|点按|短按|按键|控制键|键盘|press(?:ing|ed)?|hold(?:ing)?|tap(?:ping|ped)?|key)\s*$", re.IGNORECASE)
SINGLE_KEY_SUFFIX_RE = re.compile(r"(?:\s*键|\s+key\b)", re.IGNORECASE)
SINGLE_KEY_GROUP_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z]\s*(?:/|、|,|或(?:者)?|和|及|\bor\b)\s*)+[A-Za-z](?![A-Za-z0-9_])", re.IGNORECASE)
QUANTITY_CONTEXT_RE = re.compile(
    r"振幅|参数|变量|系数|常数|常量|质量|冲量|公式|数学|物理量|"
    r"\b(?:amplitude|parameter|variable|coefficient|constant|mass|impulse|formula)\b", re.IGNORECASE)
DIGIT_LIST_RE = re.compile(
    r"(?:数字键|number\s+keys?|press(?:\s+(?:number\s+)?keys?)?|按(?:下)?\s*(?:数字键)?)\s*"
    r"((?:\d\s*(?:、|,|/|或|和|及)\s*)*\d)(?!\d)", re.IGNORECASE)
DIGIT_SUFFIX_RE = re.compile(r"(?<![\d.])(\d)\s*键")
DIGIT_NAMED_RE = re.compile(r"(?<![A-Za-z0-9_])Digit([0-9])(?![A-Za-z0-9_])", re.IGNORECASE)
DIRECTION_LIST = r"[上下左右](?:\s*(?:/|、|和|或)\s*[上下左右]|[上下左右])*"
DIRECTION_RE = re.compile(r"(" + DIRECTION_LIST + r")\s*方向键")
REVERSE_DIRECTION_RE = re.compile(r"方向键\s*(" + DIRECTION_LIST + r")")
UNICODE_ARROW_RE = re.compile(r"[↑↓←→]")

HOLD_RE = re.compile(r"按住|长按|持续\s*(?:按|保持|持住)|press\s+and\s+hold|\bhold\b|\bheld\b",
                     re.IGNORECASE)
TAP_RE = re.compile(r"点按|短按|点\s*/\s*长按|\btap\b", re.IGNORECASE)
NEGATIVE_RE = re.compile(
    r"(?:不按|未按|尚未按|不要按|不得按|无需按|禁止按|不发送|未发送|尚未发送|"
    r"不输入|未输入|不要输入|不得输入|do\s+not\s+press|don't\s+press|without\s+pressing)"
    r"\s*(?:原生\s*)?", re.IGNORECASE)
POSITIVE_RE = re.compile(r"按|press|hold|tap", re.IGNORECASE)
RELEASE_RE = re.compile(r"(?:释放|松开|release|key\s*up)\s*(?:原生\s*)?$", re.IGNORECASE)
DURATION_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(毫秒|秒|milliseconds?|ms|seconds?|secs?|s)", re.IGNORECASE)
WAIT_RE = re.compile(
    r"(?:等待|wait(?:\s+for)?)\s*(?:约|大约|至少|approximately|about|at\s+least)?\s*"
    r"(\d+(?:\.\d+)?)\s*(毫秒|秒|milliseconds?|ms|seconds?|secs?|s)", re.IGNORECASE)
CLAUSE_DELIMITERS = "，,。；;\n"


# These acquisition instructions are not native-key/wait primitives. A trailing
# "observe/compare" must not erase the movement or conditional work before it.
UNMAPPED_ACQUISITION_RE = re.compile(
    r"走入|走进|走到|走出|驶入|驾驶|行驶|飞行|移动到|移动至|站到|站近|退到|跨过|穿过|"
    r"(?:进入|完成|赢下|输掉|击败|获得|拾取|触发|命中|死亡|结束|到期).{0,24}(?:后|再)|"
    r"\b(?:walk(?:ing)?|driv(?:e|ing)|fl(?:y|ying)|travel(?:ling|ing)?|cross(?:ing)?)\b|"
    r"\bmove\s+(?:to|into|through)\b|"
    r"\bafter\b.{0,40}\b(?:win(?:ning)?|finish(?:ing)?|collect(?:ing)?|acquir(?:e|ing)|dying)\b",
    re.IGNORECASE)

__all__ = [
    "SCHEMA",
    "MAX_ACTIONS",
    "DEFAULT_HOLD_MS",
    "NAMED_KEY_ALIASES",
    "ARROW_ALIASES",
    "NAMED_KEY_RE",
    "WASD_RE",
    "SINGLE_KEY_RE",
    "SINGLE_KEY_PREFIX_RE",
    "SINGLE_KEY_SUFFIX_RE",
    "SINGLE_KEY_GROUP_RE",
    "QUANTITY_CONTEXT_RE",
    "DIGIT_LIST_RE",
    "DIGIT_SUFFIX_RE",
    "DIGIT_NAMED_RE",
    "DIRECTION_LIST",
    "DIRECTION_RE",
    "REVERSE_DIRECTION_RE",
    "UNICODE_ARROW_RE",
    "HOLD_RE",
    "TAP_RE",
    "NEGATIVE_RE",
    "POSITIVE_RE",
    "RELEASE_RE",
    "DURATION_RE",
    "WAIT_RE",
    "CLAUSE_DELIMITERS",
    "UNMAPPED_ACQUISITION_RE",
    "plan_visual_actions",
]


def _duration_ms(number, unit):
    value = float(number)
    if unit == "秒" or unit.lower().startswith("s"):
        value *= 1000
    return int(round(value))


def _contract_texts(contract):
    for field in ("input_or_trigger", "conditions", "expected"):
        value = contract.get(field)
        if field == "conditions" and isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, str) and item.strip():
                    yield f"contract.conditions[{index}]", item
        elif isinstance(value, str) and value.strip():
            yield f"contract.{field}", value


def _is_explicit_single_key(text, match):
    start, end = match.span()
    before, after = text[:start], text[end:]
    if re.match(r"\s*\.\s*\d", after) or re.search(r"\d\s*\.\s*$", before):
        return False
    if re.match(r"\s*(?:=|\+|≤|≥|<|>|\^)", after) or re.search(r"(?:=|\+|≤|≥|<|>|\^)\s*$", before):
        return False
    clause_start, clause_end = _clause_bounds(text, start)
    if QUANTITY_CONTEXT_RE.search(text[clause_start:clause_end]):
        return False
    if SINGLE_KEY_PREFIX_RE.search(before) or SINGLE_KEY_SUFFIX_RE.match(after):
        return True
    return any(group.start() <= start and end <= group.end()
               for group in SINGLE_KEY_GROUP_RE.finditer(text))


def _key_mentions(text):
    mentions = []

    def add(position, key):
        mention = (position, key)
        if mention not in mentions:
            mentions.append(mention)

    for match in NAMED_KEY_RE.finditer(text):
        add(match.start(), NAMED_KEY_ALIASES[match.group(0).lower()])
    for match in WASD_RE.finditer(text):
        for offset, key in enumerate("WASD"):
            add(match.start() + offset, key)
    for match in SINGLE_KEY_RE.finditer(text):
        if not _is_explicit_single_key(text, match):
            continue
        add(match.start(), match.group(1).upper())
    for pattern in (DIRECTION_RE, REVERSE_DIRECTION_RE):
        for match in pattern.finditer(text):
            for direction in re.finditer(r"[上下左右]", match.group(1)):
                add(match.start(1) + direction.start(), ARROW_ALIASES[direction.group(0)])
    for match in UNICODE_ARROW_RE.finditer(text):
        add(match.start(), ARROW_ALIASES[match.group(0)])
    for match in DIGIT_LIST_RE.finditer(text):
        for digit in re.finditer(r"\d", match.group(1)):
            position = match.start(1) + digit.start()
            if re.match(r"\s*(?:毫秒|秒|milliseconds?|ms|seconds?|secs?|s)",
                        text[position + 1:], re.IGNORECASE):
                continue
            add(position, digit.group(0))
    for pattern in (DIGIT_SUFFIX_RE, DIGIT_NAMED_RE):
        for match in pattern.finditer(text):
            add(match.start(1), match.group(1))
    mentions.sort(key=lambda item: item[0])
    return mentions


def _clause_bounds(text, position):
    start = max(text.rfind(delimiter, 0, position) for delimiter in CLAUSE_DELIMITERS) + 1
    ends = [text.find(delimiter, position) for delimiter in CLAUSE_DELIMITERS]
    ends = [end for end in ends if end >= 0]
    return start, min(ends) if ends else len(text)


def _is_negated(prefix):
    negatives = list(NEGATIVE_RE.finditer(prefix))
    return bool(negatives and not POSITIVE_RE.search(prefix[negatives[-1].end():]))


def _hold_ms(text, key_start, key_end):
    clause_start, clause_end = _clause_bounds(text, key_start)
    durations = list(DURATION_RE.finditer(text, clause_start, clause_end))
    if not durations:
        return DEFAULT_HOLD_MS
    nearest = min(durations, key=lambda match: max(key_start - match.end(), match.start() - key_end, 0))
    return _duration_ms(nearest.group(1), nearest.group(2))


def _key_actions(text, start, key):
    clause_start, clause_end = _clause_bounds(text, start)
    clause = text[clause_start:clause_end]
    if not HOLD_RE.search(clause):
        return [("press", None)]
    actions = [("press", None)] if TAP_RE.search(clause) else []
    actions.append(("hold", _hold_ms(text, start, start + len(key))))
    return actions


def _merge_metadata(action, atom_id, reference):
    if atom_id not in action["source_atom_ids"]:
        action["source_atom_ids"].append(atom_id)
    if reference not in action["input_text_refs"]:
        action["input_text_refs"].append(dict(reference))


def _add_action(actions, kind, key, milliseconds, atom_id, reference):
    action = {"kind": kind}
    if key is not None:
        action["key"] = key
    if milliseconds is not None:
        action["ms"] = milliseconds
    action.update({"source_atom_ids": [], "input_text_refs": []})
    _merge_metadata(action, atom_id, reference)
    actions.append(action)


def _repeat_count(text, position, key):
    named = NAMED_KEY_RE.match(text, position)
    suffix = text[named.end() if named else position + 1:]
    match = re.match(r"\s*(?:键)?\s*(?:(\d+|一|二|两|三|四|五|六|七|八|九|十)次|(once|twice)|"
                     r"(\d+)\s+times?\b)", suffix, re.IGNORECASE)
    if not match:
        return 1
    value = next(value for value in match.groups() if value is not None)
    counts = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "once": 1, "twice": 2}
    return min(MAX_ACTIONS + 1, int(value) if value.isdigit() else counts[value.lower()])


def _unsupported_sequence(text, mentions):
    if UNMAPPED_ACQUISITION_RE.search(text):
        return "unmapped_movement_or_conditional_acquisition"
    active = [(position, key) for position, key in mentions
              if not _is_negated(text[:position]) and not RELEASE_RE.search(text[:position])]
    for (start, _), (end, _) in zip(active, active[1:]):
        between = text[start:end]
        if (re.search(r"或(?:者)?|\bor\b", between, re.IGNORECASE)
                and not any(delimiter in between for delimiter in CLAUSE_DELIMITERS)):
            return "alternative_inputs_require_explicit_branch"
    if re.search(r"(?:Shift|Ctrl|Control|Alt|[A-Z])\s*\+\s*[A-Z](?![A-Za-z])", text):
        return "concurrent_inputs_unsupported"
    if len({key for _, key in mentions}) > 1:
        if re.search(r"同时(?:按|长按|点按)|一边.*一边|simultaneously|together|"
                     r"while.*(?:press|hold|tap)|hold.*\band\s+(?:press|tap)|按住.*(?:并按|且按)",
                     text, re.IGNORECASE):
            return "concurrent_inputs_unsupported"
    if re.search(r"反复|多次|直到|重复至|repeatedly|until|several\s+times", text, re.IGNORECASE):
        return "conditional_or_unbounded_sequence"
    return None


def plan_visual_actions(spec, spec_sha256=None):
    candidates, atom_states = [], []
    for parent in spec["detailed_rubrics"]["rubrics"]:
        for atom in parent["atoms"]:
            atom_id = atom["id"]
            contract = atom.get("contract") or {}
            references = [{"atom_id": atom_id, "field": field, "text": text}
                          for field, text in _contract_texts(contract)]
            text = str(contract.get("input_or_trigger") or "")
            reference = {"atom_id": atom_id, "field": "contract.input_or_trigger", "text": text}
            mentions = _key_mentions(text)
            unsupported = _unsupported_sequence(text, mentions)
            has_explicit_key = False
            if not unsupported:
                events = [(position, 0, key) for position, key in mentions]
                events.extend((match.start(), 1, _duration_ms(match.group(1), match.group(2)))
                              for match in WAIT_RE.finditer(text))
                for position, event_kind, value in sorted(events, key=lambda event: (event[0], event[1])):
                    if event_kind == 1:
                        _add_action(candidates, "wait", None, value, atom_id, reference)
                        continue
                    if _is_negated(text[:position]) or RELEASE_RE.search(text[:position]):
                        continue
                    has_explicit_key = True
                    for _ in range(_repeat_count(text, position, value)):
                        for kind, milliseconds in _key_actions(text, position, value):
                            _add_action(candidates, kind, value, milliseconds, atom_id, reference)
            atom_states.append({"atom_id": atom_id, "has_explicit_key": has_explicit_key,
                                "input_text_refs": references, "unsupported": unsupported})

    # Do not inject start/reset keys: they can invalidate Ready-state or ordered triggers.
    actions, omitted = candidates[:MAX_ACTIONS], candidates[MAX_ACTIONS:]
    omitted_ids = {id(action) for action in omitted}
    atom_coverage, uncovered = [], []
    for state in atom_states:
        atom_id = state["atom_id"]
        atom_actions = [action for action in candidates if atom_id in action["source_atom_ids"]]
        covered_indices = [index for index, action in enumerate(actions)
                           if atom_id in action["source_atom_ids"]]
        reason = None
        if state["unsupported"]:
            status, reason = "uncovered", state["unsupported"]
        elif not state["has_explicit_key"] and not atom_actions:
            status, reason = "uncovered", "no_explicit_native_key"
        elif any(id(action) in omitted_ids for action in atom_actions):
            status, reason = "partial", "actions_truncated"
        elif not state["has_explicit_key"]:
            status, reason = "partial", "wait_only"
        else:
            status = "covered"
        row = {"atom_id": atom_id, "status": status, "covered_action_indices": covered_indices}
        if reason:
            row["reason"] = reason
        atom_coverage.append(row)
        if status == "uncovered":
            uncovered.append({"atom_id": atom_id, "reason": reason,
                              "input_text_refs": state["input_text_refs"]})
    plan = {"schema": SCHEMA, "spec_sha256": spec_sha256, "formal_ranking": False,
            "action_count": len(actions), "actions": actions, "atom_coverage": atom_coverage,
            "uncovered": uncovered, "uncovered_count": len(uncovered), "truncated": bool(omitted),
            "omitted_action_count": len(omitted),
            "coverage_semantics": "action_mapping_only; preconditions and observation coverage require execution evidence",
            "judgment_policy": "single_atom; shared execution does not share verdicts"}
    canonical = json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    plan["plan_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return plan
