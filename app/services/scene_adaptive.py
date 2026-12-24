"""Bounded visual acquisition; actor decisions are audit data, never verdicts."""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import hashlib
import json
import math
import os
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator
from pydantic.json_schema import SkipJsonSchema

from app.services.browser_keys import canonical_browser_key
from app.services.judge_provenance import atomic_write_json, verify_invocation


class AdaptivePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    harness_id: str = Field(min_length=1)
    max_decisions: int = Field(default=8, ge=1, le=46)
    decision_timeout_s: int = Field(default=120, ge=1, le=180)
    max_actions: int = Field(default=46, ge=1, le=46)
    max_batch_actions: int = Field(default=4, ge=1, le=8)
    # Outside the default Plan schema: plan_schema_for_request shows it (GAME_KEYS_SCHEMA) only to a
    # run whose policy enables actor_key_guard, so the schema of every other run is unchanged.
    game_keys: SkipJsonSchema[list[str] | None] = None

    @field_validator("game_keys")
    @classmethod
    def single_canonical_keys(cls, value):
        if value is None:
            return None
        keys = [canonical_browser_key(key) for key in value]
        if not 1 <= len(keys) <= 40 or any(not key or "+" in key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("game_keys lists 1-40 distinct single keys (an actor chord combines listed keys)")
        return keys

    @model_serializer(mode="wrap")
    def omit_absent_game_keys(self, handler):
        result = handler(self)
        if self.game_keys is None:
            # Without the guard a policy serializes exactly as before the field existed.
            result.pop("game_keys", None)
        return result


def _key_listed(key, game_keys):
    """A single letter matches either case; every other key name must match exactly."""
    if len(key) == 1 and key.isalpha():
        return key.casefold() in {listed.casefold() for listed in game_keys if len(listed) == 1}
    return key in game_keys


def unlisted_keys(actions, game_keys):
    """Keys of press/hold/key_down/key_up actions (each key of a chord) that the scene's game_keys do not list."""
    from app.services.scene_harness import key_chord
    return [key for action in actions if action.kind in {"press", "hold", "key_down", "key_up"}
            for key in key_chord(action.key) if not _key_listed(key, game_keys)]


class AdaptiveAction(BaseModel):
    """Complete native inputs only: no JS and no held input across decisions."""
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["press", "hold", "click", "move", "wait", "wheel", "reload"]
    key: str = Field(default="", max_length=100)
    x: float = Field(default=640, ge=0, le=1279, allow_inf_nan=False)
    y: float = Field(default=360, ge=0, le=719, allow_inf_nan=False)
    ms: int = Field(default=200, ge=0, le=2000)
    button: Literal["left", "right", "middle"] = "left"
    dx: float = Field(default=0, ge=-10000, le=10000, allow_inf_nan=False)
    dy: float = Field(default=0, ge=-10000, le=10000, allow_inf_nan=False)

    @field_validator("key")
    @classmethod
    def special_key_casing(cls, value):
        return canonical_browser_key(value)

    @model_validator(mode="before")
    @classmethod
    def empty_fixed_action_predicate(cls, value):
        # Some actors copy the fixed-action schema's optional null placeholder.
        # It requests no JavaScript. Keep rejecting every actual predicate and
        # other unknown field; the provider's original response remains archived.
        if isinstance(value, dict) and "until_js" in value and value["until_js"] is None:
            return {key: item for key, item in value.items() if key != "until_js"}
        return value

    @model_validator(mode="after")
    def keyboard_key(self):
        if self.kind in {"press", "hold"} and not self.key:
            raise ValueError("keyboard action requires a key")
        return self


class AdaptiveDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    FRAGMENT_MS: ClassVar[int] = 5000

    decision: Literal["act", "stop"]
    actions: list[AdaptiveAction] = Field(default_factory=list, max_length=8)
    reason: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def action_or_stop(self):
        if bool(self.actions) != (self.decision == "act"):
            raise ValueError("act requires actions; stop must have no actions")
        if sum(a.ms for a in self.actions if a.kind in {"hold", "wait"}) > self.FRAGMENT_MS:
            raise ValueError(f"one native fragment may wait/hold for at most {self.FRAGMENT_MS} ms")
        return self


# evaluation policy adaptive_long_wait (with freeze_clock=decisions): page time advances only during
# the actor's actions, so a scene's game time is bounded by its waits. A wait with no input held may
# then last up to LONG_WAIT_MS; a hold keeps the 2000 ms bound. Calls and decisions are unchanged.
LONG_WAIT_MS = 10_000


class AdaptiveLongWaitAction(AdaptiveAction):
    ms: int = Field(default=200, ge=0, le=LONG_WAIT_MS)

    @model_validator(mode="after")
    def short_hold(self):
        if self.kind == "hold" and self.ms > 2000:
            raise ValueError(f"a hold lasts at most 2000 ms; only a wait may last up to {LONG_WAIT_MS} ms")
        return self


class AdaptiveLongWaitDecision(AdaptiveDecision):
    FRAGMENT_MS: ClassVar[int] = LONG_WAIT_MS

    actions: list[AdaptiveLongWaitAction] = Field(default_factory=list, max_length=8)


# evaluation policy adaptive_held_keys: inside one fragment an actor may put a key down, act while it
# is held (for example a direction held through a strike that reads it on release) and release it.
# Every key put down is released in the same fragment, so no input is held across decisions.
HELD_KEY_KINDS = ("key_down", "key_up")
HELD_WAIT_MS = 2000


def _held_keys_released(actions):
    held = []
    for action in actions:
        if action.kind == "key_down":
            if action.key in held:
                raise ValueError(f"key_down {action.key} while it is already held")
            held.append(action.key)
        elif action.kind == "key_up":
            if action.key not in held:
                raise ValueError(f"key_up {action.key} without a key_down earlier in this fragment")
            held.remove(action.key)
        elif held and action.kind == "wait" and action.ms > HELD_WAIT_MS:
            raise ValueError(f"a wait while a key is held lasts at most {HELD_WAIT_MS} ms")
    if held:
        raise ValueError("every key put down with key_down is released with key_up in the same fragment; "
                         f"still held: {', '.join(held)}")


class AdaptiveHeldAction(AdaptiveAction):
    kind: Literal["press", "hold", "click", "move", "wait", "wheel", "reload", "key_down", "key_up"]

    @model_validator(mode="after")
    def held_key(self):
        if self.kind in HELD_KEY_KINDS and not self.key:
            raise ValueError("key_down and key_up require a key")
        return self


class AdaptiveLongWaitHeldAction(AdaptiveLongWaitAction):
    kind: Literal["press", "hold", "click", "move", "wait", "wheel", "reload", "key_down", "key_up"]

    @model_validator(mode="after")
    def held_key(self):
        if self.kind in HELD_KEY_KINDS and not self.key:
            raise ValueError("key_down and key_up require a key")
        return self


class AdaptiveHeldDecision(AdaptiveDecision):
    actions: list[AdaptiveHeldAction] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def held_keys_released(self):
        _held_keys_released(self.actions)
        return self


class AdaptiveLongWaitHeldDecision(AdaptiveLongWaitDecision):
    actions: list[AdaptiveLongWaitHeldAction] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def held_keys_released(self):
        _held_keys_released(self.actions)
        return self


def decision_model(request):
    """The decision schema a request was (or is) sent with."""
    protocol = (request or {}).get("native_action_protocol", {})
    if "held_keys" in protocol:
        return AdaptiveLongWaitHeldDecision if "long_wait" in protocol else AdaptiveHeldDecision
    return AdaptiveLongWaitDecision if "long_wait" in protocol else AdaptiveDecision


class _RejectedNativeDecision(Exception):
    """An archived, unexecuted response that consumes one actor decision."""


# A transient failed send is resent unchanged inside the same decision; it never
# refills the decision budget and every send keeps its own invocation receipt.
DECISION_SEND_ATTEMPTS = 3
# Shared request slots are bounded by the other roles' own provider timeouts.
# This finite bound only keeps the host clock check on the queue step.
QUEUE_LIMIT_MS = 3_600_000


def _transient(error):
    """429, 5xx/transport, timeout or an unparsable reply; not credentials or truncation."""
    from app.services.scoring import JudgeUnmeasurable
    return isinstance(error, TimeoutError) or (
        isinstance(error, JudgeUnmeasurable) and error.kind in {"rate_limit", "service", "invalid_scene_attempt"})


PROMPT = """Collect evidence from the EXISTING game; you are not its judge.
Read the attached actual screenshot, timestamped state, frozen scenario and contracts.
Choose a short native action fragment to observe the requested feature, or stop.
Return only JSON matching schema.json. Never return a verdict, repair the game, write
state, run JavaScript, change clocks, or treat your description as evidence.
The game continues running while you think. Your screenshot may be old by dispatch.
Prefer stable views and short complete fragments; this is not real-time frame control.
Keep a time-sensitive trigger/wait/restore sequence within one fragment when it fits
the action and duration budgets. Splitting it across model calls adds your thinking
latency to the game interval. If it cannot fit, report the acquisition limitation;
do not silently lengthen the test or use pause to replace its required running time.
A game's own pause/menu key is allowed when relevant, but the host never freezes time.
No key or mouse button may remain held between decisions. All images and actions are
retained, including unsuccessful exploration. Stop when further acquisition is not
useful or the budget is exhausted; stopping never establishes PASS or FAIL.
"""

# freeze_clock=decisions: the host stops page time between this scene's decisions. Only the three
# statements about a running clock change; every other word of the actor prompt is the same.
DECISION_CLOCK_PROMPT = PROMPT
for _running, _stopped in (
        ("The game continues running while you think. Your screenshot may be old by dispatch.\n",
         "The host stops page time while you think: the screenshot and state show the moment your\n"
         "fragment starts from, and page time runs again when its first action is sent.\n"),
        ("Splitting it across model calls adds your thinking\nlatency to the game interval.",
         "Splitting it releases held inputs and adds a host\nclock stop between fragments, though not your thinking time."),
        ("A game's own pause/menu key is allowed when relevant, but the host never freezes time.\n",
         "A game's own pause/menu key is allowed when relevant; the host stops page time only\n"
         "between fragments, never during your actions.\n")):
    assert DECISION_CLOCK_PROMPT.count(_running) == 1
    DECISION_CLOCK_PROMPT = DECISION_CLOCK_PROMPT.replace(_running, _stopped)
CHORDS = ("press and hold accept a chord such as Shift+K. hold puts its keys down in order, keeps them all held "
          "for its ms, so game frames see them held together, and releases them in reverse; press sends the chord "
          "as one instantaneous keystroke, which a game that reads held modifiers on a later frame can miss.")
_DECISION_CLOCK_BASE = ("The host stops page time at the end of each fragment, before its last screenshot, and runs it "
                        "again immediately before your next fragment's first action. Page time does not advance while "
                        "you decide, so you can respond to exactly the state shown; it advances only during your actions. ")
# The wording of captures made before the restart sentence was narrowed; re-verification reproduces it.
DECISION_CLOCK_V1 = (_DECISION_CLOCK_BASE + "When a run ends before the scene's target and that end is not itself "
                     "under observation, restart it promptly: waiting at a terminal state spends actions without new evidence.")
DECISION_CLOCK = (_DECISION_CLOCK_BASE + "When a run ends before the scene's target and that end is not itself under "
                  "observation, restart it promptly with a game control that keeps what the scene still needs, since "
                  "waiting at a terminal state spends actions without new evidence. The host never repeats a scene's "
                  "preparation (prepare_js): a game restart or reset that returns to an earlier stage than the prepared "
                  "one, such as a key that restarts the whole championship, career, match or course from a prepared later "
                  "race, fight, game or section, discards that state for the rest of the scene. When only such a reset "
                  "would continue, stop instead.")
DECISION_CLOCK_VERSIONS = (DECISION_CLOCK, DECISION_CLOCK_V1)
GAME_KEYS = ("These are the keys this game binds for this scene, read from its own input handlers and audited. "
             "press and hold may use only these keys (a chord only combines listed keys; a letter matches either "
             "case). The host rejects a response with any other key before dispatching any of its actions; the "
             "rejected response still spends one decision.")
BINDINGS = ("Prefer keys and buttons that this scene's instructions name or that the game shows on screen for "
            "the control you need; a key the game does not bind sends it no input and still spends an action.")
SEGMENTS = ("Some atomic checks of this scene carry a segment: this scene observes only the instances or trials its "
            "covers names, and other scenes observe the rest of the same case. Spend this scene's budget on the "
            "covered instances.")
LONG_WAIT = (f"This scene's evaluation policy lets one wait, with no key or button held, last up to {LONG_WAIT_MS} ms, "
             "because page time stops between your decisions; use it where only native time must pass, such as a round, "
             "countdown or match running on. A hold still lasts at most 2000 ms.")
HELD_KEYS = ("key_down puts a key (or a chord such as Shift+K) down and keeps it held while this fragment's later "
             "actions run; key_up releases it. Use them when the game reads one key while another is held, for "
             "example a direction held through a strike that reads it on release: key_down d, press k, wait, key_up d. "
             "Every key put down is released with key_up in the same fragment, and a wait while a key is held lasts at "
             f"most {HELD_WAIT_MS} ms.")
KEYBOARD_HELD = ("press/hold/key_down/key_up require a native key; every key put down is released before another "
                 "decision.")
UNSUPPORTED_HELD = ("No JavaScript, until_js predicates or mouse_down. Return stop with no actions if no useful "
                    "supported fragment fits.")


def _prompt(request):
    """The actor prompt the request was (or is) sent with; older requests carry no clock entry."""
    return DECISION_CLOCK_PROMPT if "clock" in request.get("native_action_protocol", {}) else PROMPT


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fail(message):
    from app.services.scene_harness import InvalidAttempt
    raise InvalidAttempt(message)


def _file(work, relative, directory, *, nonempty=True):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        _fail("unsafe adaptive evidence path")
    path = (work / relative).resolve()
    if (not path.is_relative_to(work.resolve() / directory)
            or not path.is_file() or nonempty and not path.stat().st_size):
        _fail(f"missing or unsafe adaptive evidence: {relative}")
    return path


def adaptive_capture_files(work):
    """All actor inputs/outputs, relative to work, for protected-file inventories."""
    work = Path(work).resolve()
    result = {}
    for path in sorted((work / "acquisition").rglob("*")):
        if path.is_file():
            # A retained failed send may hold an empty provider body. Required
            # decision files are size-checked when the capture is validated.
            _file(work, path.relative_to(work).as_posix(), "acquisition", nonempty=False)
            result[path.relative_to(work).as_posix()] = _sha(path)
    return result


def _model_settings(harness_id):
    from app.services import terra_judge
    if harness_id == terra_judge.HARNESS:
        identity = terra_judge.DirectJudge.configured().identity
        return {key: identity[key] for key in ("model", "endpoint_sha256", "request_parameters")}
    if harness_id.startswith("deepseek-api+"):
        from app.services.deepseek_judge import DEFAULT_BASE_URL, generation_request_parameters
        from app.services.judge_request_parameters import generation_parameters
        model = harness_id.split("+", 1)[1]
        endpoint = os.environ.get("JUDGE_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
        return {"model": model, "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
                "request_parameters": generation_parameters(
                    generation_request_parameters(model), source="api_request")["sent"]}
    from app.services.scene_harness import scene_codex_model, scene_codex_reasoning_effort
    model = scene_codex_model(harness_id, allow_xhigh=True)
    if not model:
        _fail("adaptive acquisition requires an explicit supported model harness")
    endpoint = os.environ.get("ARENA_CODEX_BASE_URL")
    return {"model": model, "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest() if endpoint else None,
            "configured_parameters": {"reasoning_effort": scene_codex_reasoning_effort(harness_id)}}


def validate_actor_binding(policy, progress_harness):
    """Validate a new plan's actor without changing the model's response."""
    if not isinstance(progress_harness, str) or not progress_harness:
        _fail("adaptive acquisition requires an explicit request.progress_harness")
    if policy.harness_id != progress_harness:
        _fail("adaptive_policy.harness_id must equal request.progress_harness: "
              f"expected {progress_harness!r}, received {policy.harness_id!r}")
    _model_settings(progress_harness)


def _invocation(directory, name, settings, request):
    """Check actual model input and output, including embedded image bytes."""
    from app.services.scene_harness import MODEL_DATA_NOTE
    process = json.loads((directory / f"{name}-process.json").read_text())
    relative = process.get("invocation", f"invocations/{process.get('invocation_id', '')}")
    invocation = (directory / relative).resolve()
    if invocation.parent != directory.resolve() / "invocations":
        _fail("adaptive model invocation escapes its decision directory")
    if process.get("schema") == "judge-invocation/v1":
        verified = verify_invocation(invocation)
        actual, parsed = verified["process"], verified["parsed"]
        images = actual["images"]
        parameters = {"request_parameters": actual.get("request_parameters", {}).get("sent")}
    else:
        from app.services.local_judge_record import verify_local_record
        from app.services.model_json_envelope import parse_model_object
        actual = verify_local_record(invocation)
        parsed, _ = parse_model_object((invocation / "raw-response.txt").read_text())
        images = json.loads((invocation / "request.json").read_text())["images"]
        parameters = {"configured_parameters": actual.get("configured_parameters")}
    image_sha = request["observation"]["sha256"]
    material = {"request.json": request, "schema.json": decision_model(request).model_json_schema(),
                "image_files": [{"path": "observation.png", "sha256": image_sha}]}
    prompt = _prompt(request) + MODEL_DATA_NOTE + json.dumps(material, ensure_ascii=False, separators=(",", ":"))
    alias = json.loads((directory / f"{name}-request.json").read_text())
    if (actual != process or actual.get("status") != "completed" or actual.get("name") != name
            or {"model": actual.get("model"), "endpoint_sha256": actual.get("endpoint_sha256"), **parameters} != settings
            or len(images) != 1 or images[0].get("sha256") != image_sha
            or (invocation / "prompt.txt").read_text() != prompt
            or alias != {"model": settings["model"], "prompt": prompt}):
        _fail("adaptive model invocation/input differs from its frozen settings")
    return parsed, {"path": relative, "process_sha256": _sha(invocation / "process.json")}


RELOAD_UNAVAILABLE = ("Unavailable in this scene: the host controls its page clock, so a reload cannot start "
                      "a new document time origin, and a reload would also discard the scene's preparation.")


def _request(work, scenario, row, cursor, step, *, duration_budget=True, native_protocol=True, reload_rule=None,
             clock_rule=None, chord_rule=True, binding_rule=True, long_wait=None, segment_rule=None,
             held_keys=None):
    # Scenes whose page clock the host installed cannot reload (scene_clock.freezes_preparation);
    # under freeze_clock=decisions the host also stops it between decisions.
    # Re-verification passes whether the original request disclosed that, so older captures reproduce.
    reload_rule = "clock_control" in row if reload_rule is None else reload_rule
    clock_rule = row.get("clock_control", {}).get("mode") == "decisions" if clock_rule is None else clock_rule
    if long_wait is None:
        long_wait = clock_rule is not False and row.get("clock_control", {}).get("adaptive_wait_ms") == LONG_WAIT_MS
    fragment_ms = LONG_WAIT_MS if long_wait else 5000
    event = row["events"][cursor + 1]
    image = _file(work, event["screenshot"], "screenshots")
    parent_path = work / "request.json"
    parent = json.loads(parent_path.read_text()) if parent_path.is_file() else {}
    if held_keys is None:
        # The run's frozen evaluation policy (adaptive_held_keys); re-verification passes what the
        # original request disclosed, so older captures reproduce.
        policy = parent.get("evaluation_policy") if isinstance(parent, dict) else None
        settings = policy.get("settings") if isinstance(policy, dict) else None
        held_keys = isinstance(settings, dict) and settings.get("adaptive_held_keys") is True
    atom_ids = {check.atom_id for check in scenario.atomic_checks}
    contracts = [
        {"criterion_id": rub["criterion_id"], "text": rub.get("text"), "atom": atom}
        for rub in parent.get("rubric_specification", {}).get("detailed_rubrics", {}).get("rubrics", [])
        for atom in rub.get("atoms", []) if atom.get("id") in atom_ids]
    owners = {scenario.criterion_id, *(check.criterion_id for check in scenario.atomic_checks
                                      if check.criterion_id)}
    remaining = {"decisions": scenario.adaptive_policy.max_decisions - step + 1,
                 "actions": scenario.adaptive_policy.max_actions - cursor,
                 "max_batch_actions": scenario.adaptive_policy.max_batch_actions}
    if duration_budget:
        remaining["max_fragment_wait_hold_ms"] = fragment_ms
    request = {
        "role": "acquisition", "scenario": scenario.model_dump(mode="json"),
        "parent_request_sha256": _sha(parent_path) if parent_path.is_file() else None,
        "criteria": [r for r in parent.get("criteria", []) if r.get("id") in owners],
        "atomic_contracts": contracts,
        "observation": {"event_index": cursor + 1, "event": event,
                        "image": "observation.png", "sha256": _sha(image)},
        "executed_actions": [r["action"] for r in row["actions"][:cursor]],
        "remaining": remaining,
    }
    if native_protocol:
        request["native_action_protocol"] = {
            "version": 1,
            "move": "Absolute viewport x/y only. dx and dy must both be zero; never use wheel deltas for pointer movement.",
            "wheel": "dx/dy scroll the page; they do not turn the camera or move the pointer.",
            "duration": ("Only hold/wait consume ms. Each is at most 2000 ms; their combined duration in one response must be at most 5000 ms."
                         if not long_wait else
                         f"Only hold/wait consume ms. Each hold is at most 2000 ms and each wait at most {LONG_WAIT_MS} ms; "
                         f"their combined duration in one response must be at most {LONG_WAIT_MS} ms."),
            "action_limit": min(scenario.adaptive_policy.max_batch_actions, remaining["actions"]),
            "time_limit_ms": fragment_ms,
            "keyboard": "press/hold require a native key; all held inputs are released before another decision.",
            "unsupported": "No JavaScript, until_js predicates, key_down or mouse_down. Return stop with no actions if no useful supported fragment fits.",
        }
        if chord_rule:
            request["native_action_protocol"]["chords"] = CHORDS
        if reload_rule:
            request["native_action_protocol"]["reload"] = RELOAD_UNAVAILABLE
        if clock_rule:
            request["native_action_protocol"]["clock"] = clock_rule if isinstance(clock_rule, str) else DECISION_CLOCK
        if binding_rule:
            request["native_action_protocol"]["bindings"] = BINDINGS
        if scenario.adaptive_policy.game_keys is not None:
            request["native_action_protocol"]["game_keys"] = {
                "keys": list(scenario.adaptive_policy.game_keys), "rule": GAME_KEYS}
        if long_wait:
            request["native_action_protocol"]["long_wait"] = LONG_WAIT
        if held_keys:
            request["native_action_protocol"].update(keyboard=KEYBOARD_HELD, unsupported=UNSUPPORTED_HELD,
                                                     held_keys=HELD_KEYS)
        if (any(getattr(check, "segment", None) is not None for check in scenario.atomic_checks)
                if segment_rule is None else segment_rule):
            request["native_action_protocol"]["segments"] = SEGMENTS
        previous = work / f"acquisition/{scenario.id}/{step - 1:04d}/decision.json"
        if step > 1 and previous.is_file():
            rejected = json.loads(previous.read_text())
            if rejected.get("status") == "rejected":
                request["previous_rejection"] = {
                    "decision_index": step - 1, "error": rejected["validation_error"],
                    "response_sha256": rejected["response_sha256"],
                    "executed": False,
                }
    return request


def _decision(raw, policy, remaining, request=None):
    from app.services.scene_harness import Action
    try:
        # InvocationResult is a dict carrying provenance. Normalize only its
        # container so rejection diagnostics also reproduce from archived JSON.
        decision = decision_model(request).model_validate(dict(raw) if isinstance(raw, dict) else raw)
        actions = [Action.model_validate(action.model_dump()) for action in decision.actions]
    except ValueError as error:
        _fail(f"invalid adaptive decision: {error}")
    if len(decision.actions) > min(policy.max_batch_actions, remaining):
        _fail("adaptive decision exceeds its remaining native action budget")
    if (request or {}).get("native_action_protocol", {}).get("reload") and any(
            action.kind == "reload" for action in decision.actions):
        _fail("adaptive decision uses reload, which is unavailable while the host controls this scene's page clock")
    if policy.game_keys is not None:
        unlisted = unlisted_keys(decision.actions, policy.game_keys)
        if unlisted:
            _fail(f"adaptive decision uses key(s) {sorted(set(unlisted))}, which this scene's audited game_keys "
                  f"{policy.game_keys} do not list; the host dispatched none of its actions")
    return decision, actions


def effective_decision_timeout_s(policy: AdaptivePolicy) -> int:
    """Effective per-decision timeout, applying optional ARENA_ADAPTIVE_MIN_DECISION_TIMEOUT_S floor."""
    import os as _os
    try:
        min_timeout_s = max(0, int(_os.environ.get("ARENA_ADAPTIVE_MIN_DECISION_TIMEOUT_S", "0") or 0))
    except ValueError:
        min_timeout_s = 0
    return max(policy.decision_timeout_s, min_timeout_s)


class AdaptiveCapture:
    """One model call per fragment, with its exact input retained before dispatch."""

    def __init__(self, scenario, row, work, timing, model_call, persist, *, request_slot=None):
        self.scenario, self.row, self.work = scenario, row, Path(work)
        self.timing, self.model_call, self.persist = timing, model_call, persist
        self.request_slot = request_slot
        self.policy = scenario.adaptive_policy
        root = self.work / "acquisition" / scenario.id
        root.mkdir(parents=True, exist_ok=False)
        self.settings = _model_settings(self.policy.harness_id)
        self.effective_timeout_s = effective_decision_timeout_s(self.policy)
        atomic_write_json(
            root / "policy.json",
            {
                "policy": self.policy.model_dump(),
                "model_settings": self.settings,
                "effective_decision_timeout_s": self.effective_timeout_s,
            },
        )
        self.metadata = row["acquisition"] = {
            "mode": "adaptive", "policy_sha256": _sha(root / "policy.json"),
            "status": "running", "stop_reason": None, "decisions": []}

    def _stop(self, reason):
        self.metadata.update(status="completed", stop_reason=reason)
        self.persist()
        return []

    async def next_batch(self):
        while True:
            try:
                return await self._next_batch()
            except _RejectedNativeDecision as error:
                if len(self.metadata["decisions"]) >= self.policy.max_decisions:
                    self.metadata.update(status="failed", stop_reason="invalid_decision_budget")
                    self.persist()
                    _fail(str(error))

    async def _send(self, directory, step, record, save, prompt=PROMPT):
        """One decision's request, resent only after a failed send; every send is retained."""
        name = f"acquire-{step:04d}"
        effective_timeout_s = self.effective_timeout_s

        def decide(check_dispatch=None):
            async def send():
                if check_dispatch is not None:
                    check_dispatch()
                return await self.model_call(directory, prompt, name, self.policy.harness_id,
                                             effective_timeout_s, data_only=True,
                                             data_images=[directory / "observation.png"])
            return self.timing.run(
                "adaptive decision", send,
                limit_ms=effective_timeout_s * 1000)

        for attempt in range(1, DECISION_SEND_ATTEMPTS + 1):
            sent = set(directory.glob("invocations/*"))
            try:
                if self.request_slot is None:
                    return await decide()
                async with AsyncExitStack() as slot:
                    # Waiting for a shared slot and pacing is a separate host step,
                    # not actor time. Only a continuing decision's initial send
                    # may pass an operator pause; retries are new requests.
                    check_dispatch, record["queue"] = await self.timing.run(
                        "adaptive decision queue",
                        lambda: slot.enter_async_context(self.request_slot(in_flight=step > 1 and attempt == 1)),
                        limit_ms=QUEUE_LIMIT_MS)
                    return await decide(check_dispatch)
            except Exception as error:
                attempted = sorted(set(directory.glob("invocations/*")) - sent)
                integrity = self.row.get("integrity_error")
                timed_out = (integrity is not None and integrity.get("operation") == "adaptive decision"
                             and integrity.get("reason") == "driver_operation_timeout")
                if (attempt == DECISION_SEND_ATTEMPTS or not attempted
                        or not (timed_out or integrity is None and _transient(error))):
                    raise
                failure = {"attempt": attempt, "error": f"{type(error).__name__}: {error}"[:2000],
                           "invocations": [path.relative_to(directory).as_posix() for path in attempted]}
                if timed_out:
                    # Actor latency, not a driver interruption: keep it with the send.
                    failure["timeout"] = self.row.pop("integrity_error")
                record.setdefault("provider_failures", []).append(failure)
                save()
                # A CLI transport reuses this output path; its bytes stay in the invocation.
                (directory / f"{name}.json").unlink(missing_ok=True)
                delay = 2 ** (attempt - 1)
                await self.timing.run("adaptive decision retry wait", lambda: asyncio.sleep(delay),
                                      expected_ms=delay * 1000)

    async def _next_batch(self):
        cursor = len(self.row["actions"])
        if cursor >= self.policy.max_actions:
            return self._stop("action_budget")
        if len(self.metadata["decisions"]) >= self.policy.max_decisions:
            return self._stop("decision_budget")
        step = len(self.metadata["decisions"]) + 1
        relative = f"acquisition/{self.scenario.id}/{step:04d}"
        directory = self.work / relative
        # An interrupted live browser cannot be reconstructed by replaying cached inputs.
        directory.mkdir(parents=True, exist_ok=False)
        request = _request(self.work, self.scenario, self.row, cursor, step)
        atomic_write_json(directory / "request.json", request)
        atomic_write_json(directory / "schema.json", decision_model(request).model_json_schema())
        image = _file(self.work, request["observation"]["event"]["screenshot"], "screenshots")
        (directory / "observation.png").write_bytes(image.read_bytes())
        record = {"schema": "scene-adaptive-decision/v1", "scenario_id": self.scenario.id,
                  "decision_index": step, "status": "started",
                  "policy_sha256": self.metadata["policy_sha256"],
                  "input_event_index": cursor + 1,
                  "input_screenshot": request["observation"]["event"]["screenshot"],
                  "input_screenshot_sha256": request["observation"]["sha256"],
                  "request_sha256": _sha(directory / "request.json"),
                  "action_start": cursor}
        reference = {"path": relative + "/decision.json", "sha256": None}
        self.metadata["decisions"].append(reference)

        def save():
            atomic_write_json(directory / "decision.json", record)
            reference["sha256"] = _sha(directory / "decision.json")
            self.persist()

        save()
        try:
            response, interval = await self._send(directory, step, record, save, _prompt(request))
            atomic_write_json(directory / "response.json", response)
            parsed, invocation = _invocation(directory, f"acquire-{step:04d}", self.settings, request)
            if parsed != response:
                _fail("adaptive response copy differs from original model reply")
            event_end = request["observation"]["event"]["capture"]["screenshot"]["host_end"]["monotonic_ms"]
            record.update(response_sha256=_sha(directory / "response.json"),
                          invocation=invocation, capture=interval,
                          screenshot_age_ms_at_response=interval["host_end"]["monotonic_ms"] - event_end)
            from app.services.scene_harness import InvalidAttempt
            try:
                decision, actions = _decision(response, self.policy, self.policy.max_actions - cursor, request)
            except InvalidAttempt as error:
                record.update(status="rejected", validation_error=str(error),
                              actions=[], action_end=cursor)
                save()
                raise _RejectedNativeDecision(str(error)) from error
            record.update(status="completed", decision=decision.decision,
                          actions=[action.model_dump() for action in actions],
                          action_end=cursor + len(actions))
            save()
            if decision.decision == "stop":
                return self._stop("agent_stop")
            return actions
        except _RejectedNativeDecision:
            raise
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}"[:2000])
            self.metadata.update(status="failed", stop_reason="model_error")
            save()
            raise


def captured_adaptive_actions(scenario, row, work):
    """Bind realized native actions to the frozen policy and exact model inputs."""
    work = Path(work)
    policy = scenario.adaptive_policy
    policy_path = _file(work, f"acquisition/{scenario.id}/policy.json", "acquisition")
    try:
        frozen = json.loads(policy_path.read_text())
    except (OSError, ValueError) as error:
        _fail(f"invalid frozen adaptive policy: {error}")
    metadata = row.get("acquisition", {})
    if (not isinstance(metadata, dict) or set(metadata) != {
            "mode", "policy_sha256", "status", "stop_reason", "decisions"}
            or metadata["mode"] != "adaptive" or metadata["status"] != "completed"
            or metadata["policy_sha256"] != _sha(policy_path) or frozen.get("policy") != policy.model_dump()):
        _fail("adaptive acquisition is incomplete or its frozen policy changed")
    refs = metadata["decisions"]
    if not isinstance(refs, list) or not 1 <= len(refs) <= policy.max_decisions:
        _fail("adaptive decision budget or records changed")
    actions, stopped = [], False
    try:
        for step, ref in enumerate(refs, 1):
            relative = f"acquisition/{scenario.id}/{step:04d}"
            if (not isinstance(ref, dict) or set(ref) != {"path", "sha256"}
                    or ref["path"] != relative + "/decision.json"):
                _fail("adaptive decision reference changed")
            path = _file(work, ref["path"], "acquisition")
            if _sha(path) != ref["sha256"]:
                _fail("adaptive decision file changed")
            record = json.loads(path.read_text())
            directory, cursor = path.parent, len(actions)
            request_path = _file(work, relative + "/request.json", "acquisition")
            response_path = _file(work, relative + "/response.json", "acquisition")
            saved_request = json.loads(request_path.read_text())
            # Earlier captures did not disclose the fragment duration ceiling.
            # Reconstruct their exact input; the invocation still binds its bytes.
            request = _request(
                work, scenario, row, cursor, step,
                duration_budget="max_fragment_wait_hold_ms" in saved_request.get("remaining", {}),
                native_protocol="native_action_protocol" in saved_request,
                reload_rule="reload" in saved_request.get("native_action_protocol", {}),
                clock_rule=(saved_request.get("native_action_protocol", {}).get("clock")
                            if saved_request.get("native_action_protocol", {}).get("clock") in DECISION_CLOCK_VERSIONS
                            else "clock" in saved_request.get("native_action_protocol", {})),
                chord_rule="chords" in saved_request.get("native_action_protocol", {}),
                binding_rule="bindings" in saved_request.get("native_action_protocol", {}),
                long_wait="long_wait" in saved_request.get("native_action_protocol", {}),
                segment_rule="segments" in saved_request.get("native_action_protocol", {}),
                held_keys="held_keys" in saved_request.get("native_action_protocol", {}))
            if (saved_request != request
                    or record.get("request_sha256") != _sha(request_path)
                    or record.get("response_sha256") != _sha(response_path)
                    or _sha(_file(work, relative + "/observation.png", "acquisition"))
                    != request["observation"]["sha256"]):
                _fail("adaptive decision input/response or screenshot changed")
            from app.services.scene_harness import InvalidAttempt
            validation_error = None
            try:
                decision, batch = _decision(json.loads(response_path.read_text()), policy, policy.max_actions - cursor,
                                            request)
            except InvalidAttempt as error:
                if "native_action_protocol" not in request:
                    raise
                decision, batch, validation_error = None, [], str(error)
            parsed, invocation = _invocation(directory, f"acquire-{step:04d}", frozen["model_settings"], request)
            if parsed != json.loads(response_path.read_text()) or record.get("invocation") != invocation:
                _fail("adaptive recorded response differs from original model reply")
            expected = {
                    "schema": "scene-adaptive-decision/v1", "scenario_id": scenario.id,
                    "decision_index": step, "status": "rejected" if validation_error else "completed",
                    "policy_sha256": metadata["policy_sha256"], "action_start": cursor,
                    "action_end": cursor + len(batch), "input_event_index": cursor + 1,
                    "input_screenshot": request["observation"]["event"]["screenshot"],
                    "input_screenshot_sha256": request["observation"]["sha256"],
                    "actions": [a.model_dump() for a in batch]}
            if validation_error:
                expected["validation_error"] = validation_error
                if "decision" in record:
                    _fail("rejected native decision cannot claim execution")
            else:
                expected["decision"] = decision.decision
            if stopped or any(record.get(key) != value for key, value in expected.items()):
                _fail("adaptive decision differs from its recorded native fragment")
            interval = record["capture"]
            for edge in ("host_start", "host_end"):
                if any(type(interval[edge][k]) not in (int, float) or not math.isfinite(interval[edge][k])
                       for k in ("monotonic_ms", "wall_time_ms")):
                    _fail("adaptive decision has invalid timing")
            start, end = (interval[edge]["monotonic_ms"] for edge in ("host_start", "host_end"))
            screenshot_end = request["observation"]["event"]["capture"]["screenshot"]["host_end"]["monotonic_ms"]
            # Use the effective timeout frozen in policy.json when present so the same archive
            # validates identically regardless of the verifier's local env var settings.
            if "effective_decision_timeout_s" in frozen:
                frozen_timeout_s = frozen["effective_decision_timeout_s"]
                if (
                    not isinstance(frozen_timeout_s, int)
                    or isinstance(frozen_timeout_s, bool)
                    or frozen_timeout_s < policy.decision_timeout_s
                ):
                    _fail("adaptive policy has invalid frozen effective_decision_timeout_s")
                allowed_timeout_s = frozen_timeout_s
            else:
                allowed_timeout_s = effective_decision_timeout_s(policy)
            if (not screenshot_end <= start <= end or end - start > allowed_timeout_s * 1000
                    or record["screenshot_age_ms_at_response"] != end - screenshot_end
                    or batch and row["actions"][cursor]["host_start"]["monotonic_ms"] < end):
                _fail("adaptive decision/input timing changed")
            actions.extend(batch)
            stopped = decision is not None and decision.decision == "stop"
        if record["status"] != "completed":
            _fail("adaptive acquisition ended with an invalid native decision")
        reason = ("agent_stop" if stopped else "action_budget" if len(actions) == policy.max_actions
                  else "decision_budget" if len(refs) == policy.max_decisions else None)
        if reason is None or metadata["stop_reason"] != reason:
            _fail("adaptive acquisition has no valid stopping boundary")
        if [a.model_dump() for a in actions] != [r["action"] for r in row["actions"]]:
            _fail("adaptive runtime actions differ from archived decisions")
        expected = {work / ref["path"] for ref in refs}
        if set((work / "acquisition" / scenario.id).glob("*/decision.json")) != expected:
            _fail("adaptive acquisition has unbound decision records")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        _fail(f"invalid adaptive acquisition: {error}")
    return actions


def validate_adaptive_capture(plan, runtime, work):
    """Additional adaptive provenance validation; native runtime validation still applies."""
    if (not isinstance(runtime, list) or not all(isinstance(row, dict) for row in runtime)
            or [row.get("id") for row in runtime] != [s.id for s in plan.scenarios]):
        _fail("adaptive capture scenario identities changed")
    for scenario, row in zip(plan.scenarios, runtime, strict=True):
        if scenario.acquisition_mode == "adaptive":
            captured_adaptive_actions(scenario, row, work)
        elif "acquisition" in row:
            _fail("fixed scenario cannot claim adaptive acquisition")
