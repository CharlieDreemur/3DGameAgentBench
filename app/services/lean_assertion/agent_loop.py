"""Run an observing agent with a host-managed evidence ledger.

The agent chooses inputs and observations at each turn. The host records
state readings, actions and screenshots. A submission must cite entries
that satisfy the atom's evidence requirements.
"""
from __future__ import annotations

from app.services.lean_assertion import parse_model_json
import asyncio
import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

# What the host accepts as evidence, per kind. An atom declares one or more kinds; a citation is
# only usable for a kind the ledger entry actually carries.
LEDGER_KIND = {"state": "read", "event": "read", "image": "screenshot", "hud": "screenshot",
               # A scene-graph measurement requires a geometry probe.
               "geometry": "geometry_probe", "video": "screenshot", "audio": "audio_probe",
               # The host reads source evidence directly from the artifact.
               "source": "source", "code": "source"}


@dataclass
class Entry:
    """One host-recorded observation. `frame` is game time, not wall time.

    ``sha256`` fixes the evidence: it hashes the recorded values, or the bytes of the image file,
    so a citation points at content rather than at a path that could later change. ``verify()``
    re-hashes and reports a mismatch, which is what makes "the agent cited frame N" checkable
    after the fact instead of merely asserted.
    """
    id: str
    kind: str            # "read" | "screenshot" | "action"
    frame: int
    payload: dict | str  # values for a read, path for a screenshot, description for an action
    sha256: str = ""
    ts: float = field(default_factory=time.time)

    def verify(self) -> bool:
        """Does the recorded content still hash to what was recorded?"""
        return bool(self.sha256) and self.sha256 == _digest(self.kind, self.payload)

    def public(self) -> dict:
        """What the agent is told about its own action -- no hidden state."""
        return {"id": self.id, "kind": self.kind, "frame": self.frame, "sha256": self.sha256,
                **({"path": self.payload} if self.kind == "screenshot" else
                   {"values": self.payload} if self.kind == "read" else
                   {"did": self.payload})}


def _digest(kind: str, payload) -> str:
    """A content hash for one ledger entry: file bytes for an image, canonical JSON otherwise."""
    import hashlib

    if kind == "screenshot":
        path = Path(payload if isinstance(payload, str) else (payload or {}).get("path", ""))
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return ""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()

class Ledger:
    """Append-only record of what the host observed, and the only thing a verdict may cite."""

    def __init__(self):
        self.entries: list[Entry] = []

    def add(self, kind: str, frame: int, payload) -> Entry:
        entry = Entry(id=f"L{len(self.entries) + 1}", kind=kind, frame=frame, payload=payload,
                      sha256=_digest(kind, payload))
        self.entries.append(entry)
        return entry

    def get(self, entry_id: str) -> Entry | None:
        for entry in self.entries:
            if entry.id == entry_id:
                return entry
        return None

    def to_json(self) -> dict:
        return {"entries": [asdict(e) for e in self.entries]}


def route_index_for(atom: dict, provided: set[str]) -> int | None:
    """Zero-based index of the first declared alternative route this channel can evidence.

    A frozen contract that lists `evidence_any_of` demands an explicit route for PASS/FAIL; a lean
    row without one is rejected wholesale ("evidence alternatives require an explicit valid
    selected_evidence_route") and its verdict is discarded. The channel knows which ledger kinds it
    actually produced, so it can name the route instead of leaving the field empty. Returns None
    when no declared route is covered -- the contract then keeps the row at UNKNOWN rather than
    inventing a route.
    """
    contract = (atom or {}).get("contract") or {}
    alternatives = contract.get("evidence_any_of") or []
    if not alternatives:
        return None
    common = {LEDGER_KIND.get(_kind(entry), _kind(entry))
              for entry in (contract.get("evidence") or []) if _kind(entry)}
    for index, route in enumerate(alternatives):
        kinds = {LEDGER_KIND.get(_kind(entry), _kind(entry))
                 for entry in (route or []) if _kind(entry)}
        if (kinds | common) <= provided:
            return index
    return None


def required_evidence_routes(atom: dict) -> list[set[str]]:
    """The evidence this atom demands, read from its FROZEN contract, as complete routes.

    Returns a list of routes, where satisfying ANY route is enough and every kind inside the
    chosen route must be present. An atom declaring {state, image} with no alternatives therefore
    yields [{state, image}]: a state reading alone is not enough, which is the same rule the
    fixed pipeline enforces and the same hole this function exists to close.

    Reading the contract rather than taking a caller-supplied list matters: passing
    required_kinds=["state"] by hand let the experiment answer a state+image atom with a state
    read, reproducing exactly the false-PASS shape fixed in recovery.merge() earlier.
    """
    contract = atom.get("contract") or {}
    common = {LEDGER_KIND.get(_kind(e), _kind(e))
              for e in (contract.get("evidence") or []) if _kind(e)}
    alternatives = contract.get("evidence_any_of") or []
    if not alternatives:
        return [common] if common else []
    routes = []
    for route in alternatives:
        kinds = {LEDGER_KIND.get(_kind(e), _kind(e)) for e in (route or []) if _kind(e)}
        if kinds:
            routes.append(kinds | common)
    return routes or ([common] if common else [])


def _kind(entry):
    if isinstance(entry, dict):
        return entry.get("kind")
    return entry if isinstance(entry, str) else None


def check_citations(ledger: Ledger, cites, atom: dict | None = None,
                    required_kinds=None) -> dict:
    """Is this answer supported by host-recorded evidence the atom actually demands?

    Mechanical on purpose: no model is asked whether the citation supports the claim. The claim's
    CONTENT still needs a judge; this only establishes that there is something real to judge, of
    the right kind, at a recorded moment.

    The atom's own contract decides what "the right kind" means. A citation set must cover one
    complete route -- every kind in it, not merely one of them -- and every cited entry must still
    hash to the content recorded at the time.
    """
    if not isinstance(cites, list) or not cites:
        return {"ok": False, "why": "no citations: an answer without a ledger entry is a narrative"}
    resolved, tampered = [], []
    for raw in cites:
        entry_id = raw.get("id") if isinstance(raw, dict) else raw
        entry = ledger.get(str(entry_id))
        if entry is None:
            return {"ok": False, "why": f"citation {entry_id!r} does not exist in the ledger"}
        if not entry.verify():
            tampered.append(entry.id)
        resolved.append(entry)
    if tampered:
        return {"ok": False, "why": f"cited evidence changed after it was recorded: {tampered}"}
    routes = required_evidence_routes(atom) if atom is not None else (
        [{LEDGER_KIND.get(k, k) for k in (required_kinds or [])}] if required_kinds else [])
    if not routes:
        # Nothing is declared, so nothing specific can be demanded -- but an ACTION entry is still
        # not evidence: "I pressed a key" says nothing about the game. At least one observation
        # (a read or a screenshot) must be cited even for an undeclared atom.
        have_observation = {entry.kind for entry in resolved} & {"read", "screenshot"}
        if not have_observation:
            return {"ok": False, "why": "cited only actions; an action is not an observation"}
        return {"ok": True, "why": "no evidence kind declared; an observation was cited"}
    have = {entry.kind for entry in resolved}
    if "assert_verified" in have:
        have.add("read")
    if any(route <= have for route in routes):
        return {"ok": True, "why": f"cited {sorted(have)} covering {sorted(routes[0])}"}
    return {"ok": False,
            "why": f"cited {sorted(have)} but the atom requires a complete route of "
                   + " or ".join(str(sorted(r)) for r in routes)}


AGENT_SYSTEM_PROMPT = """You drive a browser game to reach a target state, then answer whether a
specific condition holds there. You act in small steps and SEE the result of every step.

Every tool returns a ledger id and what the host observed:

  step(n)               advance n frames (the host owns the clock; the game only moves when you do)
  keys([...], frames)   hold these keys for that many frames, then release
  screenshot(label)     capture the screen; the host stores it and tells you the ledger id
  read([fields...])     read exported state; the host tells you the values

Reply with ONE JSON action per turn:

  {"tool": "fields"}                                   every exported field name + a sample
  {"tool": "read", "fields": ["phase"]}
  {"tool": "keys", "keys": ["k"], "frames": 60}       hold k for 60 frames, then release
  {"tool": "hold", "keys": ["k"], "frames": 60}        press and KEEP holding, advancing frames
  {"tool": "unhold", "keys": ["k"]}                    release held keys
  {"tool": "unhold"}                                   release everything held
  {"tool": "click", "text": "Operation Ruinfall", "frames": 15}
                                                       click a visible button/menu item by visible
                                                       text, CSS "selector", or viewport (x,y), then step
  {"tool": "mouse", "action": "move"|"down"|"up"|"click"|"drag"|"wheel",
   "dx": 120, "dy": -20, "button": "right", "frames": 10}
                                                       aim/rotate 3D camera (dx/dy supports pointer-lock),
                                                       right-click ADS/scope, drag, or scroll wheel
  {"tool": "step", "frames": 30}
  {"tool": "step_until", "expr": "S.day && S.day.isStorm === true",
   "before_expr": "S.day && S.day.hours >= 17.8", "max_frames": 36000, "step_size": 120,
   "keys": ["t"], "capture_before": true, "burst_after": 3, "burst_every": 20, "label": "storm_window"}
                                                       fast-forward under the stepped clock until `expr`
                                                       (or `before_expr` right before a time/event window!)
                                                       becomes true. Runs in-page (super fast, ~0.5s for
                                                       20,000 frames). Set `capture_before: true` to snap
                                                       a baseline frame right before entering the window,
                                                       and `burst_after: N` to capture N frames after entry
                                                       for before/after and motion comparison!
  {"tool": "steer", "control_js": "if (S.phase === 'match_over') return 'STOP'; mem.tick = (mem.tick || 0) + 1; if (S.phase === 'serve') return ['k']; if (S.phase === 'rally') return S.ball.x < S.player.x ? ['a'] : ['d']; return ['Enter'];",
   "max_frames": 36000, "step_size": 10, "capture_before": true, "burst_after": 2, "label": "reach_match_over"}
                                                       MULTI-STEP FINITE STATE MACHINE (FSM) PLAYTHROUGH
                                                       & CLOSED-LOOP NAVIGATION! Supply a JS function body
                                                       `control_js` receiving `(S, mem)` where `S` is a
                                                       read-only snapshot of `window.__arena_state` and
                                                       `mem` is a persistent scratchpad object across ticks.
                                                       Return `'STOP'` when arrived, a key list like
                                                       `['w','d']`, or `{keys:[...], click:{x,y},
                                                       mouse:{dx,dy}}`. Ideal for BOTH 3D
                                                       navigation AND deep multi-stage playthroughs (e.g.
                                                       finishing a match/wave/stage, surviving to Night 7,
                                                       or reaching an end-screen) using 100% REAL inputs
                                                       under the stepped clock! Use ONLY fields that exist
                                                       in `S` (missing fields abort immediately with
                                                       `missing_paths`).
  {"tool": "act", "steps": [{"tool": "click", "text": "Grand Relay", "frames": 20},
   {"tool": "look", "label": "grand_relay_flight"}]}   run up to 8 short actions in ONE turn (saves turns)
  {"tool": "screenshot", "label": "serve_charged"}     save a frame (you do not see it)
  {"tool": "look", "label": "serve_charged"}           save a frame AND freeze it into the ledger for citation
  {"tool": "burst", "frames": 48, "every": 12, "keys": ["Space"], "label": "flip"}
                                                       step frames (optionally holding keys) and
                                                       capture a chronological sequence of up to 6
                                                       screenshots into the ledger (ideal for jumps,
                                                       flips, animations, or transient VFX)
  {"tool": "hints"}                                    the key prompts the game displays on screen
  {"tool": "listeners"}                                which key names the game's code listens for
  {"tool": "source", "pattern": "serve_charge", "context": 4}
                                                       HOST-read lines from the artifact's own
                                                       bytes (regex; numbered, unedited). Limit to at most
                                                       2 source queries; spend turns PLAYING the game, not grepping!
  {"tool": "goal", "expr": "S.phase === 'serve' && S.ball.y > 0.5"}
                                                       the PRE-state you are trying to reach;
                                                       the host reports target_reached every
                                                       turn while you work toward it
  {"tool": "answer", "status": "PASS" | "FAIL" | "UNKNOWN",
   "claim": "one sentence", "cites": ["L3", "L7"]}
  {"tool": "verdict", "status": "PASS" | "FAIL" | "UNKNOWN",
   "claim": "what the cited frame shows, in one sentence",
   "cites": ["L3"]}                                   answer a purely visual requirement
  {"tool": "assert", "expr": "S.charge >= 0.9", "claim": "one sentence", "cites": ["L9"]}

WHEN THE REQUIREMENT IS A STATE CONDITION, USE `assert`, NOT `answer`. `assert` is the only way
to get a decisive state verdict: YOU write the predicate, the HOST evaluates it in the live page
and derives PASS/FAIL from the value, ignoring any status you write yourself. An `answer` that
only cites a state reading is treated as an unproven narrative.
For hybrid state+image atoms, either cite both the state reading AND screenshot in `assert`, or
run `assert` first (the host records a verified `assert_verified` ledger id) and then submit
`answer` citing BOTH that `assert_verified` id and your screenshot id.

Your predicate is then checked by a second reader for ONE thing: does it actually establish what
the atom asks? These are refused, with the reason returned to you:
  - a predicate true no matter what ("S.score >= 0", "S.phase !== '__never__'");
  - a predicate about a different quantity than the requirement names;
  - a predicate so weak that the requirement could fail while it holds.
Write the predicate to be exactly as strong as the requirement, no stronger and no weaker.

`expr` is a JavaScript expression over `S`, the artifact's exported state -- exactly the field
names your `read` calls return. Examples:
  "S.phase === 'battle' && S.enemies.length === 0"
  "S.score >= 3 && S.lives === 1"
  "S.ball.y < 0.5 && Math.abs(S.ball.vx) < 0.01"

The host refuses a predicate in these cases, and the refusal arrives as a note you should act on:
  - it already holds on a fresh page before any action, while the atom names a trigger: then it
    cannot show what the trigger did. Perform the trigger first, then assert.
  - it names a field the artifact does not export (you get `fields_absent` back: read the real
    field names and try again).
  - it errors, or returns undefined.
Do not write a predicate that is true no matter what (`true`, `S.phase !== '__never__'`): the host
checks and refuses it, and it is not evidence of anything.

The atom below declares which kinds of evidence it needs. Your citations must cover ALL of them
in one route: an atom that needs a state reading AND a visible confirmation cannot be answered
with a state reading alone, however true it is. Read the contract before you plan your turns.

If the requirement is purely visual, your job is not to reach a state but to CAPTURE A FRAME THAT
ANSWERS IT: look, and if the frame does not show what the requirement names, step or press and look
again. Then use "verdict" and cite that one screenshot.

If the requirement needs BOTH a state reading AND a frame (the contract lists both kinds), cover
both halves and cite both: assert the state half with `assert`, then submit `answer` citing that
predicate's reading AND the screenshot. A citation set covering only one half is refused.

If the requirement is about a RELATIONSHIP over time -- "swings faster as speed increases", "banks
as it turns", "the interval between two shakes", "the duration of the wind-up" -- ONE frame cannot
show it, and answering from one is refused. Take TWO frames at moments you can describe, cite BOTH,
and say what changed between them:
  look at the slow state   -> L5
  hold the faster input    -> L6
  look at the fast state   -> L7
  {"tool": "verdict", "status": "PASS", "claim": "tail swings ~2x faster at L7 than at L5, and
   L6 is the sustained input that produced the change", "cites": ["L5", "L7"]}
A single still picture cannot show a rate.

- If the frame does not show what the requirement names, DO NOT answer yet: you have turns left,
  so step or press to get a clearer view and look again. Answer UNKNOWN only when you have
  genuinely run out of ways to see it.

Rules that decide whether your answer is accepted:
- Every answer MUST cite ledger ids. The host rejects an answer with no citations, with an
  unknown id, or whose cited entries are the wrong kind (an atom that needs a picture cannot be
  answered with a state reading).
- If you cannot reach the target state, answer UNKNOWN and cite what you DID observe. Do not
  invent a verdict, and do not claim to have seen something you did not.
- Look before you conclude: one read or one look early saves ten wasted frames.
- DO NOT GUESS FIELD NAMES OR WASTE TURNS ON REDUNDANT DISCOVERY. Turn-0 preflight ALREADY gives
  you `initial_fields`, `visible_key_hints`, `visible_buttons`, and `source_key_names` — do NOT
  re-call `fields`, `hints`, or `listeners` unless you changed screen and genuinely need updated
  controls. A read of a missing field returns `__absent_fields__` naming exactly what was missing.
- The keys are whatever THIS game listens for. If a key does nothing, try another; say so in your
  next read rather than pressing it again.
- HOW TO TELL "nothing happened": compare the values a read returned before and after your action.
  If the field you care about is identical, the action had no effect and repeating it will not help.
  For example, if SPACE leaves `phase` at `ready`, try another key. Look for
  a start/confirm key first (Enter is the common one) and only then use the gameplay keys.
- The host re-evaluates the goal after every action and reports `target_reached` (true/false/null).
  Trust it: when it turns true, stop exploring and answer. When it stays false while your action
  clearly did nothing, change the action.

WORK IN TWO PHASES, AND SAY WHERE YOU ARE. Almost every state requirement has a precondition:
"press K in the air" means the ball must be in play first, and "tip lands in the front court"
means you must have served and jumped. First reach the precondition, then assert.

  {"tool": "goal", "expr": "S.phase === 'serve' && S.ball.y > 0.5"}
  ...host now reports target_reached every turn...

If `target_reached` stays false, adjust your actions. This alone cannot establish a failure.
For example, verify that the ball is in play before testing a gameplay key.
- You have a limited number of turns. Reading the same field repeatedly or running >2 `source`
  queries wastes turns. Use `visible_buttons` from preflight with `click({"text": ...})` to enter
  the EXACT mode named by the requirement (NEVER press Enter blindly if the requirement specifies
  a non-default mode!). Use `act` to chain setup + action + `look` in a single turn.
- SOME ACTIONS NEED TO BE HELD. A charge meter, a power bar, a wind-up, a jump: pressing for 2
  frames and releasing does nothing, and the state will look identical each time. Before concluding
  "that key does nothing", hold it for a few dozen frames and read the meter that should move.
  `keys` with a large `frames` holds for that long; `hold` latch keeps it down across turns.
- CHORDED / SIMULTANEOUS INPUTS ("while holding K, press A/D"): NEVER release the held key first!
  Inside `act`, use `hold` -> `look` -> `keys` (the second key) -> `look` -> `unhold` so the held
  key stays down while the second key is pressed and both states are captured for comparison.
- A value that moves (a charge from 0 to 0.4 to 1) is proof the key IS the right one, even if the
  phase has not changed yet. Read the meter, not only the phase.
"""


def check_ok(answer, ledger, atom, required_kinds) -> bool:
    return check_citations(ledger, answer.get("cites") or [], atom=atom,
                           required_kinds=required_kinds)["ok"]

AUDIT_PROMPT = """You check whether a cited screenshot actually supports a claimed verdict.

You are given the requirement, the claim that was made, and the screenshot(s) the claim cites.
Answer only from what is visible in the image(s). Do not infer behaviour or motion.

Reply with JSON only:
{"supported": "yes" | "no" | "unclear",
 "what_is_visible": "one sentence",
 "why": "why the claim does or does not follow from this frame (one sentence)"}"""


async def _audit_submission(*, model_call, harness_id, timeout, atom, ledger, answer) -> dict:
    """Re-examine the frames the answer cites, with the claim in hand.

    A claim that cites a screenshot the agent captured but never looked at cannot be supported:
    that is refused mechanically, with no model call. When the cited frames WERE looked at, the
    deciding model is shown them together with the claim and must agree it is supported.
    """
    import json as _json

    cites = answer.get("cites") or []
    shots, looked = [], set()
    for entry in ledger.entries:
        if entry.kind != "screenshot":
            continue
        payload = entry.payload
        path = payload.get("path") if isinstance(payload, dict) else payload
        if isinstance(payload, dict) and payload.get("caption"):
            looked.add(entry.id)
        for cited in cites:
            cid = cited.get("id") if isinstance(cited, dict) else cited
            if str(cid) == entry.id and path:
                shots.append((entry.id, path))
    if not shots:
        # A state-only atom: nothing visual to audit.
        return {"ok": True, "why": "no screenshot cited"}
    unseen = [sid for sid, _ in shots if sid not in looked]
    if unseen:
        return {"ok": False,
                "why": (f"the answer cites {unseen} but the agent never looked at those frames; "
                        f"a screenshot it did not examine cannot support a claim")}
    requirement = (atom.get("check") or atom.get("expect") or "")[:1500]
    prompt = (AUDIT_PROMPT + "\n\n=== REQUIREMENT ===\n" + requirement
              + "\n\n=== CLAIM ===\n" + str(answer.get("claim") or "")[:800]
              + "\n\n=== CITED FRAMES ===\n" + ", ".join(sid for sid, _ in shots))
    try:
        reply = await model_call({"system": AUDIT_PROMPT,
                                  "messages": [{"role": "user", "content": prompt}]},
                                 harness_id, timeout, images=[p for _, p in shots][:4])
        verdict = parse_model_json(reply, "evidence audit")
    except Exception as error:  # noqa: BLE001 - an audit that cannot run must not pass a claim
        return {"ok": False, "why": f"the evidence audit could not run: {type(error).__name__}: "
                                    f"{error}"[:200]}
    supported = str(verdict.get("supported") or "").lower()
    if supported != "yes":
        return {"ok": False,
                "why": f"the cited frame(s) do not support the claim: "
                       f"{str(verdict.get('why') or verdict.get('what_is_visible') or supported)[:300]}"}
    return {"ok": True, "why": str(verdict.get("why") or "claim supported by the cited frame")[:300]}

def _answer_from_ledger(ledger: Ledger, atom: dict | None, required_kinds) -> dict | None:
    """Build UNKNOWN-with-citations from what the ledger already holds, when the agent did not.

    This does NOT decide anything: the status is UNKNOWN unless the goal predicate was evaluated
    by the host and found true, which `run_agent` reports separately. What it recovers is the
    citations, so an exploration that ran out of turns still leaves an auditable record instead of
    "the agent never answered".
    """
    observation = next((e for e in reversed(ledger.entries)
                        if e.kind in {"read", "screenshot"}), None)
    if observation is None:
        return None
    cites = [observation.id]
    # Try to also cover the other half of the evidence route, so the record is complete.
    for entry in reversed(ledger.entries):
        if entry.kind != observation.kind and entry.kind in {"read", "screenshot"}:
            cites.append(entry.id)
            break
    return {"status": "UNKNOWN", "cites": cites, "from_ledger_fallback": True,
            "claim": "the agent ran out of turns without answering; this records what it observed"}

def render_observation(atom: dict, target: str, ledger: Ledger, budget_left: dict,
                       last_results: list[dict]) -> str:
    """The per-turn user message: immutable atom prefix first (prefix-cache friendly), volatile state last."""
    routes = required_evidence_routes(atom) if atom else []
    needed = " or ".join(" + ".join(sorted(r)) for r in routes) if routes else "(any observation)"
    contract = (atom or {}).get("contract") or {}
    atom_view = {k: atom.get(k) for k in
                 ("atom_id", "check", "do", "expect", "when", "input_or_trigger", "tolerance")}
    if not atom_view.get("input_or_trigger") and contract.get("input_or_trigger"):
        atom_view["input_or_trigger"] = contract.get("input_or_trigger")
    parts = [f"=== EVIDENCE YOU MUST CITE: {needed} ===",
             "=== ATOM (what must be established) ===",
             json.dumps(atom_view, ensure_ascii=False),
             "", "=== TARGET STATE ===", target or "(none declared)",
             "", "=== BUDGET LEFT ===", json.dumps(budget_left),
             ""]
    turns_left = (budget_left or {}).get("turns")
    if isinstance(turns_left, int) and turns_left <= 0:
        parts.append("!! FINAL TURN (0 TURNS LEFT AFTER THIS). Answer now with what you have, citing "
                     "the ledger. UNKNOWN with citations is a valid, useful answer; running "
                     "out of turns without answering is not.")
    elif isinstance(turns_left, int) and turns_left == 1:
        parts.append("!! 1 TURN LEFT AFTER THIS. Finish any final observation now and answer on this "
                     "or the next turn, citing the ledger.")
    if last_results:
        parts.append("=== RESULTS OF YOUR LAST ACTIONS ===")
        for row in last_results:
            parts.append(json.dumps(row, ensure_ascii=False)[:1200])
        # Spell out whether anything moved: an agent that has to infer "still nothing" from two
        # JSON blobs tends to keep doing the same thing, which is exactly what happened.
        seen = [e.payload for e in ledger.entries if e.kind == "read"]
        if len(seen) >= 2 and seen[-1] == seen[-2]:
            parts.append("NOTE: the exported state did not change at all since your previous "
                         "read. Whatever you just did had no effect; try a DIFFERENT key.")
        parts.append("")
    recent = ledger.entries[-8:]
    if recent:
        parts.append("=== RECENT LEDGER ENTRIES (cite these ids) ===")
        for entry in recent:
            parts.append(json.dumps(entry.public(), ensure_ascii=False)[:600])
    parts += ["", "Reply with ONE JSON action."]
    return "\n".join(parts)


__all__ = ["Entry", "Ledger", "check_citations", "render_observation", "AGENT_SYSTEM_PROMPT",
           "LEDGER_KIND"]

# The host evaluates the agent's predicate against the live page.
PREDICATE_JS = r"""
((expr) => {
  const rawS = window.__arena_state;
  if (!rawS || typeof rawS !== 'object') return {ok: false, err: 'the artifact exports no state'};
  // Clone exported state so a predicate can never mutate live game state (e.g. accidental
  // assignment `S.phase = 'battle'`), and wrap recursively in a read-only Proxy to catch
  // undefined nested property accesses (e.g. `S.player.hp` when the game exports `health`).
  let cloned;
  try {
    cloned = typeof structuredClone === 'function' ? structuredClone(rawS) : JSON.parse(JSON.stringify(rawS));
  } catch (e) {
    try { cloned = JSON.parse(JSON.stringify(rawS)); }
    catch (e2) { cloned = rawS; }
  }
  const missingPaths = new Set();
  const wrap = (obj, prefix) => {
    if (!obj || typeof obj !== 'object') return obj;
    if (ArrayBuffer.isView(obj) || obj instanceof Date || obj instanceof Map
        || obj instanceof Set || obj instanceof RegExp) {
      return obj;
    }
    return new Proxy(obj, {
      get(target, prop, receiver) {
        if (typeof prop === 'symbol') return Reflect.get(target, prop, receiver);
        const val = Reflect.get(target, prop, receiver);
        const path = prefix ? (prefix + '.' + String(prop)) : String(prop);
        if (val === undefined && !(prop in target)) {
          if (!(Array.isArray(target) && typeof prop === 'string' && /^\d+$/.test(prop))) {
            missingPaths.add(path);
          }
          return undefined;
        }
        return (val && typeof val === 'object') ? wrap(val, path) : val;
      },
      set() {
        throw new TypeError('predicate cannot mutate exported state');
      },
      defineProperty() {
        throw new TypeError('predicate cannot mutate exported state');
      },
      deleteProperty() {
        throw new TypeError('predicate cannot mutate exported state');
      }
    });
  };
  let f;
  try { f = new Function('S', '"use strict"; return (' + expr + '\n);'); }
  catch (e) { return {ok: false, err: 'syntax: ' + String(e).slice(0, 200)}; }
  let v;
  try { v = f(wrap(cloned, '')); }
  catch (e) {
    return {ok: false, err: 'runtime: ' + String(e).slice(0, 200),
            missing_paths: [...missingPaths].slice(0, 10)};
  }
  // Snapshot missingPaths BEFORE JSON.stringify(v) so Proxy lookups for .toJSON never pollute it.
  const recordedMissing = [...missingPaths].slice(0, 10);
  // Boolean-ness is decided by JS, not by a `=== true` test: `S.phase === 'battle'` or
  // `S.activeTargets.length` is a legitimate predicate, while assignment is blocked above.
  const type = v === null ? 'null' : typeof v;
  let raw;
  try { raw = (type === 'object') ? JSON.stringify(v).slice(0, 300) : String(v); }
  catch (e) { raw = 'unserialisable'; }
  return {ok: true, truthy: !!v, type, raw, missing_paths: recordedMissing};
})
"""


async def _evaluate_predicate(page, expr: str) -> dict:
    """Evaluate one predicate in the page; never raises."""
    try:
        outcome = await page.evaluate(PREDICATE_JS, expr)
    except Exception as error:  # noqa: BLE001 - an unevaluable predicate decides nothing
        return {"ok": False, "err": f"{type(error).__name__}: {error}"[:200]}
    return outcome if isinstance(outcome, dict) else {"ok": False, "err": "no result"}


def predicate_fields(expr: str) -> list[str] | None:
    """Top-level state fields the predicate names, or None when they cannot be established."""
    from app.services.lean_assertion.state_pass import projected_fields
    return projected_fields({"assert_js": expr})


_TEXT_ONLY_MODEL_TOKENS = (
    "deepseek-chat",
    "deepseek-reasoner",
    "deepseek-r1",
    "deepseek-v3",
    "qwen3-coder",
    "qwen-coder",
)


def _harness_supports_vision(harness_id: str | None) -> bool:
    """Conservatively detect text-only explorer harnesses so we never attach PNGs to them."""
    text = str(harness_id or "").strip().lower()
    if not text:
        return True
    return not any(tok in text for tok in _TEXT_ONLY_MODEL_TOKENS)


MAX_HYBRID_FRAME_DRIFT = 60


def _hybrid_shots_coherent(ledger: Ledger, assert_frame: int, shot_entries: list) -> bool:
    """True when at least one cited screenshot is frame-coherent with the asserted state.

    Uses ``lo < le.frame <= hi`` (inclusive upper bound) because ``keys`` / ``hold`` / ``click``
    stamp their ``action`` ledger entry at the step's END frame — so an assert immediately
    following an action shares ``assert_frame == action_entry.frame == hi`` and must NOT be
    paired with a pre-action screenshot at ``lo < hi``.
    """
    if not shot_entries:
        return True
    for se in shot_entries:
        s_frame = se.frame
        if abs(s_frame - assert_frame) > MAX_HYBRID_FRAME_DRIFT:
            continue
        lo, hi = (assert_frame, s_frame) if assert_frame <= s_frame else (s_frame, assert_frame)
        intervening = False
        for le in ledger.entries:
            if le.kind == "action" and lo < le.frame <= hi:
                payload = le.payload if isinstance(le.payload, dict) else {}
                if any(k in payload for k in (
                    "keys", "holding", "click", "mouse", "steer", "step_until", "precondition_hook"
                )):
                    intervening = True
                    break
        if not intervening:
            return True
    return False


def _cite_id(raw_cid) -> str:
    """Normalize string or dict-shaped (`{'id': 'L2'}`) citation entries to a ledger id string."""
    if isinstance(raw_cid, dict):
        return str(raw_cid.get("id") or "")
    return str(raw_cid or "")


def _cited_only_boot_shots(ledger: Ledger, cites: list) -> bool:
    """True when at least one screenshot is cited and EVERY cited screenshot is a Turn-0 boot shot."""
    shots = []
    for raw_cid in cites or []:
        e = ledger.get(_cite_id(raw_cid))
        if e is not None and e.kind == "screenshot":
            shots.append(e)
    if not shots:
        return False
    return all(isinstance(e.payload, dict) and e.payload.get("is_boot") is True for e in shots)


def trigger_is_required(atom: dict | None) -> bool:
    """Does this atom name an input/trigger that a PASS must be attributed to?

    An atom about the state at load time legitimately holds before anything is pressed; one that
    says "after jumping, press K" does not. Without this distinction the vacuity probe would throw
    away every initial-state atom.
    """
    contract = (atom or {}).get("contract") or {}
    text = str(contract.get("input_or_trigger") or (atom or {}).get("input_or_trigger") or "").strip()
    if not text:
        return False
    low = text.lower()
    if low in {"无", "none", "n/a", "na", "-", "无需输入", "无输入"}:
        return False
    # Pure passive observation instructions ("观察标题页/查看初始界面/observe boot screen") with no
    # input action words do NOT require a gameplay trigger before a Turn-0 boot screenshot is valid.
    has_action = bool(re.search(
        r"(?:按|点击|长按|松开|移动|转向|拖拽|滑动|发射|射击|跳跃|冲刺|拾取|交互|触发|重启|切换|输入|进入|开始|"
        r"\b(?:press|click|hold|release|move|turn|drag|scroll|shoot|fire|jump|dash|pick|interact|trigger|restart|switch|enter|start|key|mouse)\b)",
        low,
    ))
    is_passive_obs = bool(re.search(
        r"(?:观察|查看|检查|核对|确认|审视|\b(?:observe|inspect|check|verify|look\s+at|view)\b)",
        low,
    ))
    if is_passive_obs and not has_action:
        return False
    return True


def assert_status(*, evaluation, absent, vacuity, trigger_required, fields, expr,
                  input_performed: bool | None = None, goal_reached: bool | None = None,
                  state_changed_since_boot: bool | None = None):
    """Turn a host evaluation into a verdict, refusing every way it can be vacuous.

    Returns ``(status, unknown_reason)``. The refusals are the point:

      * a predicate that errored, or that read a field the artifact does not export, decides
        nothing -- a missing field must never be reported as FAIL, which would punish the
        implementation for the artifact's export gap;
      * a predicate that names no state field is a constant dressed as a check;
      * a predicate already true on a fresh page BEFORE any action cannot evidence what the
        atom's trigger did, so a PASS from one is exactly the false PASS this probe exists for;
      * a predicate that evaluates false when the required trigger was never performed or the
        declared goal precondition was never reached is UNKNOWN (``precondition_not_reached``),
        never a false FAIL against a working game.
    """
    if not evaluation.get("ok"):
        return "UNKNOWN", f"predicate_error: {str(evaluation.get('err'))[:160]}"
    if evaluation.get("type") == "undefined":
        return "UNKNOWN", "predicate_returned_undefined"
    if absent:
        return "UNKNOWN", "state_field_missing: " + ", ".join(absent)
    missing_paths = evaluation.get("missing_paths") or []
    if missing_paths:
        return "UNKNOWN", "nested_state_field_missing: " + ", ".join(str(p) for p in missing_paths[:5])
    if not fields and not re.search(r"\bS\b", expr):
        return "UNKNOWN", "predicate_does_not_read_the_exported_state"
    if evaluation.get("truthy"):
        if trigger_required:
            if not isinstance(vacuity, dict) or not vacuity.get("ok"):
                return "UNKNOWN", ("vacuity_probe_failed: "
                                   + str((vacuity or {}).get("err"))[:120])
            if vacuity.get("truthy"):
                return "UNKNOWN", ("predicate_already_held: true on a fresh page before any "
                                   "action, so it cannot evidence this atom's trigger")
        return "PASS", None
    if trigger_required and input_performed is False:
        return "UNKNOWN", "precondition_not_reached: no input trigger was performed before assert"
    if goal_reached is False:
        return "UNKNOWN", "precondition_not_reached: declared goal state was not reached before assert"
    if trigger_required and goal_reached is None and state_changed_since_boot is False:
        return "UNKNOWN", "precondition_not_reached: state unchanged since boot and no goal precondition reached"
    return "FAIL", None


# --------------------------------------------------------------------------------------------
# The executor. One page, hard budgets, every action through the ledger.
# --------------------------------------------------------------------------------------------
VISIBLE_HINTS_JS = r"""
(() => {
  const out = [];
  const seen = new Set();
  const add = (s) => {
    const clean = (s || '').replace(/\s+/g, ' ').trim();
    if (!clean || clean.length > 140 || seen.has(clean)) return;
    seen.add(clean);
    out.push(clean);
  };
  // Capture visible control-legend rows (e.g. `<kbd>Q</kbd> Switch player`) and HUD text.
  for (const el of document.querySelectorAll('body *')) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
    if (el.children.length === 2) {
      const a = (el.children[0].textContent || '').replace(/\s+/g, ' ').trim();
      const b = (el.children[1].textContent || '').replace(/\s+/g, ' ').trim();
      if (a && b && a.length <= 20 && b.length <= 100 && /^[A-Za-z0-9\/\s+\-]+$/.test(a)) {
        add(`${a}: ${b}`);
        continue;
      }
    }
    if (el.children.length) continue;
    const txt = (el.textContent || '').trim();
    if (!txt || txt.length > 100) continue;
    if (/^(shift\s*)?([a-z0-9]|space|enter|tab|esc|w\s*a\s*s\s*d)$/i.test(txt)
        || /press|按|controls?|keys?|mouse|click|move|jump|attack|fire|shoot|interact|switch|camera|pause|reset|start|restart|score|hp|health|stamina|controlled:|phase:|mode:|status:/i.test(txt)) {
      add(txt);
    }
  }
  return out.slice(0, 35);
})()
"""


VISIBLE_BUTTONS_JS = r"""
(() => {
  const out = [];
  const seen = new Set();
  const candidates = document.querySelectorAll(
    'button, [role="button"], a, [onclick], [tabindex], .btn, .mode-btn, .mission, .mission-card, .card, .option, [data-mode], [data-mission]'
  );
  for (const el of candidates) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width < 12 || rect.height < 12 || rect.bottom < 0 || rect.top > window.innerHeight) continue;
    const text = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    if (!text || text.length > 110) continue;
    const key = text.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({
      text,
      x: Math.round(rect.left + rect.width / 2),
      y: Math.round(rect.top + rect.height / 2),
      id: el.id || undefined,
    });
    if (out.length >= 20) break;
  }
  return out;
})()
"""


async def _visible_buttons(page):
    try:
        return await page.evaluate(VISIBLE_BUTTONS_JS)
    except Exception:  # noqa: BLE001
        return []


async def _visible_hints(page):
    try:
        return await page.evaluate(VISIBLE_HINTS_JS)
    except Exception:  # noqa: BLE001 - a page that cannot report hints is not an error
        return []


async def _goal_reached(page, target):
    """Evaluate the goal predicate in the page; None when it cannot be evaluated."""
    if not target:
        return None
    try:
        return await page.evaluate("(expr) => { try { return !!(new Function('S', "
                                   "'return (' + expr + ')')(window.__arena_state)); } "
                                   "catch (e) { return null; } }", target)
    except Exception:  # noqa: BLE001
        return None

LISTENER_SCAN_JS = r"""
(async () => {
  // The game's own source names the keys it listens for. Fetching the entry document is enough:
  // a single-file artifact carries its listener code inline, and this reads only, never executes.
  // The patterns are one-liners on purpose: a multi-line regex literal in a template string is
  // exactly the mistake that made the first version of this scan return an empty list.
  try {
    const html = await (await fetch(location.pathname, {cache: 'no-store'})).text();
    const found = new Set();
    const named = /['"](Key[A-Z]|Digit[0-9]|Arrow(?:Up|Down|Left|Right)|Enter|Space|Escape|Tab|Shift(?:Left|Right)?|Control(?:Left|Right)?|Alt)['"]/g;
    for (const m of html.matchAll(named)) found.add(m[1]);
    const single = /key\s*===?\s*['"]([a-zA-Z0-9])['"]/g;
    for (const m of html.matchAll(single)) found.add(m[1].toLowerCase());
    const listy = /(?:codes|keys)\s*[=:]\s*\[([^\]]{0,300})\]/g;
    for (const m of html.matchAll(listy))
      for (const s of m[1].matchAll(/['"]([^'"]{1,12})['"]/g)) found.add(s[1]);
    return [...found].slice(0, 40);
  } catch (e) { return []; }
})()
"""


async def _game_listeners(page):
    try:
        return await page.evaluate(LISTENER_SCAN_JS)
    except Exception:  # noqa: BLE001 - an artifact that cannot be scanned simply reports none
        return []

def _watch_fields(target: str, action: dict) -> list[str]:
    """The fields worth reading after an action: those the goal names, plus a phase-like field."""
    import re as _re
    found = _re.findall(r"S[.]([A-Za-z_$][0-9A-Za-z_$]*)", target or "")
    fields = []
    for name in found + ["phase", "rally_state"]:
        if name not in fields:
            fields.append(name)
    return fields[:8]

# Normalize common spellings to Playwright key names.
_KEY_ALIASES = {
    "enter": "Enter", "return": "Enter", "numpadenter": "Enter",
    "space": " ", "spacebar": " ", " ": " ",
    "shift": "Shift", "shiftleft": "ShiftLeft", "shiftright": "ShiftRight",
    "control": "Control", "ctrl": "Control", "alt": "Alt", "tab": "Tab", "escape": "Escape",
    "esc": "Escape", "backspace": "Backspace",
    "arrowup": "ArrowUp", "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft",
    "arrowright": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown",
    "left": "ArrowLeft", "right": "ArrowRight",
}


def normalise_key(raw: str) -> str:
    """Map the many ways a key gets written onto the one spelling Playwright accepts."""
    # A bare space IS the spacebar: stripping it would turn a legitimate key into nothing.
    text = " " if str(raw) == " " else str(raw).strip()
    if not text:
        return text
    low = text.lower().replace("-", "").replace("_", "").replace(" ", "")
    if low in _KEY_ALIASES:
        return _KEY_ALIASES[low]
    if len(text) == 1:
        return text            # a bare character: 'k', 'j', 's'
    if low.startswith("key") and len(text) == 4:
        return text[3].lower()  # KeyK -> k
    if low.startswith("digit") and len(text) == 6:
        return text[5]          # Digit1 -> 1
    return text

# Allow handlers triggered by key release to run before the next observation.
RELEASE_SETTLE_FRAMES = 1

DEFAULT_BUDGET = {"max_turns": 20, "max_frames": 3000, "max_screenshots": 6, "max_wall_seconds": 600}


def _budget_time_left(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def _remaining_call_timeout(timeout: float, deadline: float | None) -> float | None:
    """Cap a single model call by the atom's remaining wall-clock budget."""
    remaining = _budget_time_left(deadline)
    if remaining is None:
        return timeout
    if remaining <= 0:
        return None
    return min(timeout, remaining)


_LEAN_CONTEXT_SEMAPHORES: dict[tuple[int, int], asyncio.Semaphore] = {}


def _lean_context_slot():
    """Bound concurrent lean BrowserContexts without holding the global execute_plan browser lock
    across remote LLM wait turns. Controlled by ARENA_MAX_CONCURRENT_LEAN_CONTEXTS (default 4)."""
    from contextlib import asynccontextmanager
    import os as _os

    @asynccontextmanager
    async def _cm():
        raw = _os.environ.get("ARENA_MAX_CONCURRENT_LEAN_CONTEXTS", "4").strip()
        try:
            limit = int(raw)
        except ValueError:
            limit = 4
        if limit <= 0:
            yield
            return
        loop = asyncio.get_running_loop()
        key = (id(loop), limit)
        sem = _LEAN_CONTEXT_SEMAPHORES.get(key)
        if sem is None:
            if len(_LEAN_CONTEXT_SEMAPHORES) > 16:
                _LEAN_CONTEXT_SEMAPHORES.clear()
            sem = asyncio.Semaphore(limit)
            _LEAN_CONTEXT_SEMAPHORES[key] = sem
        async with sem:
            yield

    return _cm()


class LeanBrowserPool:
    """Shared single Chromium + HTTPServer pool for a lean recovery pass.

    Lazily starts one local HTTP server and one headless Chromium process on the first
    ``new_context()`` call so unit tests that mock ``run_agent`` never spawn browsers.
    Each atom gets its own isolated ``BrowserContext`` (clean cookies, storage, and JS
    state), and if Chromium disconnects or crashes mid-pass, the pool automatically
    relaunches it under an async lock.
    """

    def __init__(self, entry_path: Path | str, *, playwright_factory=None, serve_fn=None):
        self.entry_path = Path(entry_path).resolve()
        self._playwright_factory = playwright_factory
        self._serve_fn = serve_fn
        self._lock = asyncio.Lock()
        self._pw_cm = None
        self._pw = None
        self._browser = None
        self._server = None
        self._url: str | None = None
        self.launch_count = 0

    async def __aenter__(self) -> "LeanBrowserPool":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def _launch_browser_locked(self):
        from app.config import browser_launch_args
        if self._browser is not None:
            try:
                await asyncio.wait_for(self._browser.close(), timeout=5)
            except Exception:  # noqa: BLE001
                pass
            self._browser = None

        async def _reset_pw():
            pw_cm, self._pw_cm = self._pw_cm, None
            self._pw = None
            if pw_cm is not None:
                try:
                    await asyncio.wait_for(pw_cm.__aexit__(None, None, None), timeout=5)
                except Exception:  # noqa: BLE001
                    pass

        async def _ensure_pw():
            if self._pw is None:
                if self._playwright_factory is None:
                    from playwright.async_api import async_playwright
                    self._playwright_factory = async_playwright
                self._pw_cm = self._playwright_factory()
                self._pw = await self._pw_cm.__aenter__()

        await _ensure_pw()
        try:
            self._browser = await self._pw.chromium.launch(headless=True, args=browser_launch_args())
        except Exception:  # noqa: BLE001 - Playwright Node driver may have exited; recycle once
            await _reset_pw()
            await _ensure_pw()
            self._browser = await self._pw.chromium.launch(headless=True, args=browser_launch_args())
        self.launch_count += 1
        return self._browser

    async def _ensure_ready(self) -> tuple[object, str]:
        async with self._lock:
            if self._server is None:
                serve_fn = self._serve_fn
                if serve_fn is None:
                    from app.services.lean_assertion.state_pass import _serve as serve_fn
                self._server, self._url = serve_fn(self.entry_path)
            if self._browser is None or not self._browser.is_connected():
                await self._launch_browser_locked()
            return self._browser, str(self._url)

    async def _reconnect_browser(self, failed_browser) -> tuple[object, str]:
        async with self._lock:
            # Never close a still-connected shared browser out from under concurrent workers.
            if self._browser is None or not self._browser.is_connected():
                await self._launch_browser_locked()
            elif self._browser is failed_browser:
                # Browser reports connected; return it so caller can retry new_context without
                # tearing down sibling workers' active contexts.
                pass
            return self._browser, str(self._url)

    def new_context(self, *, viewport: dict | None = None):
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def _cm():
            from app.services.scene_harness import _browser_concurrency_slot

            vp = viewport or {"width": 1280, "height": 720}
            async with _lean_context_slot():
                # Gate only browser startup/context creation with the global browser slot so
                # lean atoms waiting on remote LLM calls never starve execute_plan() workers.
                async with _browser_concurrency_slot():
                    browser, url = await self._ensure_ready()
                    try:
                        context = await browser.new_context(viewport=vp)
                    except Exception:  # noqa: BLE001 - browser may have crashed right before new_context
                        browser, url = await self._reconnect_browser(browser)
                        context = await browser.new_context(viewport=vp)
                try:
                    yield context, url
                finally:
                    try:
                        await asyncio.wait_for(context.close(), timeout=10)
                    except Exception:  # noqa: BLE001
                        pass

        return _cm()

    async def aclose(self) -> None:
        async with self._lock:
            browser, self._browser = self._browser, None
            pw_cm, self._pw_cm = self._pw_cm, None
            self._pw = None
            server, self._server = self._server, None
            self._url = None
        if browser is not None:
            try:
                await asyncio.wait_for(browser.close(), timeout=10)
            except Exception:  # noqa: BLE001
                pass
        if pw_cm is not None:
            try:
                await asyncio.wait_for(pw_cm.__aexit__(None, None, None), timeout=10)
            except Exception:  # noqa: BLE001
                pass
        if server is not None:
            try:
                await asyncio.wait_for(asyncio.to_thread(server.shutdown), timeout=5)
            except Exception:  # noqa: BLE001
                pass
            try:
                server.server_close()
            except Exception:  # noqa: BLE001
                pass


async def _press_for_hold(page, key: str, held: set[str]) -> None:
    """Re-press latched keys so the current phase receives a fresh keydown."""
    if key in held:
        await page.keyboard.up(key)
        await page.keyboard.down(key)
    else:
        await page.keyboard.down(key)
        held.add(key)


async def _release_held(page, held: set[str]) -> None:
    """Release keys and clear the set of keys held across turns."""
    for key in list(held):
        try:
            await page.keyboard.up(key)
        except Exception:  # noqa: BLE001 - a page that is already gone is fine
            pass
    held.clear()


def _input_performed(ledger) -> bool:
    """Whether the agent actually performed a host-recorded native input action.

    Reads ``Entry.payload``. ``precondition_hook`` is NOT counted as native player input so
    triggered atoms still require real keyboard/mouse interaction after a precondition jump.
    Similarly, a zero-input ``steer`` (returning empty key lists with no clicks/mouse) does not
    count as player input.
    """
    for entry in ledger.entries:
        if entry.kind != "action" or not isinstance(entry.payload, dict):
            continue
        payload = entry.payload
        steer_has_input = bool(
            payload.get("steer")
            and int(payload.get("frames_stepped") or 0) > 0
            and (
                any(bool(seq) for seq in (payload.get("key_sequence") or []))
                or payload.get("click_count", 0) > 0
                or payload.get("mouse_count", 0) > 0
            )
        )
        if ((payload.get("keys") and int(payload.get("frames") or 0) > 0)
                or payload.get("holding")
                or payload.get("click")
                or payload.get("mouse")
                or steer_has_input
                or (payload.get("step_until") and int(payload.get("frames_stepped") or 0) > 0)):
            return True
    return False


_JS_SCRIPT_TYPES = frozenset({
    "", "text/javascript", "application/javascript", "application/ecmascript", "text/ecmascript", "module",
})
_STEER_FORBIDDEN_RE = re.compile(
    r"\b(?:window|document|globalThis|Function|eval|fetch|XMLHttpRequest|localStorage|sessionStorage|Reflect|__arena_state|__eval_bridge|constructor|__proto__|prototype|import)\b"
    r"|(?<!\.)\b(?:self|top|parent|frames)\b"
)
_MOTION_ZH_TOKENS = (
    "飘动", "漂移", "卷曲", "摇晃", "摆动", "动画", "切换", "对比", "连续", "静止", "冻结",
    "侧倾", "倾斜", "水花", "上升", "收缩", "步态", "呼吸", "消失", "破碎", "高涨", "移动", "闪烁", "后坐", "火花",
)
_MOTION_EN_RE = re.compile(
    r"\b(?:animation|animated|flutter(?:ing)?|drift(?:ing)?|sway(?:ing)?|rocking|motion|switching|freeze|frozen|compare|comparison|bank(?:ing)?|tilt(?:ing)?|splash|swell(?:ing)?|breath(?:ing)?|shatter|vanish|flicker|recoil|spark)\b",
    re.I,
)


def _inject_closure_bridge_html(html_text: str) -> tuple[str, list[str]]:
    """In-memory only (never touches disk HTML): attach ``window.__eval_bridge`` inside the game's
    largest inline JS ``<script>`` (skipping shaders, importmaps, JSON data scripts, and external
    ``src=`` scripts). Uses ``html.parser`` so ``</script>`` inside comments/strings or non-JS
    script types are never corrupted."""
    from html.parser import HTMLParser

    fns = re.findall(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(", html_text)
    fns += re.findall(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>", html_text)
    transition_fns = [
        f for f in dict.fromkeys(fns)
        if any(
            kw in f.lower()
            for kw in (
                "cerem", "night", "day", "siege", "stage", "level", "convoy", "test",
                "result", "end", "win", "phase", "start", "finish", "skip", "boss",
                "wave", "round", "match", "over", "gala", "relay", "storm", "mode", "diary", "page",
                "spawn", "trigger", "enter", "open", "reset", "advance", "next", "score", "damage",
                "stamina", "serve", "goal", "catch", "alarm", "victory", "lose", "fail", "complete",
            )
        )
    ][:40]

    # Map line/col offsets to string indices so HTMLParser spans map back to html_text cleanly.
    line_starts = [0]
    for idx, ch in enumerate(html_text):
        if ch == "\n":
            line_starts.append(idx + 1)

    def _offset(line: int, col: int) -> int:
        return line_starts[line - 1] + col if 1 <= line <= len(line_starts) else len(html_text)

    class _ScriptFinder(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.in_js_script = False
            self.content_start = -1
            self.spans: list[tuple[int, int]] = []

        def handle_starttag(self, tag, attrs):
            if tag.lower() != "script":
                return
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            if "src" in attr_map:
                return
            stype = attr_map.get("type", "").strip().lower().split(";", 1)[0].strip()
            if stype not in _JS_SCRIPT_TYPES:
                return
            raw_tag = self.get_starttag_text() or ""
            lno, col = self.getpos()
            self.content_start = _offset(lno, col) + len(raw_tag)
            self.in_js_script = True

        def handle_endtag(self, tag):
            if tag.lower() == "script" and self.in_js_script:
                lno, col = self.getpos()
                end_pos = _offset(lno, col)
                if 0 <= self.content_start <= end_pos:
                    self.spans.append((self.content_start, end_pos))
                self.in_js_script = False
                self.content_start = -1

    finder = _ScriptFinder()
    try:
        finder.feed(html_text)
        finder.close()
    except Exception:  # noqa: BLE001
        return html_text, transition_fns
    if not finder.spans:
        return html_text, transition_fns
    s_start, s_end = max(finder.spans, key=lambda sp: sp[1] - sp[0])
    body = html_text[s_start:s_end]
    # Strip trailing whitespace and line/block comments in O(N) without regex backtracking
    # (the old `(?:\s|//[^\n]*|/\*[\s\S]*?\*/)+\Z` suffered exponential ReDoS on trailing spaces).
    end_idx = len(body)
    while end_idx > 0:
        # 1) Trailing whitespace
        new_end = len(body[:end_idx].rstrip())
        if new_end != end_idx:
            end_idx = new_end
            continue
        # 2) Trailing block comment /* ... */
        if body[:end_idx].endswith("*/"):
            open_idx = body.rfind("/*", 0, end_idx - 2)
            if open_idx != -1:
                end_idx = open_idx
                continue
        # 3) Trailing single-line comment on the final line (full-line or inline `})(arg); // end`)
        line_start = body.rfind("\n", 0, end_idx) + 1
        line_str = body[line_start:end_idx]
        c_idx = line_str.find("//")
        if c_idx != -1 and "://" not in line_str[max(0, c_idx - 1):c_idx + 2]:
            end_idx = line_start + c_idx
            continue
        break
    # Match IIFE closing on only the final 512 chars so regex work is strictly O(1).
    tail_start = max(0, end_idx - 512)
    tail = body[tail_start:end_idx]
    m_iife = re.search(r"(\}\s*\)\s*\([^)]*\)\s*;?\s*\Z|\}\s*\([^)]*\)\s*\)\s*;?\s*\Z)", tail)
    bridge_stmt = "\n;try{window.__eval_bridge=function(__c){return eval(__c);};}catch(__e){}\n"
    if not m_iife:
        wrapped = _bridge_inside_wrapper_function(html_text, body, s_start, s_end)
        if wrapped is not None:
            return wrapped, transition_fns
    ins_at = (s_start + tail_start + m_iife.start()) if m_iife else s_end
    return html_text[:ins_at] + bridge_stmt + html_text[ins_at:], transition_fns


# A function whose body opens near the top of the script: `function boot(){`, `async function
# launch(T){`, `window.startAlpine = function(THREE) {`, `const main = (T) => {`, or a load listener.
_WRAPPER_HEAD_RE = re.compile(
    r"(?:(?<![\w$.])(?:async\s+)?function\s*\*?\s*[A-Za-z_$]?[\w$]*\s*\([^()]*\)\s*\{"
    r"|(?<![\w$.])(?:async\s+)?\([^()]*\)\s*=>\s*\{"
    r"|(?<![\w$.])(?:async\s+)?[A-Za-z_$][\w$]*\s*=>\s*\{)"
)
_REGEX_PREFIX_WORDS = frozenset({"return", "typeof", "case", "in", "of", "delete", "void", "throw", "new", "else", "do", "yield", "await"})
_WRAPPER_MIN_SHARE = 0.6


def _js_match_brace(src: str, open_idx: int) -> int | None:
    """Index of the `}` that closes `src[open_idx] == '{'`, skipping strings, template literals
    (with nested `${}`), comments and regex literals. None when the scan is unsure (unbalanced or
    unterminated), so callers fall back to the old behaviour."""
    n = len(src)
    depth = 0
    i = open_idx
    prev = ""  # last significant char; "w" after an identifier/number
    prev_word = ""
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                if src[j] == "\\":
                    j += 1
                elif src[j] == "\n":
                    return None
                j += 1
            if j >= n:
                return None
            i, prev = j + 1, c
            continue
        if c == "`":
            j = i + 1
            while j < n and src[j] != "`":
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "$" and j + 1 < n and src[j + 1] == "{":
                    k = _js_match_brace(src, j + 1)
                    if k is None:
                        return None
                    j = k + 1
                    continue
                j += 1
            if j >= n:
                return None
            i, prev = j + 1, "`"
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            k = src.find("\n", i)
            if k < 0:
                return None
            i = k
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            k = src.find("*/", i + 2)
            if k < 0:
                return None
            i = k + 2
            continue
        if c == "/" and (prev in ("", "(", ",", "=", ":", "[", "!", "&", "|", "?", "{", "}", ";", "+", "-", "*", "%", "<", ">", "~", "^")
                         or (prev == "w" and prev_word in _REGEX_PREFIX_WORDS)):
            j = i + 1
            in_class = False
            while j < n:
                ch = src[j]
                if ch == "\\":
                    j += 2
                    continue
                if ch == "\n":
                    return None
                if ch == "[":
                    in_class = True
                elif ch == "]":
                    in_class = False
                elif ch == "/" and not in_class:
                    break
                j += 1
            if j >= n:
                return None
            j += 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            i, prev = j, "w"
            prev_word = ""
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        if c.isalnum() or c in "_$":
            j = i
            while j < n and (src[j].isalnum() or src[j] in "_$"):
                j += 1
            prev_word = src[i:j]
            i, prev = j, "w"
            continue
        if not c.isspace():
            prev = c
        i += 1
    return None


def _bridge_inside_wrapper_function(html_text: str, body: str, s_start: int, s_end: int) -> str | None:
    """Many games keep all their code inside one function that runs once (`async function boot(){...}
    boot()`, `function launch(T){...} launch(window.THREE)`, `.then(launch)`, `window.startX =
    function(THREE){...}`). A bridge placed at script level cannot see that function's variables, so
    every closure read in the probe comes back null. When the first function body (among those opening near
    the top of the script) that spans most of it, put the bridge at the START of that body (after any directive
    prologue such as 'use strict', which must stay first): a closure created there sees every later
    `let`/`const` of the body once initialised plus every outer binding, and it is installed
    synchronously when the function runs, before any `await`. A script-level bridge is kept as a
    fallback that installs itself only if the function never ran. Returns None when no such function
    is found, so those scripts keep the old placement."""
    head_zone = body[: min(len(body), 3000)]
    for m_head in list(_WRAPPER_HEAD_RE.finditer(head_zone))[:24]:
        open_idx = m_head.end() - 1
        close_idx = _js_match_brace(body, open_idx)
        if close_idx is not None and (close_idx - open_idx) >= _WRAPPER_MIN_SHARE * len(body):
            break
    else:
        return None
    m_dir = re.match(r"(?:\s|/\*[\s\S]*?\*/|//[^\n]*\n)*(?:(['\"])use strict\1\s*;?)?", body[open_idx + 1:])
    in_at = s_start + open_idx + 1 + (m_dir.end() if m_dir else 0)
    # Inside the function body every `let`/`const` of the body is in scope, including ones still in their
    # temporal dead zone (the function is suspended at an `await` before them, e.g. an async asset loader
    # that has not finished). `typeof x` on such a binding throws instead of returning 'undefined', which
    # would lose the whole probe. On that error, evaluate the code once more at global scope: the same
    # result the old script-level bridge gave (closure-only fields null, __arena_state fields intact).
    inner = (
        "\n;try{window.__eval_bridge=function(__c){try{return eval(__c);}catch(__e){"
        "if(__e instanceof ReferenceError&&/before initialization/.test(String(__e.message)))return (0,eval)(__c);"
        "throw __e;}};}catch(__e){}\n"
    )
    fallback = (
        "\n;try{if(typeof window.__eval_bridge!=='function')"
        "window.__eval_bridge=function(__c){return eval(__c);};}catch(__e){}\n"
    )
    return html_text[:in_at] + inner + html_text[in_at:s_end] + fallback + html_text[s_end:]


def _extract_game_control_map(html_text: str) -> dict:
    """Static zero-cost Turn-0 control & closure map so sibling chunks of the same game
    do not spend 3+ turns re-grepping index.html for key bindings and function signatures."""
    text = html_text or ""
    # Key codes / keys referenced in keydown handlers
    key_codes = list(dict.fromkeys(re.findall(r"['\"](Key[A-Z]|Digit[0-9]|Arrow(?:Up|Down|Left|Right)|Space|Enter|Escape|Shift(?:Left|Right)?|Tab)['\"]", text)))[:24]
    # Compact function signatures (first line only) for transition/gameplay functions
    fn_sigs: list[str] = []
    seen_fn: set[str] = set()
    kws = (
        "start", "reset", "init", "enter", "trigger", "alarm", "interact", "pickup", "grab",
        "score", "win", "lose", "end", "over", "finish", "phase", "stage", "level", "round",
        "wave", "night", "day", "boss", "mode", "spawn", "update", "move", "jump", "serve",
        "kick", "pass", "cross", "shoot", "hack", "seal", "exit", "escape", "catch", "collide",
        "damage", "stamina", "replay", "cerem", "result", "publish",
    )
    for m in re.finditer(r"\b(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)\n]{0,70})\)", text):
        name, params = m.group(1), m.group(2).strip()
        if name in seen_fn:
            continue
        if any(k in name.lower() for k in kws):
            seen_fn.add(name)
            fn_sigs.append(f"{name}({params})")
            if len(fn_sigs) >= 28:
                break
    # Top-level const/let object/array declarations with short preview
    const_previews: list[str] = []
    seen_c: set[str] = set()
    for m in re.finditer(r"(?:^|\n)[ \t]{0,4}(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*([^\n]{1,90})", text):
        name, rhs = m.group(1), m.group(2).strip()
        if name in seen_c or len(name) < 1:
            continue
        low = name.lower()
        if name in {"G", "S", "P", "GS", "LOOT", "CAMERAS", "GUARDS", "EXITS"} or any(
            k in low for k in ("state", "game", "player", "loot", "guard", "cam", "exit", "score", "level", "stage", "wave", "match", "ball", "speed", "weight", "radius", "timer", "alarm", "stamina", "config", "cfg")
        ):
            seen_c.add(name)
            const_previews.append(f"{name} = {rhs[:75]}")
            if len(const_previews) >= 20:
                break
    out: dict = {}
    if key_codes:
        out["key_codes"] = key_codes
    if fn_sigs:
        out["fn_signatures"] = fn_sigs
    if const_previews:
        out["key_declarations"] = const_previews
    return out


def _extract_closure_vars(html_text: str) -> list[str]:
    """Extract likely game-state closure variable names from inline JS so precondition_hook
    callers do not guess `G` vs `state` vs `game` blindly (read-only static scan)."""
    raw_vars = re.findall(
        r"(?:^|\n)[ \t]{0,4}(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:\{|\[|new\s+(?:Map|Set|THREE)|-?\d|false|true|['\"`]|null)",
        html_text or "",
    )
    kws = (
        "state", "game", "player", "match", "world", "level", "stage", "round", "wave",
        "score", "hud", "boss", "enem", "entit", "unit", "team", "ball", "car", "ship",
        "hero", "inv", "loot", "food", "time", "day", "night", "phase", "mode", "cfg",
        "config", "sim", "run", "exped", "mission", "quest", "camp", "guard", "alarm",
        "stamina", "hp", "health", "ammo", "fuel", "heat", "wind", "weather", "clock",
        "camera", "cam", "scene", "board", "grid", "map", "track", "race", "lap",
    )
    short_ok = {"G", "S", "P", "GS", "ST", "GM", "UI", "HUD", "AI"}
    seen: list[str] = []
    for name in dict.fromkeys(raw_vars):
        low = name.lower()
        if name in short_ok or any(k in low for k in kws):
            seen.append(name)
            if len(seen) >= 30:
                break
    return seen


def _needs_multiframe_evidence(atom: dict) -> bool:
    check_text = (str((atom or {}).get("check") or "") + " " + str((atom or {}).get("expect") or ""))
    return any(tok in check_text for tok in _MOTION_ZH_TOKENS) or bool(_MOTION_EN_RE.search(check_text))


def _check_probe_js_readonly(js_code: str) -> str | None:
    """Reject probe_js expressions that attempt to mutate game/DOM state.
    probe_js is strictly for read-only inspection of internal closure variables,
    window.__arena_state, 3D scene/collider geometry, or entity lists via window.__eval_bridge."""
    s = (js_code or "").strip()
    if not s:
        return "probe_js requires a non-empty JS expression"
    # Strip string and regex literals first so selectors like `[aria-pressed="true"]`
    # or regexes like `/foo*=/` do not trigger false mutation rejections.
    s_no_str = re.sub(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`", '""', s)
    s_clean = re.sub(r"/(?:\\.|[^/\\\n])+/[gimsuy]*", "//", s_no_str)
    low = s_clean.lower()
    # Allow non-mutating sorts on freshly copied arrays (`x.slice().sort(...)` / `[...x].sort(...)`)
    # and local `let`/`var` loop counters/accumulators (`let i = 0; i++`, `let sum = 0; sum += ...`).
    low_checked = re.sub(r"\.slice\([^)]*\)\s*\.sort\(", ".slice()._safe_sort(", low)
    low_checked = re.sub(r"\[\s*\.\.\.[^\]]+\]\s*\.sort\(", "[]. _safe_sort(", low_checked)
    local_scalars = set(
        re.findall(r"\b(?:let|var)\s+([a-z_$][\w$]*)\s*=", low)
    )
    for vname in local_scalars:
        ev = re.escape(vname)
        low_checked = re.sub(rf"\b{ev}\s*(?:\+\+|--)|(?:\+\+|--)\s*{ev}\b", " ", low_checked)
        low_checked = re.sub(rf"\b{ev}\s*(?:\+=|-=)", " ", low_checked)
    forbidden = (
        "innerhtml", "outerhtml", "appendchild", "removechild", "createelement",
        "setattribute", "localstorage", "sessionstorage", "fetch(", "xmlhttprequest",
        "dispatchevent", ".pop(", ".splice(", ".shift(", ".unshift(", "delete ",
        "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "??=",
        "reflect.", "defineproperty", "defineproperties", "setprototypeof", "object.assign",
        ".sort(", ".reverse(", ".fill(", ".copywithin(", ".set(", ".add(", ".clear(",
        "++", "--", "eval(", "new function", "__proto__", ".prototype",
    )
    for tok in forbidden:
        if tok in low_checked:
            return f"probe_js must be read-only (forbidden token {tok!r})"
    if re.search(r"__arena_state\s*=(?!=)|object\.assign\s*\(\s*(?:window\.)?__arena_state", low):
        return "probe_js cannot mutate window.__arena_state (read-only access is allowed)"
    # Collect local container variables created inside this read-only IIFE (`const out = {}` / `[]`),
    # so read-only collection loops (`out[k] = ...`) are permitted while external mutations remain blocked.
    local_containers = set(
        re.findall(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:\{\s*\}|\[\s*\])", s_clean)
    )
    # Strip local variable / destructuring declarations (`const x = ...`, `const {a, b} = ...`,
    # `const [x] = ...`, and comma-separated `const p = a, v = b;`)
    stripped = re.sub(
        r"\b(?:const|let|var)\s+(?:[A-Za-z_$][\w$]*|\{[^}]*\}|\[[^\]]*\])\s*=(?![=>])",
        "",
        s_clean,
    )
    # Also allow subsequent comma-separated declarators inside a `const/let/var` statement
    # (e.g. `const p = s.mount.position, v = s.mount.velocity;`) when preceded by a comma + simple identifier
    # and the source actually has a `const`/`let`/`var` declaration.
    if re.search(r"\b(?:const|let|var)\b", s_clean):
        stripped = re.sub(
            r",\s*[A-Za-z_$][\w$]*\s*=(?![=>])",
            ", ",
            stripped,
        )
    # Allow property/index writes strictly on locally-created empty containers (`out[k] =` or `out.k =`)
    for cname in local_containers:
        stripped = re.sub(
            rf"\b{re.escape(cname)}(?:\s*\[[^\]]+\]|\s*\.[A-Za-z_$][\w$]*)\s*=(?![=>])",
            "",
            stripped,
        )
    if re.search(r"(?<![=!<>])=(?![=>])", stripped):
        return "probe_js must be read-only (mutating assignments `=` are forbidden; use precondition_hook for precondition setup)"
    return None


def read_function_source(entry_path, name: str, *, max_lines: int = 80) -> dict:
    """Host read of a named function/const definition from the artifact's own bytes."""
    from pathlib import Path as _Path

    target = re.sub(r"[^A-Za-z0-9_$]", "", str(name or "").strip())
    if not target:
        return {"error": "read_function requires a valid JS identifier `name`"}
    path = _Path(entry_path)
    try:
        lines = path.read_bytes().decode("utf-8", errors="replace").splitlines()
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"[:200]}
    pat = re.compile(
        rf"\b(?:async\s+)?function\s+{re.escape(target)}\s*\("
        rf"|\b(?:const|let|var)\s+{re.escape(target)}\s*="
    )
    for idx, line in enumerate(lines):
        if not pat.search(line):
            continue
        # Brace-balance forward up to max_lines
        out: list[str] = []
        depth = 0
        opened = False
        for j in range(idx, min(len(lines), idx + max_lines)):
            ln = lines[j]
            out.append(f"{j + 1}: {ln[:260]}")
            for ch in ln:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
            if opened and depth <= 0:
                break
            if not opened and ";" in ln and j > idx:
                break
        return {"file": path.name, "name": target, "start_line": idx + 1, "lines": out}
    return {"file": path.name, "name": target, "found": False, "note": f"no definition found for {target!r}"}


_BUSY_WAIT_FORBIDDEN_RE = re.compile(
    r"\b(?:while|do)\s*\(|\b(?:Date\.now|performance\.now)\b"
)


def _check_steer_control_js(control_js: str) -> str | None:
    """Reject steer control_js attempting to escape the read-only S/mem sandbox."""
    m = _STEER_FORBIDDEN_RE.search(control_js or "")
    if m:
        return f"steer control_js cannot reference {m.group(0)!r} (use only read-only S and mem)"
    bm = _BUSY_WAIT_FORBIDDEN_RE.search(control_js or "")
    if bm:
        return f"steer control_js cannot use busy-wait/clock loop {bm.group(0)!r} under stepped clock"
    return None


def _check_step_until_expr_readonly(expr: str) -> str | None:
    """Reject step_until condition expressions that reference globals or mutate state."""
    s = (expr or "").strip()
    if not s:
        return "step_until expr must be non-empty"
    m = _STEER_FORBIDDEN_RE.search(s)
    if m:
        return f"step_until expr cannot reference {m.group(0)!r} (use only read-only S)"
    bm = _BUSY_WAIT_FORBIDDEN_RE.search(s)
    if bm:
        return f"step_until expr cannot use busy-wait/clock loop {bm.group(0)!r} under stepped clock"
    ro_err = _check_probe_js_readonly(s)
    if ro_err is not None:
        return f"step_until expr rejected: {ro_err}"
    return None


async def run_agent(*, entry, atom, target, model_call, harness_id, timeout=600,
                    shot_dir=None, budget=None, required_kinds=None, log=None,
                    skip_submission_audit: bool = False,
                    browser_pool: LeanBrowserPool | None = None,
                    audit_harness_id: str | None = None,
                    play_hint: str | None = None,
                    allow_precondition_hook: bool = False):
    """Let the agent act, then validate its answer against the host's own record.

    Returns ``{"status", "claim", "cites", "ledger", "budget_used", "turns", "error",
    "transcript"}``. ``status`` is UNKNOWN whenever the host cannot substantiate the answer, which
    is the only safe default: an agent that says PASS with no record gets nothing.
    """
    import os as _os_env
    import tempfile

    from app.services.lean_assertion import STEPPED_CLOCK_JS
    from app.services.lean_assertion.state_pass import PROJECTED_SNAPSHOT_JS, settle

    hook_enabled = bool(allow_precondition_hook) or (
        _os_env.environ.get("ARENA_ALLOW_PRECONDITION_HOOK", "").strip().lower() in {"1", "true", "yes", "on"}
    )
    hook_uses = 0
    hook_attempts = 0
    hook_nudge_sent = False
    _FORBIDDEN_HOOK_PATTERNS = (
        "innerhtml", "outerhtml", "textcontent", "innertext", "createelement",
        "appendchild", "insertbefore", "style.", "setattribute", "__arena_state",
        "canvas", "getcontext", "fillrect", "drawimage", "fetch(", "localstorage",
    )
    HOOK_SYSTEM_ADDENDUM = (
        "\n\n=== OPTIONAL PRECONDITION HOOK (ENABLED FOR HARD-TO-REACH PRECONDITIONS) ===\n"
        "If a requirement tests a deep late-game / multi-stage / spatial / resource precondition "
        "(e.g. Night 7, Boss phase, Level 3 convoy, 7-page results board, post-match ceremony, low-food/low-stamina, "
        "or standing within 1.5m of a specific exhibit/door/NPC) that normal opening play cannot reach within 1-2 turns, "
        "DO NOT waste turns grepping! Check `closure_vars` and `closure_functions` in Turn-0 preflight, do at most ONE "
        "narrow `source` query to inspect exact field/signature names, and IMMEDIATELY call `precondition_hook` by Turn 2-3! "
        "The host injects an in-memory closure bridge `window.__eval_bridge(code)` directly INSIDE the game's own script scope "
        "(without modifying the HTML on disk or altering rendering/physics/scoring), so your `js` can read/set internal "
        "precondition state (e.g. stage counters or player position) and invoke its OWN existing transition functions:\n"
        "  {\"tool\": \"precondition_hook\", \"js\": \"G.day = 7; G.fuel = 10; startNight();\", \"reason\": \"advance to Night 7 precondition\", \"frames\": 30, \"label\": \"night7\"}\n"
        "  {\"tool\": \"precondition_hook\", \"js\": \"player.x = LOOT[0].x - 1.0; player.z = LOOT[0].z;\", \"reason\": \"position player within 1.5m of exhibit 0 before testing E pickup\", \"frames\": 10, \"label\": \"near_loot0\"}\n"
        "STRICT INTEGRITY RULES (enforced by host & recorded in Ledger):\n"
        "1. ALWAYS enter active gameplay FIRST (e.g. press Enter / click Start to dismiss the title "
        "overlay) BEFORE calling `precondition_hook`, otherwise the title overlay stays on top of the "
        "transitioned state!\n"
        "2. NEVER touch DOM/CSS/canvas/window.__arena_state (automatically rejected!).\n"
        "3. NEVER fabricate or overwrite the visual/metric outcome being tested — ONLY set up the "
        "precondition (stage/counter/position/transition function), then let the game's OWN rendering & logic run "
        "and verify with genuine user inputs (`keys`/`click`/`hold`/`steer`/`burst`/`look`/`assert`).\n"
        "=== READ-ONLY INTERNAL PROBE, AUDIO LOG, RELOAD & FUNCTION SOURCE ===\n"
        "- `{\"tool\": \"probe_js\", \"expr\": \"({px: player.x, pz: player.z, loot: LOOT.map(l => ({name:l.name, x:l.x, z:l.z, w:l.weight, v:l.value, taken:l.taken}))})\"}` "
        "reads internal closure variables, `window.__arena_state`, `window.__arena_audio_log` (records WebAudio `AudioScheduledSourceNode.start()` events with `{frame, virt_ms, node, type, freq}`), "
        "3D positions/colliders/Box3 bounds, or entity arrays WITHOUT mutating state.\n"
        "- `{\"tool\": \"read_function\", \"name\": \"updateMovement\"}` reads a full named function/const body from index.html into the Ledger (do NOT read the same function twice).\n"
        "- `{\"tool\": \"act\", \"steps\": [{\"tool\": \"reload\"}, ...]}` cleanly reloads the page at frame+20 for deterministic restart/dual-run checks.\n"
        "- NOTE: `steer` is a TOP-LEVEL tool call (never place `steer` inside `act.steps`). Keep `source`+`read_function` to <=3 calls total and execute genuine gameplay/hook actions by Turn 3-5!"
    )
    NO_SCREENSHOT_ADDENDUM = (
        "\n\n=== HEADLESS STATE/GEOMETRY/AUDIO MODE (max_screenshots=0) ===\n"
        "Screenshots are DISABLED for this run. NEVER call `look`, `screenshot`, or `burst` — they will be rejected. "
        "Use `read`, `probe_js` (including `window.__arena_audio_log` for audio checks), `read_function`, `source`, "
        "`precondition_hook`, `keys`, `hold`, `click`, `steer` (top-level), `step_until`, `act` (supports `reload`), and `answer`."
    )

    # Closure-bridge injection is defined at module level as `_inject_closure_bridge_html`.
    budget = {**DEFAULT_BUDGET, **(budget or {})}
    max_wall_seconds = budget.get("max_wall_seconds")
    started_monotonic = time.monotonic()
    deadline = (started_monotonic + float(max_wall_seconds)) if max_wall_seconds else None
    shot_dir = Path(shot_dir) if shot_dir else Path(tempfile.mkdtemp(prefix="agent-shots-"))
    shot_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger()
    held: set[str] = set()   # latched keys, survive across turns
    used = {"turns": 0, "frames": 0, "screenshots": 0, "wall_seconds": 0.0}
    wall_budget_exceeded = False
    transcript, last_results = [], []
    answer = {"status": "UNKNOWN", "claim": "the agent never answered", "cites": []}
    # Preserve the reason for the last rejected predicate.
    last_refusal = None
    schema_entry = None
    state_half_advised = False
    motion_multiframe_advised = False
    source_queries_used = 0
    read_functions_seen: set[str] = set()
    latest_preview_path: Path | None = None
    # The pre-state the agent is driving toward, set by its own `goal` action. The host evaluates
    # it every turn, which is the closed loop this channel was missing.
    goal_state = {"expr": target or "", "ever_reached": None}
    error = None
    explorer_completed = False
    _mc_accepts_images = False
    _mc_accepts_call_role = False
    _explorer_vision_ok = False
    wants_visual = False

    entry_path = Path(entry).resolve()
    owns_pool = browser_pool is None
    active_pool = LeanBrowserPool(entry_path) if owns_pool else browser_pool
    closure_functions: list[str] = []
    closure_vars: list[str] = []
    game_control_map: dict = {}
    try:
        async with active_pool.new_context(viewport={"width": 1280, "height": 720}) as (context, url):
            # The wall budget measures the agent's own work. new_context waits on the process-wide
            # browser slot, which another parent's scene capture can hold for minutes; counting that
            # wait spent whole budgets before turn 1 (turns 0, wall_budget_exceeded) with
            # --workers 2. The total elapsed time is still reported in used["wall_seconds"].
            if max_wall_seconds:
                deadline = time.monotonic() + float(max_wall_seconds)
            await context.add_init_script(STEPPED_CLOCK_JS)
            page = await context.new_page()
            if entry_path.is_file():
                try:
                    raw_html = entry_path.read_text(encoding="utf-8", errors="ignore")
                    game_control_map = _extract_game_control_map(raw_html)
                    if hook_enabled:
                        from urllib.parse import urlsplit as _urlsplit
                        patched_html, closure_functions = _inject_closure_bridge_html(raw_html)
                        closure_vars = _extract_closure_vars(raw_html)
                        entry_url_path = _urlsplit(url).path

                        async def _intercept_entry(route):
                            req = route.request
                            if req.resource_type == "document" and _urlsplit(req.url).path == entry_url_path:
                                await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=patched_html)
                            else:
                                await route.continue_()

                        await page.route("**/*", _intercept_entry)
                except Exception:  # noqa: BLE001 - fall back to unmodified page load
                    closure_functions = []
                    closure_vars = []
                    game_control_map = {}
            await page.goto(url, wait_until="load", timeout=30000)
            await settle(page)
            await page.evaluate("window.__step(20)")
            frame = 20
            # Deterministic Turn-0 pre-flight probe (0 LLM calls):
            # 1) If a state-only atom runs on a game that has no __arena_state at boot AND does not
            #    mention __arena_state anywhere in its local JS/HTML files, fail fast with 0 LLM calls.
            # 2) Otherwise pre-populate Turn 1 with live state schema + visible key hints so the
            #    agent skips 2-3 mandatory discovery turns.
            try:
                boot_schema = await page.evaluate(FIELD_SHAPE_JS)
            except Exception:  # noqa: BLE001
                boot_schema = None
            state_exported = isinstance(boot_schema, dict) and bool(boot_schema)
            if not state_exported and _is_state_only(atom, required_kinds):
                source_mentions_state = False
                try:
                    candidates_files = [entry_path] + sorted(
                        p for p in entry_path.parent.rglob("*")
                        if not p.is_symlink() and p.is_file() and p.suffix.lower() in {".js", ".mjs"}
                        and "node_modules" not in p.parts
                    )[:64]
                    for src_file in candidates_files:
                        if src_file.is_file() and "__arena_state" in src_file.read_text(encoding="utf-8", errors="ignore"):
                            source_mentions_state = True
                            break
                except Exception:  # noqa: BLE001
                    source_mentions_state = True
                if not source_mentions_state:
                    answer = {
                        "status": "UNKNOWN",
                        "claim": "state_not_exported: artifact exports no window.__arena_state and source does not define it",
                        "cites": [],
                    }
                    error = "state_not_exported"
            if error is None:
                preflight_info: dict = {}
                if state_exported:
                    schema_entry = ledger.add("read", frame, boot_schema)
                    preflight_info["initial_fields"] = schema_entry.public()
                boot_hints_cached: list = []
                try:
                    boot_hints = await _visible_hints(page)
                    if boot_hints:
                        boot_hints_cached = list(boot_hints)
                        preflight_info["visible_key_hints"] = boot_hints
                except Exception:  # noqa: BLE001
                    pass
                try:
                    boot_buttons = await _visible_buttons(page)
                    if boot_buttons:
                        preflight_info["visible_buttons"] = boot_buttons
                except Exception:  # noqa: BLE001
                    pass
                try:
                    boot_listeners = await _game_listeners(page)
                    if boot_listeners:
                        preflight_info["source_key_names"] = boot_listeners
                except Exception:  # noqa: BLE001
                    pass
                # Direct multimodal vision capability check: attach boot/live screenshots ONLY when
                # BOTH model_call accepts `images` AND the explorer harness supports vision inputs.
                import inspect as _inspect_mc
                _mc_accepts_images = False
                _mc_accepts_call_role = False
                try:
                    _mc_sig = _inspect_mc.signature(model_call)
                    _has_varkw = any(
                        p.kind == _inspect_mc.Parameter.VAR_KEYWORD for p in _mc_sig.parameters.values()
                    )
                    _mc_accepts_images = "images" in _mc_sig.parameters or _has_varkw
                    _mc_accepts_call_role = "call_role" in _mc_sig.parameters or _has_varkw
                except (TypeError, ValueError):
                    _mc_accepts_images = False
                    _mc_accepts_call_role = False
                _explorer_vision_ok = _mc_accepts_images and _harness_supports_vision(harness_id)
                # For visual atoms, capture a free Turn-0 boot screenshot (0 LLM calls) when the
                # explorer supports direct multimodal input, tagged `is_boot=True` so action-triggered
                # atoms can never be falsely decided from a 0-input boot screen.
                routes_preflight = required_evidence_routes(atom) if atom is not None else []
                wants_visual = any("screenshot" in r for r in routes_preflight) or (
                    bool(required_kinds) and any(k in {"image", "video", "hud", "screenshot"} for k in required_kinds)
                )
                if _explorer_vision_ok and wants_visual and used["screenshots"] < budget["max_screenshots"]:
                    try:
                        boot_shot_path = shot_dir / f"{used['screenshots']:02d}-boot.png"
                        await page.screenshot(path=str(boot_shot_path), type="png")
                        used["screenshots"] += 1
                        boot_shot_entry = ledger.add("screenshot", frame, {
                            "path": str(boot_shot_path),
                            "caption": "initial boot frame (attached directly as image)",
                            "is_boot": True,
                        })
                        preflight_info["boot_screenshot"] = boot_shot_entry.public()
                    except Exception:  # noqa: BLE001
                        pass
                if play_hint:
                    preflight_info["verified_reachability_hint"] = str(play_hint)[:600]
                if hook_enabled and closure_functions:
                    preflight_info["closure_functions"] = closure_functions
                if hook_enabled and closure_vars:
                    preflight_info["closure_vars"] = closure_vars
                    try:
                        live_closure_probe = await page.evaluate(
                            """(names) => {
                              if (typeof window.__eval_bridge !== 'function') return {};
                              const out = {};
                              for (const n of names) {
                                try {
                                  const v = window.__eval_bridge('(typeof ' + n + ' !== "undefined" ? ' + n + ' : undefined)');
                                  if (v === undefined) continue;
                                  if (v === null || typeof v !== 'object') {
                                    out[n] = typeof v === 'string' ? v.slice(0, 40) : v;
                                  } else if (Array.isArray(v)) {
                                    const sampleKeys = (v[0] && typeof v[0] === 'object') ? Object.keys(v[0]).slice(0, 8) : [];
                                    out[n] = {type: 'Array', len: v.length, item_keys: sampleKeys};
                                  } else {
                                    out[n] = Object.keys(v).slice(0, 14);
                                  }
                                } catch (_) {}
                              }
                              return out;
                            }""",
                            closure_vars[:18],
                        )
                        if isinstance(live_closure_probe, dict) and live_closure_probe:
                            preflight_info["live_closure_summary"] = live_closure_probe
                    except Exception:  # noqa: BLE001
                        pass
                if game_control_map:
                    preflight_info["game_control_map"] = game_control_map
                if preflight_info:
                    last_results = [{"preflight": preflight_info}]

            async def do_read(fields):
                nonlocal frame
                values = await page.evaluate(PROJECTED_SNAPSHOT_JS.strip() + "([%s])" %
                                             ",".join(json.dumps(f) for f in fields))
                values = values or {}
                # Distinguish missing fields from exported values.
                absent = [f for f in fields if f not in values]
                if absent:
                    values = {**values, "__absent_fields__": absent}
                entry = ledger.add("read", frame, values)
                return entry

            async def vacuity_probe(expr):
                """Evaluate the predicate on a FRESH page that has performed no action at all.

                A predicate already true here cannot be evidence of what the atom's trigger did.
                One extra page in the same context -- no second browser, no second server, and the
                page is closed immediately.

                The probe advances the SAME number of frames the agent has used, because the only
                difference that matters is the agent's INPUT: under the stepped clock nothing moves
                until frames are stepped, so a frame-matched probe isolates the input exactly. A
                fixed 20-frame probe would miss a predicate that becomes true after a long idle
                warm-up and would refuse it as vacuous only by luck.
                """
                probe = await context.new_page()
                try:
                    await probe.goto(url, wait_until="load", timeout=30000)
                    await settle(probe)
                    # Cap probe stepping so long FSM steers (up to 36,000 frames) never time out
                    # vacuity_probe into a false UNKNOWN; stepping in bounded chunks also keeps the
                    # page responsive.
                    probe_frames = min(max(frame, 20), 600)
                    await probe.evaluate(f"window.__step({probe_frames})")
                    return await _evaluate_predicate(probe, expr)
                finally:
                    try:
                        await probe.close()
                    except Exception:  # noqa: BLE001 - a probe page that is already gone is fine
                        pass

            while error is None and used["turns"] < budget["max_turns"]:
                call_timeout = _remaining_call_timeout(timeout, deadline)
                if call_timeout is None:
                    wall_budget_exceeded = True
                    error = f"wall_clock_budget_exceeded ({max_wall_seconds}s)"
                    break
                used["turns"] += 1
                left = {"turns": budget["max_turns"] - used["turns"],
                        "frames": budget["max_frames"] - used["frames"],
                        "screenshots": budget["max_screenshots"] - used["screenshots"]}
                if deadline is not None:
                    left["wall_seconds"] = round(_budget_time_left(deadline) or 0.0, 1)
                # Re-evaluate the declared goal each turn, using the atom target as a fallback.
                arrived = await _goal_reached(page, goal_state["expr"])
                if arrived is not None:
                    if arrived:
                        goal_state["ever_reached"] = True
                    elif goal_state["ever_reached"] is None:
                        goal_state["ever_reached"] = False
                    left["target_reached"] = arrived
                    left["goal"] = goal_state["expr"][:200]
                prompt = render_observation(atom, goal_state["expr"], ledger, left, last_results)
                # Direct multimodal vision for the explorer: attach the latest 2 frozen screenshots
                # from the ledger directly to the explorer's turn call (only when model_call accepts
                # `images` AND the explorer harness supports vision).
                attached_shots: list[tuple[str, str]] = []
                if _explorer_vision_ok and wants_visual:
                    for e in reversed(ledger.entries):
                        if e.kind != "screenshot":
                            continue
                        sp = e.payload.get("path") if isinstance(e.payload, dict) else (e.payload if isinstance(e.payload, str) else None)
                        if sp and Path(sp).is_file():
                            attached_shots.append((e.id, sp))
                            if len(attached_shots) >= 2:
                                break
                    attached_shots.reverse()
                    # Attach the live post-action preview frame if the explorer acted since its
                    # last frozen screenshot, so it never flies blind after click/keys/mouse/step.
                    if latest_preview_path is not None and latest_preview_path.is_file():
                        preview_str = str(latest_preview_path)
                        if all(sp != preview_str for _, sp in attached_shots):
                            if len(attached_shots) >= 2:
                                attached_shots = [attached_shots[-1], ("LIVE_PREVIEW_UNCITABLE", preview_str)]
                            else:
                                attached_shots.append(("LIVE_PREVIEW_UNCITABLE", preview_str))
                turn_prompt = prompt
                if attached_shots:
                    labels = ", ".join(f"{lid} ({Path(sp).name})" for lid, sp in attached_shots)
                    has_preview = any(lid == "LIVE_PREVIEW_UNCITABLE" for lid, _ in attached_shots)
                    preview_note = (
                        " NOTE: `LIVE_PREVIEW_UNCITABLE` shows the CURRENT live screen after your last action "
                        "(it is NOT in the ledger yet!). If it shows the target state you need, call "
                        "`{\"tool\": \"look\", \"label\": \"...\"}` to freeze it into the ledger before submitting `verdict`."
                        if has_preview else ""
                    )
                    turn_prompt = (
                        prompt
                        + f"\n\n=== ATTACHED LIVE SCREENSHOTS (in order): {labels} ===\n"
                        + "Inspect the attached image(s) directly. If a LEDGER screenshot (`L...`) ALREADY clearly "
                        + "shows everything the atom asks (e.g. a Ready-screen control list or initial scene), "
                        + "submit `verdict` immediately citing that ledger id — do NOT take duplicate screenshots. "
                        + "If you need a dynamic state (e.g. selecting a specific mode, triggering an action/animation, "
                        + "aiming camera, or reaching a time window), use `click(text=...)`, `mouse`, `keys`, `step_until`, "
                        + "or `act` to reach it, and capture a fresh `look` or `burst` AFTER the action so the "
                        + "frozen ledger frame actually shows the target state before submitting `verdict`."
                        + preview_note
                    )
                try:
                    import asyncio
                    mc_kwargs: dict = {}
                    if attached_shots:
                        mc_kwargs["images"] = [sp for _, sp in attached_shots]
                    if _mc_accepts_call_role:
                        mc_kwargs["call_role"] = "explorer"
                    sys_prompt_active = (
                        AGENT_SYSTEM_PROMPT
                        + (HOOK_SYSTEM_ADDENDUM if hook_enabled else "")
                        + (NO_SCREENSHOT_ADDENDUM if int(budget.get("max_screenshots") or 0) <= 0 else "")
                    )
                    reply = await asyncio.wait_for(
                        model_call(
                            {"system": sys_prompt_active,
                             "messages": [{"role": "user", "content": turn_prompt}]},
                            harness_id, call_timeout, **mc_kwargs),
                        timeout=call_timeout,
                    )
                except asyncio.TimeoutError:
                    wall_budget_exceeded = True
                    error = f"wall_clock_budget_exceeded ({max_wall_seconds}s)"
                    break
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"[:400]
                    break
                try:
                    action = reply if isinstance(reply, dict) else _loads(reply)
                    if not isinstance(action, dict):
                        raise ValueError(f"expected JSON object action, got {type(action).__name__}")
                except Exception as exc:  # noqa: BLE001 - an unusable reply is a retryable turn, not a loop abort
                    parse_err = f"{type(exc).__name__}: {exc}"[:400]
                    transcript.append({"turn": used["turns"], "action": {"tool": "(unparseable)",
                                                                        "error": parse_err}})
                    last_results = [{"rejected": "your last reply was not a JSON action: "
                                                 + parse_err[:200]}]
                    continue
                transcript.append({"turn": used["turns"], "action": action})
                if log is not None:
                    # Report progress during long runs.
                    try:
                        log(f"turn {used['turns']}/{budget['max_turns']} "
                            f"frame={frame} tool={action.get('tool')!r} "
                            f"detail={json.dumps({k: v for k, v in action.items() if k != 'tool'}, ensure_ascii=False)[:200]}")
                    except Exception:  # noqa: BLE001 - logging must never break a run
                        pass
                tool = str(action.get("tool") or "")

                if tool in {"answer", "verdict"}:
                    submission = {"status": str(action.get("status") or "UNKNOWN").upper(),
                                  "claim": str(action.get("claim") or "")[:1000],
                                  "cites": action.get("cites") or []}
                    # A state-only atom cannot be decided by a narrative, and the exit gate would
                    # downgrade this answer anyway. Refusing it HERE and saying what to do instead
                    # turns a wasted run into a retry the agent can act on: otherwise it submits,
                    # the run ends, and the atom is UNKNOWN for a reason the agent never saw.
                    if (submission["status"] in {"PASS", "FAIL"}
                            and _is_state_only(atom, required_kinds)
                            and used["turns"] < budget["max_turns"]):
                        transcript.append({"turn": used["turns"], "action": submission,
                                           "refused": "state_verdict_needs_predicate"})
                        last_results = [{"rejected": (
                            "this atom must be decided by exported state, so a status you write "
                            "yourself cannot be accepted -- only the HOST evaluating a predicate "
                            "can. Use {\"tool\": \"assert\", \"expr\": \"S.<field> <comparison>\", "
                            "\"claim\": \"...\", \"cites\": [...]} now, citing the state readings "
                            "you already have. You still have turns.")}]
                        continue
                    # Request clearer evidence when the remaining budget allows another observation.
                    unclear_unknown = (
                        submission["status"] == "UNKNOWN"
                        and submission["cites"]
                        and used["turns"] < budget["max_turns"]
                        and any(word in submission["claim"].lower()
                                for word in ("not clearly", "unclear", "cannot see",
                                             "does not show", "not visible", "misses")))
                    if unclear_unknown:
                        last_results = [{"retry": "you answered UNKNOWN because the evidence was not "
                                                  "clear enough. You still have turns: take more "
                                                  "actions and cite a clearer frame."}]
                        transcript.append({"turn": used["turns"], "action": submission,
                                           "refused": "unclear_evidence_retry"})
                        continue
                    # Prompt for a post-action capture if the only screenshot is from startup.
                    if (submission["status"] == "UNKNOWN"
                            and wants_visual
                            and latest_preview_path is not None
                            and used["screenshots"] <= 1
                            and used["screenshots"] < budget["max_screenshots"]
                            and used["turns"] < budget["max_turns"]):
                        last_results = [{"retry": (
                            "you already interacted with the game, yet you have NOT captured any "
                            "post-action screenshot into the ledger (only the initial boot frame exists). "
                            "Call `{\"tool\": \"look\", \"label\": \"live_state\"}` now to freeze the "
                            "current screen (or take further actions) before giving up."
                        )}]
                        transcript.append({"turn": used["turns"], "action": submission,
                                           "refused": "missing_post_action_screenshot"})
                        continue
                    # When precondition_hook is enabled and the explorer is about to give up UNKNOWN
                    # without ever trying the closure bridge while turns remain, nudge it ONCE to
                    # inspect `closure_functions` and call `precondition_hook` to reach the late-game
                    # / spatial precondition (never fabricating outcomes).
                    if (hook_enabled
                            and hook_uses == 0
                            and not hook_nudge_sent
                            and submission["status"] == "UNKNOWN"
                            and used["turns"] + 1 < budget["max_turns"]):
                        hook_nudge_sent = True
                        fn_hint = (", ".join(closure_functions[:12]) if closure_functions else "use `source` once")
                        last_results = [{"retry": (
                            "before giving up with UNKNOWN, remember `precondition_hook` IS ENABLED "
                            "and runs directly inside the game's closure via window.__eval_bridge! "
                            f"Available transition functions: [{fn_hint}]. "
                            "Enter gameplay first (dismiss title screen), then call `precondition_hook` "
                            "to advance to the precondition (e.g. stage/night/ceremony/results or move "
                            "the player near the target without fabricating the tested outcome) and "
                            "observe the game's real rendering!"
                        )}]
                        transcript.append({"turn": used["turns"], "action": submission,
                                           "refused": "try_precondition_hook_first"})
                        continue
                    # Motion / animation / before-after comparison guard: if the atom asks about
                    # motion, animation, fluttering, drifting, or switching between two states and
                    # the explorer cites only 1 unique screenshot, nudge it ONCE when at least 2 turns
                    # remain (1 capture + 1 submit) so we never strand the explorer on the final turn.
                    if (not motion_multiframe_advised
                            and submission["status"] in {"PASS", "FAIL"}
                            and wants_visual
                            and _needs_multiframe_evidence(atom)
                            and used["turns"] + 1 < budget["max_turns"]
                            and used["screenshots"] < budget["max_screenshots"]):
                        _cited_shot_ids = {
                            le.id for raw_cid in (submission.get("cites") or [])
                            if (le := ledger.get(_cite_id(raw_cid))) is not None
                            and le.kind == "screenshot"
                        }
                        if len(_cited_shot_ids) == 1:
                            motion_multiframe_advised = True
                            last_results = [{"retry": (
                                "this requirement checks motion/animation/state-change or comparison, "
                                "which ONE still screenshot cannot prove to an independent visual judge. "
                                "Capture a chronological `burst` (e.g. frames=60, every=15, count=3) or "
                                "a second `look` after stepping/switching, then submit `verdict` citing ALL frames."
                            )}]
                            transcript.append({"turn": used["turns"], "action": submission,
                                               "refused": "motion_needs_multiframe"})
                            continue
                    # Check cited frames and any required state observations against the claim.
                    # If the submission cites host-verified `assert_verified` ledger entries,
                    # bind mechanized provenance + host-derived state_status directly from the
                    # ledger (never trusting self-reported status; FAIL dominates if multiple).
                    # For hybrid state+image atoms, also enforce frame coherence between the
                    # asserted state and cited screenshot(s) so stale cross-state citations fail closed.
                    # Enforce hybrid frame coherence against module-level MAX_HYBRID_FRAME_DRIFT.
                    verified_entries = []
                    cited_shot_entries = []
                    for raw_cid in submission.get("cites") or []:
                        cid = raw_cid.get("id") if isinstance(raw_cid, dict) else raw_cid
                        v_entry = ledger.get(str(cid))
                        if v_entry is None:
                            continue
                        if (v_entry.kind == "assert_verified"
                                and isinstance(v_entry.payload, dict)
                                and v_entry.payload.get("audit_ok") is True
                                and v_entry.payload.get("status") in {"PASS", "FAIL"}):
                            verified_entries.append(v_entry)
                        elif v_entry.kind == "screenshot":
                            cited_shot_entries.append(v_entry)
                    if verified_entries:
                        chosen = next(
                            (e for e in verified_entries if e.payload.get("status") == "FAIL"),
                            verified_entries[-1],
                        )
                        coherent = _hybrid_shots_coherent(ledger, chosen.frame, cited_shot_entries)
                        if coherent:
                            submission["verdict_basis"] = "host_evaluated_predicate"
                            submission["state_status"] = chosen.payload["status"]
                            submission["predicate"] = chosen.payload
                        elif used["turns"] < budget["max_turns"]:
                            shot_frames = [se.frame for se in cited_shot_entries]
                            last_results = [{"rejected": (
                                f"cited assert_verified (frame {chosen.frame}) and screenshot(s) "
                                f"(frames {shot_frames}) are not frame-coherent (max drift "
                                f"{MAX_HYBRID_FRAME_DRIFT} frames with no intervening mutating action). "
                                "Capture a screenshot at the asserted state or re-run assert at the screenshot state."
                            )}]
                            continue
                        else:
                            shot_frames = [se.frame for se in cited_shot_entries]
                            submission["status"] = "UNKNOWN"
                            submission["hybrid_incoherent"] = True
                            submission["claim"] = (
                                f"[hybrid_frame_incoherent: assert_verified@{chosen.frame} vs shots@{shot_frames}] "
                                + str(submission.get("claim") or "")
                            )[:1000]
                            answer = submission
                            break
                    if (not mechanized_answer(submission)
                            and _needs_state_half(atom, required_kinds, ledger, submission)):
                        # Ask ONCE for a mechanized state half via `assert`.
                        advised = not state_half_advised
                        transcript.append({"turn": used["turns"], "action": submission,
                                           "advised": "state_half_not_mechanized",
                                           "retrying": advised})
                        if advised and used["turns"] < budget["max_turns"]:
                            state_half_advised = True
                            last_results = [{"hint": (
                                "good: you cited a reading AND a frame. This contract requires a "
                                "mechanized state half: run {\"tool\": \"assert\", \"expr\": ...} "
                                "to get a host-verified assert_verified ledger id, then cite BOTH "
                                "that assert_verified id and your screenshot id in `answer`. "
                                "You still have turns.")}]
                            continue
                    if not skip_submission_audit:
                        audit_timeout = _remaining_call_timeout(timeout, deadline)
                        if audit_timeout is None:
                            wall_budget_exceeded = True
                            break
                        audit = await _audit_submission(
                            model_call=model_call, harness_id=audit_harness_id or harness_id,
                            timeout=audit_timeout, atom=atom, ledger=ledger, answer=submission)
                        if not audit["ok"]:
                            transcript.append({"turn": used["turns"], "action": submission,
                                               "refused": "evidence_audit",
                                               "why": audit["why"]})
                            last_results = [{"rejected": "your answer was not accepted: "
                                                         + audit["why"]}]
                            if used["turns"] < budget["max_turns"]:
                                continue
                            answer = {**submission, "status": "UNKNOWN",
                                      "audit_refused": True,
                                      "claim": f"[answer refused by the host audit: {audit['why']}] "
                                               + submission["claim"]}
                            break
                    answer = submission
                    explorer_completed = True
                    break
                last_results = []
                try:
                    if tool == "read":
                        fields = [str(f) for f in (action.get("fields") or [])][:20]
                        entry = await do_read(fields)
                        last_results.append(entry.public())
                    elif tool == "assert":
                        # The host evaluates the predicate itself; the model's `status` is ignored.
                        # This is the only way to a decisive state verdict, so a channel that
                        # self-reports is structurally unable to publish one.
                        expr = str(action.get("expr") or "").strip()
                        cites = action.get("cites") or []
                        if not expr:
                            last_results.append({"rejected": "assert needs an `expr`, a JS "
                                                            "predicate over the exported state"})
                        else:
                            wanted = predicate_fields(expr)
                            try:
                                live_keys = set(await page.evaluate(
                                    "() => Object.keys(window.__arena_state || {})"))
                            except Exception:  # noqa: BLE001
                                live_keys = set()
                            absent = sorted(f for f in (wanted or []) if f not in live_keys)
                            now = await _evaluate_predicate(page, expr)
                            needs_trigger = trigger_is_required(atom)
                            vacuity = await vacuity_probe(expr) if needs_trigger else None
                            # Count only real, host-recorded input actions in the ledger (never a
                            # failed/rejected transcript entry or an empty-key no-op).
                            input_performed = _input_performed(ledger)
                            goal_ok = None
                            if goal_state.get("expr"):
                                try:
                                    g_eval = await _evaluate_predicate(page, goal_state["expr"])
                                    if g_eval.get("ok"):
                                        goal_ok = bool(g_eval.get("truthy") or goal_state.get("ever_reached") is True)
                                except Exception:  # noqa: BLE001
                                    goal_ok = None
                            state_changed = None
                            if needs_trigger and goal_ok is None and isinstance(boot_schema, dict) and boot_schema:
                                try:
                                    now_schema = await page.evaluate(FIELD_SHAPE_JS)
                                    if isinstance(now_schema, dict):
                                        state_changed = (now_schema != boot_schema)
                                except Exception:  # noqa: BLE001
                                    state_changed = None
                            status, unknown_reason = assert_status(
                                evaluation=now, absent=absent, vacuity=vacuity,
                                trigger_required=needs_trigger, fields=wanted, expr=expr,
                                input_performed=input_performed, goal_reached=goal_ok,
                                state_changed_since_boot=state_changed)
                            citation_check = check_citations(ledger, cites, atom=atom,
                                                             required_kinds=required_kinds)
                            record = {"predicate": expr[:400], "referenced_fields": wanted,
                                      "fields_absent": absent, "evaluated": now,
                                      "vacuity_probe": vacuity, "status": status,
                                      "unknown_reason": unknown_reason,
                                      "citations_ok": citation_check["ok"],
                                      "citations_why": citation_check["why"]}
                            last_results.append(record)
                            last_refusal = record
                            decisive = status in {"PASS", "FAIL"}
                            # For hybrid state+image atoms, allow host-verifying the state predicate
                            # even if the screenshot citation hasn't been added yet: record a tamper-proof
                            # `assert_verified` entry so the agent can cite [L_assert, L_shot] in `answer`.
                            routes = required_evidence_routes(atom) if atom is not None else []
                            hybrid_needs_visual = (
                                decisive and not citation_check["ok"]
                                and any("read" in r and "screenshot" in r for r in routes)
                            )
                            if decisive and (citation_check["ok"] or hybrid_needs_visual):
                                # The mechanical half proved what the predicate RETURNED. It
                                # cannot see that the predicate is a tautology or is about a
                                # different quantity, so the semantic half runs before the value
                                # is allowed to mean anything.
                                audit_timeout = _remaining_call_timeout(timeout, deadline)
                                if audit_timeout is None:
                                    wall_budget_exceeded = True
                                    break
                                audit = await _audit_predicate(
                                    model_call=model_call, harness_id=audit_harness_id or harness_id,
                                    timeout=audit_timeout, atom=atom, expr=expr, observed=now)
                                record["predicate_audit"] = audit
                                transcript.append({"turn": used["turns"], "action": action,
                                                   "predicate_audit": audit})
                                if audit["ok"]:
                                    cited_shot_entries = [
                                        le for raw_cid in cites
                                        if (le := ledger.get(_cite_id(raw_cid))) is not None and le.kind == "screenshot"
                                    ]
                                    if citation_check["ok"]:
                                        # Enforce the SAME frame-coherence and submission-audit gates on
                                        # `tool == "assert"` when screenshots are cited (hybrid atoms).
                                        if cited_shot_entries and not _hybrid_shots_coherent(ledger, frame, cited_shot_entries):
                                            verified = ledger.add("assert_verified", frame, {
                                                "predicate": expr[:400],
                                                "status": status,
                                                "evaluated": now,
                                                "audit_ok": True,
                                            })
                                            shot_frames = [se.frame for se in cited_shot_entries]
                                            last_results.append({
                                                **verified.public(),
                                                "rejected": (
                                                    f"assert (frame {frame}) and cited screenshot(s) (frames {shot_frames}) "
                                                    f"are not frame-coherent (max drift {MAX_HYBRID_FRAME_DRIFT} frames with "
                                                    f"no intervening mutating action). Capture a fresh screenshot now and "
                                                    f"submit `answer` citing BOTH {verified.id} and the new screenshot."
                                                ),
                                            })
                                            continue
                                        candidate_answer = {
                                            "status": status,
                                            "state_status": status,
                                            "claim": str(action.get("claim") or "")[:1000],
                                            "cites": cites,
                                            "verdict_basis": "host_evaluated_predicate",
                                            "predicate": record,
                                        }
                                        if cited_shot_entries and not skip_submission_audit:
                                            sub_timeout = _remaining_call_timeout(timeout, deadline)
                                            if sub_timeout is None:
                                                wall_budget_exceeded = True
                                                break
                                            sub_audit = await _audit_submission(
                                                model_call=model_call, harness_id=audit_harness_id or harness_id,
                                                timeout=sub_timeout, atom=atom, ledger=ledger,
                                                answer=candidate_answer)
                                            if not sub_audit["ok"]:
                                                transcript.append({"turn": used["turns"], "action": candidate_answer,
                                                                   "refused": "evidence_audit",
                                                                   "why": sub_audit["why"]})
                                                last_results.append({"rejected": "your assert submission was not accepted: "
                                                                                 + sub_audit["why"]})
                                                if used["turns"] < budget["max_turns"]:
                                                    continue
                                                answer = {**candidate_answer, "status": "UNKNOWN",
                                                          "audit_refused": True,
                                                          "claim": f"[answer refused by the host audit: {sub_audit['why']}] "
                                                                   + candidate_answer["claim"]}
                                                break
                                        answer = candidate_answer
                                        explorer_completed = True
                                        break
                                    verified = ledger.add("assert_verified", frame, {
                                        "predicate": expr[:400],
                                        "status": status,
                                        "evaluated": now,
                                        "audit_ok": True,
                                    })
                                    last_results.append({
                                        **verified.public(),
                                        "note": (
                                            f"host verified your state predicate ({status}) as {verified.id}. "
                                            f"Now take/cite a screenshot and submit `answer` citing BOTH "
                                            f"{verified.id} and your screenshot id."
                                        ),
                                    })
                                    continue
                                status, unknown_reason = "UNKNOWN", (
                                    "predicate_not_faithful: " + str(audit["why"])[:200])
                                record["status"] = status
                                record["unknown_reason"] = unknown_reason
                            if status == "UNKNOWN":
                                last_results.append({
                                    "note": "the host did not accept a verdict from this "
                                            "predicate: " + str(unknown_reason)[:200]
                                            + ". Change the predicate, or take the action the "
                                              "atom's trigger names and assert again."})
                            elif not citation_check["ok"]:
                                last_results.append({
                                    "note": "the predicate decided, but your citations do not "
                                            "cover the evidence this atom requires: "
                                            + citation_check["why"][:200]})
                    elif tool == "step":
                        frames = min(int(action.get("frames") or 1), max(0, left["frames"]))
                        await page.evaluate(f"window.__step({frames})")
                        frame += frames
                        used["frames"] += frames
                        entry = ledger.add("action", frame, {"step": frames})
                        last_results.append(entry.public())
                    elif tool == "keys":
                        from app.services.lean_assertion.state_pass import expand_keys
                        keys = expand_keys(action.get("keys") or [])[:6]
                        frames = min(int(action.get("frames") or 2), max(0, left["frames"]))
                        for key in keys:
                            if key not in held:
                                await page.keyboard.down(key)
                        await page.evaluate(f"window.__step({frames})")
                        for key in reversed(keys):
                            if key not in held:
                                await page.keyboard.up(key)
                        # Step once after release so keyup handlers can update the observed state.
                        await page.evaluate(f"window.__step({RELEASE_SETTLE_FRAMES})")
                        frame += frames + RELEASE_SETTLE_FRAMES
                        used["frames"] += frames + RELEASE_SETTLE_FRAMES
                        entry = ledger.add("action", frame, {"keys": keys, "frames": frames})
                        last_results.append(entry.public())
                    elif tool == "hold":
                        from app.services.lean_assertion.state_pass import expand_keys
                        keys = expand_keys(action.get("keys") or [])[:6]
                        for key in keys:
                            await _press_for_hold(page, key, held)
                        # Explicitly advance the clock while the keys are held.
                        frames = min(int(action.get("frames") or 30), max(0, left["frames"]))
                        if frames:
                            await page.evaluate(f"window.__step({frames})")
                            frame += frames
                            used["frames"] += frames
                        entry = ledger.add("action", frame,
                                           {"holding": sorted(held), "stepped": frames})
                        last_results.append(entry.public())
                    elif tool == "unhold":
                        from app.services.lean_assertion.state_pass import expand_keys
                        keys = (expand_keys(action.get("keys")) if action.get("keys")
                                else list(held))
                        released = [key for key in keys if key in held]
                        for key in released:
                            await page.keyboard.up(key)
                            held.discard(key)
                        if released:
                            await page.evaluate(f"window.__step({RELEASE_SETTLE_FRAMES})")
                            frame += RELEASE_SETTLE_FRAMES
                            used["frames"] += RELEASE_SETTLE_FRAMES
                        entry = ledger.add("action", frame, {"holding": sorted(held)})
                        last_results.append(entry.public())
                    elif tool == "click":
                        selector = action.get("selector")
                        text_target = action.get("text")
                        button = str(action.get("button") or "left")
                        if button not in {"left", "right", "middle"}:
                            button = "left"
                        frames = min(int(action.get("frames") or 10), max(0, left["frames"]))
                        if text_target:
                            t_str = str(text_target).strip()
                            clicked_pos = await page.evaluate(
                                """(needle) => {
                                  const q = needle.toLowerCase();
                                  const els = [...document.querySelectorAll('button, [role="button"], a, [onclick], .btn, .mode-btn, .mission-card, .card, .option, [data-mode], [data-mission], div, span')];
                                  let best = null;
                                  for (const el of els) {
                                    const st = window.getComputedStyle(el);
                                    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
                                    const r = el.getBoundingClientRect();
                                    if (r.width < 10 || r.height < 10) continue;
                                    const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                                    if (!txt || txt.length > 160) continue;
                                    const low = txt.toLowerCase();
                                    if (low === q || low.includes(q)) {
                                      const score = (low === q ? 0 : 100) + txt.length;
                                      if (!best || score < best.score) {
                                        best = {score, text: txt, x: r.left + r.width / 2, y: r.top + r.height / 2};
                                      }
                                    }
                                  }
                                  return best;
                                }""",
                                t_str,
                            )
                            if clicked_pos and isinstance(clicked_pos, dict):
                                await page.mouse.click(float(clicked_pos["x"]), float(clicked_pos["y"]), button=button)
                                click_meta = {"text": clicked_pos.get("text", t_str)[:80], "x": round(float(clicked_pos["x"]), 1), "y": round(float(clicked_pos["y"]), 1), "button": button, "frames": frames}
                            else:
                                loc = page.get_by_text(t_str, exact=False).first
                                await loc.click(button=button, timeout=5000)
                                click_meta = {"text": t_str[:80], "button": button, "frames": frames}
                        elif selector:
                            loc = page.locator(str(selector)).first
                            await loc.click(button=button, timeout=5000)
                            click_meta = {"selector": str(selector)[:120], "button": button, "frames": frames}
                        else:
                            cx = float(action.get("x") if action.get("x") is not None else 640)
                            cy = float(action.get("y") if action.get("y") is not None else 360)
                            await page.mouse.click(cx, cy, button=button)
                            click_meta = {"x": cx, "y": cy, "button": button, "frames": frames}
                        if frames:
                            await page.evaluate(f"window.__step({frames})")
                            frame += frames
                            used["frames"] += frames
                        entry = ledger.add("action", frame, {"click": click_meta})
                        last_results.append(entry.public())
                    elif tool == "mouse":
                        m_act = str(action.get("action") or "move").lower()
                        button = str(action.get("button") or "left")
                        if button not in {"left", "right", "middle"}:
                            button = "left"
                        frames = min(int(action.get("frames") or 10), max(0, left["frames"]))
                        dx = float(action.get("dx") or 0)
                        dy = float(action.get("dy") or 0)
                        mx = action.get("x")
                        my = action.get("y")
                        if m_act == "move":
                            if mx is not None and my is not None:
                                await page.mouse.move(float(mx), float(my))
                            if dx or dy:
                                # Dispatch synthetic movementX/movementY mousemove so pointer-lock 3D FPS cameras rotate.
                                await page.evaluate(
                                    """([dx, dy]) => {
                                      const steps = Math.max(1, Math.min(20, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy)) / 18)));
                                      const target = document.pointerLockElement || document.querySelector('canvas') || document;
                                      for (let i = 0; i < steps; i++) {
                                        target.dispatchEvent(new MouseEvent('mousemove', {
                                          bubbles: true, cancelable: true,
                                          movementX: dx / steps, movementY: dy / steps,
                                          clientX: 640 + (dx * (i + 1)) / steps,
                                          clientY: 360 + (dy * (i + 1)) / steps,
                                        }));
                                      }
                                    }""",
                                    [dx, dy],
                                )
                        elif m_act == "down":
                            if mx is not None and my is not None:
                                await page.mouse.move(float(mx), float(my))
                            await page.mouse.down(button=button)
                        elif m_act == "up":
                            await page.mouse.up(button=button)
                        elif m_act == "click":
                            cx = float(mx if mx is not None else 640)
                            cy = float(my if my is not None else 360)
                            await page.mouse.click(cx, cy, button=button)
                        elif m_act == "drag":
                            sx = float(mx if mx is not None else 640)
                            sy = float(my if my is not None else 360)
                            await page.mouse.move(sx, sy)
                            await page.mouse.down(button=button)
                            await page.mouse.move(sx + dx, sy + dy, steps=8)
                            await page.mouse.up(button=button)
                        elif m_act == "wheel":
                            await page.mouse.wheel(dx, dy if dy else float(action.get("deltaY") or -120))
                        if frames:
                            await page.evaluate(f"window.__step({frames})")
                            frame += frames
                            used["frames"] += frames
                        entry = ledger.add("action", frame, {"mouse": {"action": m_act, "dx": dx, "dy": dy, "button": button, "frames": frames}})
                        last_results.append(entry.public())
                    elif tool == "step_until":
                        expr = str(action.get("expr") or "").strip()
                        before_expr = str(action.get("before_expr") or "").strip()
                        if not expr and not before_expr:
                            last_results.append({"rejected": "step_until requires a JS `expr` (and/or `before_expr`) predicate over S"})
                        else:
                            # Fast in-page stepping loop: runs chunk steps + predicate checks inside
                            # Chromium with a single IPC call per phase, while checking real wall-clock
                            # time (via `window.__arena_real_now`, since `performance.now`/`Date.now`
                            # are virtualized by stepped_clock.js) every sub-chunk so heavy WebGL games
                            # can never hang a renderer/GPU process past the wall-clock budget.
                            max_f = min(max(1, int(action.get("max_frames") or 24000)), 60000)
                            step_sz = min(max(5, int(action.get("step_size") or 120)), 600)
                            rem_budget_s = (_budget_time_left(deadline) - 5.0) if deadline is not None else 25.0
                            step_wall_ms = int(max(2.0, min(25.0, rem_budget_s)) * 1000)
                            capture_before = bool(action.get("capture_before", bool(before_expr)))
                            burst_after = min(max(0, int(action.get("burst_after") or 0)), 4)
                            burst_every = min(max(5, int(action.get("burst_every") or 20)), 120)
                            from app.services.lean_assertion.state_pass import expand_keys
                            keys = expand_keys(action.get("keys") or [])[:6]
                            label = str(action.get("label") or "until_reached")
                            pressed = []
                            stepped_total = 0
                            before_reached = None
                            reached = False
                            timed_out = False
                            captured_shots = []
                            IN_PAGE_UNTIL_JS = r"""
                            ([expr, maxFrames, stepSize, maxWallMs]) => {
                              let fn;
                              try { fn = new Function('S', '"use strict"; return (' + expr + '\n);'); }
                              catch (e) { return {ok: false, err: 'syntax: ' + String(e), stepped: 0, reached: false, timed_out: false}; }
                              const realNow = (typeof window.__arena_real_now === 'function') ? window.__arena_real_now : null;
                              const t0 = realNow ? realNow() : 0;
                              const subStep = Math.min(Math.max(1, stepSize), 20);
                              let stepped = 0;
                              while (stepped <= maxFrames) {
                                let hit = false;
                                try { hit = !!fn(window.__arena_state || {}); } catch (e) { hit = false; }
                                if (hit) return {ok: true, reached: true, stepped, timed_out: false};
                                if (stepped >= maxFrames) break;
                                if (realNow && maxWallMs > 0 && (realNow() - t0) >= maxWallMs) {
                                  return {ok: true, reached: false, stepped, timed_out: true, elapsed_ms: Math.round(realNow() - t0)};
                                }
                                const chunk = Math.min(subStep, maxFrames - stepped);
                                window.__step(chunk);
                                stepped += chunk;
                              }
                              return {ok: true, reached: false, stepped, timed_out: false};
                            }
                            """
                            try:
                                for key in keys:
                                    if key not in held:
                                        await page.keyboard.down(key)
                                        pressed.append(key)
                                # Phase 1 (optional): jump right BEFORE the window/trigger and snap baseline
                                if before_expr:
                                    r1 = await page.evaluate(IN_PAGE_UNTIL_JS, [before_expr, max_f, step_sz, step_wall_ms])
                                    st1 = int((r1 or {}).get("stepped") or 0)
                                    frame += st1
                                    stepped_total += st1
                                    before_reached = bool((r1 or {}).get("reached"))
                                    timed_out = timed_out or bool((r1 or {}).get("timed_out"))
                                    if before_reached and capture_before and wants_visual and used["screenshots"] < budget["max_screenshots"]:
                                        bp = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}-before.png"
                                        await page.screenshot(path=str(bp), type="png")
                                        used["screenshots"] += 1
                                        be = ledger.add("screenshot", frame, {
                                            "path": str(bp),
                                            "caption": f"baseline right before window ({before_expr[:80]}) at frame {frame}",
                                        })
                                        captured_shots.append(be.public())
                                # Phase 2: jump to the actual trigger/window predicate
                                if expr and not timed_out:
                                    rem = max(1, max_f - stepped_total)
                                    rem_budget2_s = (_budget_time_left(deadline) - 5.0) if deadline is not None else 25.0
                                    step_wall2_ms = int(max(2.0, min(25.0, rem_budget2_s)) * 1000)
                                    r2 = await page.evaluate(IN_PAGE_UNTIL_JS, [expr, rem, step_sz if not before_expr else min(step_sz, 30), step_wall2_ms])
                                    st2 = int((r2 or {}).get("stepped") or 0)
                                    frame += st2
                                    stepped_total += st2
                                    reached = bool((r2 or {}).get("reached"))
                                    timed_out = timed_out or bool((r2 or {}).get("timed_out"))
                                elif not expr:
                                    reached = bool(before_reached)
                                used["frames"] += min(stepped_total, 200)
                                if reached and wants_visual and used["screenshots"] < budget["max_screenshots"]:
                                    path = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}.png"
                                    await page.screenshot(path=str(path), type="png")
                                    used["screenshots"] += 1
                                    shot_e = ledger.add("screenshot", frame, {
                                        "path": str(path),
                                        "caption": f"captured {path.name} when step_until({(expr or before_expr)[:80]}) became true at frame {frame}",
                                    })
                                    captured_shots.append(shot_e.public())
                                    latest_preview_path = None
                                    # Optional post-entry motion burst (e.g. wave sway / mount rocking)
                                    for bi in range(1, burst_after + 1):
                                        if used["screenshots"] >= budget["max_screenshots"]:
                                            break
                                        await page.evaluate(f"window.__step({burst_every})")
                                        frame += burst_every
                                        stepped_total += burst_every
                                        used["frames"] += min(burst_every, 10)
                                        mp = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}-t{bi}.png"
                                        await page.screenshot(path=str(mp), type="png")
                                        used["screenshots"] += 1
                                        me = ledger.add("screenshot", frame, {
                                            "path": str(mp),
                                            "caption": f"post-window motion frame {bi}/{burst_after} ({label}) at frame {frame}",
                                        })
                                        captured_shots.append(me.public())
                            finally:
                                for key in reversed(pressed):
                                    try:
                                        await page.keyboard.up(key)
                                    except Exception:  # noqa: BLE001
                                        pass
                            entry = ledger.add("action", frame, {
                                "step_until": expr[:200] if expr else None,
                                "before_expr": before_expr[:200] if before_expr else None,
                                "before_reached": before_reached,
                                "reached": reached,
                                "timed_out": timed_out,
                                "frames_stepped": stepped_total,
                                "keys": keys,
                            })
                            res_row = {
                                **entry.public(),
                                "before_reached": before_reached,
                                "reached": reached,
                                "timed_out": timed_out,
                                "frames_stepped": stepped_total,
                                "captured": captured_shots,
                                "cites": [c["id"] for c in captured_shots],
                            }
                            if timed_out and not reached:
                                res_row["note"] = (
                                    f"step_until hit its wall-clock cap after {stepped_total} frames (heavy per-frame rendering). "
                                    "Do NOT retry a huge step_until; use `steer`, active gameplay inputs, or `precondition_hook` if enabled."
                                )
                            last_results.append(res_row)
                    elif tool == "steer":
                        control_js = str(action.get("control_js") or "").strip()
                        steer_policy_err = _check_steer_control_js(control_js) if control_js else None
                        if not control_js:
                            last_results.append({"rejected": "steer requires `control_js`: a JS body over (S, mem) returning 'STOP' or a key list like ['w','d']"})
                        elif steer_policy_err:
                            last_results.append({"rejected": steer_policy_err})
                        else:
                            max_f = min(max(10, int(action.get("max_frames") or 3600)), 36000)
                            step_sz = min(max(2, int(action.get("step_size") or 10)), 120)
                            capture_before = bool(action.get("capture_before", False))
                            burst_after = min(max(0, int(action.get("burst_after") or 0)), 3)
                            burst_every = min(max(4, int(action.get("burst_every") or 15)), 60)
                            label = str(action.get("label") or "steer_arrived")
                            from app.services.lean_assertion.state_pass import expand_keys
                            STEER_EVAL_JS = r"""
                            ([body, mem]) => {
                              const rawS = window.__arena_state || {};
                              let cloned;
                              try { cloned = typeof structuredClone === 'function' ? structuredClone(rawS) : JSON.parse(JSON.stringify(rawS)); }
                              catch (e) { cloned = rawS; }
                              const missingPaths = new Set();
                              const wrap = (obj, prefix) => {
                                if (!obj || typeof obj !== 'object') return obj;
                                return new Proxy(obj, {
                                  get(target, prop, receiver) {
                                    if (typeof prop === 'symbol') return Reflect.get(target, prop, receiver);
                                    const val = Reflect.get(target, prop, receiver);
                                    const path = prefix ? (prefix + '.' + String(prop)) : String(prop);
                                    if (val === undefined && !(prop in target) && !Array.isArray(target)) {
                                      missingPaths.add(path);
                                      return undefined;
                                    }
                                    return (val && typeof val === 'object') ? wrap(val, path) : val;
                                  },
                                  set() { throw new TypeError('steer control_js cannot mutate exported state'); }
                                });
                              };
                              const m = (mem && typeof mem === 'object') ? mem : {};
                              try {
                                // Shadow page globals so steer control_js can only inspect read-only S and mem.
                                // Note: 'eval' is forbidden as a formal parameter name in strict mode
                                // (and is already statically blocked by _STEER_FORBIDDEN_RE).
                                const fn = new Function(
                                  'S', 'mem',
                                  'window', 'document', 'globalThis', 'self', 'top', 'parent', 'frames', 'Function',
                                  '"use strict";\n' + body
                                );
                                const out = fn(wrap(cloned, ''), m, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined);
                                const missing = [...missingPaths].slice(0, 8);
                                if (missing.length > 0) {
                                  return {ok: false, err: 'missing_paths: ' + missing.join(', '), missing_paths: missing, stop: true, keys: [], mem: m};
                                }
                                if (out === 'STOP' || out === true || out === null) return {ok: true, stop: true, keys: [], mem: m};
                                if (Array.isArray(out)) return {ok: true, stop: false, keys: out.map(String).slice(0, 6), mem: m};
                                if (typeof out === 'string' && out) return {ok: true, stop: false, keys: [out], mem: m};
                                if (out && typeof out === 'object') {
                                  return {
                                    ok: true,
                                    stop: !!out.stop,
                                    keys: Array.isArray(out.keys) ? out.keys.map(String).slice(0, 6) : [],
                                    click: out.click || null,
                                    mouse: out.mouse || null,
                                    mem: m,
                                  };
                                }
                                return {ok: true, stop: false, keys: [], mem: m};
                              } catch (e) {
                                return {ok: false, err: String(e).slice(0, 200), missing_paths: [...missingPaths].slice(0, 8), stop: true, keys: [], mem: m};
                              }
                            }
                            """
                            captured_shots = []
                            active_keys: list[str] = []
                            key_history: list[list[str]] = []
                            fsm_mem: dict = {}
                            stepped_total = 0
                            click_count = 0
                            mouse_count = 0
                            stopped = False
                            steer_err = None
                            if capture_before and wants_visual and used["screenshots"] < budget["max_screenshots"]:
                                bp = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}-before.png"
                                await page.screenshot(path=str(bp), type="png")
                                used["screenshots"] += 1
                                be_payload = {
                                    "path": str(bp),
                                    "caption": f"before steer ({label}) at frame {frame}",
                                }
                                if not _input_performed(ledger):
                                    be_payload["is_boot"] = True
                                be = ledger.add("screenshot", frame, be_payload)
                                captured_shots.append(be.public())
                            steer_t0 = time.monotonic()
                            steer_wall_cap = 35.0
                            try:
                                while stepped_total < max_f:
                                    if (time.monotonic() - steer_t0) >= steer_wall_cap:
                                        break
                                    ev = await page.evaluate(STEER_EVAL_JS, [control_js, fsm_mem])
                                    if not isinstance(ev, dict) or not ev.get("ok"):
                                        steer_err = (ev or {}).get("err") or "steer_eval_failed"
                                        break
                                    if isinstance(ev.get("mem"), dict):
                                        fsm_mem = ev["mem"]
                                    if ev.get("stop"):
                                        stopped = True
                                        break
                                    desired = expand_keys(ev.get("keys") or [])[:6]
                                    if not key_history or key_history[-1] != desired:
                                        if len(key_history) < 8:
                                            key_history.append(list(desired))
                                    for k in list(active_keys):
                                        if k not in desired and k not in held:
                                            await page.keyboard.up(k)
                                            active_keys.remove(k)
                                    for k in desired:
                                        if k not in active_keys and k not in held:
                                            await page.keyboard.down(k)
                                            active_keys.append(k)
                                    if isinstance(ev.get("click"), dict):
                                        ck = ev["click"]
                                        if ck.get("x") is not None and ck.get("y") is not None:
                                            await page.mouse.click(float(ck["x"]), float(ck["y"]), button=str(ck.get("button") or "left"))
                                            click_count += 1
                                    if isinstance(ev.get("mouse"), dict):
                                        ms = ev["mouse"]
                                        mdx, mdy = float(ms.get("dx") or 0), float(ms.get("dy") or 0)
                                        if mdx or mdy:
                                            await page.evaluate(
                                                "([dx, dy]) => { const t = document.pointerLockElement || document.querySelector('canvas') || document; t.dispatchEvent(new MouseEvent('mousemove', {bubbles:true, cancelable:true, movementX:dx, movementY:dy})); }",
                                                [mdx, mdy],
                                            )
                                            mouse_count += 1
                                    chunk = min(step_sz, max_f - stepped_total)
                                    await page.evaluate(f"window.__step({chunk})")
                                    frame += chunk
                                    stepped_total += chunk
                                    used["frames"] += min(chunk, 10)
                                    if deadline is not None and (_budget_time_left(deadline) or 0.0) <= 5.0:
                                        break
                            finally:
                                for k in reversed(active_keys):
                                    if k not in held:
                                        try:
                                            await page.keyboard.up(k)
                                        except Exception:  # noqa: BLE001
                                            pass
                            entry = ledger.add("action", frame, {
                                "steer": label,
                                "stopped": stopped,
                                "frames_stepped": stepped_total,
                                "key_sequence": key_history,
                                "click_count": click_count,
                                "mouse_count": mouse_count,
                                "error": steer_err,
                            })
                            if wants_visual and used["screenshots"] < budget["max_screenshots"] and (stopped or stepped_total > 0):
                                sp = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}.png"
                                await page.screenshot(path=str(sp), type="png")
                                used["screenshots"] += 1
                                se = ledger.add("screenshot", frame, {
                                    "path": str(sp),
                                    "caption": f"after steer ({label}, stopped={stopped}) at frame {frame}",
                                })
                                captured_shots.append(se.public())
                                latest_preview_path = None
                                for bi in range(1, burst_after + 1):
                                    if used["screenshots"] >= budget["max_screenshots"]:
                                        break
                                    await page.evaluate(f"window.__step({burst_every})")
                                    frame += burst_every
                                    stepped_total += burst_every
                                    used["frames"] += min(burst_every, 10)
                                    mp = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}-t{bi}.png"
                                    await page.screenshot(path=str(mp), type="png")
                                    used["screenshots"] += 1
                                    me = ledger.add("screenshot", frame, {
                                        "path": str(mp),
                                        "caption": f"post-steer frame {bi}/{burst_after} ({label}) at frame {frame}",
                                    })
                                    captured_shots.append(me.public())
                            last_results.append({
                                **entry.public(),
                                "stopped": stopped,
                                "frames_stepped": stepped_total,
                                "error": steer_err,
                                "captured": captured_shots,
                                "cites": [c["id"] for c in captured_shots],
                            })
                    elif tool == "precondition_hook":
                        if not hook_enabled:
                            last_results.append({"rejected": "precondition_hook is disabled for this run"})
                        elif hook_uses >= 2 or hook_attempts >= 4:
                            last_results.append({"rejected": "precondition_hook limit reached (max 2 successful / 4 attempts per atom)"})
                        else:
                            js_code = str(action.get("js") or "").strip()
                            reason_txt = str(action.get("reason") or "")[:200]
                            low_js = js_code.lower()
                            bad_tok = next((t for t in _FORBIDDEN_HOOK_PATTERNS if t in low_js), None)
                            if not js_code:
                                last_results.append({"rejected": "precondition_hook requires non-empty `js`"})
                            elif bad_tok is not None:
                                last_results.append({"rejected": f"precondition_hook refused: forbidden token {bad_tok!r} (must never touch DOM/canvas/__arena_state)"})
                            else:
                                hook_attempts += 1
                                step_after = min(max(5, int(action.get("frames") or 30)), 300)
                                hook_res = await page.evaluate(
                                    """(code) => {
                                      try {
                                        const r = (typeof window.__eval_bridge === 'function')
                                          ? window.__eval_bridge(code)
                                          : (new Function(code))();
                                        return {ok: true, via_closure: typeof window.__eval_bridge === 'function', result: r === undefined ? null : String(r).slice(0, 160)};
                                      } catch (e) {
                                        return {ok: false, via_closure: typeof window.__eval_bridge === 'function', err: String(e).slice(0, 220)};
                                      }
                                    }""",
                                    js_code,
                                )
                                hook_ok = bool((hook_res or {}).get("ok"))
                                if hook_ok:
                                    hook_uses += 1
                                await page.evaluate(f"window.__step({step_after})")
                                frame += step_after
                                used["frames"] += min(step_after, 30)
                                entry = ledger.add("action", frame, {
                                    "precondition_hook": True,
                                    "ok": hook_ok,
                                    "reason": reason_txt,
                                    "js": js_code[:400],
                                    "frames": step_after,
                                    "error": (hook_res or {}).get("err"),
                                })
                                out_row = {**entry.public(), **(hook_res or {})}
                                if not hook_ok:
                                    if closure_vars:
                                        out_row["available_closure_vars"] = closure_vars[:20]
                                    if closure_functions:
                                        out_row["available_closure_functions"] = closure_functions[:20]
                                    out_row["hint"] = (
                                        "Failed hook did NOT consume a successful hook slot. Use exact names from "
                                        "available_closure_vars / available_closure_functions or 1 targeted `source` query."
                                    )
                                if hook_ok and wants_visual and used["screenshots"] < budget["max_screenshots"]:
                                    lbl = str(action.get("label") or f"hook{hook_uses}")
                                    hp = shot_dir / f"{used['screenshots']:02d}-{_safe(lbl)}.png"
                                    await page.screenshot(path=str(hp), type="png")
                                    used["screenshots"] += 1
                                    he = ledger.add("screenshot", frame, {
                                        "path": str(hp),
                                        "caption": f"after precondition_hook ({lbl}) at frame {frame}",
                                    })
                                    out_row["screenshot"] = he.public()
                                    latest_preview_path = None
                                    if _needs_multiframe_evidence(atom) and used["screenshots"] < budget["max_screenshots"]:
                                        await page.evaluate("window.__step(20)")
                                        frame += 20
                                        used["frames"] += 10
                                        hp2 = shot_dir / f"{used['screenshots']:02d}-{_safe(lbl)}-t1.png"
                                        await page.screenshot(path=str(hp2), type="png")
                                        used["screenshots"] += 1
                                        he2 = ledger.add("screenshot", frame, {
                                            "path": str(hp2),
                                            "caption": f"post-hook motion follow-up ({lbl}) at frame {frame}",
                                        })
                                        out_row["followup_screenshot"] = he2.public()
                                last_results.append(out_row)
                    elif tool == "act":
                        steps = action.get("steps")
                        if not isinstance(steps, list) or not steps:
                            last_results.append({"rejected": "act requires a non-empty `steps` list"})
                        else:
                            from app.services.lean_assertion.state_pass import expand_keys
                            step_summaries = []
                            for sub in steps[:8]:
                                if not isinstance(sub, dict):
                                    continue
                                st = str(sub.get("tool") or "")
                                if st == "click":
                                    t_str = str(sub.get("text") or "").strip()
                                    sel = sub.get("selector")
                                    btn = str(sub.get("button") or "left")
                                    if btn not in {"left", "right", "middle"}:
                                        btn = "left"
                                    sf = min(int(sub.get("frames") or 10), max(0, budget["max_frames"] - used["frames"]))
                                    if t_str:
                                        pos = await page.evaluate(
                                            """(needle) => {
                                              const q = needle.toLowerCase();
                                              let best = null;
                                              for (const el of document.querySelectorAll('button, [role="button"], a, [onclick], .btn, .mode-btn, .mission-card, .card, .option, div, span')) {
                                                const st = window.getComputedStyle(el);
                                                if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
                                                const r = el.getBoundingClientRect();
                                                if (r.width < 10 || r.height < 10) continue;
                                                const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                                                if (!txt || txt.length > 160) continue;
                                                const low = txt.toLowerCase();
                                                if (low === q || low.includes(q)) {
                                                  const score = (low === q ? 0 : 100) + txt.length;
                                                  if (!best || score < best.score) best = {score, text: txt, x: r.left + r.width / 2, y: r.top + r.height / 2};
                                                }
                                              }
                                              return best;
                                            }""",
                                            t_str,
                                        )
                                        if pos and isinstance(pos, dict):
                                            await page.mouse.click(float(pos["x"]), float(pos["y"]), button=btn)
                                        else:
                                            await page.get_by_text(t_str, exact=False).first.click(button=btn, timeout=5000)
                                    elif sel:
                                        await page.locator(str(sel)).first.click(button=btn, timeout=5000)
                                    else:
                                        await page.mouse.click(float(sub.get("x") or 640), float(sub.get("y") or 360), button=btn)
                                    if sf:
                                        await page.evaluate(f"window.__step({sf})")
                                        frame += sf
                                        used["frames"] += sf
                                    e = ledger.add("action", frame, {"click": {"text": t_str or None, "selector": sel, "frames": sf}})
                                    step_summaries.append(e.public())
                                elif st == "keys":
                                    ks = expand_keys(sub.get("keys") or [])[:6]
                                    sf = min(int(sub.get("frames") or 10), max(0, budget["max_frames"] - used["frames"]))
                                    for k in ks:
                                        if k not in held:
                                            await page.keyboard.down(k)
                                    if sf:
                                        await page.evaluate(f"window.__step({sf})")
                                        frame += sf
                                        used["frames"] += sf
                                    for k in reversed(ks):
                                        if k not in held:
                                            await page.keyboard.up(k)
                                    e = ledger.add("action", frame, {"keys": ks, "frames": sf})
                                    step_summaries.append(e.public())
                                elif st == "step":
                                    sf = min(int(sub.get("frames") or 15), max(0, budget["max_frames"] - used["frames"]))
                                    if sf:
                                        await page.evaluate(f"window.__step({sf})")
                                        frame += sf
                                        used["frames"] += sf
                                    e = ledger.add("action", frame, {"step": sf})
                                    step_summaries.append(e.public())
                                elif st == "mouse":
                                    dx = float(sub.get("dx") or 0)
                                    dy = float(sub.get("dy") or 0)
                                    sf = min(int(sub.get("frames") or 10), max(0, budget["max_frames"] - used["frames"]))
                                    if dx or dy:
                                        await page.evaluate(
                                            """([dx, dy]) => {
                                              const target = document.pointerLockElement || document.querySelector('canvas') || document;
                                              target.dispatchEvent(new MouseEvent('mousemove', {bubbles: true, cancelable: true, movementX: dx, movementY: dy}));
                                            }""",
                                            [dx, dy],
                                        )
                                    if sf:
                                        await page.evaluate(f"window.__step({sf})")
                                        frame += sf
                                        used["frames"] += sf
                                    e = ledger.add("action", frame, {"mouse": {"dx": dx, "dy": dy, "frames": sf}})
                                    step_summaries.append(e.public())
                                elif st in {"look", "screenshot"}:
                                    if used["screenshots"] < budget["max_screenshots"]:
                                        lbl = str(sub.get("label") or f"act{used['screenshots']}")
                                        sp = shot_dir / f"{used['screenshots']:02d}-{_safe(lbl)}.png"
                                        await page.screenshot(path=str(sp), type="png")
                                        used["screenshots"] += 1
                                        e = ledger.add("screenshot", frame, {
                                            "path": str(sp),
                                            "caption": f"captured {sp.name} at frame {frame} (attached directly on next turn)",
                                        })
                                        step_summaries.append(e.public())
                                        latest_preview_path = None
                                elif st == "hold":
                                    ks = expand_keys(sub.get("keys") or [])[:6]
                                    for k in ks:
                                        if k not in held:
                                            await page.keyboard.down(k)
                                            held.add(k)
                                    sf = min(int(sub.get("frames") or 30), max(0, budget["max_frames"] - used["frames"]))
                                    if sf:
                                        await page.evaluate(f"window.__step({sf})")
                                        frame += sf
                                        used["frames"] += sf
                                    e = ledger.add("action", frame, {"holding": sorted(held), "stepped": sf})
                                    step_summaries.append(e.public())
                                elif st == "unhold":
                                    ks = expand_keys(sub.get("keys")) if sub.get("keys") else list(held)
                                    for k in ks:
                                        if k in held:
                                            await page.keyboard.up(k)
                                            held.discard(k)
                                    e = ledger.add("action", frame, {"holding": sorted(held)})
                                    step_summaries.append(e.public())
                                elif st == "step_until":
                                    sub_expr = str(sub.get("expr") or "").strip()
                                    if sub_expr:
                                        max_f = min(max(1, int(sub.get("max_frames") or 3600)), 36000)
                                        step_sz = min(max(5, int(sub.get("step_size") or 60)), 60)
                                        ks = expand_keys(sub.get("keys") or [])[:6]
                                        pressed_sub = []
                                        sub_reached = False
                                        sub_stepped = 0
                                        sub_t0 = time.monotonic()
                                        sub_wall_cap = 20.0
                                        try:
                                            for k in ks:
                                                if k not in held:
                                                    await page.keyboard.down(k)
                                                    pressed_sub.append(k)
                                            while sub_stepped < max_f:
                                                ev = await _evaluate_predicate(page, sub_expr)
                                                if ev.get("ok") and ev.get("truthy"):
                                                    sub_reached = True
                                                    break
                                                if (time.monotonic() - sub_t0) >= sub_wall_cap:
                                                    break
                                                chunk = min(step_sz, max_f - sub_stepped, 20)
                                                await page.evaluate(f"window.__step({chunk})")
                                                frame += chunk
                                                sub_stepped += chunk
                                                used["frames"] += min(chunk, 10)
                                                if deadline is not None and (_budget_time_left(deadline) or 0.0) <= 5.0:
                                                    break
                                        finally:
                                            for k in reversed(pressed_sub):
                                                try:
                                                    await page.keyboard.up(k)
                                                except Exception:  # noqa: BLE001
                                                    pass
                                        e = ledger.add("action", frame, {"step_until": sub_expr[:200], "reached": sub_reached, "frames_stepped": sub_stepped, "keys": ks})
                                        step_summaries.append({**e.public(), "reached": sub_reached, "frames_stepped": sub_stepped})
                                elif st == "hints":
                                    hs = await _visible_hints(page)
                                    e = ledger.add("read", frame, {"visible_key_hints": hs})
                                    step_summaries.append(e.public())
                                elif st == "read":
                                    flds = [str(f) for f in (sub.get("fields") or [])][:20]
                                    e = await do_read(flds)
                                    step_summaries.append(e.public())
                                elif st == "probe_js":
                                    p_js = str(sub.get("expr") or sub.get("js") or "").strip()
                                    p_err = _check_probe_js_readonly(p_js)
                                    if p_err is not None:
                                        step_summaries.append({"rejected_substep": "probe_js", "note": p_err})
                                    else:
                                        p_res = await page.evaluate(
                                            """(code) => {
                                              try {
                                                const wrapped = '(' + code + ')';
                                                const val = (typeof window.__eval_bridge === 'function')
                                                  ? window.__eval_bridge(wrapped)
                                                  : (new Function('return ' + wrapped))();
                                                const seen = new WeakSet();
                                                const jsonStr = JSON.stringify(val, (k, v) => {
                                                  if (typeof v === 'number') return Number.isFinite(v) ? Math.round(v * 10000) / 10000 : String(v);
                                                  if (v && typeof v === 'object') {
                                                    if (seen.has(v)) return '[Circular]';
                                                    seen.add(v);
                                                  }
                                                  return v;
                                                });
                                                if (jsonStr === undefined) return {ok: true, value: null};
                                                if (jsonStr.length <= 4000) return {ok: true, value: JSON.parse(jsonStr)};
                                                return {ok: true, value: jsonStr.slice(0, 4000) + '...(truncated)'};
                                              } catch (e) {
                                                return {ok: false, err: String(e).slice(0, 220)};
                                              }
                                            }""",
                                            p_js,
                                        )
                                        e = ledger.add("read", frame, {
                                            "probe_js": p_js[:220],
                                            "ok": bool((p_res or {}).get("ok")),
                                            "value": (p_res or {}).get("value"),
                                            **({"err": (p_res or {}).get("err")} if (p_res or {}).get("err") else {}),
                                        })
                                        step_summaries.append(e.public())
                                elif st == "precondition_hook":
                                    if not hook_enabled:
                                        step_summaries.append({"rejected_substep": "precondition_hook", "note": "precondition_hook is disabled"})
                                    elif hook_uses >= 3 or hook_attempts >= 6:
                                        step_summaries.append({"rejected_substep": "precondition_hook", "note": "precondition_hook limit reached"})
                                    else:
                                        h_js = str(sub.get("js") or "").strip()
                                        h_reason = str(sub.get("reason") or "")[:200]
                                        bad_tok = next((t for t in _FORBIDDEN_HOOK_PATTERNS if t in h_js.lower()), None)
                                        if not h_js or bad_tok is not None:
                                            step_summaries.append({"rejected_substep": "precondition_hook", "note": f"invalid/forbidden hook js ({bad_tok})"})
                                        else:
                                            hook_attempts += 1
                                            h_frames = min(max(2, int(sub.get("frames") or 10)), 300)
                                            h_res = await page.evaluate(
                                                """(code) => {
                                                  try {
                                                    const r = (typeof window.__eval_bridge === 'function')
                                                      ? window.__eval_bridge(code)
                                                      : (new Function(code))();
                                                    return {ok: true, via_closure: typeof window.__eval_bridge === 'function', result: r === undefined ? null : String(r).slice(0, 160)};
                                                  } catch (e) {
                                                    return {ok: false, via_closure: typeof window.__eval_bridge === 'function', err: String(e).slice(0, 220)};
                                                  }
                                                }""",
                                                h_js,
                                            )
                                            h_ok = bool((h_res or {}).get("ok"))
                                            if h_ok:
                                                hook_uses += 1
                                            await page.evaluate(f"window.__step({h_frames})")
                                            frame += h_frames
                                            used["frames"] += min(h_frames, 30)
                                            e = ledger.add("action", frame, {
                                                "precondition_hook": True,
                                                "ok": h_ok,
                                                "reason": h_reason,
                                                "js": h_js[:400],
                                                "frames": h_frames,
                                                "error": (h_res or {}).get("err"),
                                            })
                                            step_summaries.append({**e.public(), **(h_res or {})})
                                elif st == "read_function":
                                    fn_n = str(sub.get("name") or "").strip()
                                    if fn_n in read_functions_seen:
                                        step_summaries.append({"rejected_substep": "read_function", "note": f"function {fn_n!r} was ALREADY read earlier — ACT now instead of re-reading!"})
                                    else:
                                        read_functions_seen.add(fn_n)
                                        source_queries_used += 1
                                        found_fn = read_function_source(entry_path, fn_n, max_lines=int(sub.get("max_lines") or 80))
                                        e = ledger.add("source", frame, found_fn)
                                        step_summaries.append(e.public())
                                elif st == "source":
                                    needs_src = any("source" in r for r in routes_preflight) or (bool(required_kinds) and "code" in required_kinds)
                                    if not needs_src and source_queries_used >= 3:
                                        step_summaries.append({"rejected_substep": "source", "note": "source budget exhausted (3/3); execute gameplay/hook/probe_js now"})
                                    else:
                                        source_queries_used += 1
                                        found_s = read_source(entry_path, str(sub.get("pattern") or ""), context=int(sub.get("context") or 3))
                                        e = ledger.add("source", frame, found_s)
                                        step_summaries.append(e.public())
                                elif st == "fields":
                                    if schema_entry is None:
                                        shape = await page.evaluate(FIELD_SHAPE_JS)
                                        schema_entry = ledger.add("read", frame, shape or {})
                                    step_summaries.append({**schema_entry.public(), "note": "cached schema"})
                                elif st == "steer":
                                    step_summaries.append({"rejected_substep": "steer", "note": "`steer` must be a TOP-LEVEL tool call (not inside act.steps)"})
                                elif st == "reload":
                                    await page.goto(url, wait_until="load", timeout=30000)
                                    await settle(page)
                                    await page.evaluate("window.__step(20)")
                                    frame += 20
                                    used["frames"] += 20
                                    held.clear()
                                    e = ledger.add("action", frame, {"reload": True})
                                    step_summaries.append(e.public())
                                else:
                                    step_summaries.append({"rejected_substep": st, "note": f"unsupported act substep {st!r}; use click/keys/hold/unhold/step/step_until/mouse/look/read/probe_js/precondition_hook/read_function/source/fields/reload/hints"})
                            last_results.append({"act_steps": step_summaries})
                    elif tool == "hints":
                        hints = await _visible_hints(page)
                        entry = ledger.add("read", frame, {"visible_key_hints": hints})
                        res_h = entry.public()
                        if hints == boot_hints_cached:
                            res_h = {**res_h, "warning": "visible_key_hints are UNCHANGED since preflight/last check. Do NOT call `hints` again — take an action (`act`/`click`/`keys`/`steer`/`precondition_hook`)!"}
                        boot_hints_cached = hints
                        last_results.append(res_h)
                    elif tool == "listeners":
                        names = await _game_listeners(page)
                        entry = ledger.add("read", frame, {"source_key_names": names})
                        last_results.append({**entry.public(), "warning": "source_key_names never change mid-run; do NOT call `listeners` again."})
                    elif tool == "goal":
                        # Track the desired precondition so each turn can report target_reached.
                        declared = str(action.get("expr") or "").strip()
                        if not declared:
                            last_results.append({"rejected": "goal needs an `expr`: the state "
                                                            "condition you are trying to reach"})
                        else:
                            goal_state["expr"] = declared
                            reached = await _goal_reached(page, declared)
                            goal_state["ever_reached"] = (
                                True if reached is True else (False if reached is False else None)
                            )
                            entry = ledger.add("read", frame, {"goal_declared": declared[:300],
                                                               "reached": reached})
                            last_results.append({**entry.public(),
                                                 "target_reached": reached})
                    elif tool == "fields":
                        # Served from the first answer: a schema does not change mid-run.
                        already_cached = schema_entry is not None
                        if schema_entry is None:
                            shape = await page.evaluate(FIELD_SHAPE_JS)
                            schema_entry = ledger.add("read", frame, shape or {})
                        last_results.append({
                            **schema_entry.public(),
                            "note": "cached: the schema does not change",
                            **({"warning": "STOP calling `fields` — the full schema was ALREADY provided in preflight/previous turn. Take an action (`act`/`keys`/`click`/`steer`/`precondition_hook`) or submit `verdict`!"} if already_cached else {}),
                        })
                    elif tool == "probe_js":
                        expr_js = str(action.get("expr") or action.get("js") or "").strip()
                        probe_err = _check_probe_js_readonly(expr_js)
                        if probe_err is not None:
                            last_results.append({"rejected": probe_err})
                        else:
                            probe_res = await page.evaluate(
                                """(code) => {
                                  try {
                                    const wrapped = '(' + code + ')';
                                    const val = (typeof window.__eval_bridge === 'function')
                                      ? window.__eval_bridge(wrapped)
                                      : (new Function('return ' + wrapped))();
                                    const seen = new WeakSet();
                                    const jsonStr = JSON.stringify(val, (k, v) => {
                                      if (typeof v === 'number') return Number.isFinite(v) ? Math.round(v * 10000) / 10000 : String(v);
                                      if (v && typeof v === 'object') {
                                        if (seen.has(v)) return '[Circular]';
                                        seen.add(v);
                                      }
                                      return v;
                                    });
                                    if (jsonStr === undefined) return {ok: true, value: null};
                                    if (jsonStr.length <= 4000) return {ok: true, value: JSON.parse(jsonStr)};
                                    return {ok: true, value: jsonStr.slice(0, 4000) + '...(truncated)'};
                                  } catch (e) {
                                    return {ok: false, err: String(e).slice(0, 220)};
                                  }
                                }""",
                                expr_js,
                            )
                            entry = ledger.add("read", frame, {
                                "probe_js": expr_js[:220],
                                "ok": bool((probe_res or {}).get("ok")),
                                "value": (probe_res or {}).get("value"),
                                **({"err": (probe_res or {}).get("err")} if (probe_res or {}).get("err") else {}),
                            })
                            out_p = entry.public()
                            if not (probe_res or {}).get("ok") and closure_vars:
                                out_p = {**out_p, "available_closure_vars": closure_vars[:20]}
                            last_results.append(out_p)
                    elif tool == "read_function":
                        fn_name = str(action.get("name") or "").strip()
                        needs_source_evidence = any("source" in r for r in routes_preflight) or (
                            bool(required_kinds) and "code" in required_kinds
                        )
                        if fn_name in read_functions_seen:
                            last_results.append({
                                "rejected": f"function {fn_name!r} was ALREADY read earlier. Do NOT repeat read_function — ACT on the game now!"
                            })
                        elif not needs_source_evidence and source_queries_used >= 3:
                            last_results.append({
                                "rejected": "source/read_function budget exhausted (3/3). STOP reading source and ACT now using keys/click/hold/steer/precondition_hook + probe_js!"
                            })
                        else:
                            read_functions_seen.add(fn_name)
                            source_queries_used += 1
                            found_fn = read_function_source(entry_path, fn_name, max_lines=int(action.get("max_lines") or 80))
                            entry = ledger.add("source", frame, found_fn)
                            last_results.append(entry.public())
                    elif tool == "source":
                        # Host reads the artifact's own bytes. `pattern` is a regex; the host
                        # returns the real numbered lines, so a citation points at text the
                        # artifact ships rather than at what the model believes it ships.
                        needs_source_evidence = any("source" in r for r in routes_preflight) or (
                            bool(required_kinds) and "code" in required_kinds
                        )
                        if not needs_source_evidence and source_queries_used >= 3:
                            last_results.append({
                                "rejected": (
                                    "source query budget exhausted (3/3 for runtime atom). STOP grepping and ACT now "
                                    "using keys/click/hold/steer/step_until/precondition_hook + read/assert/look!"
                                )
                            })
                        else:
                            source_queries_used += 1
                            found = read_source(entry_path, str(action.get("pattern") or ""),
                                                context=int(action.get("context") or 3))
                            entry = ledger.add("source", frame, found)
                            res_obj = entry.public()
                            if not needs_source_evidence and source_queries_used >= 2:
                                res_obj = {
                                    **res_obj,
                                    "warning": (
                                        "You have already used 2+ source queries. STOP grepping and PLAY/TEST the live game "
                                        "with keys/click/hold/steer/step_until/precondition_hook + assert/look!"
                                    ),
                                }
                            last_results.append(res_obj)
                    elif tool == "look":
                        if used["screenshots"] >= budget["max_screenshots"]:
                            last_results.append({"rejected": "screenshot budget exhausted"})
                        else:
                            label = str(action.get("label") or f"look{used['screenshots']}")
                            path = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}.png"
                            await page.screenshot(path=str(path), type="png")
                            used["screenshots"] += 1
                            captioned = {"caption": None}
                            if _explorer_vision_ok and wants_visual:
                                # Direct multimodal explorer sees the PNG itself on the next turn;
                                # skip the redundant secondary caption VLM call to save latency & tokens.
                                captioned["caption"] = f"captured {path.name} at frame {frame} (attached directly on next turn)"
                            elif not _mc_accepts_images:
                                captioned["caption"] = f"captured {path.name} at frame {frame} (text-only model_call)"
                            else:
                                try:
                                    look_kwargs = {"images": [str(path)]}
                                    if _mc_accepts_call_role:
                                        look_kwargs["call_role"] = "explorer"
                                    described = await model_call(
                                        {"system": "Describe only what is visible in this screenshot, "
                                                   "including any key prompts, buttons, or instructions printed "
                                                   "on screen. Return JSON only: {\"caption\": \"one short paragraph, no guesses\"}.",
                                         "messages": [{"role": "user", "content": "What is on screen? Reply with JSON {\"caption\": \"...\"}"}]},
                                        harness_id, min(float(timeout or 60), 60.0),
                                        **look_kwargs)
                                    if isinstance(described, dict):
                                        captioned["caption"] = str(described.get("caption") or described)[:800]
                                    else:
                                        captioned["caption"] = str(described)[:800]
                                except Exception as exc:  # noqa: BLE001
                                    captioned["caption_error"] = f"{type(exc).__name__}: {exc}"[:200]
                            entry = ledger.add("screenshot", frame, {**captioned, "path": str(path)})
                            latest_preview_path = None
                            last_results.append(entry.public())
                    elif tool == "screenshot":
                        if used["screenshots"] >= budget["max_screenshots"]:
                            last_results.append({"rejected": "screenshot budget exhausted"})
                        else:
                            label = str(action.get("label") or f"shot{used['screenshots']}")
                            path = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}.png"
                            await page.screenshot(path=str(path), type="png")
                            used["screenshots"] += 1
                            entry = ledger.add("screenshot", frame, str(path))
                            last_results.append(entry.public())
                    elif tool == "burst":
                        # Chronological sequence capture (GameGen-Verifier style): step frames
                        # while optionally pressing keys and capture screenshots every N frames
                        # so motion/flip/VFX atoms have multi-frame visual proof.
                        remaining_shots = max(0, budget["max_screenshots"] - used["screenshots"])
                        if remaining_shots <= 0:
                            last_results.append({"rejected": "screenshot budget exhausted"})
                        else:
                            total_frames = min(max(1, int(action.get("frames") or 40)), max(0, left["frames"]))
                            every = max(1, int(action.get("every") or max(1, total_frames // min(4, remaining_shots))))
                            max_count = min(int(action.get("count") or 4), remaining_shots, 6)
                            from app.services.lean_assertion.state_pass import expand_keys
                            keys = expand_keys(action.get("keys") or [])[:6]
                            label = str(action.get("label") or "burst")
                            pressed = []
                            captured = []
                            try:
                                for key in keys:
                                    if key not in held:
                                        await page.keyboard.down(key)
                                        pressed.append(key)
                                stepped_so_far = 0
                                while len(captured) < max_count and stepped_so_far < total_frames:
                                    chunk = min(every, total_frames - stepped_so_far)
                                    await page.evaluate(f"window.__step({chunk})")
                                    frame += chunk
                                    used["frames"] += chunk
                                    stepped_so_far += chunk
                                    idx = len(captured) + 1
                                    path = shot_dir / f"{used['screenshots']:02d}-{_safe(label)}-{idx}.png"
                                    await page.screenshot(path=str(path), type="png")
                                    used["screenshots"] += 1
                                    entry = ledger.add("screenshot", frame, {
                                        "path": str(path),
                                        "caption": f"burst frame {idx}/{max_count} ({label}) at frame {frame}",
                                    })
                                    captured.append(entry.public())
                            finally:
                                for key in reversed(pressed):
                                    try:
                                        await page.keyboard.up(key)
                                    except Exception:  # noqa: BLE001
                                        pass
                            if keys and stepped_so_far > 0:
                                ledger.add("action", frame, {"keys": keys, "frames": stepped_so_far, "burst": label})
                            last_results.append({
                                "burst": label,
                                "keys": keys,
                                "frames_stepped": stepped_so_far,
                                "captured": captured,
                                "cites": [c["id"] for c in captured],
                            })
                    else:
                        last_results.append({"rejected": f"unknown tool {tool!r}; "
                                                        f"use read/step/keys/click/screenshot/answer"})
                except Exception as exc:  # noqa: BLE001 - a bad action is a data point
                    last_results.append({"error": f"{type(exc).__name__}: {exc}"[:300]})
                if tool in {"step", "keys", "hold", "unhold", "burst", "click", "mouse", "step_until", "steer", "precondition_hook", "act"}:
                    # Every state-mutating action's result includes what the state looks like now.
                    # Read-only tools (read/look/screenshot/hints/listeners/source/goal/fields)
                    # cannot mutate game state, so skipping the extra read saves DOM/context bloat.
                    try:
                        probe_fields = _watch_fields(target, action)
                        observed = await do_read(probe_fields)
                        last_results.append({"after_action": observed.public()})
                    except Exception as exc:  # noqa: BLE001
                        last_results.append({"after_action_error": f"{type(exc).__name__}: {exc}"[:200]})
                    # Capture an uncitable live preview frame after interactive mutations so the
                    # multimodal explorer immediately sees what its action did without flying blind
                    # or burning screenshot budget (burst already captured fresh frames).
                    if _mc_accepts_images and wants_visual and tool != "burst":
                        try:
                            preview_file = shot_dir / "_live_preview.png"
                            await page.screenshot(path=str(preview_file), type="png")
                            latest_preview_path = preview_file
                        except Exception:  # noqa: BLE001
                            pass
            await _release_held(page, held)
    finally:
        if owns_pool:
            await active_pool.aclose()

    # The atom's frozen contract decides what evidence is required; `required_kinds` remains for
    # callers that have an atom-free budget probe.
    if not answer["cites"]:
        # Check the evidence already recorded if the agent submitted no citations.
        fallback = _answer_from_ledger(ledger, atom, required_kinds)
        if fallback is not None:
            answer = fallback
    if last_refusal is not None and answer.get("verdict_basis") != "host_evaluated_predicate":
        # The last thing the host said about this atom was WHY it would not accept a verdict.
        # That reason outranks "the agent never answered", which says nothing about the atom.
        answer = {**answer,
                  "claim": (str(answer.get("claim") or "")
                            + f" [last predicate refused: {last_refusal.get('unknown_reason')}]"
                            ).strip(),
                  "predicate": last_refusal}
    check = check_citations(ledger, answer["cites"], atom=atom, required_kinds=required_kinds)
    mechanized = answer.get("verdict_basis") == "host_evaluated_predicate"
    # State-only decisions require a predicate evaluated by the host.
    state_only = _is_state_only(atom, required_kinds)
    unmechanized = state_only and answer["status"] in {"PASS", "FAIL"} and not mechanized
    input_done = _input_performed(ledger)
    only_boot = _cited_only_boot_shots(ledger, answer["cites"])
    boot_trigger_blocked = (
        trigger_is_required(atom)
        and answer["status"] in {"PASS", "FAIL"}
        and not mechanized
        and (only_boot or not input_done)
    )
    status = answer["status"] if check["ok"] else "UNKNOWN"
    if unmechanized or boot_trigger_blocked:
        status = "UNKNOWN"
    why = None if check["ok"] else check["why"]
    if unmechanized:
        # Kept separate from `unsubstantiated_because`: the citations WERE valid, so this is not
        # an evidence problem. It is the shape of the claim that is unusable.
        why = ("state-only atom answered without a host-evaluated predicate: the status was the "
               "model's own reading of the values, which is not checkable after the fact")
    elif boot_trigger_blocked:
        why = ("boot_frame_cannot_evidence_triggered_atom: action-triggered atom cannot be decided "
               "from a pre-input Turn-0 boot screenshot with zero input actions")
    effective_completed = (
        explorer_completed
        and error is None
        and not wall_budget_exceeded
        and not answer.get("from_ledger_fallback")
        and not answer.get("hybrid_incoherent")
        and not answer.get("audit_refused")
    )
    used["wall_seconds"] = round(time.monotonic() - started_monotonic, 2)
    return {"status": status,
            "state_status": answer.get("state_status"),
            "claim": answer["claim"], "cites": answer["cites"],
            "substantiated": check["ok"] and not answer.get("hybrid_incoherent") and not answer.get("audit_refused"),
            "explorer_completed": effective_completed,
            "input_performed": input_done,
            "cited_only_boot": only_boot,
            "used_hook": hook_uses > 0,
            "hook_uses": hook_uses,
            "injected": hook_uses > 0,
            "play_hint_used": bool(play_hint),
            "unsubstantiated_because": why,
            # "mechanized" is the difference between a verdict and an opinion: it is True only
            # when the HOST evaluated a predicate and derived the status from its return value.
            "mechanized": mechanized,
            "verdict_basis": answer.get("verdict_basis"),
            "predicate": answer.get("predicate"),
            "wall_budget_exceeded": wall_budget_exceeded,
            "ledger": ledger.to_json(), "budget_used": used, "budget": budget,
            "turns": used["turns"], "error": error, "transcript": transcript,
            "screenshots": [e.payload for e in ledger.entries if e.kind == "screenshot"]}


PREDICATE_AUDIT_PROMPT = """You check whether a JavaScript predicate is a FAITHFUL formalisation of a requirement.

You are NOT asked whether the requirement holds. You are asked one narrow question: if the
predicate returns true, does that establish the requirement as written -- or could the predicate
be true while the requirement is false?

Flag the following predicate defects:
  - a predicate that is true regardless of the game (a field compared to an impossible value, a
    tautology, a length check on something that always exists);
  - a predicate about a DIFFERENT quantity than the requirement names;
  - a predicate so weak that the requirement could fail while it holds ("the ball exists" for
    "the tip lands short");
  - a predicate that hard-codes the observation instead of expressing the condition.

Reply with JSON only:
{"faithful": "yes" | "no" | "unclear",
 "requirement_it_actually_checks": "one sentence: what this predicate really establishes",
 "why": "one sentence naming the gap, or why there is none"}"""


async def _audit_predicate(*, model_call, harness_id, timeout, atom, expr, observed) -> dict:
    """Ask whether the predicate means what the atom says, before its value is published.

    The mechanical half of this channel proves only that a predicate returned a value at a
    moment. It cannot see that ``S.score_a >= 0`` is always true, or that a predicate about the
    score is being used for a requirement about ball speed: both are well-formed and both were
    written by real runs. This is the semantic half, and it fails closed.
    """
    requirement = (atom.get("check") or atom.get("expect") or "")[:1200]
    contract = (atom or {}).get("contract") or {}
    if not requirement and contract.get("expected"):
        requirement = str(contract["expected"])[:1200]
    prompt = (PREDICATE_AUDIT_PROMPT
              + "\n\n=== REQUIREMENT (the atom's own text) ===\n" + requirement
              + "\n\n=== PREDICATE ===\n" + expr[:800]
              + "\n\n=== VALUE IT RETURNED, AT THE MOMENT OF THE CLAIM ===\n"
              + json.dumps(observed, ensure_ascii=False)[:400])
    try:
        import inspect as _inspect_audit
        audit_kwargs = {}
        try:
            _sig = _inspect_audit.signature(model_call)
            if "call_role" in _sig.parameters or any(
                p.kind == _inspect_audit.Parameter.VAR_KEYWORD for p in _sig.parameters.values()
            ):
                audit_kwargs["call_role"] = "judge"
        except (TypeError, ValueError):
            pass
        reply = await model_call({"system": PREDICATE_AUDIT_PROMPT,
                                  "messages": [{"role": "user", "content": prompt}]},
                                 harness_id, timeout, **audit_kwargs)
        verdict = parse_model_json(reply, "predicate audit")
    except Exception as error:  # noqa: BLE001 - an audit that cannot run must not pass a claim
        return {"ok": False, "why": f"the predicate audit could not run: "
                                    f"{type(error).__name__}: {error}"[:200]}
    faithful = str(verdict.get("faithful") or "").lower()
    if faithful != "yes":
        return {"ok": False,
                "why": ("the predicate is not a faithful formalisation of the requirement: "
                        + str(verdict.get("why") or verdict.get("requirement_it_actually_checks")
                              or faithful)[:300])}
    return {"ok": True,
            "actually_checks": str(verdict.get("requirement_it_actually_checks") or "")[:300],
            "why": str(verdict.get("why") or "faithful")[:300]}


def mechanized_answer(answer) -> bool:
    """Did this answer come from a predicate the host evaluated?"""
    return answer.get("verdict_basis") == "host_evaluated_predicate"


def _needs_state_half(atom, required_kinds, ledger, answer) -> bool:
    """Does this answer cite a state reading for an atom whose route also demands a frame?

    True means: the citations are complete (both halves present) but the state half is an
    unchecked reading. The caller turns that into a refusal naming `assert`.
    """
    if atom is None:
        return False
    routes = required_evidence_routes(atom)
    if not routes or not all("screenshot" in route for route in routes):
        return False
    cited = {ledger.get(str(c.get("id") if isinstance(c, dict) else c)).kind
             for c in (answer.get("cites") or [])
             if ledger.get(str(c.get("id") if isinstance(c, dict) else c)) is not None}
    return "read" in cited and "screenshot" in cited


def _is_state_only(atom, required_kinds) -> bool:
    """Is exported state the only thing this atom's evidence route can carry?

    An atom that also demands a frame keeps the visual audit path: its PASS is checked against
    pixels, so it is not a bare narrative. Only the state-and-nothing-else case needs a
    host-evaluated predicate to mean anything.
    """
    routes = required_evidence_routes(atom) if atom is not None else (
        [{LEDGER_KIND.get(k, k) for k in (required_kinds or [])}] if required_kinds else [])
    if not routes:
        return False
    # "Only state can carry this" means EVERY route is exactly a read. Excluding screenshots was
    # not enough: `{geometry, state}` collapsed to `{read, geometry_probe}`, and the old test
    # (`"read" in route and no screenshot`) called that state-only, so the channel claimed an atom
    # whose contract also demands the scene graph and could never evidence it.
    return all(route == {"read"} for route in routes)


def _safe(label: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:40]


SOURCE_WINDOW = 400          # lines returned per source observation
_TAG_OR_SCRIPT = re.compile(r"<script\b", re.IGNORECASE)

FIELD_SHAPE_JS = r"""
(() => {
  // The exported state's own vocabulary, so the agent can stop guessing names. Two levels deep:
  // enough to see `players[0].y`, not so much that one call eats the turn's context.
  const clip = (v, d) => {
    if (v === null) return 'null';
    const t = typeof v;
    if (t === 'number') return Number.isFinite(v) ? Math.round(v * 1000) / 1000 : String(v);
    if (t === 'string') return v.slice(0, 60);
    if (t === 'boolean') return v;
    if (t !== 'object') return t;
    if (Array.isArray(v)) return {type: 'array', length: v.length, sample: d < 1 && v.length ? clip(v[0], d + 1) : undefined};
    if (d >= 2) return 'object(' + Object.keys(v).length + ')';
    const o = {};
    for (const k of Object.keys(v).slice(0, 40)) { try { o[k] = clip(v[k], d + 1); } catch (e) { o[k] = 'getter-threw'; } }
    return o;
  };
  let s; try { s = window.__arena_state; } catch (e) { return {__error: String(e)}; }
  if (!s || typeof s !== 'object') return {__error: '__arena_state is not exported'};
  const out = {};
  for (const k of Object.keys(s).slice(0, 80)) { try { out[k] = clip(s[k], 0); } catch (e) { out[k] = 'getter-threw'; } }
  return {fields: Object.keys(s), shape: out};
})()
"""


def read_source(entry_path, pattern: str, *, context: int = 3, max_matches: int = 8) -> dict:
    """Host read of the artifact's OWN bytes, optionally filtered by a regex.

    Returns ``{file, lines, matches, total_lines, searchable}``. This is deliberately not a page
    read: the agent must cite the artifact as shipped, and a value the page computed at runtime
    is not the source. Encoding is replaced rather than raised on -- a single-file game can carry
    arbitrary bytes, and a decode error must not be reported as "the source says nothing".
    """
    from pathlib import Path as _Path
    import time as _time

    path = _Path(entry_path)
    try:
        raw = path.read_bytes()
    except Exception as error:  # noqa: BLE001 - an unreadable artifact is a named gap
        return {"error": f"{type(error).__name__}: {error}"[:200], "searchable": False}
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    compiled = None
    if pattern:
        if len(pattern) > 240 or re.search(r"\(\?[=!<]|\[\\s\\S\]|\.\*.*\.\*|\.\+.*\.\+", pattern):
            return {"file": path.name, "matches": 0, "hits": [], "total_lines": len(lines),
                    "searchable": bool(_TAG_OR_SCRIPT.search(text)),
                    "error": "pattern rejected (unsafe backtracking regex)"}
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as error:
            return {"error": f"pattern is not a valid regex: {error}", "searchable": False,
                    "total_lines": len(lines)}
    if compiled is None:
        window = lines[:SOURCE_WINDOW]
        return {"file": path.name, "lines": _numbered(window, 1), "matches": 0,
                "total_lines": len(lines), "searchable": bool(_TAG_OR_SCRIPT.search(text)),
                "note": "no pattern given: the first " + str(len(window)) + " lines"}
    hits, seen = [], set()
    t_start = _time.monotonic()
    for index, line in enumerate(lines, 1):
        if (_time.monotonic() - t_start) > 1.5:
            break
        if not compiled.search(line[:2000]):
            continue
        low, high = max(1, index - context), min(len(lines), index + context)
        if any(number in seen for number in range(low, high + 1)):
            continue
        seen.update(range(low, high + 1))
        hits.append(_numbered(lines[low - 1:high], low))
        if len(hits) >= max_matches:
            break
    return {"file": path.name, "matches": len(hits), "hits": hits, "total_lines": len(lines),
            "searchable": bool(_TAG_OR_SCRIPT.search(text)),
            **({"note": "no line matched the pattern"} if not hits else {})}


def _numbered(window, first: int) -> list[str]:
    return [f"{first + offset}: {line[:300]}" for offset, line in enumerate(window)]


def _loads(text):
    return parse_model_json(text, "agent reply")


# --------------------------------------------------------------------------------------------
# Freeze and replay: the agent runs once, the verdict is reproduced without it.
#
# This is what makes an uncertain search usable inside a benchmark that demands repeatability.
# The agent's ledger already records every action WITH the frame it happened at, so the transcript
# is itself a deterministic plan: replaying it under the stepped clock touches no random source
# and calls no model. The only thing kept from the exploration is the action sequence -- the
# verdict is re-derived from fresh observations each time, so a replay cannot inherit a
# foregone conclusion.
# --------------------------------------------------------------------------------------------
def freeze(transcript: list[dict], *, meta: dict | None = None) -> dict:
    """Turn an agent transcript into a deterministic replayable plan.

    Only actions are kept. Reads and screenshots are dropped because replay re-observes; keeping
    them would let a stale payload stand in for a fresh measurement.
    """
    steps = []
    for row in transcript or []:
        action = row.get("action") or {}
        tool = str(action.get("tool") or "")
        if tool == "step":
            steps.append({"tool": "step", "frames": int(action.get("frames") or 1)})
        elif tool == "keys":
            steps.append({"tool": "keys", "keys": list(action.get("keys") or []),
                          "frames": int(action.get("frames") or 2)})
        elif tool == "hold":
            steps.append({"tool": "hold", "keys": list(action.get("keys") or []),
                          "frames": action.get("frames") or 30})
        elif tool == "unhold":
            steps.append({"tool": "unhold", "keys": list(action.get("keys") or [])})
        # screenshot / look / hints / read / answer contribute nothing to a replayable plan:
        # they are observations, and a replay takes its own.
    return {"version": 1, "steps": steps, **(meta or {})}


async def replay(*, entry, plan: dict, check, repeats: int = 3, shot_dir=None,
                 budget=None, fields=None, shot_every: int = 0) -> dict:
    """Execute a frozen plan `repeats` times and report whether the observations agree.

    ``check`` receives each run's observations ({"reads": [...], "screenshots": [...]}) and returns
    the verdict for that run, so the caller decides what "same conclusion" means. The result
    reports every run and whether they all agree; a disagreement is reported, never averaged.

    Determinism is the whole point: the stepped clock, real keyboard events, host-captured PNGs.
    If two runs disagree, either the artifact reads something external (network, wall clock) or
    the plan's timing is not actually pinned -- both are worth knowing before publishing.
    """
    import tempfile

    from playwright.async_api import async_playwright

    from app.config import browser_launch_args
    from app.services.lean_assertion import STEPPED_CLOCK_JS
    from app.services.lean_assertion.state_pass import (PROJECTED_SNAPSHOT_JS, _serve,
                                                       normalise_key, settle)

    shot_dir = Path(shot_dir) if shot_dir else Path(tempfile.mkdtemp(prefix="replay-shots-"))
    shot_dir.mkdir(parents=True, exist_ok=True)
    budget = {**DEFAULT_BUDGET, **(budget or {})}
    runs = []
    entry_path = Path(entry).resolve()
    server, url = _serve(entry_path)
    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
            for attempt in range(repeats):
                context = await browser.new_context(viewport={"width": 1280, "height": 720})
                await context.add_init_script(STEPPED_CLOCK_JS)
                page = await context.new_page()
                await page.goto(url, wait_until="load", timeout=30000)
                await settle(page)
                await page.evaluate("window.__step(20)")
                frame, held = 20, set()
                reads, shots = [], []
                counter = {"frames": 0, "screenshots": 0}
                try:
                    for step in plan.get("steps") or []:
                        tool = step.get("tool")
                        frames = int(step.get("frames") or 0)
                        room = max(0, budget["max_frames"] - counter["frames"])
                        frames = min(frames, room)
                        if tool == "step":
                            await page.evaluate(f"window.__step({frames})")
                            frame += frames
                            counter["frames"] += frames
                        elif tool == "keys":
                            keys = [normalise_key(k) for k in (step.get("keys") or [])][:4]
                            for key in keys:
                                if key not in held:
                                    await page.keyboard.down(key)
                            await page.evaluate(f"window.__step({frames})")
                            for key in reversed(keys):
                                if key not in held:
                                    await page.keyboard.up(key)
                            frame += frames
                            counter["frames"] += frames
                        elif tool == "hold":
                            for key in [normalise_key(k) for k in (step.get("keys") or [])][:4]:
                                if key not in held:
                                    await page.keyboard.down(key)
                                    held.add(key)
                            # Same clock advance as the exploration: a replay that holds without
                            # stepping watches a frozen game and diverges from the run it replays.
                            stepped = int(step.get("frames") or 30)
                            if stepped:
                                await page.evaluate(f"window.__step({stepped})")
                        elif tool == "unhold":
                            targets = ([normalise_key(k) for k in step["keys"]]
                                       if step.get("keys") else list(held))
                            for key in targets:
                                if key in held:
                                    await page.keyboard.up(key)
                                    held.discard(key)
                        if fields:
                            reads.append({"frame": frame,
                                          "values": await page.evaluate(
                                              PROJECTED_SNAPSHOT_JS.strip() + "([%s])"
                                              % ",".join(json.dumps(f) for f in fields))})
                        if shot_every and counter["screenshots"] < budget["max_screenshots"]:
                            path = shot_dir / f"r{attempt:02d}-{counter['screenshots']:02d}.png"
                            await page.screenshot(path=str(path), type="png")
                            counter["screenshots"] += 1
                            shots.append({"frame": frame, "path": str(path),
                                          "sha256": _digest("screenshot", str(path))})
                    verdict = check({"reads": reads, "screenshots": shots, "frame": frame})
                except Exception as error:  # noqa: BLE001 - a broken replay is a data point
                    verdict = {"status": "ERROR", "error": f"{type(error).__name__}: {error}"[:300]}
                finally:
                    await context.close()
                runs.append({"attempt": attempt + 1, "verdict": verdict,
                             "frames": counter["frames"],
                             "screenshots": counter["screenshots"],
                             "final_read": reads[-1]["values"] if reads else None})
            await browser.close()
    finally:
        server.shutdown()
        server.server_close()

    signatures = [json.dumps(run["verdict"], sort_keys=True, ensure_ascii=False) for run in runs]
    finals = [json.dumps(run["final_read"], sort_keys=True, ensure_ascii=False) for run in runs]
    return {"repeats": repeats, "runs": runs,
            "verdicts": [run["verdict"].get("status") for run in runs],
            "verdict_agreement": len(set(signatures)) == 1,
            "final_state_agreement": len(set(finals)) == 1,
            "plan": plan}


__all__ += ["freeze", "replay"]
