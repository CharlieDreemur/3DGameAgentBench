"""Evidence contract for agentic acquisition.

The agent chooses actions; the host captures every artifact and this module decides whether the
captured trace is complete enough to judge. An agent never supplies evidence and never scores.
Nothing here calls a model or a browser: it is the gate that keeps an adaptive run honest.

Wiring point (not enabled yet): a visual atom is handed to the acquisition agent as
`goal_for_atom`, the host appends to `Trace`, and `validate_trace` decides whether the frozen
trace may go to the judge. A trace that fails the contract becomes UNKNOWN with a reason,
never a FAIL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Verdict = Literal["complete", "missing_evidence"]

DEFAULT_REQUIRED_FRAMES = ("before_action", "after_action")
DEFAULT_REQUIRED_STATES = ("before_action", "after_action")


@dataclass(frozen=True)
class EvidenceContract:
    """What a judge needs before it may decide anything about one atom."""

    atom_id: str
    property: str
    observable: str
    required_frames: tuple[str, ...] = DEFAULT_REQUIRED_FRAMES
    required_states: tuple[str, ...] = DEFAULT_REQUIRED_STATES
    requires_source_quote: bool = False
    requires_image: bool = True
    requires_state: bool = True
    max_actions: int = 60

    def missing(self, trace: "Trace") -> list[str]:
        absent = []
        for name in self.required_frames:
            if not any(frame.label == name for frame in trace.frames):
                absent.append(f"frame:{name}")
        for name in self.required_states:
            if not any(state.label == name for state in trace.states):
                absent.append(f"state:{name}")
        if self.requires_source_quote and not trace.source_quotes:
            absent.append("source_quote")
        if len(trace.actions) > self.max_actions:
            absent.append(f"actions>{self.max_actions}")
        return absent


@dataclass
class Frame:
    label: str
    captured_ms: int
    path: str


@dataclass
class StateSample:
    label: str
    captured_ms: int
    value: dict


@dataclass
class Trace:
    """Only the host appends here; the agent may not write frames, states or quotes."""

    actions: list[dict] = field(default_factory=list)
    frames: list[Frame] = field(default_factory=list)
    states: list[StateSample] = field(default_factory=list)
    source_quotes: list[str] = field(default_factory=list)

    def record_action(self, action: dict, at_ms: int) -> None:
        self.actions.append({**action, "at_ms": at_ms})

    def record_frame(self, label: str, path: str, at_ms: int) -> None:
        self.frames.append(Frame(label=label, captured_ms=at_ms, path=path))

    def record_state(self, label: str, value: dict, at_ms: int) -> None:
        self.states.append(StateSample(label=label, captured_ms=at_ms, value=value))

    def cite_source(self, quote: str) -> None:
        self.source_quotes.append(quote)


def goal_for_atom(contract: EvidenceContract) -> dict:
    """The agent's whole instruction for one atom: the goal and the evidence it must leave behind."""
    return {
        "goal": {
            "property": contract.property,
            "observable": contract.observable,
        },
        "evidence_required": {
            "frames": list(contract.required_frames),
            "states": list(contract.required_states),
            "source_quote": contract.requires_source_quote,
        },
        "limits": {"max_actions": contract.max_actions},
        "rules": [
            "You may act in the game; you may not write evidence, verdicts or state values.",
            "Every frame and state sample is captured and timestamped by the host.",
            "Stop when the goal state is observable, or report that it is unreachable.",
        ],
    }


def validate_trace(contract: EvidenceContract, trace: Trace) -> dict:
    """Return the gate result; an incomplete trace is UNKNOWN with a precise reason."""
    absent = contract.missing(trace)
    if absent:
        return {"verdict": "missing_evidence", "atom_id": contract.atom_id,
                "missing": absent, "usable_for_judgment": False}
    order = [frame.captured_ms for frame in trace.frames]
    if order != sorted(order):
        return {"verdict": "missing_evidence", "atom_id": contract.atom_id,
                "missing": ["frame_order"], "usable_for_judgment": False}
    return {"verdict": "complete", "atom_id": contract.atom_id, "missing": [],
            "usable_for_judgment": True}


def trace_from_attempt(attempt: Path, scene_id: str) -> Trace:
    """Rebuild the host-captured trace of one scene from the attempt directory.

    The executor archives one runtime record per scene. Each `events` row carries the state it
    observed and the screenshot it took at `t_ms`; `_original`/`_prepared` stages are the
    before-action evidence, every later stage is after-action.
    """
    import json

    attempt = Path(attempt)
    trace = Trace()
    runtime = attempt / "runtime.json"
    rows = []
    if runtime.is_file():
        try:
            rows = json.loads(runtime.read_text())
        except ValueError:
            rows = []
    for row in rows if isinstance(rows, list) else []:
        if str(row.get("id")) != scene_id:
            continue
        for event in row.get("events") or []:
            stage = str(event.get("stage") or "")
            label = "before_action" if stage in {"original", "prepared"} else "after_action"
            at_ms = int(event.get("t_ms") or 0)
            state = event.get("state")
            if isinstance(state, dict):
                trace.record_state(label, state, at_ms=at_ms)
            shot = event.get("screenshot")
            if isinstance(shot, str):
                trace.record_frame(label, shot, at_ms=at_ms)
    if not trace.frames:
        shots = sorted((attempt / "screenshots").glob(f"{scene_id}_*.png"))
        for index, shot in enumerate(shots):
            suffix = shot.stem.rsplit("_", 1)[-1]
            label = "before_action" if suffix in {"original", "prepared"} else "after_action"
            trace.record_frame(label, str(shot), at_ms=index)
    return trace


# --- host ledger: the only place an agent's observations can come from -----------------------
#
# This ledger supports reconstruction of traces from existing attempts.
# Its submission checks use caller-supplied hashes and evidence flags.
# For scoring, lean_assertion.agent_loop verifies hashes and full evidence
# routes, audits visual claims and evaluates state predicates on the host.



@dataclass
class LedgerEntry:
    id: str
    kind: Literal["frame", "state"]
    frame: int
    sha256: str
    payload: dict

    def verify(self) -> bool:
        """Does the recorded hash still match the recorded content?

        A frame's hash is over the image BYTES; a state's is over its canonical JSON. Recomputing
        here is what makes a citation checkable after the fact -- the production channel learned
        this the hard way (see the note above): a hash that is merely non-empty proves only that
        somebody wrote a string.
        """
        import hashlib
        import json as _json

        if self.kind == "frame":
            path = (self.payload or {}).get("path")
            if not path:
                return False
            try:
                actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except OSError:
                return False
            return actual == self.sha256
        canonical = _json.dumps(self.payload or {}, sort_keys=True, ensure_ascii=False,
                                separators=(",", ":"))
        return (self.sha256
                and hashlib.sha256(canonical.encode("utf-8")).hexdigest() == self.sha256)


class Ledger:
    """Append-only record of host observations. The agent may cite entries, never write them."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    def record(self, kind: str, payload: dict, *, frame: int, sha256: str = "") -> str:
        entry = LedgerEntry(id=f"e{len(self._entries) + 1}", kind=kind, frame=frame,
                            sha256=sha256, payload=payload)
        self._entries.append(entry)
        return entry.id

    def get(self, entry_id: str) -> LedgerEntry | None:
        return next((entry for entry in self._entries if entry.id == entry_id), None)

    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    def dump(self) -> list[dict]:
        return [entry.__dict__ for entry in self._entries]

    @classmethod
    def load(cls, rows: list[dict]) -> "Ledger":
        ledger = cls()
        for row in rows:
            ledger._entries.append(LedgerEntry(**row))
        return ledger


def validate_submission(contract: EvidenceContract, ledger: Ledger, submission: dict) -> dict:
    """Check an agent's claim against the ledger; the agent's own status is never trusted.

    Returns `ready_for_judgment` with the cited evidence, or `unknown` with a precise reason. A
    verdict (PASS/FAIL) is decided later by the independent judge, never here.
    """
    cites = submission.get("cites")
    if not isinstance(cites, list) or not cites:
        return {"verdict": "unknown", "reason": "no_cites", "atom_id": contract.atom_id}
    resolved = []
    for cite in cites:
        entry = ledger.get(str(cite))
        if entry is None:
            return {"verdict": "unknown", "reason": f"unknown_cite:{cite}",
                    "atom_id": contract.atom_id}
        resolved.append(entry)
    frames = [entry for entry in resolved if entry.kind == "frame"]
    states = [entry for entry in resolved if entry.kind == "state"]
    if contract.requires_image and not frames:
        return {"verdict": "unknown", "reason": "no_frame_cite", "atom_id": contract.atom_id}
    if contract.requires_state and not states:
        return {"verdict": "unknown", "reason": "no_state_cite", "atom_id": contract.atom_id}
    if any(not entry.sha256 for entry in frames):
        return {"verdict": "unknown", "reason": "frame_without_hash", "atom_id": contract.atom_id}
    # A non-empty hash is not evidence; a hash that still matches its content is. Without this,
    # a stale or forged digest passes a check whose whole purpose is to detect exactly that.
    tampered = [entry.id for entry in resolved if entry.sha256 and not entry.verify()]
    if tampered:
        return {"verdict": "unknown", "reason": f"evidence_changed_after_recording:{tampered}",
                "atom_id": contract.atom_id}
    return {"verdict": "ready_for_judgment", "atom_id": contract.atom_id,
            "evidence": [entry.__dict__ for entry in resolved]}


# --- the loop: the agent picks a primitive, the host executes and records -------------------

ALLOWED_PRIMITIVES = ("step", "keys", "click", "screenshot", "read", "submit")


@dataclass
class LoopBudget:
    max_rounds: int = 20
    max_frames: int = 3000


class PrimitiveError(RuntimeError):
    pass


def run_loop(agent, primitives, contract: EvidenceContract, *, budget: LoopBudget | None = None) -> dict:
    """Drive the acquisition loop. `primitives` is the host side; `agent` only returns actions.

    The agent never receives a writable handle: `primitives` returns observations, this function
    records them in the ledger and passes back only ledger ids plus a compact summary.
    """
    budget = budget or LoopBudget()
    ledger = Ledger()
    frames_used = 0
    rounds = 0
    last_submission = None
    while rounds < budget.max_rounds:
        rounds += 1
        action = agent.next_action({"round": rounds, "frames_used": frames_used,
                                    "ledger": [entry.__dict__ for entry in ledger.entries()]})
        if isinstance(action, dict):
            action = _infer_primitive(action)
        if not isinstance(action, dict) or action.get("primitive") not in ALLOWED_PRIMITIVES:
            raise PrimitiveError(f"unsupported primitive: {action!r}")
        name = action["primitive"]
        if name == "submit":
            last_submission = action.get("submission") or {}
            return {"rounds": rounds, "frames_used": frames_used, "ledger": ledger.dump(),
                    "submission": last_submission,
                    "result": validate_submission(contract, ledger, last_submission)}
        if name == "step":
            count = int(action.get("frames") or 0)
            observation = primitives.step(count)
            frames_used += max(count, 0)
            ledger.record("state", observation or {}, frame=frames_used)
        elif name == "keys":
            count = int(action.get("frames") or 0)
            observation = primitives.keys(list(action.get("keys") or []), count)
            frames_used += max(count, 0)
            ledger.record("state", observation or {}, frame=frames_used)
        elif name == "click":
            observation = primitives.click(float(action.get("x") or 0),
                                          float(action.get("y") or 0))
            ledger.record("state", observation or {}, frame=frames_used)
        elif name == "screenshot":
            shot = primitives.screenshot(str(action.get("label") or "shot"))
            digest = str(shot.get("sha256") or "")
            if not digest:
                raise PrimitiveError("screenshot primitive returned no sha256")
            ledger.record("frame", {"path": shot.get("path"), "label": shot.get("label")},
                          frame=frames_used, sha256=digest)
        else:
            observation = primitives.read(list(action.get("fields") or []))
            ledger.record("state", observation or {}, frame=frames_used)
        if frames_used > budget.max_frames:
            return {"rounds": rounds, "frames_used": frames_used, "ledger": ledger.dump(),
                    "submission": None,
                    "result": {"verdict": "unknown", "reason": "frame_budget_exceeded",
                               "atom_id": contract.atom_id}}
    return {"rounds": rounds, "frames_used": frames_used, "ledger": ledger.dump(),
            "submission": last_submission,
            "result": {"verdict": "unknown", "reason": "round_budget_exceeded",
                       "atom_id": contract.atom_id}}


def _infer_primitive(action: dict) -> dict:
    """Models sometimes omit `primitive`; infer it from the payload shape, never from intent."""
    if isinstance(action.get("primitive"), dict):
        return _infer_primitive(action["primitive"])
    if "primitive" in action:
        return action
    if "cites" in action:
        return {"primitive": "submit", "submission": action}
    for key, name in (("submission", "submit"), ("keys", "keys"), ("fields", "read"),
                      ("label", "screenshot")):
        if key in action:
            return {**action, "primitive": name}
    if "x" in action and "y" in action:
        return {**action, "primitive": "click"}
    if "frames" in action:
        return {**action, "primitive": "step"}
    return action


async def run_loop_async(agent, primitives, contract: EvidenceContract, *,
                         budget: LoopBudget | None = None, observe_each_turn: bool = False) -> dict:
    """Async twin of `run_loop` for the Playwright host."""

    budget = budget or LoopBudget()
    ledger = Ledger()
    frames_used = 0
    rounds = 0
    last_submission = None
    while rounds < budget.max_rounds:
        rounds += 1
        if observe_each_turn:
            shot = await _maybe_await(primitives.screenshot(f"turn-{rounds:02d}"))
            digest = str((shot or {}).get("sha256") or "")
            if digest:
                ledger.record("frame", {"path": shot.get("path"), "label": shot.get("label")},
                              frame=frames_used, sha256=digest)
        action = await _maybe_await(agent.next_action(
            {"round": rounds, "frames_used": frames_used,
             "ledger": [entry.__dict__ for entry in ledger.entries()]}))
        if isinstance(action, dict):
            action = _infer_primitive(action)
        if not isinstance(action, dict) or action.get("primitive") not in ALLOWED_PRIMITIVES:
            raise PrimitiveError(f"unsupported primitive: {action!r}")
        name = action["primitive"]
        if name == "submit":
            last_submission = action.get("submission") or {}
            return {"rounds": rounds, "frames_used": frames_used, "ledger": ledger.dump(),
                    "submission": last_submission,
                    "result": validate_submission(contract, ledger, last_submission)}
        if name in {"step", "keys"}:
            count = int(action.get("frames") or 0)
            if name == "step":
                observation = await _maybe_await(primitives.step(count))
            else:
                observation = await _maybe_await(
                    primitives.keys(list(action.get("keys") or []), count))
            frames_used += max(count, 0)
            ledger.record("state", observation or {}, frame=frames_used)
        elif name == "click":
            observation = await _maybe_await(primitives.click(float(action.get("x") or 0),
                                                             float(action.get("y") or 0)))
            ledger.record("state", observation or {}, frame=frames_used)
        elif name == "screenshot":
            shot = await _maybe_await(primitives.screenshot(str(action.get("label") or "shot")))
            digest = str((shot or {}).get("sha256") or "")
            if not digest:
                raise PrimitiveError("screenshot primitive returned no sha256")
            ledger.record("frame", {"path": shot.get("path"), "label": shot.get("label")},
                          frame=frames_used, sha256=digest)
        else:
            observation = await _maybe_await(primitives.read(list(action.get("fields") or [])))
            ledger.record("state", observation or {}, frame=frames_used)
        if frames_used > budget.max_frames:
            return {"rounds": rounds, "frames_used": frames_used, "ledger": ledger.dump(),
                    "submission": None,
                    "result": {"verdict": "unknown", "reason": "frame_budget_exceeded",
                               "atom_id": contract.atom_id}}
    return {"rounds": rounds, "frames_used": frames_used, "ledger": ledger.dump(),
            "submission": last_submission,
            "result": {"verdict": "unknown", "reason": "round_budget_exceeded",
                       "atom_id": contract.atom_id}}


async def _maybe_await(value):
    if hasattr(value, "__await__"):
        return await value
    return value


class PlaywrightPrimitives:
    """The host side of the loop: a real page, real keys, host-captured screenshots."""

    def __init__(self, page, screenshot_dir, *, observe_js: str = "window.__arena_state || {}",
                 frame_ms: int = 16, fields: list[str] | None = None):
        from pathlib import Path
        self.page = page
        self.screenshot_dir = Path(screenshot_dir)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self.observe_js = observe_js
        self.frame_ms = frame_ms
        # One stable view for every primitive: an agent must be able to track the same fields
        # across read/step/keys, otherwise its observations do not compose.
        self.fields = list(fields or [])

    async def _state(self):
        value = await self.page.evaluate(self.observe_js)
        state = value if isinstance(value, dict) else {"value": value}
        if self.fields:
            return {field: state.get(field) for field in self.fields}
        return state

    async def _advance(self, frames: int):
        if frames <= 0:
            return
        from app.services.scene_clock import step_page_clock
        for _ in range(frames):
            try:
                await step_page_clock(self.page)
            except Exception:
                await self.page.wait_for_timeout(self.frame_ms)

    async def step(self, frames: int):
        await self._advance(frames)
        return await self._state()

    @staticmethod
    def normalize_key(key: str) -> str:
        """Accept the names a model naturally writes; Playwright wants its own spellings."""
        named = {"space": " ", "spacebar": " ", "esc": "Escape", "enter": "Enter",
                 "return": "Enter", "up": "ArrowUp", "down": "ArrowDown",
                 "left": "ArrowLeft", "right": "ArrowRight", "shift": "Shift",
                 "ctrl": "Control", "control": "Control", "alt": "Alt", "tab": "Tab"}
        lowered = key.strip().lower()
        if lowered in named:
            return named[lowered]
        return key if len(key) == 1 else key[0].upper() + key[1:]

    async def keys(self, keys: list[str], frames: int):
        pressed = [self.normalize_key(key) for key in keys]
        for key in pressed:
            await self.page.keyboard.down(key)
        try:
            await self._advance(frames)
        finally:
            for key in pressed:
                await self.page.keyboard.up(key)
        return await self._state()

    async def click(self, x: float, y: float):
        await self.page.mouse.click(x, y)
        await self._advance(1)
        return await self._state()

    async def screenshot(self, label: str):
        import hashlib
        raw = await self.page.screenshot()
        digest = hashlib.sha256(raw).hexdigest()
        safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in label)[:60]
        path = self.screenshot_dir / f"{safe}.png"
        path.write_bytes(raw)
        return {"path": str(path), "label": label, "sha256": digest}

    async def read(self, fields: list[str]):
        state = await self._state()
        return {field: state.get(field) for field in fields}


# --- routing: which acquisition channel an atom should use --------------------------------

FIXED_ONLY_KINDS = {"event", "geometry", "video", "audio"}


def route_atom(kinds: set[str]) -> str:
    """Pick the acquisition channel for one atom from its declared evidence kinds.

    image-only atoms go to the agent loop, source-only atoms to source mode, and anything that
    needs timing or geometry binding stays on the fixed plan. A mixed contract keeps the fixed
    plan: a wrong route is worse than a slow one.
    """
    if not kinds:
        return "fixed"
    if kinds <= {"source"}:
        return "source"
    if kinds <= {"image", "state"} and "image" in kinds:
        return "agent"
    if kinds & FIXED_ONLY_KINDS:
        return "fixed"
    return "fixed"


def route_atoms(atoms: list[dict]) -> dict[str, list[str]]:
    """Group atom ids by channel; each atom is {id, kinds}."""
    routes: dict[str, list[str]] = {"agent": [], "source": [], "fixed": []}
    for atom in atoms:
        routes[route_atom(set(atom.get("kinds") or []))].append(atom["id"])
    return routes
