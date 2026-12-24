"""Run a state-feedback controller under the stepped clock.

The controller selects keyboard inputs each frame. The driver reports
observed state and any controller exception for the current round.
"""
from __future__ import annotations

# Runs the controller under the stepped clock, dispatching real KeyboardEvents. Returns reach
# telemetry (max/observed values of every exported numeric field) so the caller can decide
# whether the target state was actually reached.
DRIVER_JS = r"""
([code, maxFrames, stopPhase]) => {
  const control = new Function('S', 'frame', 'mem', 'return (' + code + ')(S, frame, mem);');
  const keyName = c => ({Space: ' ', Enter: 'Enter', Escape: 'Escape', Tab: 'Tab',
    ShiftLeft: 'Shift', ShiftRight: 'Shift', ControlLeft: 'Control',
    ArrowLeft: 'ArrowLeft', ArrowRight: 'ArrowRight', ArrowUp: 'ArrowUp', ArrowDown: 'ArrowDown'}[c]
    || (c.startsWith('Key') ? c.slice(3).toLowerCase() : c.startsWith('Digit') ? c.slice(5) : c));
  const fire = (type, code) => {
    const target = document.body || document;
    const ev = new KeyboardEvent(type, {code, key: keyName(code), bubbles: true, cancelable: true});
    target.dispatchEvent(ev);
  };
  const held = new Set(), mem = {}, peak = {}, everTrue = {}, seen = {};
  const note = S => {
    if (!S || typeof S !== 'object') return;
    for (const k of Object.keys(S)) {
      const v = S[k];
      if (typeof v === 'number' && Number.isFinite(v)) { if (!(k in peak) || v > peak[k]) peak[k] = v; }
      else if (v === true) everTrue[k] = (everTrue[k] || 0) + 1;
      else if (typeof v === 'string' && v.length <= 40) {
        (seen[k] = seen[k] || {}); seen[k][v] = (seen[k][v] || 0) + 1;
      }
    }
  };
  let keyEvents = 0, error = null, end = null;
  for (let f = 0; f < maxFrames; f++) {
    const S = window.__arena_state;
    let want;
    try {
      const r = control(S, f, mem);
      want = new Set(Array.isArray(r) ? r : (r && Array.isArray(r.keys)) ? r.keys : []);
    } catch (e) { error = 'controller: ' + String(e).slice(0, 200); break; }
    for (const k of [...held]) if (!want.has(k)) { held.delete(k); fire('keyup', k); keyEvents++; }
    for (const k of want) if (!held.has(k)) { held.add(k); fire('keydown', k); keyEvents++; }
    window.__step(1);
    if (f % 6 === 0) note(window.__arena_state);
    const s2 = window.__arena_state;
    if (stopPhase && s2 && (String(s2.phase).toLowerCase() === stopPhase
        || s2.gameOver === true || s2.game_over === true)) { end = {frame: f, phase: s2.phase}; break; }
  }
  for (const k of [...held]) fire('keyup', k);
  const topSeen = {};
  for (const k in seen) {
    topSeen[k] = Object.entries(seen[k]).sort((a, b) => b[1] - a[1]).slice(0, 12).map(x => x[0] + '×' + x[1]);
  }
  return {frames: end ? end.frame : maxFrames, ended: end, error, keyEvents, peak, everTrue, seen: topSeen};
}
"""

CONTROLLER_PROMPT = """You write an autoplay controller that drives a browser game to a deep state.

The host steps the game clock one frame at a time, so your controller is called exactly once per
frame and its timing is exact. Return the keys to hold for that frame.

  function control(S, frame, mem) -> ["KeyA"] | [] | ["Enter"]

S is window.__arena_state (read only), frame counts from 0, mem is yours across frames.
Return ["Enter"] on the first frames to start. Held keys not returned this frame are released.
Read only fields that appear in the snapshots below and guard for missing ones: a thrown
exception ends the run. Do not use timers, promises, Date or Math.random; decide synchronously.

Strategy: read the task prompt for the real controls and goal, then write a reactive policy that
avoids the nearest hazard, takes the correct branch, and survives. Going far matters more than
looking clever. Use the state fields that warn you earliest.

Reply with JSON only: {"controller": "<full function control(...) {...} source>",
                       "plan": "two sentences on the strategy"}"""


def controller_prompt(*, task_prompt: str, schema_snapshots: dict, feedback: dict | None = None) -> str:
    """One LLM instruction; `feedback` is the previous round's telemetry so a retry can improve."""
    import json
    parts = [CONTROLLER_PROMPT, "", "=== TASK PROMPT ===", task_prompt,
             "", "=== REAL EXPORTED-STATE SNAPSHOTS ==="]
    for name, snapshot in schema_snapshots.items():
        parts.append(f"{name}: " + json.dumps(snapshot, ensure_ascii=False)[:5000])
    if feedback:
        parts += ["", "=== PREVIOUS CONTROLLER RESULT (it did not go far enough) ===",
                  json.dumps(feedback, ensure_ascii=False)[:3500],
                  "", "Analyse where it stopped (which hazard, which unreached phase) and fix that."]
    parts.append("Now return the controller JSON.")
    return "\n".join(parts)


def best_round(rounds: list[dict]) -> dict | None:
    """Pick the round that got furthest; ties break on survival time."""
    def score(round_):
        result = round_.get("result") or {}
        return (result.get("frames") or 0)

    usable = [r for r in rounds if (r.get("result") or {}).get("error") is None]
    return max(usable, key=score) if usable else (rounds[-1] if rounds else None)


def arrival_report(round_: dict, target_field: str = "distance", target_value: float | None = None) -> dict:
    """Did the controller actually reach the state the atoms need?"""
    result = round_.get("result") or {}
    peak = result.get("peak") or {}
    reached = None
    if target_value is not None:
        reached = bool((peak.get(target_field) or 0) >= target_value)
    return {"frames": result.get("frames"), "seconds_of_play": round((result.get("frames") or 0) / 60, 1),
            "ended": result.get("ended"), "controller_error": result.get("error"),
            "key_events": result.get("keyEvents"), "peak": {target_field: peak.get(target_field)},
            "target": {target_field: target_value}, "reached": reached}


__all__ = ["DRIVER_JS", "CONTROLLER_PROMPT", "controller_prompt", "best_round", "arrival_report"]
