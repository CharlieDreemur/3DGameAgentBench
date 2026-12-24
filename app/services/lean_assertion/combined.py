"""Collect state and screenshots in a single scripted run.

The plan selects screenshot moments. Each capture records its frame index.
A missing screenshot produces a ``capture_failed`` diagnostic.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from app.services.lean_assertion import STEPPED_CLOCK_JS

COMBINED_PLAN_PROMPT = """You write one scripted run that produces BOTH state and screenshot evidence.

The host steps the game clock one frame at a time (exact timing), sends only keyboard input, and
can, at the moments you name, save a screenshot in addition to reading window.__arena_state.

Reply with JSON only:
{"feasible": true,
 "steps": [{"press": "Enter", "hold_frames": 2}, {"wait": 30},
           {"screenshot": "ready_screen", "wait": 2}],
 "trace": {"frames": 600, "every": 6},
 "state_assert_js": "function check(S, trace) { return <boolean>; }",
 "shot_checks": [{"shot": "ready_screen", "check": "<what the screenshot must show>",
                  "present": true}],
 "record": ["field.path"],
 "note": "one sentence"}
or {"feasible": false, "infeasible_reason": "..."}

Rules:
- state_assert_js receives the final state S and the per-frame trace; return true when the
  state-side requirement holds. Omit it if the atom is purely visual.
- The trace only covers the window named by "trace" at the END of the run. If a value you need
  existed EARLIER in the run, put a {"screenshot": ...} or a step there instead of expecting it in
  the trace: a predicate that requires a value the plan never samples is unsatisfiable and will be
  rejected as inconsistent.
- each shot_checks entry is one yes/no question about that screenshot. When "present" is true
  (default), phrase "check" as the requirement as written (yes = requirement holds). When
  "present" is false, phrase "check" positively as the forbidden element/defect to look for
  (e.g. "overlapping HUD text is visible", so yes = defect visible -> FAIL, no = absent -> PASS).
- Name at least one screenshot moment if the atom mentions appearance, text, HUD, model, colour,
  animation or anything a state field cannot show.
- Do not invent thresholds. If the atom is silent, ask only what it names."""

SHOT_VERDICT_PROMPT = """You answer ONE yes/no question about ONE screenshot of a browser game.

Question: {check}

If the screenshot does not show the region or moment the question is about, answer "unknown" and
say what is missing. Do not guess, and do not infer motion or behaviour from a single frame.

Reply with JSON only:
{{"answer": "yes" | "no" | "unknown", "what_is_visible": "one sentence", "missing": "", "confidence": "high" | "medium" | "low"}}"""


ARRIVAL_PROMPT = """You write a short controller that drives the game from load into a target state.

The host steps the clock one frame at a time; your controller is called every frame.

Return one of these shapes:
  ["KeyW"]                       hold exactly these keys for this frame (others are released)
  {"hold": ["k"]}                LATCH k: it stays down every following frame until you unhold it
  {"unhold": ["k"]}              release a latched key
  {"release": true}              release everything latched

Use latching for anything that is press-and-hold. For example, when charging a serve,
returning [] releases unlatched keys and can reset the charge.

Return ["Enter"] in the first frames to start. Your controller must also carry
`state_assert_js`: the condition to check AFTER arriving. A run that arrives but has nothing to
check decides nothing and is rejected before it starts.

Write the code in ONE pass. Do not trace the game frame by frame in your head and do not simulate
what each key does over time. Pick the 2-4 state fields that name the target, write a policy
that moves toward them, and stop. A short controller that runs is worth more than an exhaustively
reasoned one that never gets written.

Reply with JSON only:
{"controller": "function control(S, frame, mem) { ... }",
 "arrive_when": "(S) => <boolean: the state this atom needs>",
 "state_assert_js": "function check(S, trace) { return <boolean: what must hold here>; }",
 "max_frames": 3600,
 "note": "one sentence on how it gets there"}
If the target is not reachable by keyboard within a few minutes of game time, reply
{"feasible": false, "infeasible_reason": "precondition_unreachable: ..."}."""


def arrival_fields_missing(plan: dict, snapshot: dict) -> list:
    """Field names the arrival predicate reads that the artifact never exports."""
    import re as _re
    if not isinstance(plan, dict) or not isinstance(snapshot, dict):
        return []
    expression = plan.get("arrive_when") or ""
    wanted = set(_re.findall(r"S\.([A-Za-z_][A-Za-z0-9_]*)|S\?\." , expression))
    wanted = {w for w in _re.findall(r"S\.([A-Za-z_][A-Za-z0-9_]*)", expression)}
    flat = set()

    def walk(value, prefix=""):
        if isinstance(value, dict):
            for key, child in value.items():
                flat.add(f"{prefix}{key}")
                walk(child, f"{prefix}{key}.")
    walk(snapshot)
    top = {name.split(".")[0] for name in flat}
    return sorted(w for w in wanted if w not in top and w not in flat)


def arrival_usable(plan: dict) -> bool:
    """A controller that exists is usable; "feasible" is optional in the reply."""
    if not isinstance(plan, dict) or plan.get("feasible") is False:
        return False
    return bool(plan.get("controller")) and bool(plan.get("arrive_when"))


def arrival_prompt(atom: dict, task_prompt: str = "", schema_snapshots: dict | None = None) -> str:
    """Build a controller prompt from the artifact’s exported state snapshots."""
    parts = [ARRIVAL_PROMPT, "", "=== ATOM (what the run must reach) ===", json.dumps(atom, ensure_ascii=False)]
    if schema_snapshots:
        parts += ["", "=== REAL EXPORTED-STATE SNAPSHOTS (use only these field names) ==="]
        for name, snapshot in schema_snapshots.items():
            parts.append(f"{name}: " + json.dumps(snapshot, ensure_ascii=False)[:6000])
    if task_prompt:
        parts += ["", "=== TASK PROMPT (excerpt) ===", task_prompt[:5000]]
    return "\n".join(parts)


def combined_prompt(atom: dict, task_prompt: str = "", fields=None) -> str:
    """Use observed state fields in the planning prompt when available."""
    return (COMBINED_PLAN_PROMPT + "\n\n=== ATOM ===\n" + json.dumps(atom, ensure_ascii=False) +
            ("\n\n=== EXPORTED STATE FIELDS (real, from a live visit of this artifact) ===\n" +
             ", ".join(sorted(fields)) +
             "\nUse ONLY these names under S. A name that is not in this list does not exist in "
             "this build's window.__arena_state, and a predicate that reads it decides nothing."
             if fields else "") +
            ("\n\n=== TASK PROMPT (excerpt) ===\n" + task_prompt[:6000] if task_prompt else ""))


def shot_prompt(check: str) -> str:
    from string import Formatter  # noqa: F401 - the template uses doubled braces
    return SHOT_VERDICT_PROMPT.format(check=check)


async def run_combined(*, entry: Path, plan: dict, shot_dir: Path, screenshot_fn=None,
                       arrival: dict | None = None, image_format: str = "jpeg") -> dict:
    """Drive one session, sampling state every N frames and saving the planned screenshots."""
    from playwright.async_api import async_playwright
    from app.config import browser_launch_args
    from app.services.lean_assertion.state_pass import settle, SNAPSHOT_JS, _press, _hold, _serve

    import asyncio
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _managed_browser(pw_ctx):
        _browser = await pw_ctx.chromium.launch(headless=True, args=browser_launch_args())
        try:
            yield _browser
        finally:
            try:
                await asyncio.wait_for(_browser.close(), timeout=10)
            except Exception:  # noqa: BLE001
                pass

    entry = Path(entry).resolve()
    shot_dir.mkdir(parents=True, exist_ok=True)
    server, url = _serve(entry)
    record = {"shots": {}, "trace": [], "final": None, "capture_failed": []}
    try:
        async with async_playwright() as pw, _managed_browser(pw) as browser:
            context = await browser.new_context(viewport={"width": 1280, "height": 720})
            await context.add_init_script(STEPPED_CLOCK_JS)
            page = await context.new_page()
            await page.goto(url, wait_until="load", timeout=30000)
            await settle(page)
            await page.evaluate("window.__step(20)")
            trace_cfg = plan.get("trace") or {}
            every = max(1, int(trace_cfg.get("every", 6)))
            body = SNAPSHOT_JS.strip()
            if body.endswith("()"):
                body = body[:-2]
            # Sampling starts BEFORE the first step so a predicate may legitimately look for the
            # state the run started from. Sampling only the tail is what made a plan and its own
            # assertion mutually unsatisfiable.
            record["trace"].append(await page.evaluate(body))
            if arrival:
                absent = arrival_fields_missing(arrival, await page.evaluate(body))
                if absent:
                    record["arrival"] = {"reached": False, "fields_missing": absent,
                                         "error": "the arrive_when predicate reads field(s) this "
                                                  "artifact does not export: " + ", ".join(absent[:5])}
                    return record
                # Reach the target with the controller before running assertion steps.
                record["arrival"] = await page.evaluate(
                    """([code, arriveExpr, maxFrames]) => {
                         const control = new Function('S','frame','mem','return (' + code + ')(S,frame,mem);');
                         const arrived = new Function('S','return (' + arriveExpr + ')(S);');
                         const keyName = c => ({Space:' ',Enter:'Enter'}[c]
                           || (c.startsWith('Key') ? c.slice(3).toLowerCase() : c));
                         const fire = (t, code) => (document.body || document).dispatchEvent(
                           new KeyboardEvent(t, {code, key: keyName(code), bubbles: true}));
                         // Keys apply for one frame unless latched with hold. release clears all latches.
                         const held = new Set(), latched = new Set(), mem = {}; let error = null, reached = false, used = 0;
                         let stalledSince = null, stallFrames = 0, endPhase = null;
                         const signature = S => { try { return JSON.stringify(S); } catch (e) { return null; } };
                         let last = null;
                         // Track changes in the fields used by the arrival predicate.
                         const lookAt = (() => {
                           const found = String(arriveExpr).match(/S[.][A-Za-z_$][0-9A-Za-z_$]*|S[.][A-Za-z_$]/g) || [];
                           return [...new Set(found.map(x => x.slice(2)))].slice(0, 12);
                         })();
                         const progress = {};
                         let changedFields = 0;
                         for (let f = 0; f < maxFrames; f++) {
                           used = f;
                           const S = window.__arena_state;
                           let want;
                           try { const r = control(S, f, mem);
                                 want = new Set(Array.isArray(r) ? r : (r && r.keys) || []);
                                 if (r && !Array.isArray(r)) {
                                   if (r.release === true) latched.clear();
                                   for (const k of r.hold || []) latched.add(k);
                                   for (const k of r.unhold || []) latched.delete(k);
                                 } }
                           catch (e) { error = String(e).slice(0, 200); break; }
                           for (const k of [...held]) if (!want.has(k) && !latched.has(k)) { held.delete(k); fire('keyup', k); }
                           for (const k of new Set([...want, ...latched])) if (!held.has(k)) { held.add(k); fire('keydown', k); }
                           window.__step(1);
                           try { if (arrived(window.__arena_state)) { reached = true;
                                   for (const k of held) fire('keyup', k); break; } } catch (e) {}
                           // Stop on terminal phases or a persistent stall.
                           const now = window.__arena_state;
                           endPhase = (now && typeof now.phase === 'string') ? String(now.phase).toLowerCase() : null;
                           if (endPhase && (endPhase === 'blocked' || endPhase === 'gameover'
                                            || endPhase === 'game_over' || endPhase === 'failed')) break;
                           const sig = signature(now);
                           if (sig !== null && sig === last) { stallFrames++; }
                           else { stallFrames = 0; last = sig; }
                           // Did any field the plan itself names move since the first frame?
                           if (now) {
                             for (const k of lookAt) {
                               const v = signature(now[k]);
                               if (!(k in progress)) { progress[k] = v; }
                               else if (progress[k] !== v) { progress[k] = v; changedFields++; }
                             }
                           }
                           // 900 unchanged frames at 60 fps is 15 s of game time with no change in
                           // ANY exported field: nothing the controller does is taking effect.
                           if (stallFrames >= 900) break;
                         }
                         for (const k of held) fire('keyup', k);
                         return {reached, error, frames_used: used, end_phase: endPhase,
                                 stalled_frames: stallFrames,
                                 watched_fields: lookAt, watched_field_changes: changedFields};
                       }""",
                    [arrival["controller"], arrival["arrive_when"], int(arrival.get("max_frames", 3600))])
                record["trace"].append(await page.evaluate(body))
                if not record["arrival"]["reached"]:
                    return record
            for index, step in enumerate(plan.get("steps") or []):
                if "screenshot" in step:
                    label = str(step["screenshot"])
                    path = shot_dir / f"{index:02d}-{label}.{image_format}"
                    try:
                        # The production worker accepts images only as PNG, so a caller that will
                        # send these to the judge must ask for PNG here. JPEG is the default
                        # because it is much smaller and the visual verdict does not need lossless.
                        if image_format == "png":
                            path = path.with_suffix(".png")
                            await page.screenshot(path=str(path), type="png")
                        else:
                            await page.screenshot(path=str(path), type="jpeg", quality=72)
                        record["shots"][label] = str(path)
                    except Exception as error:  # noqa: BLE001 - record, never substitute
                        record["capture_failed"].append({"label": label, "error": str(error)[:200]})
                    await page.evaluate(f"window.__step({int(step.get('wait', 2))})")
                elif "wait" in step:
                    await page.evaluate(f"window.__step({int(step['wait'])})")
                elif "press" in step:
                    await _press(page, step["press"], int(step.get("hold_frames", 2)))
                elif "hold" in step:
                    await _hold(page, list(step["hold"]), int(step.get("hold_frames", 30)))
                record["trace"].append(await page.evaluate(body))
            if trace_cfg.get("frames"):
                record["trace"].extend(await page.evaluate(
                    """([n, every]) => { const snap = %s; const out = [];
                         for (let i = 0; i < n; i += every) { window.__step(every); out.push(snap()); }
                         return out; }""" % body,
                    [int(trace_cfg["frames"]), every]))
            record["final"] = await page.evaluate(SNAPSHOT_JS)
    finally:
        try:
            await asyncio.wait_for(asyncio.to_thread(server.shutdown), timeout=5)
        except Exception:  # noqa: BLE001
            pass
        server.server_close()
    return record


def _literals_in(expression: str) -> set:
    """String literals compared against in the predicate, e.g. 'running', 'ready'."""
    import re as _re
    return set(_re.findall(r"['\"]([A-Za-z_][A-Za-z0-9_]{1,40})['\"]", expression or ""))


def _observed_values(record: dict) -> set:
    """Every string value that actually appears in the final state or the trace."""
    seen = set()

    def walk(value):
        if isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                walk(child)
        elif isinstance(value, str):
            seen.add(value)

    walk(record.get("final"))
    for sample in record.get("trace") or []:
        walk(sample)
    return seen


def _vacuity(plan: dict, record: dict) -> str | None:
    """Detect a predicate that demands evidence the plan never captured.

    A plausible-looking assertion can be unsatisfiable by construction -- e.g. it requires the
    trace to contain phase 'ready' while the plan only starts tracing after the press that leaves
    'ready'. That is a defect in the generated plan, not a game failure, so it must not become
    FAIL. We only flag literals that appear in NO sample anywhere, which keeps real failures
    (where the value exists but differs) decidable.
    """
    expression = plan.get("state_assert_js") or ""
    if not expression or not (record.get("trace") or record.get("final")):
        return None
    observed = _observed_values(record)
    missing = sorted(lit for lit in _literals_in(expression) if lit not in observed)
    if missing:
        return ("the predicate requires value(s) " + ", ".join(missing[:4]) +
                " that never appear in any sampled state or trace frame; the plan captures a "
                "different window than the predicate inspects")
    return None


def verdict_from_shots(plan: dict, record: dict, answers: dict) -> dict:
    """Combine state predicate and per-screenshot answers into one decision.

    Every requested shot must have an answer; any "unknown" answer makes the whole atom UNKNOWN,
    because a missing visual fact cannot be papered over by the ones that were visible.
    """
    from app.services.lean_assertion.repeated import _run_predicate
    from app.services.lean_assertion.visual import verdict_from_answer

    state_value = None
    if plan.get("state_assert_js"):
        vacuous = _vacuity(plan, record)
        if vacuous:
            return {"status": "UNKNOWN", "unknown_reason": "assertion_inconsistent_with_plan",
                    "reasoning": vacuous}
        if not isinstance(record.get("final"), dict) or not record["final"]:
            return {"status": "UNKNOWN", "unknown_reason": "state_field_missing",
                    "reasoning": "no readable exported state for the state half of this atom"}
        result = _run_predicate(plan["state_assert_js"], record["final"], record.get("trace") or [])
        if not result.get("ok"):
            return {"status": "UNKNOWN", "unknown_reason": "assertion_error",
                    "reasoning": str(result.get("err"))[:200]}
        state_value = result["value"]

    shot_values = []
    for spec in plan.get("shot_checks") or []:
        label = spec.get("shot")
        answer = answers.get(label)
        if answer is None:
            return {"status": "UNKNOWN", "unknown_reason": "capture_failed",
                    "reasoning": f"no answer for screenshot {label!r}"}
        verdict = verdict_from_answer(answer, atom_says_present=spec.get("present", True))
        if verdict["status"] == "UNKNOWN":
            return {"status": "UNKNOWN", "unknown_reason": verdict["unknown_reason"],
                    "reasoning": f"screenshot {label!r}: " + verdict["reasoning"]}
        shot_values.append((label, verdict["status"], verdict["reasoning"]))

    failed = [s for s in shot_values if s[1] == "FAIL"]
    if failed:
        return {"status": "FAIL", "reasoning": failed[0][2], "shots": shot_values,
                "state_half": state_value}
    if state_value is False:
        return {"status": "FAIL", "reasoning": "state predicate returned false", "shots": shot_values,
                "state_half": state_value}
    if state_value is None and not shot_values:
        return {"status": "UNKNOWN", "unknown_reason": "unclear",
                "reasoning": "the plan asserts neither a state fact nor a screenshot fact"}
    return {"status": "PASS",
            "reasoning": "state half and screenshot half both hold" if state_value is not None
                         else "all screenshot checks hold",
            "shots": shot_values, "state_half": state_value}


def diagnostic_for(atom: dict, outcome: dict, record: dict | None = None) -> dict:
    from app.services.lean_assertion.agent_loop import route_index_for
    status = outcome["status"]
    return {
        "evidence_route": (route_index_for(atom, {"read", "screenshot"})
                           if status in ("PASS", "FAIL") else None),
        "id": f"{atom.get('atom_id')}/combined",
        "scenario_id": "combined_state_screenshot",
        "criterion_id": atom.get("parent_id"),
        "atom_id": atom.get("atom_id"),
        "case_id": "combined",
        "case_text": atom.get("check"),
        "status": status,
        "reasoning": outcome.get("reasoning", ""),
        "judgment_completed": status in ("PASS", "FAIL"),
        "unknown_reason": outcome.get("unknown_reason"),
        "evidence_refs": ([{"scenario_id": "combined_state_screenshot", "kind": "state",
                            "record": "combined-log", "screenshots": list((record or {}).get("shots", {}))}]
                          if status in ("PASS", "FAIL") else []),
        "combined": {k: v for k, v in outcome.items() if k != "reasoning"},
    }


__all__ = ["combined_prompt", "shot_prompt", "run_combined", "verdict_from_shots", "diagnostic_for"]
