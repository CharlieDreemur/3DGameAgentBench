"""Execute a lean state-assertion pass for one artifact and return atomic diagnostics.

This is a *parallel* route, not a step inside the plan/build/audit/judge loop:

    atoms --(one LLM call: keyboard script + assertion)--> host executes under the stepped clock
          --> diagnostics in the same shape aggregate_atomic produces

The caller merges by ``atom_id``: atoms this pass decided are removed from the general
pipeline's workload, and the rest keep their existing route. Nothing here writes game state,
takes screenshots or reads source, so its evidence claim is narrow and falsifiable: either the
exported state satisfies the atom's own predicate after the scripted input, or it does not.

Anything that needs another channel is reported ``not_planned`` with the channel it needs, so
the caller can route it instead of buying an UNKNOWN.
"""
from __future__ import annotations

import functools
import json
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from app.services.lean_assertion import (EVAL_EXPR_JS, INFEASIBLE_ROUTES, STEPPED_CLOCK_JS,
                                         classify_result, infeasible_route, plan_prompt)

# Bounds on what one plan may ask the browser to do. A plan is untrusted code and its
# frame counts are unbounded; these are generous next to a real reachability script
# (60 s at 60 fps = 3,600 frames) and are reported when they bite.
STEP_FRAME_BUDGET = 9000
STEP_SAMPLE_BUDGET = 240


SNAPSHOT_JS = r"""
(() => {
  const clip = (v, d) => {
    if (v === null) return null; const t = typeof v;
    if (t === 'string') return v.slice(0, 80);
    if (t === 'number') return Number.isFinite(v) ? Math.round(v * 1e6) / 1e6 : String(v);
    if (t === 'boolean') return v;
    if (t !== 'object') return undefined;
    if (d >= 5) return Array.isArray(v) ? 'array(' + v.length + ')' : 'object(' + Object.keys(v).length + ')';
    if (Array.isArray(v)) return v.slice(0, 4).map(x => clip(x, d + 1));
    const o = {};
    for (const k of Object.keys(v).slice(0, 80)) {
      try { const c = clip(v[k], d + 1); if (c !== undefined) o[k] = c; } catch (e) { o[k] = 'getter-threw'; }
    }
    return o;
  };
  try { return clip(window.__arena_state, 0); } catch (e) { return {__error: String(e)}; }
})()
"""

# Project trace samples to the top-level fields read by the plan, retaining clip semantics.
PROJECTED_SNAPSHOT_JS = r"""
((fields) => {
  const clip = (v, d) => {
    if (v === null) return null; const t = typeof v;
    if (t === 'string') return v.slice(0, 80);
    if (t === 'number') return Number.isFinite(v) ? Math.round(v * 1e6) / 1e6 : String(v);
    if (t === 'boolean') return v;
    if (t !== 'object') return undefined;
    if (d >= 5) return Array.isArray(v) ? 'array(' + v.length + ')' : 'object(' + Object.keys(v).length + ')';
    if (Array.isArray(v)) return v.slice(0, 4).map(x => clip(x, d + 1));
    const o = {};
    for (const k of Object.keys(v).slice(0, 80)) {
      try { const c = clip(v[k], d + 1); if (c !== undefined) o[k] = c; } catch (e) { o[k] = 'getter-threw'; }
    }
    return o;
  };
  let s; try { s = window.__arena_state; } catch (e) { return {__error: String(e)}; }
  if (!s || typeof s !== 'object') return null;
  const o = {};
  for (const k of fields) {
    if (!Object.prototype.hasOwnProperty.call(s, k)) continue;
    try { const c = clip(s[k], 1); if (c !== undefined) o[k] = c; } catch (e) { o[k] = 'getter-threw'; }
  }
  return o;
})
"""

# A predicate that reaches the state any way other than `S.field` / `S['field']` cannot be
# projected: its field set is unknown at snapshot time. Those keep the full snapshot.
_DYNAMIC_STATE_ACCESS = re.compile(
    r"\bS\s*\[\s*(?!['\"])"                       # S[expr]
    r"|Object\.(?:keys|values|entries|assign|fromEntries)\s*\(\s*S\b"
    r"|for\s*\(\s*(?:const|let|var)\s+\w+\s+in\s+S\b"
    r"|JSON\.stringify\s*\(\s*S\b"
    r"|\{\s*[\w$\s,]+\}\s*=\s*S\b"                # destructuring
    r"|[\w$.]+\s*\(\s*S\s*[,)]"                   # S passed into a helper
    r"|[,]\s*S\s*[,)]")
_STATE_FIELD = re.compile(r"\bS\s*\.\s*([A-Za-z_$][\w$]*)")
_STATE_INDEX = re.compile(r"\bS\s*\[\s*['\"]([A-Za-z_$][\w$]*)['\"]\s*\]")


def projected_fields(plan: dict) -> list[str] | None:
    """The top-level state fields this plan's predicates read, or None to keep the full snapshot.

    None is returned whenever the field set cannot be established statically: an unprojectable
    snapshot is slower, but a wrongly projected one makes a predicate read ``undefined`` and
    could turn a real PASS into FAIL. Speed never wins that trade.
    """
    expressions = [plan.get("assert_js"), plan.get("precondition_js"), plan.get("arrive_when")]
    expressions += [step.get("assert_trace_js") for step in plan.get("steps") or []
                    if isinstance(step, dict)]
    text = "\n".join(str(expr) for expr in expressions if expr)
    if not text.strip():
        return None
    if _DYNAMIC_STATE_ACCESS.search(text):
        return None
    names = set(_STATE_FIELD.findall(text)) | set(_STATE_INDEX.findall(text))
    # A plan may also declare what it records; union it in rather than trusting one source.
    for path in plan.get("record") or []:
        head = str(path).split(".", 1)[0].split("[", 1)[0].strip()
        if head and re.fullmatch(r"[A-Za-z_$][\w$]*", head):
            names.add(head)
    return sorted(names) or None


class _Handler(SimpleHTTPRequestHandler):
    """Same asset-fallback rule as the scene harness."""

    def __init__(self, *args, entry_directory=None, **kwargs):
        self.entry_directory = Path(entry_directory).resolve() if entry_directory else None
        super().__init__(*args, **kwargs)

    def translate_path(self, path):
        original = super().translate_path(path)
        requested = unquote(urlsplit(path).path)
        if self.entry_directory and requested.startswith("/assets/") and not Path(original).exists():
            assets = (self.entry_directory / "assets").resolve()
            bundled = (self.entry_directory / requested.lstrip("/")).resolve()
            if bundled.is_relative_to(assets) and bundled.is_file():
                return str(bundled)
        return original

    def log_message(self, *args):
        pass


def _serve(entry: Path):
    entry = entry.resolve()
    root = entry.parents[2] if len(entry.parents) > 2 else entry.parent
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
        _Handler, directory=str(root), entry_directory=str(entry.parent)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/{entry.relative_to(root).as_posix()}"
    return server, url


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


def normalise_key(raw) -> str:
    """Map the many ways a key gets written onto the one spelling Playwright accepts."""
    # A bare space IS the spacebar: stripping it would turn a legitimate key into nothing.
    text = " " if str(raw) == " " else str(raw).strip()
    if not text:
        return text
    low = text.lower().replace("-", "").replace("_", "").replace(" ", "")
    if low in _KEY_ALIASES:
        return _KEY_ALIASES[low]
    if len(text) == 1:
        return text
    if low.startswith("key") and len(text) == 4:
        return text[3].lower()
    if low.startswith("digit") and len(text) == 6:
        return text[5]
    return text


def expand_keys(raw) -> list[str]:
    """Expand a key or '+'-joined chord (e.g. 'W+Shift+D') into Playwright-valid key names."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            out.extend(expand_keys(item))
        return out
    text = str(raw)
    if text == " ":
        return [" "]
    stripped = text.strip()
    if not stripped:
        return []
    if "+" in stripped and len(stripped) > 1:
        parts = [p for p in stripped.split("+") if p.strip()]
        if len(parts) > 1:
            return [k for k in (normalise_key(p) for p in parts) if k]
    norm = normalise_key(stripped)
    return [norm] if norm else []


async def _press(page, key, hold_frames):
    keys = expand_keys(key)
    for k in keys:
        await page.keyboard.down(k)
    await page.evaluate(f"window.__step({int(hold_frames)})")
    for k in reversed(keys):
        await page.keyboard.up(k)


async def _hold(page, keys, frames):
    expanded = expand_keys(keys)
    for key in expanded:
        await page.keyboard.down(key)
    await page.evaluate(f"window.__step({int(frames)})")
    for key in reversed(expanded):
        await page.keyboard.up(key)


async def _eval(page, expression, arg_name=None, arg=None):
    return await page.evaluate(EVAL_EXPR_JS, [expression, arg_name, arg])


async def settle(page, timeout_ms=2500, fallback_ms=700):
    """Wait until the artifact has exported its state without stalling on a frozen stepped clock.

    Under STEPPED_CLOCK_JS, ``setTimeout`` and ``requestAnimationFrame`` are frozen until
    ``window.__step(...)`` is invoked. A bare ``wait_for_function(..., timeout=2500)`` therefore
    stalled for 2.5s + 0.7s on every game that initializes ``window.__arena_state`` inside rAF or
    a boot timer. Instead, check immediately and advance a few stepped frames so boot hooks run
    in ~20 ms while still keeping a bounded fallback for async script loads.
    """
    check_expr = "() => Boolean(window.__arena_state && typeof window.__arena_state === 'object')"
    try:
        if await page.evaluate(check_expr):
            return "exported_state"
    except Exception:  # noqa: BLE001
        pass
    # Advance stepped frames in small increments so rAF/setTimeout initializers fire promptly.
    for _ in range(5):
        try:
            await page.evaluate("() => { if (typeof window.__step === 'function') window.__step(4); }")
            if await page.evaluate(check_expr):
                return "exported_state"
        except Exception:  # noqa: BLE001
            break
    try:
        await page.wait_for_function(
            "() => window.__arena_state && typeof window.__arena_state === 'object'",
            timeout=timeout_ms, polling=25)
        return "exported_state"
    except Exception:  # noqa: BLE001 - any failure falls back to bounded settle
        await page.wait_for_timeout(fallback_ms)
        return "fixed_sleep"


async def _run_plan(page, url, plan) -> dict:
    """Execute one assertion plan in a fresh page; returns a raw verdict record."""
    record = {"atom_id": plan.get("atom_id"), "trace": None, "error": None,
              # What a false assertion means. Only the planner knows whether it wrote "the world
              # must stay still" or "a later state must be reached", and the two must not be
              # scored the same way. Missing means "final_state" (the historical reading).
              "_assertion_kind": (plan.get("assertion_kind") or "final_state")}
    await page.goto(url, wait_until="load", timeout=30000)
    record["settle"] = await settle(page)
    await page.evaluate("window.__step(20)")
    # The precondition names the state the ATOM's action starts from, which is usually after the
    # game has been started. Evaluate it in two places and accept either:
    #   (a) before any step  -- for atoms whose precondition really is the ready screen;
    #   (b) right after the leading start press(es) -- for atoms that need a running game.
    # Record whether the assertion already holds before any input.
    # A true baseline alone cannot establish that an action caused a change.
    baseline_assert = await _eval(page, plan.get("assert_js") or "undefined")
    record["vacuity"] = {"assert_true_at_start": baseline_assert.get("v") is True,
                         "ok": baseline_assert.get("ok")}
    precondition = await _eval(page, plan.get("precondition_js") or "true")
    if precondition.get("ok") and precondition.get("v") is not True:
        start_keys = {"Enter", "NumpadEnter", "Space"}
        consumed = 0
        for step in plan.get("steps") or []:
            key = step.get("press") if isinstance(step, dict) else None
            if key in start_keys:
                consumed += 1
                await _press(page, key, int(step.get("hold_frames", 2)))
                await page.evaluate("window.__step(2)")
            elif "wait" in step and consumed:
                consumed += 1
                await page.evaluate(f"window.__step({int(step['wait'])})")
            else:
                break
        if consumed:
            retry = await _eval(page, plan.get("precondition_js") or "true")
            if retry.get("ok") and retry.get("v") is True:
                precondition = {**retry, "evaluated_after_start": consumed}
                record["steps_already_run"] = consumed
    record["precondition"] = {"ok": precondition.get("ok"), "value": precondition.get("v"),
                              "err": precondition.get("err")}
    if not precondition.get("ok"):
        record["verdict"] = "PRECONDITION_ERROR"
        record["error"] = precondition.get("err")
        record["final_state"] = await page.evaluate(SNAPSHOT_JS)
        return record
    if precondition.get("v") is not True:
        record["verdict"] = "PRECONDITION_UNMET"
        record["final_state"] = await page.evaluate(SNAPSHOT_JS)
        return record
    trace_error = None
    already = int(record.get("steps_already_run") or 0)
    # Bound the plan's frame and sample counts and record each truncation.
    budget = {"max_frames": STEP_FRAME_BUDGET, "max_samples": STEP_SAMPLE_BUDGET,
              "frames": 0, "truncated": []}
    # A trace is the only step that samples hundreds of times, so it is the only one projected.
    # A trace predicate that cannot be projected statically keeps the full snapshot: reading a
    # field the projection dropped would see `undefined` and could turn a real PASS into FAIL.
    projection = projected_fields(plan)
    if projection is not None:
        record["trace_projection"] = projection

    def remaining():
        return max(0, budget["max_frames"] - budget["frames"])

    def take(asked, what):
        """The frames this step may actually run, recording what was cut."""
        ran = min(int(asked), remaining())
        budget["frames"] += ran
        if ran < int(asked):
            budget["truncated"].append({"step": what, "asked": int(asked), "ran": ran,
                                        "reason": f"the plan's total stepped frames would exceed "
                                                  f"{budget['max_frames']}"})
        return ran

    for step in (plan.get("steps") or [])[already:]:
        if "wait" in step:
            # Charge waits against the shared frame budget.
            await page.evaluate(f"window.__step({take(step['wait'], 'wait')})")
        elif "press" in step:
            await _press(page, step["press"], int(step.get("hold_frames", 2)))
            take(step.get("hold_frames") or 0, "press")
        elif "hold" in step:
            await _hold(page, list(step["hold"]), int(step.get("hold_frames", 30)))
            take(step.get("hold_frames") or 0, "hold")
        elif "trace" in step:
            frames_n = take(step["trace"], "trace")
            every = max(1, int(step.get("every", 1)))
            # Increasing the sampling interval changes per-frame deltas.
            # Preserve the interval for stillness and invariance predicates.
            raised_for_budget = -(-frames_n // budget["max_samples"])
            if raised_for_budget > every and plan.get("assertion_kind") in ("stillness", "invariance"):
                # Refuse to decimate a predicate whose meaning is "nothing moved": halving the
                # sampling rate there can invert a true PASS into a false FAIL, which is worse than
                # a slower run. The trace is shortened instead, and that is reported.
                keep = max(1, min(frames_n, budget["max_samples"] * every))
                budget["truncated"].append(
                    {"step": "trace", "asked": frames_n, "ran": keep,
                     "reason": "sampling more coarsely would falsify a stillness/invariance "
                               "predicate; the window was shortened instead"})
                frames_n = keep
                raised_for_budget = every
            every = max(every, raised_for_budget)
            if projection is None:
                # SNAPSHOT_JS is an already-invoked arrow, so embedding it directly would store
                # the snapshot VALUE and calling it would throw "snap is not a function".
                snapshot_body = SNAPSHOT_JS.strip()
                if snapshot_body.endswith("()"):
                    snapshot_body = snapshot_body[:-2]
                frames = await page.evaluate(
                    """([n, every]) => { const snap = %s; const out = [];
                         for (let i = 0; i < n; i += every) {
                           window.__step(every);
                           out.push({t: window.__det ? window.__det.virt : i, S: snap()});
                         } return out; }""" % snapshot_body,
                    [frames_n, every])
            else:
                frames = await page.evaluate(
                    """([n, every, fields]) => { const snap = %s; const out = [];
                         for (let i = 0; i < n; i += every) {
                           window.__step(every);
                           out.push({t: window.__det ? window.__det.virt : i, S: snap(fields)});
                         } return out; }""" % PROJECTED_SNAPSHOT_JS.strip(),
                    [frames_n, every, projection])
            if step.get("assert_trace_js"):
                result = await _eval(page, step["assert_trace_js"], "frames", frames)
                record["trace"] = {"ok": result.get("ok"), "value": result.get("v"),
                                   "err": result.get("err"), "samples": len(frames)}
                record["_trace_expression"] = step.get("assert_trace_js")
                record["_trace_frames"] = frames[-3:]
                if not result.get("ok"):
                    trace_error = result.get("err")
    if budget["truncated"]:
        # Published, never silent: a truncated plan measures less than it asked for, and a
        # reader deciding whether FAIL means anything needs to know which window actually ran.
        record["budget_truncated"] = budget["truncated"]
    if trace_error:
        record["verdict"] = "ASSERT_ERROR"
        record["error"] = trace_error
    elif record["trace"] is not None:
        if not record["trace"]["ok"]:
            record["verdict"] = "ASSERT_ERROR"
            record["error"] = record["trace"]["err"]
        elif not record["trace"].get("samples"):
            # JavaScript every() returns true on an empty trace, which supplies no evidence.
            record["verdict"] = "NO_SAMPLES"
            record["error"] = ("the trace collected no samples (the frame budget was already "
                               "spent), so the predicate was evaluated against an empty window")
        elif record["trace"]["value"]:
            record["verdict"] = "PASS"
        elif record.get("_assertion_kind") in ("stillness", "invariance"):
            # A still/invariant property holds from the start and degrades; false after the run
            # means the world moved or the quantity drifted -- a real violation.
            record["verdict"] = "FAIL"
        else:
            # Failure to reach a target leaves the game's behavior at that target unobserved.
            record["verdict"] = "TARGET_NOT_REACHED"
            record["error"] = ("the assertion names a later state that this scripted run never "
                               "reached; that is not a game failure")
    else:
        assertion = await _eval(page, plan.get("assert_js") or "undefined")
        record["assert"] = {"ok": assertion.get("ok"), "value": assertion.get("v"),
                            "err": assertion.get("err")}
        # eval_expr.js reports the value as "v"; using the wrong key here silently raised KeyError
        # and every atom landed as runtime_error.
        if not assertion.get("ok"):
            record["verdict"] = "ASSERT_ERROR"
            record["error"] = assertion.get("err")
        elif assertion.get("v"):
            vacuous = (record.get("vacuity") or {}).get("assert_true_at_start")
            if vacuous and (record.get("_assertion_kind") or "final_state") != "stillness":
                # The predicate held before the plan did anything, so this PASS does not show the
                # atom's action produced the required state. Report the fact; a human or a second
                # channel must decide whether the requirement is genuinely satisfied.
                record["verdict"] = "PASS_VACUOUS"
                record["error"] = ("the assertion was already true on a fresh page, before any "
                                   "plan step; a PASS from it does not demonstrate the requirement")
            else:
                record["verdict"] = "PASS"
        elif record.get("_assertion_kind") == "reachability":
            record["verdict"] = "TARGET_NOT_REACHED"
            record["error"] = ("the assertion names a later state that this scripted run never "
                               "reached; that is not a game failure")
        else:
            record["verdict"] = "FAIL"
    record["final_state"] = await page.evaluate(SNAPSHOT_JS)
    return record


def ensure_start_step(plan: dict) -> dict:
    """Add a missing start press when a precondition requires a running game."""
    steps = plan.get("steps")
    if not isinstance(steps, list):
        return plan
    precondition = plan.get("precondition_js") or ""
    running = ("battle" in precondition or "running" in precondition or "playing" in precondition
               or "phase === " in precondition and "ready" not in precondition)
    start_keys = {"Enter", "NumpadEnter", "Space"}
    pressed = {step.get("press") for step in steps if isinstance(step, dict)}
    if running and not (pressed & start_keys):
        plan = dict(plan)
        plan["steps"] = [{"press": "Enter", "hold_frames": 2}] + steps
        plan["auto_start_added"] = True
    return plan



# Spatial extent includes object size and cannot measure drift between frames.
_SPATIAL_UNDER_TEMPORAL = re.compile(
    r"\(?\s*(mx\s*-\s*mn|max\s*-\s*min|spread)\s*\)?\s*<\s*(1e-\d|[0-9.]+)")
_GEOM_BOUNDS = re.compile(r"(mx|mn|min|max)\s*=\s*Math\.(min|max)\([^)]*\bp\.[xyz]")


def _geometry_vs_tolerance(expression: str) -> str | None:
    """Detect a stillness predicate that measures spatial extent instead of change over time."""
    if not expression or not _SPATIAL_UNDER_TEMPORAL.search(expression):
        return None
    if not _GEOM_BOUNDS.search(expression):
        return None
    return ("this predicate compares a spatial extent (max-min over all coordinates) against a "
            "tolerance, which includes the object's own size and can never hold; a stillness "
            "requirement must compare each sample against the previous one")


def _self_consistency(trace_expression: str, frames: list, *, assertion_kind: str = "final_state") -> str | None:
    """Check stillness and invariance predicates against a constant reference trace.

    A predicate that rejects this positive control cannot support a failure.
    Reachability predicates may legitimately be false on the initial state.
    """
    if not trace_expression or not frames:
        return None
    if assertion_kind not in ("stillness", "invariance"):
        # Only a property that must hold from the start can be checked against a frozen sample.
        if assertion_kind == "reachability":
            return None
    import json as _json
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        return None
    # A reference sample: every frame identical to the last real one. Nothing moves, nothing
    # changes -- the weakest possible input. If the predicate returns false here too, it cannot be
    # telling "still" from "moving"; if it returns true, it at least admits a still world, and a
    # real FAIL then means "the world moved".
    snap = frames[-1].get("S") if isinstance(frames[-1], dict) else frames[-1]
    frozen = [{"t": 0, "S": snap}, {"t": 16.67, "S": snap}, {"t": 33.33, "S": snap}]
    program = ("let s='';process.stdin.on('data',c=>s+=c);process.stdin.on('end',()=>{"
               "const {frames,expr}=JSON.parse(s);"
               "try{const f=new Function('return ('+expr+')')();"
               "process.stdout.write(JSON.stringify({ok:true,value:f(frames)===true}))}"
               "catch(e){process.stdout.write(JSON.stringify({ok:false,err:String(e).slice(0,150)}))}});")
    try:
        done = subprocess.run([node, "-e", program], input=_json.dumps({"frames": frozen, "expr": trace_expression}),
                              text=True, capture_output=True, timeout=20)
        result = _json.loads(done.stdout)
    except Exception:
        return None
    if not result.get("ok"):
        return None
    if result.get("value") is True:
        return None
    return ("the predicate returns false even for a fully frozen sample (every frame identical), so "
            "it cannot distinguish a still world from a moving one; a FAIL from it says nothing "
            "about the game")

def _plan_sanity(record: dict) -> dict:
    """Cheap self-check on a plan's assertion before trusting its verdict.

    An LLM-written predicate can be wrong in ways that look like a game failure: a guard that
    returns undefined, a comparison against a field that is null at that moment, an inverted
    inequality. We cannot prove the predicate is right, but we can refuse the ones that are
    obviously not measuring anything:
      - the precondition must have evaluated (a false precondition is fine and is reported);
      - a PASS/FAIL must have come from a real value, not from a thrown expression;
      - the same state sampled twice must give the same answer (already guaranteed by the clock).
    """
    if record.get("verdict") in ("ASSERT_ERROR", "PRECONDITION_ERROR", "RUNTIME_ERROR"):
        return {"ok": False, "why": record.get("error") or record["verdict"]}
    precondition = record.get("precondition") or {}
    if not precondition.get("ok"):
        return {"ok": False, "why": "precondition threw: " + str(precondition.get("err"))}
    if record.get("trace") is not None and not record["trace"].get("ok"):
        return {"ok": False, "why": "trace predicate threw: " + str(record["trace"].get("err"))}
    if record.get("trace") is not None and record["trace"].get("value") is False:
        expression = str(record.get("_trace_expression") or "")
        bad = _geometry_vs_tolerance(expression)
        if bad:
            return {"ok": False, "why": bad}
        vacuous = _self_consistency(expression, record.get("_trace_frames") or [],
                                    assertion_kind=record.get("_assertion_kind"))
        if vacuous:
            return {"ok": False, "why": vacuous}
    assertion = record.get("assert")
    if assertion is not None and not assertion.get("ok"):
        return {"ok": False, "why": "assertion threw: " + str(assertion.get("err"))}
    return {"ok": True}


def _diagnostic(atom: dict, outcome: dict, verdict_record: dict | None) -> dict:
    """One diagnostic in the shape aggregate_atomic emits for a single atom case."""
    classified = classify_result(outcome["verdict"], feasible=outcome["feasible"],
                                 precondition_met=outcome["verdict"] != "PRECONDITION_UNMET")
    status = outcome["verdict"] if outcome["verdict"] in ("PASS", "FAIL") else "UNKNOWN"
    reason = None
    if status == "UNKNOWN":
        reason = {"PRECONDITION_UNMET": "precondition_unreached",
                  "TARGET_NOT_REACHED": "target_state_not_reached",
                  "NO_SAMPLES": "trace_window_empty",
                  "PASS_VACUOUS": "assertion_true_before_action",
                  "ASSERT_ERROR": "assertion_error",
                  "PLAN_DISAGREEMENT": "plan_disagreement",
                  "RUNTIME_ERROR": "runtime_error"}.get(outcome["verdict"],
                                                        outcome.get("not_planned_reason") or "state_route_not_plannable")
    from app.services.lean_assertion.agent_loop import route_index_for
    return {
        "evidence_route": (route_index_for(atom, {"read"})
                           if status in ("PASS", "FAIL") else None),
        "id": f"{atom.get('atom_id')}/state-assertion",
        "scenario_id": "lean_state_assertion",
        "criterion_id": atom.get("parent_id"),
        "atom_id": atom.get("atom_id"),
        "case_id": "state-assertion",
        "case_text": atom.get("check"),
        "status": status,
        "reasoning": (outcome.get("error") or outcome.get("note") or
                      f"state assertion route: {classified['reason']}"),
        "judgment_completed": outcome["verdict"] in ("PASS", "FAIL"),
        "unknown_reason": reason,
        "evidence_refs": ([{"scenario_id": "lean_state_assertion", "kind": "state",
                            "record": "lean-assertion-trace"}] if status in ("PASS", "FAIL") else []),
        "evaluator_route": "lean_state_assertion",
        "coverage": classified,
        **({"lean_assertion": {"frames": (verdict_record or {}).get("final_state") is not None,
                               "assertion": (verdict_record or {}).get("assert"),
                               "precondition": (verdict_record or {}).get("precondition")}}
           if verdict_record else {}),
    }


def _parse_plan_reply(reply):
    """A planner reply as a dict, or a ValueError that names the real cause."""
    from app.services.lean_assertion import parse_model_json

    return parse_model_json(reply, "state-route planner reply")

async def evaluate_lean_atoms(*, source: Path, entry: str, atoms: list[dict], task_prompt: str,
                             model_call, harness_id: str, timeout: int = 600,
                             batch_size: int = 14, plan_path: Path | None = None,
                             progress=None, plan_calls=None) -> dict:
    """Plan and execute the state-assertion route for ``atoms``.

    Returns ``{"diagnostics": [...], "plans": [...], "stats": {...}}``. Diagnostics carry the same
    keys ``aggregate_atomic`` writes, so a caller can merge them by ``atom_id``; atoms marked
    ``not_planned`` are left for the general pipeline with the channel they need named.

    ``plan_calls``: optional list of extra callables, each producing an INDEPENDENT plan for the
    same atoms. When supplied, every plan is executed and an atom is only decided if all
    executions agree. Disagreement becomes UNKNOWN (``plan_disagreement``).
    """
    from playwright.async_api import async_playwright

    entry_path = (Path(source) / entry).resolve()
    if not entry_path.is_file():
        raise ValueError(f"entry not found: {entry_path}")
    server, url = _serve(entry_path)
    diagnostics, plans, stats = [], [], {"planned": 0, "feasible": 0, "decisive": 0, "not_planned": 0}
    try:
        async with async_playwright() as pw:
            from app.config import browser_launch_args
            browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
            context = await browser.new_context(viewport={"width": 1280, "height": 720})
            await context.add_init_script(STEPPED_CLOCK_JS)
            probe = await context.new_page()
            await probe.goto(url, wait_until="load", timeout=30000)
            await settle(probe)
            await probe.evaluate("window.__step(20)")
            snapshots = {"ready": await probe.evaluate(SNAPSHOT_JS)}
            await _press(probe, "Enter", 2)
            await probe.evaluate("window.__step(90)")
            snapshots["after_enter"] = await probe.evaluate(SNAPSHOT_JS)
            await probe.close()
            if not isinstance(snapshots["ready"], dict) or "present" in (snapshots["ready"] or {}):
                # No readable exported state: the whole route is unavailable for this artifact.
                for atom in atoms:
                    diagnostics.append(_diagnostic(atom, {
                        "verdict": "NOT_PLANNED", "feasible": False,
                        "not_planned_reason": "state_field_missing: no readable window.__arena_state"},
                        None))
                    stats["not_planned"] += 1
                return {"diagnostics": diagnostics, "plans": [], "stats": stats}

            for start in range(0, len(atoms), batch_size):
                batch = atoms[start:start + batch_size]
                prompt = plan_prompt(task_prompt=task_prompt, schema_snapshots=snapshots, atoms=batch)
                # Keep model and parse errors local to the affected batch.
                try:
                    reply = await model_call(
                        {"messages": [{"role": "user", "content": prompt}]}, harness_id, timeout)
                    raw = _parse_plan_reply(reply)
                except Exception as error:  # noqa: BLE001 - one batch must not abort the pass
                    for atom in batch:
                        diagnostics.append(_diagnostic(atom, {
                            "verdict": "NOT_PLANNED", "feasible": False,
                            "not_planned_reason": f"planner_call_failed: {type(error).__name__}",
                            "error": f"{type(error).__name__}: {error}"[:300]}, None))
                        stats["not_planned"] += 1
                    plans.extend([{} for _ in batch])
                    stats["planned"] += len(batch)
                    continue
                by_id = {row.get("atom_id"): row for row in raw.get("plans") or [] if isinstance(row, dict)}
                extra_maps = []
                for extra in plan_calls or []:
                    try:
                        other = await extra({"messages": [{"role": "user", "content": prompt}]},
                                            harness_id, timeout)
                        other = other if isinstance(other, dict) else json.loads(other)
                        extra_maps.append({row.get("atom_id"): row
                                           for row in other.get("plans") or [] if isinstance(row, dict)})
                    except Exception:  # noqa: BLE001 - a failed extra plan simply does not vote
                        extra_maps.append({})
                for atom in batch:
                    plan = by_id.get(atom.get("atom_id")) or {}
                    plans.append(plan)
                    stats["planned"] += 1
                    if not plan.get("feasible"):
                        reason = plan.get("infeasible_reason") or "unclear: not planned"
                        diagnostics.append(_diagnostic(atom, {
                            "verdict": "NOT_PLANNED", "feasible": False,
                            "not_planned_reason": reason,
                            "note": f"needs {infeasible_route(reason)}"}, None))
                        stats["not_planned"] += 1
                        continue
                    stats["feasible"] += 1
                    planar = ensure_start_step(plan)
                    page = await context.new_page()
                    try:
                        record = await _run_plan(page, url, planar)
                    except Exception as error:  # noqa: BLE001 - one atom must not stop the pass
                        record = {"atom_id": atom.get("atom_id"), "verdict": "RUNTIME_ERROR",
                                  "error": f"{type(error).__name__}: {error}"}
                    finally:
                        await page.close()
                    sanity = _plan_sanity(record)
                    if not sanity["ok"] and record["verdict"] in ("PASS", "FAIL"):
                        record["verdict"] = "ASSERT_ERROR"
                        record["error"] = "predicate self-check failed: " + sanity["why"]
                    # Independent agreement: a second plan must produce the same decisive verdict.
                    if extra_maps and record["verdict"] in ("PASS", "FAIL"):
                        votes = [record["verdict"]]
                        for extra_map in extra_maps:
                            other_plan = extra_map.get(atom.get("atom_id"))
                            if not other_plan or not other_plan.get("feasible"):
                                continue
                            other_page = await context.new_page()
                            try:
                                other_record = await _run_plan(other_page, url, other_plan)
                            except Exception:  # noqa: BLE001
                                other_record = {"verdict": "RUNTIME_ERROR"}
                            finally:
                                await other_page.close()
                            if other_record["verdict"] in ("PASS", "FAIL"):
                                votes.append(other_record["verdict"])
                        if len(votes) > 1 and len(set(votes)) > 1:
                            record["verdict"] = "PLAN_DISAGREEMENT"
                            record["error"] = "independent plans disagreed: " + ", ".join(votes)
                    diagnostics.append(_diagnostic(atom, {
                        "verdict": record["verdict"], "feasible": True,
                        "note": plan.get("note"), "error": record.get("error")}, record))
                    if record["verdict"] in ("PASS", "FAIL"):
                        stats["decisive"] += 1
                    if progress is not None:
                        await progress({"atom_id": atom.get("atom_id"), "verdict": record["verdict"]})
            await browser.close()
    finally:
        server.shutdown()
        server.server_close()
    if plan_path is not None:
        plan_path.write_text(json.dumps({"plans": plans, "stats": stats}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    return {"diagnostics": diagnostics, "plans": plans, "stats": stats}


__all__ = ["evaluate_lean_atoms", "INFEASIBLE_ROUTES"]
