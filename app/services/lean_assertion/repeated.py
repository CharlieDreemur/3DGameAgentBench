"""Repeated-run evaluators: comparative (F4), statistical (F5) and regression (F7).

One mechanism serves all three, because they differ only in what is compared:

    F4 comparative  -- two scripted conditions (A/B), compare the two observations
    F5 statistical  -- N identical runs, compare the observed rate against a required rate
    F7 regression   -- the same script at two checkpoints, compare before/after

Why one file
------------
All three need the same three things the general pipeline does not give cheaply: a scripted,
exactly-timed run with no LLM in the loop; a way to say "these two runs must differ/agree"; and a
deterministic verdict. Sharing one executor means a fix to timing or sampling helps all three.

Evidence discipline
-------------------
Each evaluator returns a diagnostic in the shape ``aggregate_atomic`` writes, and it never
invents a result: too few usable runs is UNKNOWN (``insufficient_trials``), not PASS. The
comparison itself is an LLM-written JS predicate over the collected observations, exactly as in
the state-assertion pass, so the requirement text stays the judge of what "differ" means.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.services.lean_assertion import STEPPED_CLOCK_JS
from app.services.lean_assertion.state_pass import settle, SNAPSHOT_JS, _press, _hold, _eval, _serve

# A run = open the page, step the clock, optionally drive input, and sample at the end (or per
# frame when the atom needs a series).
RUN_SCRIPT_JS = r"""
([steps, traceFrames, traceEvery]) => {
  const out = {samples: [], trace: []};
  for (const step of steps) {
    if (step.wait) window.__step(step.wait);
    else if (step.press) {
      const ev = t => Object.assign(new KeyboardEvent(t, {code: step.press, bubbles: true}),
                                    {});
      document.body.dispatchEvent(ev('keydown'));
      window.__step(step.hold_frames || 2);
      document.body.dispatchEvent(ev('keyup'));
    }
  }
  if (traceFrames) {
    for (let i = 0; i < traceFrames; i += traceEvery) {
      window.__step(traceEvery);
      out.trace.push(window.__snapshot());
    }
  }
  out.samples.push(window.__snapshot());
  return out;
}
"""

COMPARATIVE_PROMPT = """You are writing a comparison assertion for a browser-game benchmark.

You may run the game twice (condition A and condition B) under an exactly stepped clock, send only
keyboard input, and read window.__arena_state. You cannot take screenshots, read source, or modify
state.

Given the atom, design two conditions that differ ONLY in the property the atom is about, then
write the assertion that compares the two observations.

Reply with JSON only:
{"feasible": true,
 "condition_a": {"label": "short name", "steps": [{"press": "Space", "hold_frames": 4}, {"wait": 30}]},
 "condition_b": {"label": "short name", "steps": [...]},
 "compare_js": "function compare(a, b) { return <boolean>; }",
 "record": ["field.path"],
 "note": "one sentence on what the comparison proves"}
or {"feasible": false, "infeasible_reason": "needs_visual: ..."}

a and b are the exported-state snapshots after each condition. compare_js must return true when the
atom holds. It must be falsifiable: a game where the two conditions behave identically returns
false, it must not throw."""

STATISTICAL_PROMPT = """You are writing a repeated-trial assertion for a browser-game benchmark.

The host can run the same scripted session N times under an exactly stepped clock (same clock
every run, no real time) and report how often a condition held. You may send only keyboard input
and read window.__arena_state.

Given the atom, write the per-run script and the predicate that decides whether that run satisfied
the atom; the host will report the observed rate.

Reply with JSON only:
{"feasible": true,
 "steps": [{"press": "Enter", "hold_frames": 2}, {"wait": 600}],
 "per_run_js": "function run(S, trace) { return <boolean>; }",
 "required_rate": 0.5,
 "min_trials": 10,
 "record": ["field.path"],
 "note": "one sentence on what the rate means"}
or {"feasible": false, "infeasible_reason": "..."}

per_run_js receives the final state S and the per-frame trace; it returns true when this run
satisfies the atom. required_rate is the minimum fraction of runs that must satisfy it, taken from
the atom's own wording (do not invent a stricter threshold; if the atom says "often", say 0.5 and
explain that the threshold is the atom's qualitative term made explicit)."""

REGRESSION_PROMPT = """You are writing a regression assertion for a browser-game benchmark.

The host runs the same scripted session against two builds (earlier checkpoint and current
checkpoint) under an exactly stepped clock, then compares the two observations. You may send only
keyboard input and read window.__arena_state.

Given the atom, write the script and the predicate that must hold for both builds.

Reply with JSON only:
{"feasible": true,
 "steps": [{"press": "Enter", "hold_frames": 2}, {"wait": 120}],
 "assert_js": "function run(S) { return <boolean>; }",
 "record": ["field.path"],
 "note": "one sentence on what must not regress"}
or {"feasible": false, "infeasible_reason": "..."}"""


async def _run_session(context, url, steps, trace_frames=0, trace_every=1):
    """One scripted session in a fresh page of `context`; returns the final snapshot and trace.

    The page MUST come from the context, not from the browser: the stepped clock is installed as a
    context init script, so a browser-level page has no window.__step and every action throws.
    """
    page = await context.new_page()
    try:
        await page.goto(url, wait_until="load", timeout=30000)
        await settle(page)
        await page.evaluate("window.__step(20)")
        for step in steps or []:
            if "wait" in step:
                await page.evaluate(f"window.__step({int(step['wait'])})")
            elif "press" in step:
                await _press(page, step["press"], int(step.get("hold_frames", 2)))
            elif "hold" in step:
                await _hold(page, list(step["hold"]), int(step.get("hold_frames", 30)))
        trace = []
        if trace_frames:
            every = max(1, int(trace_every))
            snapshot_body = SNAPSHOT_JS.strip()
            if snapshot_body.endswith("()"):
                snapshot_body = snapshot_body[:-2]
            trace = await page.evaluate(
                """([n, every]) => { const snap = %s; const out = [];
                     for (let i = 0; i < n; i += every) { window.__step(every); out.push(snap()); }
                     return out; }""" % snapshot_body,
                [int(trace_frames), every])
        final = await page.evaluate(SNAPSHOT_JS)
        return {"final": final, "trace": trace}
    finally:
        await page.close()


def _diag(atom, status, reasoning, *, unknown_reason=None, extra=None):
    diagnostic = {
        "id": f"{atom.get('atom_id')}/repeated-run",
        "scenario_id": "repeated_run",
        "criterion_id": atom.get("parent_id"),
        "atom_id": atom.get("atom_id"),
        "case_id": "repeated-run",
        "case_text": atom.get("check"),
        "status": status,
        "reasoning": reasoning,
        "judgment_completed": status in ("PASS", "FAIL"),
        "unknown_reason": unknown_reason if status == "UNKNOWN" else None,
        "evidence_refs": ([{"scenario_id": "repeated_run", "kind": "state", "record": "repeated-run-log"}]
                          if status in ("PASS", "FAIL") else []),
    }
    if extra:
        diagnostic["repeated_run"] = extra
    return diagnostic


async def evaluate_comparative(*, atom, model_call, harness_id, timeout=600, source=None, entry=None):
    """F4: two differing conditions, one comparison predicate."""
    from playwright.async_api import async_playwright
    from app.config import browser_launch_args

    entry_path = (Path(source) / entry).resolve()
    server, url = _serve(entry_path)
    try:
        plan = await model_call({"messages": [{"role": "user", "content": json.dumps(
            {"prompt": COMPARATIVE_PROMPT, "atom": atom}, ensure_ascii=False)}]}, harness_id, timeout)
        if not plan.get("feasible"):
            return _diag(atom, "UNKNOWN", plan.get("infeasible_reason", "not plannable"),
                         unknown_reason="not_plannable")
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
            context = await browser.new_context(viewport={"width": 1280, "height": 720})
            await context.add_init_script(STEPPED_CLOCK_JS)
            a = await _run_session(context, url, plan["condition_a"].get("steps"))
            b = await _run_session(context, url, plan["condition_b"].get("steps"))
            await browser.close()
    finally:
        server.shutdown()
        server.server_close()
    # Compare outside the browser: the predicate is pure over the two snapshots.
    # A snapshot that never materialised makes every comparison vacuous: `undefined !== undefined`
    # is false, so an unguarded predicate silently reports FAIL. Require both sides to be real.
    missing = [label for label, obs in (("A", a), ("B", b))
               if not isinstance(obs.get("final"), dict) or not obs["final"]]
    if missing:
        return _diag(atom, "UNKNOWN",
                     f"condition {'/'.join(missing)} produced no readable exported state; "
                     "the scripted steps did not reach the state the comparison needs",
                     unknown_reason="state_field_missing",
                     extra={"conditions": [plan["condition_a"].get("label"), plan["condition_b"].get("label")]})
    result = _compare_offline(plan.get("compare_js"), a["final"], b["final"])
    if not result["ok"]:
        return _diag(atom, "UNKNOWN", f"comparison failed: {result['err']}",
                     unknown_reason="assertion_error")
    status = "PASS" if result["value"] else "FAIL"
    return _diag(atom, status,
                 f"{plan.get('note', '')}; A={plan['condition_a'].get('label')} B={plan['condition_b'].get('label')}",
                 extra={"conditions": [plan["condition_a"].get("label"), plan["condition_b"].get("label")],
                        "a_final": a["final"], "b_final": b["final"]})


PREDICATE_RUNNER = (Path(__file__).resolve().parent / "predicate_runner.js")


def _run_node_predicate(kind, expression, **payload):
    """Evaluate an LLM-written predicate in Node; never raises, always reports ok/err."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node or not expression:
        return {"ok": False, "err": "node or predicate unavailable"}
    body = json.dumps({"kind": kind, "expr": expression, **payload})
    try:
        done = subprocess.run([node, str(PREDICATE_RUNNER)], input=body, text=True,
                              capture_output=True, timeout=30)
    except Exception as error:  # noqa: BLE001 - a crashed predicate is a data point
        return {"ok": False, "err": f"{type(error).__name__}: {error}"[:200]}
    try:
        return json.loads(done.stdout)
    except ValueError:
        return {"ok": False, "err": (done.stderr or done.stdout)[-200:]}


def _compare_offline(expression, a, b):
    """F4 predicate over the two condition snapshots."""
    return _run_node_predicate("a_b", expression, a=a, b=b)


def _run_predicate(expression, final, trace):
    """F5/F7 predicate over one run's final state and frame trace."""
    return _run_node_predicate("run", expression, S=final, trace=trace)


async def evaluate_statistical(*, atom, model_call, harness_id, timeout=600, trials=None,
                               source=None, entry=None):
    """F5: N identical scripted runs, compare the observed rate against the atom's own threshold."""
    from playwright.async_api import async_playwright
    from app.config import browser_launch_args

    entry_path = (Path(source) / entry).resolve()
    server, url = _serve(entry_path)
    try:
        plan = await model_call({"messages": [{"role": "user", "content": json.dumps(
            {"prompt": STATISTICAL_PROMPT, "atom": atom}, ensure_ascii=False)}]}, harness_id, timeout)
        if not plan.get("feasible"):
            return _diag(atom, "UNKNOWN", plan.get("infeasible_reason", "not plannable"),
                         unknown_reason="not_plannable")
        count = int(trials or plan.get("min_trials") or 10)
        required = float(plan.get("required_rate", 0.5))
        outcomes = []
        from app.services.lean_assertion.determinism import _seeded_clock
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
            for trial_idx in range(count):
                seed = (0x2F6E2B1 + trial_idx * 0x9E3779B1) & 0xFFFFFFFF
                context = await browser.new_context(viewport={"width": 1280, "height": 720})
                try:
                    await context.add_init_script(_seeded_clock(seed))
                    session = await _run_session(context, url, plan.get("steps"), trace_frames=600, trace_every=6)
                finally:
                    await context.close()
                if not isinstance(session.get("final"), dict) or not session["final"]:
                    outcomes.append({"ok": False, "err": "empty exported state"})
                    continue
                outcome = _run_predicate(plan.get("per_run_js"), session["final"], session["trace"])
                outcomes.append(outcome)
            await browser.close()
    finally:
        server.shutdown()
        server.server_close()
    usable = [o for o in outcomes if o["ok"]]
    # A rate estimated from a handful of runs is noise. Require both a floor and most of the
    # requested trials, and never fewer than the plan's own min_trials when that is larger.
    floor = max(5, int(plan.get("min_trials") or 0), (count * 2) // 3)
    if len(usable) < floor:
        return _diag(atom, "UNKNOWN",
                     f"only {len(usable)}/{count} runs produced a usable observation "
                     f"(need {floor}); a rate from fewer runs would be noise",
                     unknown_reason="insufficient_trials",
                     extra={"requested": count, "usable": len(usable), "required": floor})
    rate = sum(1 for o in usable if o["value"]) / len(usable)
    status = "PASS" if rate >= required else "FAIL"
    return _diag(atom, status,
                 f"{plan.get('note', '')}; observed {rate:.2f} vs required {required:.2f} over {len(usable)} runs",
                 extra={"trials": len(usable), "rate": rate, "required_rate": required})


async def evaluate_regression(*, atom, model_call, harness_id, timeout=600,
                              old_source=None, new_source=None, entry=None):
    """F7: the same script against two builds; the assertion must hold for both."""
    from playwright.async_api import async_playwright
    from app.config import browser_launch_args

    plan = await model_call({"messages": [{"role": "user", "content": json.dumps(
        {"prompt": REGRESSION_PROMPT, "atom": atom}, ensure_ascii=False)}]}, harness_id, timeout)
    if not plan.get("feasible"):
        return _diag(atom, "UNKNOWN", plan.get("infeasible_reason", "not plannable"),
                     unknown_reason="not_plannable")
    observations = {}
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
        for label, source in (("earlier", old_source), ("current", new_source)):
            if source is None:
                continue
            server, url = _serve((Path(source) / entry).resolve())
            try:
                context = await browser.new_context(viewport={"width": 1280, "height": 720})
                await context.add_init_script(STEPPED_CLOCK_JS)
                observations[label] = await _run_session(context, url, plan.get("steps"))
                await context.close()
            finally:
                server.shutdown()
                server.server_close()
        await browser.close()
    outcomes = {label: _run_predicate(plan.get("assert_js"), obs["final"], obs["trace"])
                for label, obs in observations.items()}
    if not all(o.get("ok") for o in outcomes.values()):
        return _diag(atom, "UNKNOWN", "regression predicate failed to evaluate",
                     unknown_reason="assertion_error")
    # Regression means: held before, must still hold now.
    earlier, current = outcomes.get("earlier"), outcomes.get("current")
    if earlier is None or current is None:
        missing = "earlier" if earlier is None else "current"
        return _diag(atom, "UNKNOWN",
                     f"regression needs two builds; the {missing} build was not supplied "
                     "(caller must pass old_source and new_source)", unknown_reason="insufficient_trials")
    if current["value"]:
        status = "PASS"
        reasoning = f"{plan.get('note', '')}; holds on the current build"
    elif earlier["value"]:
        status = "FAIL"
        reasoning = f"{plan.get('note', '')}; held on the earlier build and no longer holds"
    else:
        status = "UNKNOWN"
        reasoning = "the property does not hold on either build; this is not a regression"
    return _diag(atom, status, reasoning,
                 unknown_reason=None if status != "UNKNOWN" else "not_applicable",
                 extra={"earlier": earlier, "current": current})


__all__ = ["evaluate_comparative", "evaluate_statistical", "evaluate_regression",
           "COMPARATIVE_PROMPT", "STATISTICAL_PROMPT", "REGRESSION_PROMPT"]
