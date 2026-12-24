"""Evaluate geometric predicates on an accessible Three.js scene.

Refresh world matrices and record world-space bounds, positions and
quaternions. A scene confined to a module closure may be inaccessible.
Missing measurements leave the corresponding check UNKNOWN.
"""
from __future__ import annotations

import json
from pathlib import Path


SCENE_REGISTRY_HOOK = r"""
(() => {
  // The games keep their THREE.Scene inside a closure, so nothing is reachable from window.
  // Register scenes as they are CONSTRUCTED instead: this reads no game state, changes no
  // behaviour, and only keeps a reference for measurement.
  const seen = new Set();
  Object.defineProperty(window, '__arena_scenes', {value: [], writable: false, configurable: false});
  const remember = (candidate) => {
    try {
      if (candidate && (candidate.isScene || candidate.isObject3D) && !seen.has(candidate)) {
        seen.add(candidate);
        if (candidate.isScene) window.__arena_scenes.push(candidate);
      }
    } catch (e) {}
  };
  // Patch every plausible constructor site once the module system defines them.
  const patch = (obj, name) => {
    if (!obj || typeof obj[name] !== 'function' || obj[name].__arenaPatched) return;
    const Original = obj[name];
    const Wrapped = function (...args) { const instance = new Original(...args); remember(instance); return instance; };
    Wrapped.prototype = Original.prototype;
    Wrapped.__arenaPatched = true;
    try { Object.defineProperty(obj, name, {value: Wrapped, writable: true, configurable: true}); } catch (e) {}
  };
  window.__arenaPatchThree = (THREE) => { if (THREE) ['Scene', 'Group'].forEach(n => patch(THREE, n)); };
  // three.js sets window.__THREE__ to its revision; poll briefly for a global THREE namespace.
  let tries = 0;
  const timer = setInterval(() => {
    tries += 1;
    if (window.THREE) { window.__arenaPatchThree(window.THREE); }
    if (tries > 40 || window.__arena_scenes.length) clearInterval(timer);
  }, 50);
})();
"""

SCENE_PROBE = r"""
(() => {
  const out = {objects: [], roots: 0, error: null, three: null};
  try {
    // three.js keeps the renderer/scene off the globals in most builds; look for a scene by shape.
    const candidates = [];
    for (const key of Object.keys(window)) {
      let v; try { v = window[key]; } catch (e) { continue; }
      if (v && typeof v === 'object' && v.isScene) candidates.push([key, v]);
    }
    if (!candidates.length && window.__arena_scene) candidates.push(['__arena_scene', window.__arena_scene]);
    if (!candidates.length && window.__arena_scenes && window.__arena_scenes.length) {
      candidates.push(['__arena_scenes[0]', window.__arena_scenes[0]]);
    }
    if (!candidates.length) {
      out.error = 'no THREE.Scene reachable: not on window and no Scene was constructed after the ' +
                  'registry hook was installed (the module may have loaded before the hook)';
      out.registry_seen = (window.__arena_scenes || []).length;
      return out;
    }
    const [name, scene] = candidates[0];
    out.three = name;
    try { scene.updateMatrixWorld(true); } catch (e) {}
    const seen = new WeakSet();
    const walk = (node, path, depth) => {
      if (!node || seen.has(node) || depth > 8) return;
      seen.add(node);
      const row = {path, type: node.type || 'Object3D', name: node.name || ''};
      try {
        if (node.matrixWorld) {
          const e = node.matrixWorld.elements;
          row.position = [e[12], e[13], e[14]].map(v => Math.round(v * 1e4) / 1e4);
        }
        if (node.geometry) {
          if (!node.geometry.boundingBox) node.geometry.computeBoundingBox();
          const bb = node.geometry.boundingBox;
          if (bb) {
            row.local_box = {min: [bb.min.x, bb.min.y, bb.min.z].map(v => Math.round(v * 1e4) / 1e4),
                             max: [bb.max.x, bb.max.y, bb.max.z].map(v => Math.round(v * 1e4) / 1e4)};
            const s = node.scale || {x: 1, y: 1, z: 1};
            row.size = [Math.abs(bb.max.x - bb.min.x) * Math.abs(s.x),
                        Math.abs(bb.max.y - bb.min.y) * Math.abs(s.y),
                        Math.abs(bb.max.z - bb.min.z) * Math.abs(s.z)].map(v => Math.round(v * 1e4) / 1e4);
          }
        }
        row.visible = node.visible !== false;
      } catch (e) { row.error = String(e).slice(0, 120); }
      out.objects.push(row);
      for (const child of node.children || []) walk(child, path + '/' + (child.name || child.type || '?'), depth + 1);
    };
    out.roots = (scene.children || []).length;
    walk(scene, name, 0);
  } catch (e) { out.error = String(e).slice(0, 200); }
  return out;
})()
"""

GEOMETRY_PLAN_PROMPT = """You write a geometry predicate for a browser-game benchmark.

The host gives you a measurement of the live Three.js scene graph: one row per object with
path, type, name, world position, local bounding box and world size. You may NOT modify anything;
the probe already ran.

Given the atom, write a predicate over that measurement.

Reply with JSON only:
{"feasible": true,
 "steps": [{"press": "Enter", "hold_frames": 2}, {"wait": 120}],
 "assert_js": "function check(scene, trace) { return <boolean>; }",
 "needs_objects": ["substring that must exist in some path or name"],
 "note": "one sentence"}
or {"feasible": false, "infeasible_reason": "needs_visual: ..."}

scene is the probe result: {objects: [{path, type, name, position, size, local_box, visible}], roots}.
trace is the same shape sampled at earlier moments (may be empty).
- Use ONLY numbers that appear in the measurement; do not invent object names.
- needs_objects lists the paths/names your predicate relies on; if any is absent the host reports
  UNKNOWN (a missing object is not a violated requirement).
- Do not require exact equality on floating point; compare with a stated tolerance."""


def geometry_prompt(atom: dict, measurement: dict, task_prompt: str = "") -> str:
    sample = json.dumps(measurement, ensure_ascii=False)[:8000]
    return (GEOMETRY_PLAN_PROMPT + "\n\n=== ATOM ===\n" + json.dumps(atom, ensure_ascii=False) +
            "\n\n=== SCENE MEASUREMENT (this artifact, truncated) ===\n" + sample +
            ("\n\n=== TASK PROMPT (excerpt) ===\n" + task_prompt[:4000] if task_prompt else ""))


def objects_present(measurement: dict, wanted: list) -> list:
    """Which required object names/paths are absent from the measurement."""
    if not wanted:
        return []
    haystack = " | ".join(
        f"{row.get('path', '')} {row.get('name', '')} {row.get('type', '')}"
        for row in (measurement.get("objects") or []))
    return [needle for needle in wanted if needle and needle not in haystack]


def judge_geometry(plan: dict, measurement: dict) -> dict:
    """Decide from a measurement, or say precisely why it cannot be decided."""
    from app.services.lean_assertion.repeated import _run_node_predicate

    if not isinstance(measurement, dict) or measurement.get("error"):
        return {"status": "UNKNOWN", "unknown_reason": "geometry_unavailable",
                "reasoning": "scene probe failed: " + str((measurement or {}).get("error"))[:200]}
    if not measurement.get("objects"):
        return {"status": "UNKNOWN", "unknown_reason": "geometry_unavailable",
                "reasoning": "no measurable objects in the scene graph"}
    absent = objects_present(measurement, plan.get("needs_objects") or [])
    if absent:
        return {"status": "UNKNOWN", "unknown_reason": "object_not_found",
                "reasoning": "predicate needs object(s) absent from the scene: " + ", ".join(absent[:5])}
    result = _run_node_predicate("run", plan.get("assert_js") or "", S=measurement, trace=[])
    if not result.get("ok"):
        return {"status": "UNKNOWN", "unknown_reason": "assertion_error",
                "reasoning": str(result.get("err"))[:200]}
    return {"status": "PASS" if result["value"] else "FAIL",
            "reasoning": plan.get("note") or "geometry predicate evaluated",
            "objects_measured": len(measurement.get("objects") or [])}


async def measure_scene(*, entry: Path, steps=None) -> dict:
    """Drive the scripted steps, then return the scene-graph measurement."""
    from playwright.async_api import async_playwright
    from app.config import browser_launch_args
    from app.services.lean_assertion import STEPPED_CLOCK_JS
    from app.services.lean_assertion.state_pass import _press, _hold, _serve

    server, url = _serve(Path(entry).resolve())
    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
            context = await browser.new_context(viewport={"width": 1280, "height": 720})
            await context.add_init_script(STEPPED_CLOCK_JS)
            await context.add_init_script(SCENE_REGISTRY_HOOK)
            page = await context.new_page()
            await page.goto(url, wait_until="load", timeout=30000)
            await page.wait_for_timeout(900)
            await page.evaluate("window.__step(20)")
            for step in steps or []:
                if "wait" in step:
                    await page.evaluate(f"window.__step({int(step['wait'])})")
                elif "press" in step:
                    await _press(page, step["press"], int(step.get("hold_frames", 2)))
                elif "hold" in step:
                    await _hold(page, list(step["hold"]), int(step.get("hold_frames", 30)))
            measurement = await page.evaluate(SCENE_PROBE)
            await browser.close()
            return measurement
    finally:
        server.shutdown()
        server.server_close()


def diagnostic_for(atom: dict, outcome: dict) -> dict:
    status = outcome["status"]
    return {
        "id": f"{atom.get('atom_id')}/geometry",
        "scenario_id": "geometry_probe",
        "criterion_id": atom.get("parent_id"),
        "atom_id": atom.get("atom_id"),
        "case_id": "geometry",
        "case_text": atom.get("check"),
        "status": status,
        "reasoning": outcome.get("reasoning", ""),
        "judgment_completed": status in ("PASS", "FAIL"),
        "unknown_reason": outcome.get("unknown_reason"),
        "evidence_refs": ([{"scenario_id": "geometry_probe", "kind": "geometry",
                            "record": "scene-graph-measurement"}]
                          if status in ("PASS", "FAIL") else []),
        "geometry": {k: v for k, v in outcome.items() if k != "reasoning"},
    }


__all__ = ["SCENE_PROBE", "SCENE_REGISTRY_HOOK", "geometry_prompt", "judge_geometry", "measure_scene", "diagnostic_for",
           "objects_present"]
