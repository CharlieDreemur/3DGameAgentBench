"""Task-level Full-Source Cartographer + Playwright Scenario Runner
+ Per-Atom Bounded Evidence Pack + Independent High-Effort Dual Judge (Route A).

Architecture (strictly fail-closed, read-only probing, provenance-stamped):
  Stage 1 — Full-Source Cartographer:
    1a. Reverse-engineers a compact, strictly read-only `readonly_inspect_js` (validated by
        `_check_probe_js_readonly` + runtime state-mutation detection), `boot_steps`,
        `control_paradigm`, and `game_summary`.
    1b. Splits non-code atoms into <=18-atom batches (splitting oversized parents so none are
        dropped) and plans cohesive Playwright scenarios in parallel,
        followed by a coverage-gap pass for any uncovered atoms.
  Stage 2 — Deterministic Host Scenario Execution:
    Runs a quick boot + inspect_js smoke test on one shared warm `LeanBrowserPool` per
    `(model, task_id)`, then executes sanitized scenarios concurrently with stall detection,
    read-only `step_until` sandbox validation, and a host ledger (inputs, frames, bounded
    `inspect` JSON snapshots, `window.__arena_audio_log` tails, transition probes, and
    SHA256-stamped chronological PNG screenshots).
  Stage 3 — Bounded Diff Evidence Slicing + Independent High-Effort Dual Judge:
    Compacts oversized arrays while keeping all scalar keys, renders full-baseline + JSON-diff
    timelines (explicitly flagging truncation or skipped screenshots), validates screenshot
    paths/magic/SHA256, and runs parallel <=6-atom sub-batches through 2 independent judge
    slots (+ selective 3rd tie-break for PASS only) with host-side fail-closed gates.
"""
from __future__ import annotations

import asyncio
import base64
from collections import Counter, defaultdict, deque
from collections.abc import Awaitable, Callable
import hashlib
import json
import os
import random
import re
import time
from typing import Any
import urllib.error
import urllib.request
from pathlib import Path

from app.services.lean_assertion import STEPPED_CLOCK_JS
from app.services.lean_assertion.agent_loop import (
    LeanBrowserPool,
    _check_probe_js_readonly,
    _check_steer_control_js,
    _check_step_until_expr_readonly,
    _inject_closure_bridge_html,
    read_source,
)
from app.services.lean_assertion.state_pass import expand_keys, settle
from app.services.trajectory_evaluator import LOADED_EVALUATOR_SHA256

LLMCallable = Callable[
    [str, str, list[Path] | None, str, int, int, bool],
    Awaitable[tuple[dict[str, Any], dict[str, Any]]],
]


def _extract_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("Empty model response")
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from: {s[:240]!r}")


def _call_openai_json_once_sync(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    images: list[Path],
    effort: str,
    temperature: float = 0.0,
    timeout: int = 420,
    max_tokens: int = 16384,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for p in images:
        raw = p.read_bytes()
        mime = "image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        b64 = base64.b64encode(raw).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    is_kimi = "kimi" in model.lower() or "k3" in model.lower()
    eff_temp = 1.0 if is_kimi else temperature
    payload = {
        "model": model,
        "temperature": eff_temp,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "claude-code/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        doc = json.loads(resp.read().decode("utf-8", errors="replace"))
    choice = doc["choices"][0]
    msg = choice["message"]
    finish_reason = choice.get("finish_reason")
    usage = doc.get("usage") or {}
    content_str = msg.get("content") or ""
    if not content_str.strip():
        raise ValueError(
            f"Empty model response (finish_reason={finish_reason}, "
            f"completion_tokens={usage.get('completion_tokens')}, max_tokens={max_tokens})"
        )
    try:
        parsed = _extract_json(content_str)
    except Exception as parse_exc:
        if finish_reason == "length":
            raise ValueError(
                f"Truncated JSON (finish_reason=length, completion_tokens={usage.get('completion_tokens')}, "
                f"max_tokens={max_tokens}): {parse_exc}"
            ) from parse_exc
        raise
    return parsed, usage, finish_reason


def make_openai_llm_caller(
    *,
    base_url: str,
    api_key: str,
    model: str,
    api_concurrency: int = 8,
    max_rpm: float = 0.0,
) -> LLMCallable:
    sem = asyncio.Semaphore(max(1, int(api_concurrency)))
    rpm_lock = asyncio.Lock()
    req_times: deque[float] = deque()
    rpm_cap = max(0, int(max_rpm))

    async def _wait_rpm() -> None:
        if rpm_cap <= 0:
            return
        while True:
            async with rpm_lock:
                now = time.monotonic()
                while req_times and (now - req_times[0]) >= 60.0:
                    req_times.popleft()
                if len(req_times) < rpm_cap:
                    req_times.append(now)
                    return
                sleep_s = max(0.05, 60.0 - (now - req_times[0]) + 0.05)
            await asyncio.sleep(min(sleep_s, 2.0))

    async def _call(
        system_prompt: str,
        user_text: str,
        images: list[Path] | None = None,
        effort: str = "high",
        timeout: int = 420,
        max_tokens: int = 16384,
        allow_effort_fallback: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        max_attempts = 3
        last_err: Exception | None = None
        cur_effort = effort
        cur_max_tokens = max_tokens
        for attempt in range(max_attempts):
            await _wait_rpm()
            try:
                async with sem:
                    parsed, usage, _ = await asyncio.to_thread(
                        _call_openai_json_once_sync,
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        system_prompt=system_prompt,
                        user_text=user_text,
                        images=images or [],
                        effort=cur_effort,
                        temperature=0.0 if attempt == 0 else 0.15,
                        timeout=timeout,
                        max_tokens=cur_max_tokens,
                    )
                return parsed, usage
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
                last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
                print(f"[LLM-HTTP-ERR] attempt={attempt+1}/{max_attempts} HTTP {e.code}: {err_body[:140]}", flush=True)
                if e.code in {429, 500, 502, 503, 504} and attempt < max_attempts - 1:
                    retry_after = 0.0
                    try:
                        ra = e.headers.get("Retry-After") if e.headers else None
                        if ra:
                            retry_after = min(30.0, max(0.0, float(ra)))
                    except Exception:
                        retry_after = 0.0
                    backoff = max(retry_after, min(25.0, (1.8 * (1.8 ** attempt)) + random.uniform(0.3, 1.4)))
                    await asyncio.sleep(backoff)
                    continue
                raise last_err
            except Exception as e:
                last_err = e
                is_len = "finish_reason=length" in str(e)
                is_timeout = isinstance(e, TimeoutError) or "timed out" in str(e).lower()
                if allow_effort_fallback and (is_len or (is_timeout and attempt >= 1)):
                    _step_down = {"max": "xhigh", "xhigh": "high", "high": "medium"}
                    if cur_effort in _step_down:
                        cur_effort = _step_down[cur_effort]
                if is_len:
                    cur_max_tokens = min(32768, max(cur_max_tokens, 24576) + 8192)
                print(f"[LLM-ERR] attempt={attempt+1}/{max_attempts} {type(e).__name__}: {e}", flush=True)
                if attempt < max_attempts - 1:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                raise
        assert last_err is not None
        raise last_err

    _call._judge_model = model  # type: ignore[attr-defined]
    return _call


_VENDOR_JS_PAT = re.compile(
    r"(^|/)(three(\.min|\.module)?\.js|orbitcontrols|cannon|ammo|rapier|pixi|babylon|lodash|jquery|"
    r"vendor|libs?|node_modules|_shared|assets)(/|\.|$)",
    re.I,
)


def _prepare_clean_source(entry_path: Path, max_chars: int = 55000) -> str:
    """Extract a compact, high-signal JS blueprint from index.html plus local non-vendor .js files:
    strips CSS, base64, and pure 3D mesh/geometry builder boilerplate while keeping
    constants, state, controls, physics, collision, scoring, HUD, and arena_state."""
    raw_html = entry_path.read_text(encoding="utf-8", errors="ignore")
    gdir = entry_path.parent.resolve()
    files: list[tuple[str, str]] = [(entry_path.name, raw_html)]
    seen: set[Path] = {entry_path.resolve()}
    for src in re.findall(r'<script[^>]+src=["\']([^"\']+)["\']', raw_html, re.I):
        if src.startswith(("http://", "https://", "//", "data:")):
            continue
        try:
            cand = (gdir / src.split("?")[0].split("#")[0]).resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if cand.is_relative_to(gdir) and cand.suffix.lower() in {".js", ".mjs"} and cand not in seen and cand.is_file():
            rel = cand.relative_to(gdir).as_posix()
            if not _VENDOR_JS_PAT.search(rel) and cand.stat().st_size <= 800_000:
                seen.add(cand)
                files.append((rel, cand.read_text(encoding="utf-8", errors="ignore")))
    if len(files) == 1 and len(raw_html) < 4000:
        for cand in sorted(gdir.rglob("*.js")):
            if cand.is_symlink():
                continue
            rc = cand.resolve()
            if not rc.is_relative_to(gdir) or rc in seen or not rc.is_file():
                continue
            rel = rc.relative_to(gdir).as_posix()
            if _VENDOR_JS_PAT.search(rel) or rc.stat().st_size > 800_000:
                continue
            seen.add(rc)
            files.append((rel, rc.read_text(encoding="utf-8", errors="ignore")))

    all_numbered: list[str] = []
    for fname, raw in files:
        cleaned = re.sub(r"data:[a-zA-Z0-9+/=;,.-]{120,}", "data:<B64>", raw)
        cleaned = re.sub(r"['\"][A-Za-z0-9+/=]{300,}['\"]", '"<BLOB>"', cleaned)
        cleaned = re.sub(r"<style\b[^>]*>[\s\S]*?</style>", "", cleaned, flags=re.I)
        if len(files) > 1:
            all_numbered.append(f"=== FILE: {fname} ===")
        for i, ln in enumerate(cleaned.splitlines()):
            if ln.strip():
                all_numbered.append(f"{i+1}: {ln.rstrip()}")

    joined = "\n".join(all_numbered)
    if len(joined) <= max_chars:
        return joined
    keep_re = re.compile(
        r"(^=== FILE:|__arena_state|addEventListener|keydown|keyup|pointerlock|mouse|click|function\s+|const\s+[A-Z0-9_]+\s*=|"
        r"\b(state|phase|mode|score|loot|player|guard|camera|exit|alarm|speed|weight|stamina|hp|health|wave|night|day|round|"
        r"level|stage|timer|clock|reset|start|end|win|lose|over|pause|replay|hud|overlay|btn|button|prompt|audio|oscillator|"
        r"collide|collision|radius|dist|hypot|grab|pickup|interact|shoot|fire|jump|dash|sail|wind|rally|serve|goal)\b)",
        re.I,
    )
    keep_idx: set[int] = set()
    for i, ln in enumerate(all_numbered):
        if keep_re.search(ln):
            for j in range(max(0, i - 1), min(len(all_numbered), i + 2)):
                keep_idx.add(j)
    for j in range(min(80, len(all_numbered))):
        keep_idx.add(j)
    for j in range(max(0, len(all_numbered) - 120), len(all_numbered)):
        keep_idx.add(j)
    filtered = [all_numbered[i][:220] for i in sorted(keep_idx)]
    out = "\n".join(filtered)
    if len(out) <= max_chars:
        return out
    half = max_chars // 2
    return out[:half] + "\n...<MIDDLE TRUNCATED>...\n" + out[-half:]


def batch_atoms_by_parent(atoms: list[dict[str, Any]], max_batch_size: int = 18) -> list[list[dict[str, Any]]]:
    """Group atoms by parent_id while splitting oversized parents into <=max_batch_size chunks."""
    by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in atoms:
        by_parent[str(it.get("parent_id") or "")].append(it)
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for pid in sorted(by_parent):
        plist = by_parent[pid]
        for s_i in range(0, len(plist), max_batch_size):
            chunk = plist[s_i : s_i + max_batch_size]
            if cur and len(cur) + len(chunk) > max_batch_size:
                batches.append(cur)
                cur = []
            cur.extend(chunk)
    if cur:
        batches.append(cur)
    return batches


INSPECT_SYSTEM = """You are a 3D Browser Game Reverse-Engineer.
Given the filtered source code of `index.html`, output ONE compact JSON object ONLY:
{
  "game_summary": "concise summary of controls (exact keys/buttons), coordinate system, phases/modes, key variables & functions",
  "control_paradigm": "world_wasd" | "heading_turn" | "mouse_aim" | "lane_switch" | "click_ui" | "other",
  "boot_steps": [ {"op": "keys", "keys": ["Enter"], "frames": 15} ],
  "readonly_inspect_js": "(() => { ... return {...}; })()"
}
RULES:
- `boot_steps`: minimal 1-3 genuine-input JSON object steps to leave title/ready screen and enter active gameplay.
- `readonly_inspect_js`:
  - Strictly READ-ONLY JS expression executed within the game closure via `window.__eval_bridge`.
  - NEVER assign to any game variable or DOM. Use separate `const x = ...;` statements.
  - NEVER shadow a closure variable with the same name (`const G = typeof G !== 'undefined' ? G : null` throws a TDZ ReferenceError!); always use a prefixed local name like `const _G = typeof G !== 'undefined' ? G : null;`.
  - Guard uncertain variables with `typeof x !== 'undefined'`.
  - If the source defines `window.__arena_state`, it is always readable here and is the most reliable source: take phase/mode, score, timers, player and entity values from it first (`const _A = window.__arena_state || {};`) and read closure variables only for details it lacks — a closure variable that the bridge cannot reach silently reads as null.
  - Return a compact JSON object (<2500 chars) with player position/heading/velocity, key entities/items/enemies (compact `{id/name, x, z, hp/taken/active}`), phase/mode, score, timers, and `audio_len: (window.__arena_audio_log||[]).length`."""

SCENARIO_BATCH_SYSTEM = """You are a 3D Browser Game Test Architect.
You are given a game's `game_summary`, `control_paradigm`, verified `boot_steps`, `readonly_inspect_js`,
filtered source code, AND a subset of evaluation atoms (grouped by parent) to cover with 100% GENUINE-INPUT Playwright scenarios.

STRICT INTEGRITY RULES:
1. NEVER mutate game state. Use ONLY genuine inputs via JSON OBJECT steps (NEVER plain strings!).
2. Design **1 to 3 concise, high-impact scenarios** covering ALL listed atoms.
   - Keep mutually exclusive modes/endings in separate scenarios.
   - NEVER bundle quick-win ready-screen / HUD / single-action atoms into long multi-stage completion scenarios; isolate fast atoms into short (<15s) scenarios.
   - For gameplay scenarios (not testing title/ready screen), ALWAYS start with `boot_steps` so the game actually leaves the title/ready state!
3. IMPORTANT — `keys` vs `hold`:
   - `keys` presses keys, steps `frames`, then RELEASES them and steps 2 settle frames BEFORE returning!
   - To inspect while keys are STILL HELD (e.g. simultaneous opposite keys `a` + `d`, or holding Shift while running), ALWAYS use `hold` -> `inspect` -> `unhold` (NEVER `keys`!).
4. For `steer` and `step_until`: `S` IS a shallow read-only copy of `window.__arena_state` (read `S.phase`, `S.score` directly — NEVER write `S.__arena_state`!), plus `S.__probe` (the result of `readonly_inspect_js`). NEVER reference `window`, `document`, `globalThis`, or `Function`, and NEVER use `while(...)` loops or `Date.now()`/`performance.now()` busy-waits (the stepped clock freezes `Date.now()` and will hang Chromium). Use standard Playwright key names (`PageUp`, `PageDown`, `Escape`, `ArrowUp`, `ShiftLeft`, never `PgUp`/`Esc`). Return `'STOP'` when target reached, or key list.
   - World-axis WASD template: `const p=S.__probe.player; const t=S.__probe.target; if(!p||!t) return 'STOP'; if(Math.hypot(p.x-t.x,p.z-t.z)<1.2) return 'STOP'; const ks=[]; if(p.z>t.z+0.3) ks.push('w'); if(p.z<t.z-0.3) ks.push('s'); if(p.x>t.x+0.3) ks.push('a'); if(p.x<t.x-0.3) ks.push('d'); return ks;`
   - Heading-relative turn template: compute angle error `da = Math.atan2(t.x-p.x, t.z-p.z) - p.yaw` wrapped to `[-PI, PI]`; return `['a','w']` or `['d','w']` to turn toward target.
5. Always `inspect` BEFORE and AFTER key actions; for visual/motion/HUD atoms ALWAYS capture `screenshot` BEFORE AND AFTER the action (and `burst` for motion/animation atoms — never rely on a single frame to judge an animation!).
6. Keep each scenario compact (8–22 steps). Include 1–2 `source_patterns` regexes if atoms check constants/formulas.

EVERY element of `steps` MUST be a JSON object using one of these exact schemas:
- {"op": "inspect", "label": "before_pickup"}
- {"op": "screenshot", "label": "hud_before"}
- {"op": "click", "text": "Start", "frames": 20}  (or {"op": "click", "x": 640, "y": 360, "frames": 15} for canvas focus — NEVER empty text:"")
- {"op": "keys", "keys": ["Enter"], "frames": 10}
- {"op": "hold", "keys": ["ShiftLeft", "w"], "frames": 60, "emit_repeat": false}  (set `"emit_repeat": true` ONLY when testing OS auto-repeat `keydown` with `e.repeat=true`, e.g. key-repeat debounce/guard checks)
- {"op": "unhold", "keys": ["ShiftLeft", "w"]}  (NEVER call `unhold` immediately after `blur_focus` when testing whether `blur`/`visibilitychange` clears held keys — `unhold` dispatches a real `keyup` that would mask a missing `blur` listener!)
- {"op": "mouse", "action": "move"|"click"|"down"|"up"|"wheel", "dx": 80, "dy": 0, "button": "left", "frames": 10}  (dx/dy MUST be plain numbers!)
- {"op": "step", "frames": 120}
- {"op": "step_until", "expr": "S.__probe && S.__probe.alarm === true", "max_frames": 2400, "step_size": 15, "keys": [], "burst_on_hit": true, "label": "wait_alarm"}  (set `burst_on_hit: true` for transient VFX/flash/hitstop/particle/impact atoms to auto-capture pre, exact-hit, and post-hit keyframes!)
- {"op": "steer", "control_js": "...", "max_frames": 1200, "step_size": 6, "label": "go_target"}
- {"op": "burst", "keys": ["w"], "frames": 40, "every": 10, "count": 4, "label": "walk_burst"}
- {"op": "sample_60hz", "keys": ["Space"], "frames": 90, "every": 2, "label": "jump_arc"}  (high-frequency 30-60Hz read-only telemetry trace returning per-field min/max/first/last/peak_delta + keyframe samples for physics, jump arcs, velocity decay, collision bounds, and cooldown timers)
- {"op": "reload", "label": "fresh_session"}  (automatically captures `storage_before` / `storage_after` localStorage snapshots)
- {"op": "replay_compare", "steps": [ ... ], "label": "determinism_check"}  (runs `steps` twice in fresh identical contexts and records exact Run-A vs Run-B diff for seeded determinism atoms)
- {"op": "blur_focus", "frames": 20, "mode": "tab", "label": "blur_test"}  (the user switches away for `frames` and comes back: this page's window really loses focus (trusted window `blur`, `document.hasFocus()` false); `"mode": "tab"` (default, another browser tab/page) also hides the page (`document.hidden` + `visibilitychange`), `"mode": "window"` (another app window) keeps it visible; keys/buttons held before the switch are released on the other page, so this page gets NO `keyup`/`mouseup`; on return a trusted `focus` fires with no new press, and a later press of the same key is a fresh keydown. Clears the harness's internal `held` tracker so subsequent cleanup does not synthesize a masking `keyup`. Pick the mode the atom names: tab/other page → "tab", other window/app → "window")
Note: `window.__arena_audio_log` automatically records oscillator/buffer `start` events, `ctx_suspend`/`ctx_resume`, and `GainNode.gain` ramps (`gain_setValueAtTime`, `gain_linearRampToValueAtTime`, etc.) for WebAudio/mute/volume checks.

Reply with ONE valid JSON object ONLY:
{
  "scenarios": [
    {
      "id": "S_unique_short_id",
      "description": "What this scenario tests",
      "atom_ids": ["..."],
      "source_patterns": ["..."],
      "steps": [ {"op": "inspect", "label": "boot"}, {"op": "keys", "keys": ["Enter"], "frames": 15} ]
    }
  ]
}"""

DUAL_JUDGE_SYSTEM = """You're an independent, rigorous 3D game evaluation judge.
You are given a tamper-proof HOST-RECORDED EVIDENCE PACK from a real headless Chromium run using
100% genuine Playwright user inputs (NO state-mutation hooks were used).

STRICT FAIL-CLOSED RULES:
1. For EACH atom_id below, FIRST verify whether the host-recorded evidence actually established the
   atom's required precondition (`precondition_verified: true | false`) and executed the required
   trigger/action cleanly.
   - If the required mode/phase/precondition was NOT reached or the required action was NOT executed,
     you MUST output `"precondition_verified": false` and `"answer": "unknown"` — NEVER output `"no"` (FAIL)!
2. TEST-BOT LIMITATIONS ARE NOT GAME BUGS:
   - If the automated test script failed to reach a target, missed a shot due to bad aiming, lost a match,
     crashed into a wall, timed out in `step_until`, ended a `steer` with `stopped: false` / `stalled: true`,
     omitted a required before/after screenshot, used `keys` (which releases keys + steps 2 settle frames before
     returning) when simultaneous key-hold was required, or only captured a single frame of a multi-frame
     animation/transition, you MUST output `"precondition_verified": false` and `"answer": "unknown"` — NEVER `"no"` (FAIL)!
   - If scenario execution `errors` or `probe_error` affected the step testing this atom, output `"unknown"`.
3. POLARITY RULE FOR NEGATIVE/ABSENCE REQUIREMENTS:
   - If a requirement states something mustn't happen / mustn't exist / was REMOVED (e.g. "范围外按 E 不会拾取",
     "已撤回字段不再暴露", "no overlapping text", "无残留"), answer `"yes"` (PASS) when the forbidden
     behavior/element is ABSENT under the required test, and `"no"` (FAIL) ONLY when the forbidden
     behavior/element ACTUALLY OCCURS!
4. CHECK THE ENTIRE TIMELINE & ACTUAL PIXELS:
   - Inspect ALL recorded frames (including later frames in the timeline — do NOT pass an atom if an early frame
     looks fine but a later frame violates the invariant!).
   - Note that subsequent `INSPECT` lines may show `probe_diff` / `state_diff` (only keys changed since the
     previous `INSPECT`; unchanged keys retain their previous values, and `"<removed>"` only means a dynamic
     sub-object key was absent in that transient frame — NOT that the game deleted a public API field!).
   - For visual/HUD/camera/clipping checks, verify the ACTUAL rendered pixels in the attached screenshots — never
     assume visual correctness solely from numeric constants. When the timeline reports host-computed
     `pixel_diff_vs_prev` (`changed_pct`, `mae`, `max_ch_diff`) between consecutive screenshots (e.g. while paused),
     treat those metrics as ground truth: NEVER claim two screenshots are "visually unchanged" if `changed_pct >= 5%`
     or `mae >= 2.0`!
   - CHECKPOINT NOTATION: Labels like `C1–C10`, `C4起`, or `cp1–cp10` in atom text refer to **benchmark build
     rounds** (the evaluated artifact is the final build round `cpN`), NOT in-game ends, waves, or levels.
5. Answer `"yes"` (PASS) ONLY when `precondition_verified` is `true` AND the host-recorded runtime
   screenshots and/or exact `inspect` state values/deltas CLEARLY AND UNAMBIGUOUSLY satisfy the
   requirement.
   - NO VACUOUS / ZERO-STATE PASS: If the atom requires an active mechanic, scoring/combo change,
     resource depletion, or state transition, you MUST observe a real non-zero precondition and
     substantive runtime state delta (NEVER pass on `0 -> 0` or unchanged initial values!).
   - NO PURE STATIC INFERENCE: Source excerpts may ONLY corroborate runtime evidence (NEVER pass
     a runtime/visual/state-transition claim from source code + boot-only state alone without
     observing the target mechanic execute at runtime!).
6. Answer `"no"` (FAIL) ONLY when `precondition_verified` is `true` AND the game's actual recorded
   runtime behavior/rendering CLEARLY VIOLATES the requirement as written.
7. Answer `"unknown"` whenever evidence is incomplete, ambiguous, or the precondition/trigger
   was not clearly verified. NEVER guess.

Reply with ONE JSON object ONLY:
{
  "results": {
    "<atom_id>": {
      "precondition_verified": true | false,
      "evidence_complete": true | false,
      "answer": "yes" | "no" | "unknown",
      "evidence": "one concise sentence citing exact frames, values, or visual details",
      "missing": "what is missing if unknown (empty string when yes/no)",
      "confidence": "high" | "medium" | "low"
    }
  }
}
(Note: set `precondition_verified: false` ONLY when the required game state/trigger was NOT reached; if the state WAS reached but timeline/screenshot framing was incomplete or truncated, set `precondition_verified: true`, `evidence_complete: false`, and `answer: "unknown"`.)"""

TRAJECTORY_REPAIR_SYSTEM = """You are a 3D Browser Game Playwright Trajectory Debugger.
A genuine-input test scenario ran in Chromium, and one or more steps FAILED to reach their intended
game state (`steer` ended with `stopped: false`, `step_until` ended with `reached: false`, or an error occurred).

You are given:
- `game_summary`, `control_paradigm`, `boot_steps`, and `readonly_inspect_js` (populates `S.__probe`)
- The original scenario (`description`, `atom_ids`, `steps`)
- The actual host-recorded browser timeline showing where the player/state actually ended up

Your job: return ONE valid JSON object `{"steps": [ ... ]}` with a REPAIRED genuine-input `steps` array
(8–24 JSON object steps, NEVER plain strings, NEVER mutating game state) that fixes the trajectory:
- If the game stayed on `ready`/`title`, prepend `boot_steps`.
- If a `click` step had `clicked: false`, check its `clickable_candidates` list in the timeline and use the exact visible button text, `#id` selector, or `(x, y)` coordinates.
- If `steer` got stuck on an obstacle (pedestal/wall/pillar) or stalled, add an intermediate waypoint or offset before the target, or use heading-relative turning (`a`/`d` + `w`) if `control_paradigm` is `heading_turn`.
- If a key didn't register (e.g. `Shift` vs `ShiftLeft`), use the exact key name the game listens for.
- For simultaneous multi-key holds during an `inspect`, ALWAYS use `hold` -> `inspect` -> `unhold` (NEVER `keys`).
- If `step_until` waited passively for a moving entity (e.g. guard capture) and timed out, replace passive waiting with `steer` actively moving toward the target entity's live `(x, z)` coordinates from `S.__probe`.
- Keep `inspect` before/after key actions and `screenshot`/`burst` BEFORE and AFTER visual actions.
- NEVER reference `window`, `document`, `globalThis`, or `Function` inside `steer.control_js` — read ONLY from `S` and `mem`.
- Inside JSON string values (`expr`, `control_js`), use single quotes `'` (never unescaped `"`). All `dx`/`dy`/`x`/`y` must be plain numbers."""


def _safe(name: str) -> str:
    raw = str(name or "x")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).lstrip(".")
    if not cleaned or cleaned in {".", ".."}:
        cleaned = "x"
    if len(cleaned) > 48 or cleaned != raw:
        digest = hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
        return f"{cleaned[:48]}_{digest}"
    return cleaned


def _break_cycles(obj: Any, _seen: frozenset[int] = frozenset()) -> Any:
    if isinstance(obj, dict):
        oid = id(obj)
        if oid in _seen:
            return "[Circular]"
        nxt = _seen | {oid}
        return {k: _break_cycles(v, nxt) for k, v in obj.items()}
    if isinstance(obj, list):
        oid = id(obj)
        if oid in _seen:
            return "[Circular]"
        nxt = _seen | {oid}
        return [_break_cycles(v, nxt) for v in obj]
    if isinstance(obj, tuple):
        oid = id(obj)
        if oid in _seen:
            return "[Circular]"
        nxt = _seen | {oid}
        return tuple(_break_cycles(v, nxt) for v in obj)
    return obj


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        text = json.dumps(obj, ensure_ascii=False, indent=2)
    except ValueError:
        text = json.dumps(_break_cycles(obj), ensure_ascii=False, indent=2)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# Two fresh browser contexts do not rasterize bit-exactly: GPU/dither noise changes PNG bytes (and a handful of edge
# pixels) even when replayed state is identical, so byte hashes alone report "frames differ" for visually identical
# replays. replay_compare therefore also compares decoded pixels: a pixel counts only when some RGB channel differs by
# more than _REPLAY_PIXEL_TOL, and a pair is render-equivalent when at most _REPLAY_NOISE_PX such pixels remain.
_REPLAY_PIXEL_TOL = 16
_REPLAY_NOISE_PX = 16
_PIXEL_DIFF_JS = r"""async ([a, b, tol]) => {
  const dec = async (s) => {
    const bin = atob(s); const u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return await createImageBitmap(new Blob([u], {type: 'image/png'}), {colorSpaceConversion: 'none', premultiplyAlpha: 'none'});
  };
  const ia = await dec(a), ib = await dec(b);
  if (ia.width !== ib.width || ia.height !== ib.height) return {size_mismatch: [[ia.width, ia.height], [ib.width, ib.height]]};
  const w = ia.width, h = ia.height;
  const px = (img) => { const c = new OffscreenCanvas(w, h); const g = c.getContext('2d', {willReadFrequently: true}); g.drawImage(img, 0, 0); return g.getImageData(0, 0, w, h).data; };
  const da = px(ia), db = px(ib);
  let diff = 0, over = 0, maxd = 0;
  for (let i = 0; i < da.length; i += 4) {
    const d = Math.max(Math.abs(da[i] - db[i]), Math.abs(da[i + 1] - db[i + 1]), Math.abs(da[i + 2] - db[i + 2]));
    if (d) { diff++; if (d > maxd) maxd = d; if (d > tol) over++; }
  }
  return {px: w * h, diff_px: diff, over_tol_px: over, max_delta: maxd};
}"""


async def _replay_pixel_diffs(page: Any, pairs: list[tuple[Path, Path]]) -> list[dict[str, Any]] | None:
    """Pixel-compare paired replay screenshots in a throwaway context of the same browser (never the game page)."""
    browser = getattr(getattr(page, "context", None), "browser", None)
    if browser is None or not pairs:
        return None
    ctx = None
    try:
        ctx = await browser.new_context()
        pg = await ctx.new_page()
        out: list[dict[str, Any]] = []
        for pa, pb in pairs:
            try:
                r = await pg.evaluate(
                    _PIXEL_DIFF_JS,
                    [base64.b64encode(pa.read_bytes()).decode("ascii"), base64.b64encode(pb.read_bytes()).decode("ascii"), _REPLAY_PIXEL_TOL],
                )
            except Exception as exc:  # noqa: BLE001 - one undecodable pair must not sink the replay event
                r = {"error": str(exc)[:120]}
            out.append({"shot": pa.name, **(r if isinstance(r, dict) else {"error": "non-object result"})})
        return out
    except Exception:  # noqa: BLE001 - pixel stats are advisory; byte hashes stay authoritative for shots_identical
        return None
    finally:
        if ctx is not None:
            try:
                await asyncio.wait_for(ctx.close(), timeout=10)
            except Exception:  # noqa: BLE001
                pass


# A real switch to another tab/window, as the page sees it: a trusted window `blur` (document.hasFocus() false), for a tab
# also document.hidden + `visibilitychange`, no keyup/mouseup for input released on the other page, and a trusted `focus`
# on return. With focus emulation off for this page only, minimizing its window yields the trusted blur/focus pair in
# headless Chromium (other pages keep emulated focus); headless cannot hide a page, so tab visibility is emulated.
_SWALLOW_ON_JS = r"""() => {
  if (window.__arenaSwallowOff) return;
  const kill = (e) => { e.stopImmediatePropagation(); e.preventDefault(); };
  const types = ['keyup', 'mouseup', 'pointerup', 'click', 'auxclick', 'contextmenu'];
  for (const t of types) window.addEventListener(t, kill, true);
  window.__arenaSwallowOff = () => { for (const t of types) window.removeEventListener(t, kill, true); delete window.__arenaSwallowOff; };
}"""
_SWALLOW_OFF_JS = "() => { if (typeof window.__arenaSwallowOff === 'function') window.__arenaSwallowOff(); }"
_HIDE_JS = r"""() => { const d = document;
  try { Object.defineProperty(d, 'hidden', {configurable: true, get: () => true}); } catch (_) {}
  try { Object.defineProperty(d, 'visibilityState', {configurable: true, get: () => 'hidden'}); } catch (_) {}
  d.dispatchEvent(new Event('visibilitychange')); }"""
_SHOW_JS = r"""() => { const d = document;
  for (const k of ['hidden', 'visibilityState']) { if (Object.prototype.hasOwnProperty.call(d, k)) { try { delete d[k]; } catch (_) {} } }
  d.dispatchEvent(new Event('visibilitychange')); }"""
_FAKE_BLUR_JS = r"""() => { try { Object.defineProperty(document, 'hasFocus', {configurable: true, writable: true, value: () => false}); } catch (_) {}
  window.dispatchEvent(new FocusEvent('blur')); }"""
_FAKE_FOCUS_JS = r"""() => { if (Object.prototype.hasOwnProperty.call(document, 'hasFocus')) { try { delete document.hasFocus; } catch (_) {} }
  window.dispatchEvent(new FocusEvent('focus')); }"""
_FOCUS_STATE_JS = "() => ({hidden: document.hidden, visibilityState: document.visibilityState, hasFocus: document.hasFocus()})"


async def _wait_focus(page: Any, want: bool) -> bool:
    for _ in range(12):
        await asyncio.sleep(0.05)
        if bool(await page.evaluate("document.hasFocus()")) is want:
            return True
    return False


async def _focus_switch(page: Any, mode: str, held_keys: list[str], frames: int) -> dict[str, Any]:
    tab = mode != "window"
    rec: dict[str, Any] = {"mode": "tab" if tab else "window"}
    cdp: Any = None
    win: Any = None
    # The user lets go of held keys/buttons on the other page, so this page never receives keyup/mouseup. Release them
    # through the swallow guard BEFORE leaving: the page sees nothing either way, Playwright's pressed-key state is reset
    # (a fresh press after return is not reported as an auto-repeat), and no input is injected while the window is away
    # (injected input would hand focus straight back).
    await page.evaluate(_SWALLOW_ON_JS)
    for k in held_keys:
        try:
            await page.keyboard.up(k)
        except Exception:  # noqa: BLE001
            pass
    try:
        await page.mouse.up()
    except Exception:  # noqa: BLE001
        pass
    trusted_blur = False
    try:
        cdp = await page.context.new_cdp_session(page)
        await cdp.send("Emulation.setFocusEmulationEnabled", {"enabled": False})
        win = (await cdp.send("Browser.getWindowForTarget"))["windowId"]
        await cdp.send("Browser.setWindowBounds", {"windowId": win, "bounds": {"windowState": "minimized"}})
        trusted_blur = await _wait_focus(page, False)
    except Exception as exc:  # noqa: BLE001
        rec["trusted_error"] = str(exc)[:120]
    if not trusted_blur:
        await page.evaluate(_FAKE_BLUR_JS)
    if tab:
        await page.evaluate(_HIDE_JS)
    rec["away_state"] = await page.evaluate(_FOCUS_STATE_JS)
    await page.evaluate(f"window.__step({int(frames)})")
    if tab:
        await page.evaluate(_SHOW_JS)
    trusted_focus = False
    if trusted_blur and cdp is not None:
        try:
            await cdp.send("Browser.setWindowBounds", {"windowId": win, "bounds": {"windowState": "normal"}})
            await page.bring_to_front()
            trusted_focus = await _wait_focus(page, True)
        except Exception as exc:  # noqa: BLE001
            rec["trusted_error"] = str(exc)[:120]
    if cdp is not None:
        try:
            await cdp.send("Emulation.setFocusEmulationEnabled", {"enabled": True})
            await cdp.detach()
        except Exception:  # noqa: BLE001
            pass
    if not trusted_focus:
        await page.evaluate(_FAKE_FOCUS_JS)
    await asyncio.sleep(0.1)
    await page.evaluate(_SWALLOW_OFF_JS)
    rec.update(trusted_blur=trusted_blur, trusted_focus=trusted_focus, back_state=await page.evaluate(_FOCUS_STATE_JS))
    return rec


def _track_pressed_keys(page: Any) -> set[str]:
    """Mirror Playwright's per-page pressed-key set; returns the live set of keys sent down and not yet up.

    Playwright reports a keydown for a key it still believes is down as an auto-repeat (KeyboardEvent.repeat).
    `page.keyboard` is one object per page, so wrapping its down/up here covers every scenario op.
    """
    kb = page.keyboard
    pressed: set[str] = set()
    orig_down, orig_up = kb.down, kb.up

    async def _down(key: str, *args: Any, **kwargs: Any) -> None:
        await orig_down(key, *args, **kwargs)
        pressed.add(key)

    async def _up(key: str, *args: Any, **kwargs: Any) -> None:
        pressed.discard(key)
        await orig_up(key, *args, **kwargs)

    kb.down, kb.up = _down, _up
    return pressed


async def _release_keys_across_navigation(page: Any, pressed: set[str]) -> list[str]:
    """Release keys left down by a mid-step navigation.

    Reset Playwright's key state so later presses reach the new document
    as fresh keydown events. Suppress the unmatched keyup events there.
    """
    stale = sorted(pressed)
    if not stale:
        return stale
    try:
        await page.evaluate(_SWALLOW_ON_JS)
    except Exception:  # noqa: BLE001
        pass
    for k in stale:
        try:
            await page.keyboard.up(k)
        except Exception:  # noqa: BLE001
            pass
    pressed.clear()
    try:
        await page.evaluate(_SWALLOW_OFF_JS)
    except Exception:  # noqa: BLE001
        pass
    return stale


def _render_equivalent(diffs: list[dict[str, Any]] | None, n_pairs: int) -> bool | None:
    if not diffs or len(diffs) != n_pairs:
        return None
    if any(d.get("size_mismatch") for d in diffs):
        return False
    if any("over_tol_px" not in d for d in diffs):
        return None
    return all(int(d["over_tol_px"]) <= _REPLAY_NOISE_PX for d in diffs)


def _compute_image_pixel_diff(prev_path: Path, cur_path: Path, *, thresh: int = 8) -> dict[str, float | int] | None:
    """Compute host-verified RGB pixel diff metrics between two consecutive screenshots.

    Uses Pillow if available; returns None on decode/size mismatch so callers remain fail-safe.
    """
    try:
        from PIL import Image, ImageChops
    except Exception:
        return None
    try:
        with Image.open(prev_path) as im1, Image.open(cur_path) as im2:
            a = im1.convert("RGB")
            b = im2.convert("RGB")
            if a.size != b.size:
                return None
            diff = ImageChops.difference(a, b)
            raw = diff.tobytes()
            n_pixels = a.size[0] * a.size[1]
            if n_pixels <= 0:
                return None
            max_ch = max(raw) if raw else 0
            mae = sum(raw) / float(len(raw)) if raw else 0.0
            # Count pixels where any RGB channel differs by > thresh
            r_b = raw[0::3]
            g_b = raw[1::3]
            b_b = raw[2::3]
            changed = sum(1 for r, g, bl in zip(r_b, g_b, b_b) if r > thresh or g > thresh or bl > thresh)
            return {
                "changed_pct": round(changed / n_pixels * 100.0, 2),
                "mae": round(mae, 3),
                "max_ch_diff": int(max_ch),
            }
    except Exception:
        return None


def _key_to_dom_code(key: str) -> str:
    """Best-effort DOM KeyboardEvent.code mapping for synthetic e.repeat=true dispatch."""
    k = str(key or "")
    if len(k) == 1 and k.isalpha():
        return f"Key{k.upper()}"
    if len(k) == 1 and k.isdigit():
        return f"Digit{k}"
    if k == " ":
        return "Space"
    return k


def _norm_conf(v: Any) -> str | None:
    s = str(v or "").strip().lower()
    return s if s in {"high", "medium", "low"} else None


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None or isinstance(v, bool):
        return default
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except Exception:
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    return int(round(_safe_float(v, float(default))))


def _compact_json_obj(obj: Any, *, max_list: int = 10, max_str: int = 180, depth: int = 0) -> Any:
    """Recursively shrink oversized arrays/strings while preserving ALL dict keys and scalar values."""
    if depth > 6:
        return "<depth>"
    if isinstance(obj, dict):
        return {str(k): _compact_json_obj(v, max_list=max_list, max_str=max_str, depth=depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        n = len(obj)
        if n <= max_list:
            return [_compact_json_obj(v, max_list=max_list, max_str=max_str, depth=depth + 1) for v in obj]
        head_n = max(2, max_list - 3)
        head = [_compact_json_obj(v, max_list=max_list, max_str=max_str, depth=depth + 1) for v in obj[:head_n]]
        tail = [_compact_json_obj(v, max_list=max_list, max_str=max_str, depth=depth + 1) for v in obj[-2:]]
        return head + [f"...({n - head_n - 2} more of {n})..."] + tail
    if isinstance(obj, str) and len(obj) > max_str:
        return obj[:max_str] + f"...(len={len(obj)})"
    if isinstance(obj, float):
        return round(obj, 4)
    return obj


def _json_diff(prev: Any, curr: Any, *, depth: int = 0) -> Any:
    """Compute a compact structural diff between two JSON-like snapshots."""
    if prev == curr:
        return {} if isinstance(curr, dict) else None
    if isinstance(prev, dict) and isinstance(curr, dict) and depth < 3:
        diff: dict[str, Any] = {}
        for k, v in curr.items():
            if k not in prev:
                diff[k] = v
            elif prev[k] != v:
                if isinstance(prev[k], dict) and isinstance(v, dict):
                    sub = _json_diff(prev[k], v, depth=depth + 1)
                    if sub:
                        diff[k] = sub
                else:
                    diff[k] = v
        for k in prev:
            if k not in curr:
                diff[k] = "<removed>"
        return diff
    return curr


_IMAGE_MAGIC_PREFIXES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")
_MAX_SHOT_BYTES = 10 * 1024 * 1024


def _is_valid_shot_file(shot: dict[str, Any], allowed_dir: Path | None = None) -> bool:
    raw_path = shot.get("path")
    if not raw_path:
        return False
    try:
        p = Path(str(raw_path))
        resolved = p.resolve(strict=True)
        if not resolved.is_file():
            return False
        if allowed_dir is not None:
            base = allowed_dir.resolve(strict=True)
            resolved.relative_to(base)
        st = resolved.stat()
        if st.st_size <= 0 or st.st_size > _MAX_SHOT_BYTES:
            return False
        with resolved.open("rb") as fh:
            head = fh.read(16)
        if not any(head.startswith(m) for m in _IMAGE_MAGIC_PREFIXES):
            return False
        expected_sha = shot.get("sha256")
        if isinstance(expected_sha, str) and expected_sha:
            if _file_sha256(resolved) != expected_sha:
                return False
        return True
    except Exception:
        return False


def select_strided_shots(
    shots: list[dict[str, Any]],
    limit: int = 8,
    *,
    allowed_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Select up to `limit` verified image screenshots strided chronologically, keeping first & last."""
    valid = [s for s in (shots or []) if isinstance(s, dict) and _is_valid_shot_file(s, allowed_dir=allowed_dir)]
    if len(valid) <= limit:
        return valid
    if limit <= 1:
        return valid[-1:]
    idxs = sorted({round(i * (len(valid) - 1) / (limit - 1)) for i in range(limit)})
    return [valid[i] for i in idxs]


def format_scenario_timeline_for_judge(
    pack: dict[str, Any],
    *,
    max_chars: int = 48000,
    max_probe_chars: int = 4500,
    max_state_chars: int = 2400,
) -> str:
    """Format a lossless, diff-compressed timeline so captured probe/arena_state fields
    and errors are never silently dropped before judging."""
    ev_lines: list[str] = []
    prev_probe: Any = None
    prev_probe_frame: int | None = None
    prev_state: Any = None
    prev_state_frame: int | None = None

    for e in pack.get("events") or []:
        op = e.get("op")
        f = e.get("frame")
        if op == "reload":
            prev_probe = None
            prev_probe_frame = None
            prev_state = None
            prev_state_frame = None
            ev_lines.append(f"[f={f} RELOAD] {json.dumps({k: v for k, v in e.items() if k not in {'frame', 'op'}}, ensure_ascii=False)}")
            continue

        if op == "inspect":
            parts: list[str] = []
            raw_probe = e.get("probe")
            comp_probe = _compact_json_obj(raw_probe, max_list=16) if raw_probe is not None else None
            raw_state = e.get("arena_state")
            comp_state = _compact_json_obj(raw_state, max_list=16) if isinstance(raw_state, dict) and raw_state else None

            if comp_probe is not None:
                full_pr = json.dumps(comp_probe, ensure_ascii=False)
                if prev_probe is None or len(full_pr) <= 1100:
                    parts.append(f"probe={full_pr[:max_probe_chars]}")
                else:
                    pdiff = _json_diff(prev_probe, comp_probe)
                    if not pdiff:
                        parts.append(f"probe_diff=(UNCHANGED from f={prev_probe_frame})")
                    else:
                        parts.append(
                            f"probe_diff(vs f={prev_probe_frame})={json.dumps(pdiff, ensure_ascii=False)[:max_probe_chars]}"
                        )
                prev_probe = comp_probe
                prev_probe_frame = f
            elif e.get("probe_error"):
                parts.append(f"probe_error={e.get('probe_error')}")
            else:
                parts.append("probe=null")

            if comp_state is not None:
                full_st = json.dumps(comp_state, ensure_ascii=False)
                # Keep full compacted state on first inspect (or if probe is absent), diff thereafter
                st_budget = max_state_chars if comp_probe is None else min(max_state_chars, 2800)
                if prev_state is None or len(full_st) <= 650:
                    parts.append(f"arena_state={full_st[:st_budget]}")
                else:
                    sdiff = _json_diff(prev_state, comp_state)
                    if not sdiff:
                        parts.append(f"state_diff=(UNCHANGED from f={prev_state_frame})")
                    else:
                        parts.append(
                            f"state_diff(vs f={prev_state_frame})={json.dumps(sdiff, ensure_ascii=False)[:st_budget]}"
                        )
                prev_state = comp_state
                prev_state_frame = f

            if e.get("audio_log"):
                parts.append(f"audio={json.dumps(e.get('audio_log'), ensure_ascii=False)[:700]}")
            if e.get("probe_error") and comp_probe is not None:
                parts.append(f"probe_error={e.get('probe_error')}")
            ev_lines.append(f"[f={f} INSPECT {e.get('label')}] " + " | ".join(parts))
        elif op == "replay_compare":
            rc_summary = {
                "label": e.get("label"),
                "steps_count": e.get("steps_count"),
                "identical": e.get("identical"),
                "shots_compared": e.get("shots_compared"),
                "shots_identical": e.get("shots_identical"),
                **(
                    {
                        "shots_render_equivalent": e.get("shots_render_equivalent"),
                        "shots_note": (
                            "shots_identical compares PNG bytes, which differ across fresh browser contexts from GPU rasterization noise; "
                            f"shots_render_equivalent=true means every paired frame matches within {_REPLAY_PIXEL_TOL}/255 per channel "
                            f"except at most {_REPLAY_NOISE_PX} pixels (visually identical); false means visible differences "
                            "(see shot_pixel_diff: over_tol_px/max_delta per differing frame)"
                        ),
                        "shot_pixel_diff": [d for d in (e.get("shot_pixel_diff") or []) if d.get("diff_px") or d.get("error") or d.get("size_mismatch")][:6],
                    }
                    if e.get("shots_identical") is False
                    else {}
                ),
                "shots_count": e.get("shots_count"),
                "diff": _compact_json_obj(e.get("diff"), max_list=6, max_str=120),
                "run_a_final": _compact_json_obj(e.get("run_a_final"), max_list=6, max_str=120),
                "run_b_final": _compact_json_obj(e.get("run_b_final"), max_list=6, max_str=120),
                **({"sub_run_errors": e.get("sub_run_errors")} if e.get("sub_run_errors") else {}),
            }
            ev_lines.append(f"[f={f} REPLAY_COMPARE] {json.dumps(rc_summary, ensure_ascii=False)[:2200]}")
        elif op == "blur_focus":
            fs = {k: e.get(k) for k in ("label", "mode", "frames", "held_before_blur", "keyup_suppressed", "trusted_blur", "trusted_focus", "away_state", "trusted_error") if e.get(k) is not None}
            tab = e.get("mode", "tab") != "window"
            blur_src = "trusted window blur" if e.get("trusted_blur") else "synthetic window blur (isTrusted=false; the real focus change failed)"
            focus_src = "a trusted focus" if e.get("trusted_focus") else "a synthetic focus (isTrusted=false)"
            fs["harness_note"] = (
                f"the user switched to another {'browser tab' if tab else 'app window'} for {e.get('frames')} frames and came back: "
                f"this page's window lost focus ({blur_src}, document.hasFocus()=false)"
                + (", and the page was hidden (document.hidden=true + visibilitychange; emulated with isTrusted=false because headless Chromium cannot hide a page)" if tab else ", the page stayed visible")
                + "; keys/buttons held before the switch were released on the other page, so no keyup/mouseup reached this page; "
                f"on return {'visibilitychange then ' if tab else ''}{focus_src} fired with no new keydown/mousedown, and a later press of the same key is a fresh keydown (repeat=false)"
            )
            ev_lines.append(f"[f={f} FOCUS_SWITCH] {json.dumps(fs, ensure_ascii=False)[:1400]}")
        elif op == "sample_60hz":
            s60 = {
                "label": e.get("label"),
                "keys": e.get("keys"),
                "frames": e.get("frames"),
                "every": e.get("every"),
                "samples_count": e.get("samples_count"),
                "numeric_stats": _compact_json_obj(e.get("numeric_stats"), max_list=6, max_str=100),
                "keyframes": _compact_json_obj(e.get("keyframes"), max_list=8, max_str=100),
            }
            ev_lines.append(f"[f={f} SAMPLE_60HZ] {json.dumps(s60, ensure_ascii=False)[:2600]}")
        else:
            extra = {k: v for k, v in e.items() if k not in {"frame", "op", "path"}}
            if "prev_probe" in extra and "end_probe" in extra and extra["prev_probe"] is not None and extra["end_probe"] is not None:
                p_prev = _compact_json_obj(extra.pop("prev_probe"), max_list=8, max_str=120)
                p_end = _compact_json_obj(extra.pop("end_probe"), max_list=8, max_str=120)
                extra["probe_diff"] = _json_diff(p_prev, p_end)
                extra["end_probe"] = p_end
                ev_lines.append(f"[f={f} {str(op).upper()}] {json.dumps(extra, ensure_ascii=False)[:2000]}")
            else:
                for pk_key in ("prev_probe", "end_probe"):
                    if pk_key in extra and extra[pk_key] is not None:
                        extra[pk_key] = _compact_json_obj(extra[pk_key], max_list=8, max_str=120)
                ev_lines.append(f"[f={f} {str(op).upper()}] {json.dumps(extra, ensure_ascii=False)[:1400]}")

    if pack.get("errors"):
        ev_lines.append("SCENARIO_EXECUTION_ERRORS: " + " ; ".join(str(x)[:200] for x in pack["errors"][:8]))

    joined = "\n".join(ev_lines)
    if len(joined) <= max_chars:
        return joined
    # Preserve head (baseline) AND tail (outcomes) rather than cutting off the end!
    head_n = int(max_chars * 0.45)
    tail_n = max_chars - head_n - 60
    return joined[:head_n] + "\n...<MIDDLE TIMELINE EVENTS OMITTED FOR LENGTH>...\n" + joined[-tail_n:]


_KEY_ALIAS_MAP = {
    "pgup": "PageUp",
    "pageup": "PageUp",
    "pgdn": "PageDown",
    "pagedown": "PageDown",
    "esc": "Escape",
    "del": "Delete",
    "spacebar": "Space",
    "return": "Enter",
}


def _normalize_step_keys(keys: Any) -> list[str]:
    if not isinstance(keys, list):
        return []
    out: list[str] = []
    for k in keys:
        ks = str(k or "").strip()
        if not ks:
            continue
        out.append(_KEY_ALIAS_MAP.get(ks.lower(), ks))
    return out


def _sanitize_scenario_steps(steps: list[Any]) -> list[dict[str, Any]]:
    """Sanitize LLM-generated step dicts before execution (fix empty clicks, bad numeric fields, S.__arena_state, key aliases)."""
    out: list[dict[str, Any]] = []
    for st in steps or []:
        if not isinstance(st, dict):
            continue
        item = dict(st)
        op = str(item.get("op") or item.get("tool") or "").strip().lower()
        if not op:
            continue
        item["op"] = op
        if "keys" in item and isinstance(item.get("keys"), list):
            item["keys"] = _normalize_step_keys(item["keys"])
        if op == "click":
            t_str = str(item.get("text") or "").strip()
            sel = item.get("selector")
            if not t_str and not sel and (item.get("x") is None or item.get("y") is None):
                # Empty click intent = click canvas center to focus / acquire pointer lock
                item["x"] = 640
                item["y"] = 360
        elif op == "mouse":
            for k in ("dx", "dy"):
                if k in item:
                    item[k] = _safe_float(item.get(k), 0.0)
            for k in ("x", "y"):
                if item.get(k) is not None:
                    item[k] = _safe_float(item.get(k), 640.0 if k == "x" else 360.0)
        elif op == "step_until":
            for k in ("expr", "condition", "js"):
                if isinstance(item.get(k), str) and "__arena_state" in item[k]:
                    item[k] = re.sub(r"\bS\.__arena_state\b", "S", item[k])
        elif op == "steer":
            for k in ("control_js", "js", "code"):
                if isinstance(item.get(k), str) and "__arena_state" in item[k]:
                    item[k] = re.sub(r"\bS\.__arena_state\b", "S", item[k])
        elif op == "replay_compare":
            sub = _sanitize_scenario_steps(item.get("steps") or [])
            # Disallow nested replay_compare to prevent recursion
            item["steps"] = [s for s in sub if s.get("op") != "replay_compare"][:20]
        out.append(item)
    return out


def _compact_events_for_repair(pack: dict[str, Any]) -> str:
    return format_scenario_timeline_for_judge(pack, max_chars=9000, max_probe_chars=900, max_state_chars=500)


def _is_nav_context_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "execution context was destroyed" in msg
        or "most likely because of a navigation" in msg
        or "cannot find context with specified id" in msg
    )


def _is_pv_true_ec_false_unknown(verdict: dict[str, Any] | None) -> bool:
    if not isinstance(verdict, dict) or verdict.get("status") != "UNKNOWN":
        return False
    slots = verdict.get("slots") or []
    if not slots:
        return False
    return (
        all(s.get("status") == "UNKNOWN" for s in slots)
        and any(s.get("precondition_verified") is True for s in slots)
        and any(s.get("evidence_complete") is False for s in slots)
    )


def _scenario_missed_goal_labels(pack: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    for e in pack.get("events") or []:
        if e.get("op") == "steer" and not e.get("stopped"):
            labels.add(f"steer:{e.get('label')}")
        elif e.get("op") == "step_until" and not e.get("reached"):
            labels.add(f"step_until:{e.get('label')}")
        elif e.get("op") == "click" and e.get("clicked") is False:
            labels.add(f"click:{str(e.get('text') or '')[:40]}")
    for i, err in enumerate((pack.get("errors") or [])[:3]):
        labels.add(f"err:{str(err)[:60]}")
    return labels


def _scenario_missed_goals(pack: dict[str, Any]) -> list[str]:
    misses: list[str] = []
    for e in pack.get("events") or []:
        if e.get("op") == "steer" and not e.get("stopped"):
            flags = []
            if e.get("stalled"):
                flags.append("stalled")
            if e.get("timed_out"):
                flags.append("timed_out")
            if e.get("zero_input_frames"):
                flags.append(f"zero_input={e.get('zero_input_frames')}f")
            if "last_keys" in e:
                flags.append(f"last_keys={e.get('last_keys')}")
            flag_s = f" ({', '.join(flags)})" if flags else ""
            ep_s = ""
            if e.get("end_probe") is not None:
                ep_s = f" end_probe={json.dumps(_compact_json_obj(e['end_probe'], max_list=4, max_str=60), ensure_ascii=False)[:180]}"
            misses.append(f"steer({e.get('label')}) stopped=False{flag_s} after {e.get('stepped')}f{ep_s}")
        elif e.get("op") == "step_until" and not e.get("reached"):
            flags = []
            if e.get("stalled"):
                flags.append("stalled")
            if e.get("timed_out"):
                flags.append("timed_out")
            if e.get("expr_error"):
                flags.append(f"expr_error={e.get('expr_error')}")
            flag_s = f" ({', '.join(flags)})" if flags else ""
            ep_s = ""
            if e.get("end_probe") is not None:
                ep_s = f" end_probe={json.dumps(_compact_json_obj(e['end_probe'], max_list=4, max_str=60), ensure_ascii=False)[:180]}"
            misses.append(f"step_until({e.get('label')}) reached=False{flag_s} expr={e.get('expr')}{ep_s}")
        elif e.get("op") == "click" and e.get("clicked") is False:
            cands = e.get("clickable_candidates") or []
            cand_hint = f" candidates={cands[:4]}" if cands else ""
            misses.append(f"click({e.get('text')}) clicked=False{cand_hint}")
    for err in (pack.get("errors") or [])[:3]:
        misses.append(f"error: {err}")
    return misses


async def _smoke_check_inspect_and_boot(
    pool: LeanBrowserPool,
    patched_html: str,
    inspect_js: str,
    boot_steps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Quick (<3s) pre-flight check in Chromium to confirm `readonly_inspect_js` works cleanly
    and returns a non-null object before executing all scenarios. When at most a quarter of its
    fields hold data even after the boot steps while `window.__arena_state` is readable, the probe
    fails too, so SMOKE-REPAIR gets the state's keys to read from instead of silent nulls."""
    from urllib.parse import urlsplit

    inspect_err = _check_probe_js_readonly(inspect_js) if inspect_js else "empty inspect_js"
    if inspect_err is not None:
        return {"ok": False, "error": f"inspect_rejected: {inspect_err}", "probe": None}

    try:
        async with pool.new_context(viewport={"width": 1280, "height": 720}) as (context, url):
            await context.add_init_script(STEPPED_CLOCK_JS)
            page = await context.new_page()
            entry_url_path = urlsplit(url).path

            async def _intercept(route: Any) -> None:
                req = route.request
                if req.resource_type == "document" and urlsplit(req.url).path == entry_url_path:
                    await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=patched_html)
                else:
                    await route.continue_()

            await page.route("**/*", _intercept)
            await page.goto(url, wait_until="load", timeout=30000)
            await settle(page)
            await page.evaluate("window.__step(20)")

            pr = await page.evaluate(_SMOKE_PROBE_JS, inspect_js)
            if not isinstance(pr, dict) or not pr.get("ok"):
                return {"ok": False, "error": (pr or {}).get("err") or "probe_failed", "probe": None}
            probe = pr.get("value")
            live, total = _probe_liveness(probe)
            if total >= 3 and live * 4 <= total:
                # Title screens legitimately hold nulls: judge liveness only after the boot steps.
                await _smoke_run_boot(page, boot_steps)
                pr2 = await page.evaluate(_SMOKE_PROBE_JS, inspect_js)
                if isinstance(pr2, dict) and pr2.get("ok"):
                    probe = pr2.get("value")
                    live, total = _probe_liveness(probe)
                if total >= 3 and live * 4 <= total:
                    arena = await page.evaluate(
                        "() => { try { const a = window.__arena_state; if (!a || typeof a !== 'object') return null;"
                        " return {keys: Object.keys(a).slice(0, 40), sample: JSON.stringify(a).slice(0, 900)}; } catch (_) { return null; } }"
                    )
                    if isinstance(arena, dict) and len(arena.get("keys") or []) >= 3:
                        return {
                            "ok": False,
                            "error": (
                                f"probe_mostly_null: after boot_steps only {live}/{total} probe fields hold data "
                                f"(closure variables the bridge cannot reach read as null), but window.__arena_state "
                                f"is readable here with keys {arena['keys']}; sample: {arena.get('sample')}. "
                                "Read those values from window.__arena_state (const _A = window.__arena_state || {};) "
                                "and keep closure reads only for details it lacks."
                            ),
                            "probe": probe,
                        }
                    # Without __arena_state, inspect other globals for read-only state exports.
                    app = await page.evaluate(_APP_GLOBALS_JS)
                    if isinstance(app, list) and app:
                        listing = "; ".join(f"window.{g['name']} keys {g['keys']}" for g in app)
                        return {
                            "ok": False,
                            "error": (
                                f"probe_mostly_null: after boot_steps only {live}/{total} probe fields hold data "
                                "(closure variables the bridge cannot reach read as null) and window.__arena_state is "
                                f"absent, but the game publishes its own objects on window: {listing}. Read the "
                                "state from those objects (e.g. const _G = window.<name> || {};) and keep closure "
                                "reads only for details they lack."
                            ),
                            "probe": probe,
                        }
            return {"ok": True, "error": None, "probe": probe}
    except Exception as exc:
        return {"ok": False, "error": f"smoke_exception: {type(exc).__name__}: {exc}", "probe": None}


# Objects the game itself put on window: own properties a blank same-origin frame lacks, minus the harness's
# own globals, keeping plain objects with at least three enumerable keys (getters included, never invoked).
_APP_GLOBALS_JS = r"""() => {
  try {
    const f = document.createElement('iframe'); f.style.display = 'none'; document.documentElement.appendChild(f);
    const base = new Set(Object.getOwnPropertyNames(f.contentWindow)); f.remove();
    const harness = /^(__step|__eval_bridge|__arena|__det|__snapshot|__THREE__|THREE$|webkit|on)/;
    const out = [];
    for (const k of Object.getOwnPropertyNames(window)) {
      if (base.has(k) || harness.test(k)) continue;
      const d = Object.getOwnPropertyDescriptor(window, k);
      if (!d || !('value' in d)) continue;
      const v = d.value;
      if (!v || typeof v !== 'object' || v === window || (typeof Node === 'function' && v instanceof Node)) continue;
      let keys; try { keys = Object.keys(v); } catch (_) { continue; }
      if (keys.length < 3) continue;
      out.push({name: k, keys: keys.slice(0, 30)});
      if (out.length >= 6) break;
    }
    return out;
  } catch (_) { return null; }
}"""


_SMOKE_PROBE_JS = """(code) => {
  try {
    const val = (typeof window.__eval_bridge === 'function')
      ? window.__eval_bridge('(' + code + ')')
      : (new Function('return (' + code + ')'))();
    if (val === undefined || val === null) return {ok: false, err: 'probe returned null/undefined'};
    const seen = new WeakSet();
    const s = JSON.stringify(val, (k, v) => {
      if (typeof v === 'number') return Number.isFinite(v) ? Math.round(v * 10000) / 10000 : String(v);
      if (v && typeof v === 'object') { if (seen.has(v)) return '[Circular]'; seen.add(v); }
      return v;
    });
    // Parse the full serialization to avoid truncating a JSON value.
    return {ok: true, value: s ? JSON.parse(s) : null};
  } catch (e) {
    return {ok: false, err: String(e).slice(0, 240)};
  }
}"""


def _probe_liveness(probe: Any) -> tuple[int, int]:
    """(fields holding data, fields) over the probe's top-level keys, `audio_len` excluded. A field
    holds data when some leaf below it is neither null nor an empty string/array/object; numbers
    (0 included) and booleans count."""
    def has_leaf(v: Any) -> bool:
        if v is None or v == "" or v == [] or v == {}:
            return False
        if isinstance(v, dict):
            return any(has_leaf(x) for x in v.values())
        if isinstance(v, list):
            return any(has_leaf(x) for x in v)
        return True

    if not isinstance(probe, dict):
        return 0, 0
    keys = [k for k in probe if k != "audio_len"]
    return sum(1 for k in keys if has_leaf(probe[k])), len(keys)


async def _smoke_run_boot(page: Any, boot_steps: list[dict[str, Any]]) -> None:
    """Replay the plan's boot steps (keys / click / step) the way scenarios do; best effort."""
    for st in (boot_steps or [])[:4]:
        op = str(st.get("op") or "").strip().lower()
        try:
            if op == "keys":
                ks = expand_keys(st.get("keys") or [])[:6]
                frames = min(max(1, _safe_int(st.get("frames"), 10)), 600)
                for k in ks:
                    await page.keyboard.down(k)
                await page.evaluate(f"window.__step({frames})")
                for k in reversed(ks):
                    await page.keyboard.up(k)
                await page.evaluate("window.__step(2)")
            elif op == "click":
                t_str = str(st.get("text") or "").strip()
                if t_str:
                    await page.evaluate(
                        """(needle) => {
                          const low = needle.toLowerCase();
                          for (const el of document.querySelectorAll('button, [role="button"], a, div, span')) {
                            const txt = (el.innerText || el.textContent || '').trim();
                            if (txt && txt.length < 80 && txt.toLowerCase().includes(low)) {
                              const r = el.getBoundingClientRect();
                              if (r.width > 4 && r.height > 4) { el.click(); return true; }
                            }
                          }
                          return false;
                        }""",
                        t_str,
                    )
                elif st.get("x") is not None and st.get("y") is not None:
                    await page.mouse.click(_safe_float(st.get("x"), 640.0), _safe_float(st.get("y"), 360.0))
                frames = min(max(0, _safe_int(st.get("frames"), 15)), 300)
                if frames:
                    await page.evaluate(f"window.__step({frames})")
            elif op == "step":
                await page.evaluate(f"window.__step({min(max(1, _safe_int(st.get('frames'), 10)), 600)})")
        except Exception:
            continue


async def execute_scenario(
    pool: LeanBrowserPool,
    patched_html: str,
    entry_path: Path,
    inspect_js: str,
    scenario: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Execute one real-input Playwright scenario in an isolated BrowserContext."""
    from urllib.parse import urlsplit

    sid = _safe(scenario.get("id") or "S00")
    s_dir = out_dir / "scenarios" / sid
    shot_dir = s_dir / "shots"
    shot_dir.mkdir(parents=True, exist_ok=True)

    inspect_err = _check_probe_js_readonly(inspect_js) if inspect_js else "empty inspect_js"
    valid_inspect = inspect_js if inspect_err is None else ""

    events: list[dict[str, Any]] = []
    shots: list[dict[str, Any]] = []
    errors: list[str] = []
    if inspect_err is not None:
        errors.append(f"inspect_rejected: {inspect_err}")
    held: set[str] = set()
    frame = 0
    shot_idx = 0
    t0 = time.monotonic()

    async def _do_inspect(page: Any, label: str) -> dict[str, Any]:
        raw_state = await page.evaluate(
            """() => {
              try {
                const seen = new WeakSet();
                const s = JSON.stringify(window.__arena_state || {}, (k, x) => {
                  if (typeof x === 'number') return Number.isFinite(x) ? Math.round(x * 10000) / 10000 : String(x);
                  if (x && typeof x === 'object') { if (seen.has(x)) return '[Circular]'; seen.add(x); }
                  return x;
                });
                return s ? JSON.parse(s) : {};
              } catch (_) { return {}; }
            }"""
        )
        audio_log = await page.evaluate("() => (window.__arena_audio_log || []).slice(-24)")
        probe_val = None
        probe_error = None
        if valid_inspect:
            pr = await page.evaluate(
                """(code) => {
                  const safeStr = (v) => {
                    try {
                      const seen = new WeakSet();
                      return JSON.stringify(v, (k, x) => {
                        if (typeof x === 'number') return Number.isFinite(x) ? Math.round(x * 10000) / 10000 : String(x);
                        if (x && typeof x === 'object') { if (seen.has(x)) return '[Circular]'; seen.add(x); }
                        return x;
                      });
                    } catch (_) { return ''; }
                  };
                  const beforeState = safeStr(window.__arena_state || {});
                  try {
                    const val = (typeof window.__eval_bridge === 'function')
                      ? window.__eval_bridge('(' + code + ')')
                      : (new Function('return (' + code + ')'))();
                    const afterState = safeStr(window.__arena_state || {});
                    if (beforeState !== afterState) {
                      return {ok: false, mutated: true, err: 'probe_mutation_detected: window.__arena_state changed during read-only inspect'};
                    }
                    const s = safeStr(val);
                    if (s === undefined || s === '') return {ok: true, value: null};
                    return {ok: true, value: s.length <= 8000 ? JSON.parse(s) : s.slice(0, 8000) + '...(trunc)'};
                  } catch (e) {
                    return {ok: false, err: String(e).slice(0, 240)};
                  }
                }""",
                valid_inspect,
            )
            if isinstance(pr, dict) and pr.get("ok"):
                probe_val = pr.get("value")
            else:
                probe_error = (pr or {}).get("err") if isinstance(pr, dict) else "probe_failed"
                if probe_error:
                    errors.append(f"inspect({label}): {probe_error}")
        rec = {
            "frame": frame,
            "op": "inspect",
            "label": label,
            "arena_state": raw_state,
            "probe": probe_val,
            **({"audio_log": audio_log} if audio_log else {}),
            **({"probe_error": probe_error} if probe_error else {}),
        }
        events.append(rec)
        return rec

    screenshots_skipped = 0
    burst_hit_shots = 0

    async def _do_shot(page: Any, label: str) -> dict[str, Any]:
        nonlocal shot_idx
        shot_idx += 1
        fname = f"{shot_idx:02d}-{_safe(label)}.png"
        sp = shot_dir / fname
        await page.screenshot(path=str(sp), type="png")
        sha = _file_sha256(sp)
        pdiff = _compute_image_pixel_diff(Path(shots[-1]["path"]), sp) if shots else None
        row = {
            "frame": frame,
            "op": "screenshot",
            "label": label,
            "file": fname,
            "path": str(sp),
            "sha256": sha,
            **({"pixel_diff_vs_prev": pdiff} if pdiff is not None else {}),
        }
        shots.append(row)
        events.append(
            {
                "frame": frame,
                "op": "screenshot",
                "label": label,
                "file": fname,
                "sha256": sha,
                **({"pixel_diff_vs_prev": pdiff} if pdiff is not None else {}),
            }
        )
        return row

    steps = _sanitize_scenario_steps(scenario.get("steps") or [])

    try:
        async with pool.new_context(viewport={"width": 1280, "height": 720}) as (context, url):
            await context.add_init_script(STEPPED_CLOCK_JS)
            page = await context.new_page()
            pressed_keys = _track_pressed_keys(page)
            entry_url_path = urlsplit(url).path

            async def _intercept(route: Any) -> None:
                req = route.request
                if req.resource_type == "document" and urlsplit(req.url).path == entry_url_path:
                    await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=patched_html)
                else:
                    await route.continue_()

            await page.route("**/*", _intercept)
            await page.goto(url, wait_until="load", timeout=30000)
            await settle(page)
            await page.evaluate("window.__step(20)")
            frame = 20

            async def _recover_nav(trigger_op: str, trigger_lbl: str) -> None:
                nonlocal frame
                held.clear()
                try:
                    await page.wait_for_load_state("load", timeout=15000)
                except Exception:
                    pass
                stale_keys = await _release_keys_across_navigation(page, pressed_keys)
                await settle(page)
                await page.evaluate("window.__step(20)")
                frame += 20
                events.append(
                    {
                        "frame": frame,
                        "op": "reload",
                        "label": f"auto_nav_{trigger_op}_{trigger_lbl}",
                        "triggered_by": trigger_op,
                        **({"released_stale_keys": stale_keys} if stale_keys else {}),
                    }
                )

            nav_recoveries = 0
            next_step_i = 0
            while next_step_i < len(steps):
                step_i = next_step_i
                next_step_i += 1
                st = steps[step_i]
                if (time.monotonic() - t0) > 180.0:
                    errors.append(f"scenario wall cap (180s) hit at step {step_i}")
                    break
                op = st["op"]
                lbl = str(st.get("label") or f"s{step_i}")
                try:
                    if op == "inspect":
                        await _do_inspect(page, lbl)

                    elif op in {"screenshot", "look"}:
                        if shot_idx < 24:
                            await _do_shot(page, lbl)
                        else:
                            screenshots_skipped += 1
                            events.append({"frame": frame, "op": "screenshot_skipped", "label": lbl, "reason": "shot_limit_24"})

                    elif op == "click":
                        t_str = str(st.get("text") or "").strip()
                        sel = st.get("selector")
                        frames = min(max(0, _safe_int(st.get("frames"), 15)), 300)
                        clicked = False
                        if t_str:
                            try:
                                loc = page.get_by_role("button", name=re.compile(re.escape(t_str), re.I)).first
                                if await loc.is_visible(timeout=800):
                                    await loc.click(timeout=3000)
                                    clicked = True
                            except Exception:
                                pass
                            if not clicked:
                                clicked = await page.evaluate(
                                    """(needle) => {
                                      const low = needle.toLowerCase();
                                      for (const el of document.querySelectorAll('button, [role="button"], a, div, span')) {
                                        const txt = (el.innerText || el.textContent || '').trim();
                                        if (txt && txt.length < 80 && txt.toLowerCase().includes(low)) {
                                          const r = el.getBoundingClientRect();
                                          if (r.width > 4 && r.height > 4) { el.click(); return true; }
                                        }
                                      }
                                      return false;
                                    }""",
                                    t_str,
                                )
                        elif sel:
                            try:
                                await page.locator(str(sel)).first.click(timeout=3000)
                                clicked = True
                            except Exception as ce:
                                errors.append(f"click({sel}): {ce}")
                        elif st.get("x") is not None and st.get("y") is not None:
                            await page.mouse.click(
                                _safe_float(st.get("x"), 640.0),
                                _safe_float(st.get("y"), 360.0),
                                button=str(st.get("button") or "left"),
                            )
                            clicked = True
                        if frames > 0:
                            await page.evaluate(f"window.__step({frames})")
                            frame += frames
                        clickable_candidates: list[dict[str, Any]] = []
                        if not clicked:
                            try:
                                clickable_candidates = await page.evaluate(
                                    r"""() => {
                                      const out = [];
                                      const seen = new Set();
                                      for (const el of document.querySelectorAll('button, [role="button"], a, input[type="button"], input[type="submit"], [onclick], div, span')) {
                                        if (out.length >= 12) break;
                                        const r = el.getBoundingClientRect();
                                        if (r.width < 6 || r.height < 6) continue;
                                        const cs = window.getComputedStyle(el);
                                        if (cs.visibility === 'hidden' || cs.display === 'none' || parseFloat(cs.opacity || '1') <= 0.05) continue;
                                        const tag = el.tagName.toLowerCase();
                                        const isNative = tag === 'button' || tag === 'a' || tag === 'input' || el.getAttribute('role') === 'button' || el.hasAttribute('onclick');
                                        if (!isNative && cs.cursor !== 'pointer') continue;
                                        const txt = (el.innerText || el.value || el.getAttribute('aria-label') || '').trim().replace(/\s+/g, ' ').slice(0, 60);
                                        const id = el.id ? '#' + el.id : '';
                                        const key = id + '|' + txt + '|' + Math.round(r.left) + ',' + Math.round(r.top);
                                        if ((!txt && !id) || seen.has(key)) continue;
                                        seen.add(key);
                                        out.push({tag, id: id || undefined, text: txt, x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)});
                                      }
                                      return out;
                                    }"""
                                ) or []
                            except Exception:
                                clickable_candidates = []
                        events.append(
                            {
                                "frame": frame,
                                "op": "click",
                                "text": t_str or sel or f"({st.get('x')},{st.get('y')})",
                                "clicked": bool(clicked),
                                "frames": frames,
                                **({"clickable_candidates": clickable_candidates} if clickable_candidates else {}),
                            }
                        )

                    elif op == "keys":
                        ks = expand_keys(st.get("keys") or [])[:6]
                        frames = min(max(1, _safe_int(st.get("frames"), 10)), 600)
                        if ks:
                            for k in ks:
                                if k not in held:
                                    await page.keyboard.down(k)
                            await page.evaluate(f"window.__step({frames})")
                            for k in reversed(ks):
                                if k not in held:
                                    await page.keyboard.up(k)
                            await page.evaluate("window.__step(2)")
                            frame += frames + 2
                            events.append(
                                {
                                    "frame": frame,
                                    "op": "keys",
                                    "keys": ks,
                                    "frames": frames,
                                    "released_after": True,
                                    "settle_frames": 2,
                                }
                            )

                    elif op == "hold":
                        ks = expand_keys(st.get("keys") or [])[:6]
                        frames = min(max(1, _safe_int(st.get("frames"), 30)), 1200)
                        emit_repeat = bool(st.get("emit_repeat", False))
                        repeat_every = min(max(2, _safe_int(st.get("repeat_every_frames"), 6)), 30)
                        repeat_delay = min(max(4, _safe_int(st.get("repeat_delay_frames"), 18)), 60)
                        for k in ks:
                            if k not in held:
                                await page.keyboard.down(k)
                                held.add(k)
                        repeat_dispatches = 0
                        if emit_repeat and ks and frames > repeat_delay:
                            await page.evaluate(f"window.__step({repeat_delay})")
                            frame += repeat_delay
                            rem = frames - repeat_delay
                            dom_specs = [{"key": k, "code": _key_to_dom_code(k)} for k in ks]
                            while rem > 0:
                                await page.evaluate(
                                    """(specs) => {
                                        const t = document.activeElement || window;
                                        for (const s of specs) {
                                            t.dispatchEvent(new KeyboardEvent('keydown', {
                                                key: s.key, code: s.code, repeat: true, bubbles: true, cancelable: true
                                            }));
                                        }
                                    }""",
                                    dom_specs,
                                )
                                repeat_dispatches += 1
                                chunk = min(repeat_every, rem)
                                await page.evaluate(f"window.__step({chunk})")
                                frame += chunk
                                rem -= chunk
                        else:
                            await page.evaluate(f"window.__step({frames})")
                            frame += frames
                        events.append(
                            {
                                "frame": frame,
                                "op": "hold",
                                "keys": ks,
                                "frames": frames,
                                "still_held": sorted(held),
                                **({"emit_repeat": True, "repeat_dispatches": repeat_dispatches} if emit_repeat else {}),
                            }
                        )

                    elif op == "unhold":
                        ks = expand_keys(st.get("keys")) if st.get("keys") else list(held)
                        for k in ks:
                            if k in held:
                                await page.keyboard.up(k)
                                held.discard(k)
                        frames = min(max(0, _safe_int(st.get("frames"), 2)), 120)
                        if frames > 0:
                            await page.evaluate(f"window.__step({frames})")
                            frame += frames
                        events.append({"frame": frame, "op": "unhold", "keys": ks, "frames": frames})

                    elif op == "mouse":
                        m_act = str(st.get("action") or "move").lower()
                        dx = _safe_float(st.get("dx"), 0.0)
                        dy = _safe_float(st.get("dy"), 0.0)
                        btn = str(st.get("button") or "left")
                        frames = min(max(0, _safe_int(st.get("frames"), 10)), 300)
                        if m_act == "move":
                            if st.get("x") is not None and st.get("y") is not None:
                                await page.mouse.move(_safe_float(st.get("x"), 640.0), _safe_float(st.get("y"), 360.0), steps=max(1, min(20, _safe_int(st.get("steps"), 6))))
                            else:
                                await page.evaluate(
                                    "([dx, dy]) => { const t = document.pointerLockElement || document.querySelector('canvas') || document; t.dispatchEvent(new MouseEvent('mousemove', {bubbles:true, cancelable:true, movementX:dx, movementY:dy})); }",
                                    [dx, dy],
                                )
                        elif m_act == "drag":
                            x1 = _safe_float(st.get("from_x", st.get("x")), 640.0)
                            y1 = _safe_float(st.get("from_y", st.get("y")), 360.0)
                            x2 = _safe_float(st.get("to_x"), x1 + dx)
                            y2 = _safe_float(st.get("to_y"), y1 + dy)
                            await page.mouse.move(x1, y1)
                            await page.mouse.down(button=btn)
                            await page.mouse.move(x2, y2, steps=max(2, min(24, _safe_int(st.get("steps"), 8))))
                            await page.mouse.up(button=btn)
                        elif m_act == "down":
                            if st.get("x") is not None and st.get("y") is not None:
                                await page.mouse.move(_safe_float(st.get("x"), 640.0), _safe_float(st.get("y"), 360.0))
                            await page.mouse.down(button=btn)
                        elif m_act == "up":
                            if st.get("x") is not None and st.get("y") is not None:
                                await page.mouse.move(_safe_float(st.get("x"), 640.0), _safe_float(st.get("y"), 360.0))
                            await page.mouse.up(button=btn)
                        elif m_act == "click":
                            if st.get("x") is not None and st.get("y") is not None:
                                await page.mouse.click(_safe_float(st.get("x"), 640.0), _safe_float(st.get("y"), 360.0), button=btn)
                            else:
                                await page.mouse.click(640, 360, button=btn)
                        elif m_act == "wheel":
                            await page.mouse.wheel(dx, dy)
                        if frames > 0:
                            await page.evaluate(f"window.__step({frames})")
                            frame += frames
                        events.append({"frame": frame, "op": "mouse", "action": m_act, "dx": dx, "dy": dy, "button": btn, "frames": frames})

                    elif op == "step":
                        frames = min(max(1, _safe_int(st.get("frames"), 30)), 3600)
                        st_t0 = time.monotonic()
                        done_f = 0
                        while done_f < frames and (time.monotonic() - st_t0) < 12.0:
                            c = min(30, frames - done_f)
                            await page.evaluate(f"window.__step({c})")
                            done_f += c
                            frame += c
                        events.append({"frame": frame, "op": "step", "frames": done_f})

                    elif op == "step_until":
                        expr = str(st.get("expr") or st.get("condition") or st.get("js") or "").strip()
                        expr_err = _check_step_until_expr_readonly(expr)
                        if expr_err is not None:
                            errors.append(f"step_until({lbl}) rejected: {expr_err}")
                            events.append({"frame": frame, "op": "step_until", "label": lbl, "reached": False, "error": expr_err})
                            continue
                        max_f = min(max(10, _safe_int(st.get("max_frames"), 2400)), 18000)
                        step_sz = min(max(1, _safe_int(st.get("step_size"), 15)), 60)
                        burst_on_hit = bool(st.get("burst_on_hit"))
                        if burst_on_hit and shot_idx < 24 and burst_hit_shots < 8:
                            await _do_shot(page, f"{lbl}-pre")
                            burst_hit_shots += 1
                        ks = expand_keys(st.get("keys") or [])[:6]
                        pressed = []
                        for k in ks:
                            if k not in held:
                                await page.keyboard.down(k)
                                pressed.append(k)
                        try:
                            r = await asyncio.wait_for(
                                page.evaluate(
                                    r"""([expr, inspectCode, maxFrames, stepSize, maxWallMs]) => {
                                  let fn;
                                  try {
                                    fn = new Function(
                                      'S', 'window', 'document', 'globalThis', 'self', 'top', 'parent', 'frames', 'Function',
                                      '"use strict"; return (' + expr + '\n);'
                                    );
                                  } catch (e1) {
                                    if (/\breturn\b/.test(expr)) {
                                      try {
                                        fn = new Function(
                                          'S', 'window', 'document', 'globalThis', 'self', 'top', 'parent', 'frames', 'Function',
                                          '"use strict";\n' + expr
                                        );
                                      } catch (e2) {
                                        return {ok: false, err: String(e2), stepped: 0, reached: false};
                                      }
                                    } else {
                                      return {ok: false, err: String(e1), stepped: 0, reached: false};
                                    }
                                  }
                                  const realNow = (typeof window.__arena_real_now === 'function') ? window.__arena_real_now : null;
                                  const t0 = realNow ? realNow() : 0;
                                  let stepped = 0;
                                  let lastSig = null;
                                  let prevProbe = null;
                                  let lastProbe = null;
                                  let sameFrames = 0;
                                  let exprErr = null;
                                  const skipK = new Set(['frame','clock','time','simTick','virt_ms','audio_len','elapsed','t']);
                                  const hasLeaf = (v) => v !== null && v !== undefined && v !== '' && (typeof v !== 'object'
                                    || (Array.isArray(v) ? v.some(hasLeaf) : Object.keys(v).some((k) => k !== 'audio_len' && hasLeaf(v[k]))));
                                  const safeJson = (v, stripTimers) => {
                                    try {
                                      const seen = new WeakSet();
                                      const s = JSON.stringify(v, (k, x) => {
                                        if (stripTimers && skipK.has(k)) return undefined;
                                        if (typeof x === 'number') return Number.isFinite(x) ? Math.round(x * 1000) / 1000 : String(x);
                                        if (x && typeof x === 'object') { if (seen.has(x)) return '[C]'; seen.add(x); }
                                        return x;
                                      });
                                      return s || '';
                                    } catch (_) { return ''; }
                                  };
                                  const fullSnap = (v) => {
                                    const s = safeJson(v, false).slice(0, 2400);
                                    try { return s ? JSON.parse(s) : v; } catch (_) { return v; }
                                  };
                                  while (stepped <= maxFrames) {
                                    let S = {};
                                    try { S = JSON.parse(safeJson(window.__arena_state || {}, false) || '{}'); } catch (_) { S = {}; }
                                    // No bridge (game code in external or module scripts): evaluate the probe in page scope, as _do_inspect does,
                                    // so loops see the same probe the inspect ops saw instead of an empty one.
                                    if (inspectCode) {
                                      try {
                                        const rawP = (typeof window.__eval_bridge === 'function')
                                          ? window.__eval_bridge('(' + inspectCode + ')')
                                          : (new Function('return (' + inspectCode + ')'))();
                                        S.__probe = JSON.parse(safeJson(rawP, false) || '{}');
                                      } catch (_) { S.__probe = {}; }
                                    } else {
                                      S.__probe = {};
                                    }
                                    // Planners and repair prompts see the probe's fields beside S's own (end_probe shows the probe when it holds data),
                                    // so they often write `S.rally` for a field that only the probe has; that reads undefined forever and the step
                                    // runs to its cap. Fill S's absent/null top-level keys from the probe; S's own values always win.
                                    if (S.__probe && typeof S.__probe === 'object' && !Array.isArray(S.__probe)) {
                                      for (const k of Object.keys(S.__probe)) { if (k !== '__probe' && (S[k] === undefined || S[k] === null)) S[k] = S.__probe[k]; }
                                    }
                                    let hit = false;
                                    try { hit = !!fn(S, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined); }
                                    catch (e) { hit = false; if (exprErr === null) exprErr = String(e).slice(0, 160); }
                                    // Report the probe when it holds data, else the exported state. Stall detection
                                    // compares the WHOLE state (probe included, timer keys stripped): a probe that is
                                    // all nulls or a 2400-char prefix must not hide a game that is still moving.
                                    const targetObj = (S.__probe && hasLeaf(S.__probe)) ? S.__probe : S;
                                    const curSig = safeJson(S, true);
                                    lastProbe = fullSnap(targetObj);
                                    if (hit) {
                                      return {ok: true, reached: true, stepped, prev_probe: prevProbe, end_probe: lastProbe, expr_error: exprErr};
                                    }
                                    if (curSig && curSig === lastSig) {
                                      sameFrames += stepSize;
                                      if (sameFrames >= 480 && stepped >= 480) {
                                        return {ok: true, reached: false, stepped, stalled: true, end_probe: lastProbe, expr_error: exprErr};
                                      }
                                    } else {
                                      sameFrames = 0;
                                      lastSig = curSig;
                                      prevProbe = lastProbe;
                                    }
                                    if (stepped >= maxFrames) break;
                                    if (realNow && (realNow() - t0) >= maxWallMs) return {ok: true, reached: false, stepped, timed_out: true, end_probe: lastProbe, expr_error: exprErr};
                                    const c = Math.min(stepSize, maxFrames - stepped);
                                    window.__step(c);
                                    stepped += c;
                                  }
                                  return {ok: true, reached: false, stepped, end_probe: lastProbe, expr_error: exprErr};
                                }""",
                                [expr, valid_inspect, max_f, step_sz, 40000],
                                ),
                                timeout=60.0,
                            )
                        except asyncio.TimeoutError:
                            r = {"ok": False, "err": "step_until_eval_hard_timeout_60s", "stepped": 0, "reached": False, "timed_out": True}
                        finally:
                            for k in reversed(pressed):
                                try:
                                    await page.keyboard.up(k)
                                except Exception:
                                    pass
                        stepped = int((r or {}).get("stepped") or 0)
                        frame += stepped
                        if not (r or {}).get("ok") and (r or {}).get("err"):
                            errors.append(f"step_until({lbl}): {r['err']}")
                        su_ev: dict[str, Any] = {
                            "frame": frame,
                            "op": "step_until",
                            "label": lbl,
                            "expr": expr[:140],
                            "reached": bool((r or {}).get("reached")),
                            "stepped": stepped,
                            "timed_out": bool((r or {}).get("timed_out")),
                        }
                        if (r or {}).get("stalled"):
                            su_ev["stalled"] = True
                        if (r or {}).get("expr_error"):
                            # The expression threw on some step (read as "not reached"); keep the first error
                            # so TRAJ-REPAIR and the judge see why the wait never ended.
                            su_ev["expr_error"] = str(r["expr_error"])[:160]
                        if (r or {}).get("reached") and (r or {}).get("prev_probe") is not None:
                            su_ev["prev_probe"] = r["prev_probe"]
                        if (r or {}).get("end_probe") is not None:
                            su_ev["end_probe"] = r["end_probe"]
                        if burst_on_hit and (r or {}).get("reached") and shot_idx < 24 and burst_hit_shots < 8:
                            await _do_shot(page, f"{lbl}-hit")
                            burst_hit_shots += 1
                            burst_post_frames = min(max(1, _safe_int(st.get("burst_every"), 3)), 15)
                            burst_post_cnt = min(max(1, _safe_int(st.get("burst_count"), 2)), 3)
                            for bi in range(burst_post_cnt):
                                if shot_idx >= 24 or burst_hit_shots >= 8:
                                    break
                                await page.evaluate(f"window.__step({burst_post_frames})")
                                frame += burst_post_frames
                                await _do_shot(page, f"{lbl}-post{bi + 1}")
                                burst_hit_shots += 1
                            su_ev["burst_on_hit_shots"] = True
                        events.append(su_ev)

                    elif op == "steer":
                        ctrl = str(st.get("control_js") or st.get("js") or st.get("code") or "").strip()
                        perr = _check_steer_control_js(ctrl) if ctrl else "empty control_js"
                        if perr:
                            errors.append(f"steer({lbl}) rejected: {perr}")
                            events.append({"frame": frame, "op": "steer", "label": lbl, "error": perr})
                            continue
                        max_f = min(max(10, _safe_int(st.get("max_frames"), 1200)), 12000)
                        step_sz = min(max(1, _safe_int(st.get("step_size"), 10)), 60)
                        active_keys: list[str] = []
                        fsm_mem: dict[str, Any] = {}
                        stepped = 0
                        stopped = False
                        stalled = False
                        timed_out = False
                        s_err = None
                        last_sig: str | None = None
                        last_probe: Any = None
                        last_keys: list[str] = []
                        zero_input_frames = 0
                        same_f = 0
                        st_t0 = time.monotonic()
                        try:
                            while stepped < max_f:
                                if (time.monotonic() - st_t0) >= 45.0:
                                    timed_out = True
                                    break
                                ev = await page.evaluate(
                                    """([body, inspectCode, mem]) => {
                                      const S = Object.assign({}, window.__arena_state || {});
                                      if (inspectCode) {   // no bridge: page-scope fallback, as in _do_inspect and step_until
                                        try {
                                          S.__probe = (typeof window.__eval_bridge === 'function')
                                            ? window.__eval_bridge('(' + inspectCode + ')')
                                            : (new Function('return (' + inspectCode + ')'))();
                                        } catch (_) { S.__probe = {}; }
                                      } else {
                                        S.__probe = {};
                                      }
                                      // Planners and repair prompts see the probe's fields beside S's own (end_probe shows the probe when it holds data),
                                      // so they often write `S.rally` for a field that only the probe has; that reads undefined forever and the step
                                      // runs to its cap. Fill S's absent/null top-level keys from the probe; S's own values always win.
                                      if (S.__probe && typeof S.__probe === 'object' && !Array.isArray(S.__probe)) {
                                        for (const k of Object.keys(S.__probe)) { if (k !== '__probe' && (S[k] === undefined || S[k] === null)) S[k] = S.__probe[k]; }
                                      }
                                      const safeStr = (v, skipSet) => {
                                        try {
                                          const seen = new WeakSet();
                                          return JSON.stringify(v, (k, x) => {
                                            if (skipSet && skipSet.has(k)) return undefined;
                                            if (typeof x === 'number') return Number.isFinite(x) ? Math.round(x * 1000) / 1000 : String(x);
                                            if (x && typeof x === 'object') { if (seen.has(x)) return '[C]'; seen.add(x); }
                                            return x;
                                          }) || '';
                                        } catch (_) { return ''; }
                                      };
                                      let sig = '';
                                      let snap = null;
                                      const hasLeaf = (v) => v !== null && v !== undefined && v !== '' && (typeof v !== 'object'
                                        || (Array.isArray(v) ? v.some(hasLeaf) : Object.keys(v).some((k) => k !== 'audio_len' && hasLeaf(v[k]))));
                                      const probeLive = !!(S.__probe && hasLeaf(S.__probe));
                                      try {
                                        // Stall = the player (or probe) stopped changing. A probe of nulls never changes,
                                        // so without data fall back to the whole exported state.
                                        const skipK = new Set(['frame','clock','time','simTick','virt_ms','audio_len','elapsed','t']);
                                        if (probeLive) {
                                          const p = S.__probe.player && hasLeaf(S.__probe.player) ? S.__probe.player : S.__probe;
                                          sig = safeStr(p, skipK).slice(0, 1200);
                                        } else {
                                          sig = safeStr(S, skipK);
                                        }
                                      } catch (_) {}
                                      try {
                                        const targetP = probeLive ? S.__probe : S;
                                        const fullP = safeStr(targetP, null);
                                        if (fullP) {
                                          snap = fullP.length <= 1600 ? JSON.parse(fullP) : fullP.slice(0, 1600) + '...(trunc)';
                                        }
                                      } catch (_) {}
                                      const m = (mem && typeof mem === 'object') ? mem : {};
                                      try {
                                        const fn = new Function(
                                          'S', 'mem',
                                          'window', 'document', 'globalThis', 'self', 'top', 'parent', 'frames', 'Function',
                                          '"use strict";\\n' + body
                                        );
                                        const out = fn(S, m, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined);
                                        if (out === 'STOP' || out === true || out === null) return {ok: true, stop: true, keys: [], mem: m, sig, snap};
                                        if (Array.isArray(out)) return {ok: true, stop: false, keys: out.map(String).slice(0, 6), mem: m, sig, snap};
                                        if (typeof out === 'string' && out) return {ok: true, stop: false, keys: [out], mem: m, sig, snap};
                                        if (out && typeof out === 'object') {
                                          return {ok: true, stop: !!out.stop, keys: Array.isArray(out.keys) ? out.keys.map(String).slice(0, 6) : [], mouse: out.mouse || null, click: out.click || null, mem: m, sig, snap};
                                        }
                                        return {ok: true, stop: false, keys: [], mem: m, sig, snap};
                                      } catch (e) {
                                        return {ok: false, err: String(e).slice(0, 200), stop: true, keys: [], mem: m, sig, snap};
                                      }
                                    }""",
                                    [ctrl, valid_inspect, fsm_mem],
                                )
                                if isinstance(ev, dict) and ev.get("snap") is not None:
                                    last_probe = ev.get("snap")
                                if not isinstance(ev, dict) or not ev.get("ok"):
                                    s_err = (ev or {}).get("err") or "steer_eval_failed"
                                    errors.append(f"steer({lbl}): {s_err}")
                                    break
                                if isinstance(ev.get("mem"), dict):
                                    fsm_mem = ev["mem"]
                                if ev.get("stop"):
                                    stopped = True
                                    break
                                cur_sig = str(ev.get("sig") or "")
                                if cur_sig and cur_sig == last_sig:
                                    same_f += step_sz
                                    if same_f >= 180 and stepped >= 180:
                                        stalled = True
                                        break
                                else:
                                    same_f = 0
                                    last_sig = cur_sig
                                desired = expand_keys(ev.get("keys") or [])[:6]
                                last_keys = desired
                                has_mouse = isinstance(ev.get("mouse"), dict) and bool(_safe_float(ev["mouse"].get("dx"), 0.0) or _safe_float(ev["mouse"].get("dy"), 0.0))
                                has_click = isinstance(ev.get("click"), dict) and ev["click"].get("x") is not None
                                for k in list(active_keys):
                                    if k not in desired and k not in held:
                                        await page.keyboard.up(k)
                                        active_keys.remove(k)
                                for k in desired:
                                    if k not in active_keys and k not in held:
                                        await page.keyboard.down(k)
                                        active_keys.append(k)
                                if has_mouse:
                                    mdx = _safe_float(ev["mouse"].get("dx"), 0.0)
                                    mdy = _safe_float(ev["mouse"].get("dy"), 0.0)
                                    await page.evaluate(
                                        "([dx, dy]) => { const t = document.pointerLockElement || document.querySelector('canvas') || document; t.dispatchEvent(new MouseEvent('mousemove', {bubbles:true, cancelable:true, movementX:dx, movementY:dy})); }",
                                        [mdx, mdy],
                                    )
                                if has_click:
                                    await page.mouse.click(
                                        _safe_float(ev["click"].get("x"), 640.0),
                                        _safe_float(ev["click"].get("y"), 360.0),
                                    )
                                c = min(step_sz, max_f - stepped)
                                if not desired and not has_mouse and not has_click:
                                    zero_input_frames += c
                                await page.evaluate(f"window.__step({c})")
                                frame += c
                                stepped += c
                        finally:
                            for k in reversed(active_keys):
                                if k not in held:
                                    try:
                                        await page.keyboard.up(k)
                                    except Exception:
                                        pass
                        steer_ev: dict[str, Any] = {
                            "frame": frame,
                            "op": "steer",
                            "label": lbl,
                            "stopped": stopped,
                            "stepped": stepped,
                            **({"stalled": True} if stalled else {}),
                            **({"timed_out": True} if timed_out else {}),
                            **({"error": s_err} if s_err else {}),
                        }
                        if not stopped:
                            steer_ev["last_keys"] = last_keys
                            if zero_input_frames:
                                steer_ev["zero_input_frames"] = zero_input_frames
                            if last_probe is not None:
                                steer_ev["end_probe"] = last_probe
                        events.append(steer_ev)

                    elif op == "burst":
                        ks = expand_keys(st.get("keys") or [])[:6]
                        total_f = min(max(4, _safe_int(st.get("frames"), 40)), 600)
                        every = max(1, _safe_int(st.get("every"), 10))
                        max_cnt = min(max(1, _safe_int(st.get("count"), 4)), 5)
                        pressed = []
                        for k in ks:
                            if k not in held:
                                await page.keyboard.down(k)
                                pressed.append(k)
                        done_f = 0
                        taken = 0
                        try:
                            while done_f < total_f:
                                c = min(every, total_f - done_f)
                                await page.evaluate(f"window.__step({c})")
                                frame += c
                                done_f += c
                                if taken < max_cnt and shot_idx < 24:
                                    taken += 1
                                    await _do_shot(page, f"{lbl}-t{taken}")
                        finally:
                            for k in reversed(pressed):
                                try:
                                    await page.keyboard.up(k)
                                except Exception:
                                    pass
                        events.append(
                            {
                                "frame": frame,
                                "op": "burst",
                                "label": lbl,
                                "keys": ks,
                                "frames": done_f,
                                "requested_frames": total_f,
                                "shots_taken": taken,
                            }
                        )

                    elif op == "sample_60hz":
                        ks = expand_keys(st.get("keys") or [])[:6]
                        total_f = min(max(4, _safe_int(st.get("frames"), 90)), 600)
                        every = min(max(1, _safe_int(st.get("every"), 2)), 30)
                        pressed = []
                        for k in ks:
                            if k not in held:
                                await page.keyboard.down(k)
                                pressed.append(k)
                        try:
                            tr = await page.evaluate(
                                """([inspectCode, totalFrames, everyN, baseFrame]) => {
                                  const flattenNums = (obj, prefix, out, depth) => {
                                    if (depth > 3 || obj === null || obj === undefined) return;
                                    if (typeof obj === 'number' && Number.isFinite(obj)) {
                                      out[prefix] = Math.round(obj * 10000) / 10000;
                                      return;
                                    }
                                    if (Array.isArray(obj) && obj.length <= 6) {
                                      for (let i = 0; i < obj.length; i++) {
                                        flattenNums(obj[i], prefix + '[' + i + ']', out, depth + 1);
                                      }
                                    } else if (typeof obj === 'object' && !Array.isArray(obj)) {
                                      const ks = Object.keys(obj).slice(0, 24);
                                      for (const k of ks) {
                                        flattenNums(obj[k], prefix ? (prefix + '.' + k) : k, out, depth + 1);
                                      }
                                    }
                                  };
                                  const readSnap = () => {
                                    const nums = {};
                                    const st = window.__arena_state || {};
                                    flattenNums(st, 'S', nums, 0);
                                    if (inspectCode) {   // no bridge: page-scope fallback, as in _do_inspect
                                      try {
                                        const pr = (typeof window.__eval_bridge === 'function')
                                          ? window.__eval_bridge('(' + inspectCode + ')')
                                          : (new Function('return (' + inspectCode + ')'))();
                                        flattenNums(pr, 'P', nums, 0);
                                      } catch (_) {}
                                    }
                                    return nums;
                                  };
                                  const stats = {};
                                  const prev = {};
                                  const samples = [];
                                  let done = 0;
                                  const recSample = (f) => {
                                    const cur = readSnap();
                                    samples.push({f, v: cur});
                                    for (const [k, val] of Object.entries(cur)) {
                                      if (!stats[k]) {
                                        stats[k] = {first: val, last: val, min: val, max: val, max_step_delta: 0, changes: 0};
                                      } else {
                                        const s = stats[k];
                                        const dv = Math.abs(val - prev[k]);
                                        if (dv > 1e-6) s.changes++;
                                        if (dv > s.max_step_delta) s.max_step_delta = Math.round(dv * 10000) / 10000;
                                        if (val < s.min) s.min = val;
                                        if (val > s.max) s.max = val;
                                        s.last = val;
                                      }
                                      prev[k] = val;
                                    }
                                  };
                                  recSample(baseFrame);
                                  while (done < totalFrames) {
                                    const c = Math.min(everyN, totalFrames - done);
                                    window.__step(c);
                                    done += c;
                                    recSample(baseFrame + done);
                                  }
                                  // Keep only fields that actually changed (plus top 16 static if none)
                                  const changedStats = {};
                                  const allKeys = Object.keys(stats);
                                  for (const k of allKeys) {
                                    if (stats[k].changes > 0) changedStats[k] = stats[k];
                                  }
                                  const finalStats = Object.keys(changedStats).length ? changedStats : Object.fromEntries(allKeys.slice(0, 16).map(k => [k, stats[k]]));
                                  // Strided keyframes (up to 6) restricted to tracked keys
                                  const trackKeys = Object.keys(finalStats).slice(0, 20);
                                  const kf = [];
                                  const nS = samples.length;
                                  const pick = nS <= 6 ? samples.map((_, i) => i) : [0, Math.round(nS*0.2), Math.round(nS*0.4), Math.round(nS*0.6), Math.round(nS*0.8), nS - 1];
                                  for (const idx of [...new Set(pick)]) {
                                    const row = {f: samples[idx].f};
                                    for (const tk of trackKeys) {
                                      if (samples[idx].v[tk] !== undefined) row[tk] = samples[idx].v[tk];
                                    }
                                    kf.push(row);
                                  }
                                  return {done, samples_count: nS, numeric_stats: finalStats, keyframes: kf};
                                }""",
                                [valid_inspect, total_f, every, frame],
                            )
                        finally:
                            for k in reversed(pressed):
                                try:
                                    await page.keyboard.up(k)
                                except Exception:
                                    pass
                        done_f = int((tr or {}).get("done") or 0)
                        frame += done_f
                        events.append(
                            {
                                "frame": frame,
                                "op": "sample_60hz",
                                "label": lbl,
                                "keys": ks,
                                "frames": done_f,
                                "every": every,
                                "samples_count": int((tr or {}).get("samples_count") or 0),
                                "numeric_stats": (tr or {}).get("numeric_stats") or {},
                                "keyframes": (tr or {}).get("keyframes") or [],
                            }
                        )

                    elif op == "reload":
                        for k in list(held):
                            try:
                                await page.keyboard.up(k)
                            except Exception:
                                pass
                        held.clear()
                        storage_before = await page.evaluate(
                            "() => { try { const o = {}; for (let i = 0; i < localStorage.length && i < 20; i++) { const k = localStorage.key(i); o[k] = String(localStorage.getItem(k) || '').slice(0, 160); } return o; } catch (_) { return {}; } }"
                        )
                        await page.goto(url, wait_until="load", timeout=30000)
                        stale_keys = await _release_keys_across_navigation(page, pressed_keys)
                        await settle(page)
                        await page.evaluate("window.__step(20)")
                        frame += 20
                        storage_after = await page.evaluate(
                            "() => { try { const o = {}; for (let i = 0; i < localStorage.length && i < 20; i++) { const k = localStorage.key(i); o[k] = String(localStorage.getItem(k) || '').slice(0, 160); } return o; } catch (_) { return {}; } }"
                        )
                        events.append(
                            {
                                "frame": frame,
                                "op": "reload",
                                "label": lbl,
                                **({"storage_before": storage_before} if storage_before else {}),
                                **({"storage_after": storage_after} if storage_after else {}),
                                **({"released_stale_keys": stale_keys} if stale_keys else {}),
                            }
                        )

                    elif op == "replay_compare":
                        sub_steps = st.get("steps") or []
                        if not sub_steps:
                            errors.append(f"replay_compare({lbl}): empty steps")
                        else:
                            sub_runs: list[dict[str, Any]] = []
                            for r_idx in (1, 2):
                                sub_sc = {"id": f"{sid}_{_safe(lbl)}_r{r_idx}", "description": f"replay {r_idx}", "atom_ids": [], "steps": sub_steps}
                                sub_pk = await execute_scenario(pool, patched_html, entry_path, inspect_js, sub_sc, out_dir / "_replay_tmp")
                                last_insp = next((ev for ev in reversed(sub_pk.get("events") or []) if ev.get("op") == "inspect"), None)
                                sub_shots_dir = out_dir / "_replay_tmp" / "scenarios" / _safe(sub_sc["id"]) / "shots"
                                shot_hashes: list[tuple[str, str]] = []
                                shot_paths: list[Path | None] = []
                                for sh in sub_pk.get("shots") or []:
                                    if isinstance(sh, dict):
                                        fname = str(sh.get("file") or sh.get("path") or "")
                                        sha = str(sh.get("sha256") or "").strip()
                                        cands = ([Path(str(sh["path"]))] if sh.get("path") else []) + ([sub_shots_dir / fname] if fname else [])
                                        found = next((c for c in cands if c.is_file()), None)
                                        if sha:
                                            shot_hashes.append((fname, sha))
                                            shot_paths.append(found)
                                        elif sh.get("path") and Path(str(sh["path"])).is_file():
                                            shot_hashes.append((fname, _file_sha256(Path(str(sh["path"])))))
                                            shot_paths.append(Path(str(sh["path"])))
                                        elif fname and (sub_shots_dir / fname).is_file():
                                            shot_hashes.append((fname, _file_sha256(sub_shots_dir / fname)))
                                            shot_paths.append(sub_shots_dir / fname)
                                    else:
                                        shp = sub_shots_dir / str(sh)
                                        if shp.is_file():
                                            shot_hashes.append((str(sh), _file_sha256(shp)))
                                            shot_paths.append(shp)
                                sub_runs.append(
                                    {
                                        "probe": (last_insp or {}).get("probe"),
                                        "arena_state": (last_insp or {}).get("arena_state"),
                                        "shot_hashes": shot_hashes,
                                        "shot_paths": shot_paths,
                                        "errors": sub_pk.get("errors") or [],
                                    }
                                )
                            a_fin = _compact_json_obj({"probe": sub_runs[0]["probe"], "arena_state": sub_runs[0]["arena_state"]})
                            b_fin = _compact_json_obj({"probe": sub_runs[1]["probe"], "arena_state": sub_runs[1]["arena_state"]})
                            rc_diff = _json_diff(a_fin, b_fin)
                            sub_errs = (sub_runs[0]["errors"] or []) + (sub_runs[1]["errors"] or [])
                            ha = [h for _, h in sub_runs[0]["shot_hashes"]]
                            hb = [h for _, h in sub_runs[1]["shot_hashes"]]
                            shots_compared = bool(ha) and len(ha) == len(hb)
                            shots_identical: bool | None = (ha == hb) if (shots_compared and not sub_errs) else None
                            shots_render_equivalent: bool | None = True if shots_identical is True else None
                            shot_pixel_diff: list[dict[str, Any]] | None = None
                            if shots_identical is False:
                                pa, pb = sub_runs[0]["shot_paths"], sub_runs[1]["shot_paths"]
                                if len(pa) == len(ha) and len(pb) == len(hb) and all(pa) and all(pb):
                                    shot_pixel_diff = await _replay_pixel_diffs(page, list(zip(pa, pb)))
                                    shots_render_equivalent = _render_equivalent(shot_pixel_diff, len(ha))
                            identical: bool | None = (rc_diff == {} or rc_diff is None) if not sub_errs else None
                            events.append(
                                {
                                    "frame": frame,
                                    "op": "replay_compare",
                                    "label": lbl,
                                    "steps_count": len(sub_steps),
                                    "identical": identical,
                                    "shots_compared": shots_compared,
                                    "shots_identical": shots_identical,
                                    "shots_render_equivalent": shots_render_equivalent,
                                    **({"shot_pixel_diff": shot_pixel_diff} if shot_pixel_diff is not None else {}),
                                    "shots_count": [len(ha), len(hb)],
                                    "diff": rc_diff,
                                    "run_a_final": a_fin,
                                    "run_b_final": b_fin,
                                    **({"sub_run_errors": sub_errs[:4]} if sub_errs else {}),
                                }
                            )

                    elif op == "blur_focus":
                        held_before_blur = sorted(held)
                        switch_mode = "window" if str(st.get("mode") or "").strip().lower() == "window" else "tab"
                        frames = min(max(5, _safe_int(st.get("frames"), 20)), 180)
                        switch_rec = await _focus_switch(page, switch_mode, held_before_blur, frames)
                        frame += frames
                        await page.evaluate("window.__step(5)")
                        frame += 5
                        # Clear internal held tracker WITHOUT dispatching keyup to the page,
                        # so a subsequent `unhold` cannot synthesize a keyup that masks a missing blur listener.
                        held.clear()
                        events.append(
                            {
                                "frame": frame,
                                "op": "blur_focus",
                                "label": lbl,
                                "frames": frames,
                                "mode": switch_mode,
                                **{k: switch_rec[k] for k in ("trusted_blur", "trusted_focus", "away_state", "back_state", "trusted_error") if k in switch_rec},
                                **({"held_before_blur": held_before_blur, "keyup_suppressed": True} if held_before_blur else {}),
                            }
                        )

                except Exception as step_exc:
                    if _is_nav_context_error(step_exc) and nav_recoveries < 8:
                        nav_recoveries += 1
                        await _recover_nav(op, lbl)
                    else:
                        raise

            if not events or events[-1].get("op") != "inspect":
                try:
                    await _do_inspect(page, "final")
                except Exception as fin_exc:
                    if _is_nav_context_error(fin_exc) and nav_recoveries < 8:
                        nav_recoveries += 1
                        await _recover_nav("final_inspect", "final")
                        await _do_inspect(page, "final")
                    else:
                        raise
    except Exception as exc:
        errors.append(f"scenario_exception: {type(exc).__name__}: {exc}")

    src_snippets: list[dict[str, Any]] = []
    for pat in (scenario.get("source_patterns") or [])[:4]:
        if isinstance(pat, str) and pat.strip():
            src_snippets.append({"pattern": pat, **read_source(entry_path, pat, context=3, max_matches=4)})

    pack = {
        "scenario_id": sid,
        "description": scenario.get("description") or "",
        "atom_ids": scenario.get("atom_ids") or [],
        "elapsed_s": round(time.monotonic() - t0, 2),
        "events": events,
        "shots": shots,
        "screenshots_skipped": screenshots_skipped,
        "source_snippets": src_snippets,
        "errors": errors,
        "evaluator_sha256": LOADED_EVALUATOR_SHA256,
        "source_sha256": _file_sha256(entry_path),
    }
    _atomic_write_json(s_dir / "evidence_pack.json", pack)
    return pack


def _has_fatal_scenario_error(pack: dict[str, Any]) -> str | None:
    for err in pack.get("errors") or []:
        s = str(err or "")
        if "scenario_exception:" in s or "probe_mutation_detected:" in s:
            return s[:200]
    return None


# Some legacy manifests use short labels that require a separate task reference.
# Keep identifiers for admission checks only. The reference text belongs in the supplied pack.
_REQUIRED_CONTEXT_IDS = frozenset({
    "T108.cp10.H08.a03",
    "T102.cp10.C10#7.review.out-boundary",
    "T121.cp10.H04.a01",
    "T121.cp10.H07.a01",
    "T121.cp10.H07.a02",
    "T089.cp11.H03.a01",
    "T051.cp7.C7#SP01.a01",
    "T124.cp10.C10#7.s.flow-table",
    "T070.cp11.H01.a02",
})
_EXACT_FRAME_ID = "T091.cp11.C11#5.a6"


def missing_prompt_context(item: dict[str, Any]) -> bool:
    atom = item.get("atom") or {}
    required = item.get("atom_id") in _REQUIRED_CONTEXT_IDS or atom.get("requires_prompt_context") is True
    context = atom.get("prompt_context")
    return required and (not isinstance(context, str) or not context.strip())


def _exact_frame_required(item: dict[str, Any]) -> bool:
    return item.get("atom_id") == _EXACT_FRAME_ID or (item.get("atom") or {}).get("exact_frame_match") is True


def exact_frame_conflict(item: dict[str, Any], events: list[dict[str, Any]]) -> bool:
    if not _exact_frame_required(item):
        return False
    return any(
        isinstance(ev, dict) and ev.get("op") == "replay_compare" and ev.get("shots_compared")
        and any(isinstance(pair, dict) and isinstance(pair.get("diff_px"), int) and pair["diff_px"] > 0
                for pair in ev.get("shot_pixel_diff") or [])
        for ev in events
    )


def format_atom_requirement(item: dict[str, Any]) -> str:
    """Keep the scope, timing and tolerance of the exact child being judged."""
    a = item["atom"]
    fields = {k: a[k] for k in ("text", "when", "do", "check", "expect", "tolerance") if a.get(k)}
    context = a.get("prompt_context")
    if missing_prompt_context(item):
        fields["prompt_context"] = "Required task reference is missing. Report UNKNOWN."
    elif isinstance(context, str) and context.strip():
        fields["prompt_context"] = context
    if _exact_frame_required(item):
        fields["frame_comparison"] = "Require identical decoded pixels for each compared frame."
    return (f'- "{item["atom_id"]}" | bucket={item["bucket"]} | parent={item.get("parent_id")} '
            f'| evidence_kinds={item.get("evidence_kinds")} | '
            + " | ".join(f"{k}={v}" for k, v in fields.items()))


def blocked_rubric(item: dict[str, Any]) -> bool:
    # Missing references and explicitly contradictory expectations cannot support a verdict.
    if missing_prompt_context(item):
        return True
    notes = str(item["atom"].get("notes") or "").strip()
    return notes.startswith(("阻塞：", "判据冲突："))


def _missing_reference_verdict(scenario_id: str | None) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id, "status": "UNKNOWN", "reason": "missing_prompt_context",
        "reasoning": "The scoring package must provide this atom's frozen prompt_context.",
        "slots": [], "agreed": False,
    }


async def judge_scenario_atoms(
    pack: dict[str, Any],
    atoms_map: dict[str, dict[str, Any]],
    call_llm: LLMCallable,
    *,
    judge_effort: str = "xhigh",
    allowed_shot_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run independent high-effort dual judge (+ selective 3rd tie-break for PASS only)
    in parallel <=6-atom sub-batches using bounded diff-formatted timelines with host fail-closed gates."""
    target_aids = [aid for aid in (pack.get("atom_ids") or []) if aid in atoms_map]
    if not target_aids:
        return {}

    fatal_err = _has_fatal_scenario_error(pack)
    if fatal_err is not None:
        return {
            aid: {
                "scenario_id": pack.get("scenario_id"),
                "status": "UNKNOWN",
                "reason": "scenario_execution_error",
                "reasoning": f"host fail-closed gate: {fatal_err}",
                "slots": [],
                "agreed": False,
            }
            for aid in target_aids
        }

    timeline_txt = format_scenario_timeline_for_judge(pack)

    src_lines: list[str] = []
    for sn in pack.get("source_snippets") or []:
        hits = sn.get("hits") or []
        if hits:
            flat = [" | ".join(h[:5])[:260] for h in hits[:3] if isinstance(h, list)]
            src_lines.append(f"pattern={sn.get('pattern')}: " + " ; ".join(flat))
    src_txt = "\n".join(src_lines)[:3500]

    selected_shots = select_strided_shots(pack.get("shots") or [], limit=12, allowed_dir=allowed_shot_dir)
    shot_paths = [Path(s["path"]) for s in selected_shots]
    # Compute consecutive screenshot pixel diffs on the fly for legacy packs that lacked them,
    # so the judge receives ground-truth changed_pct / MAE when inspecting paused or static frames.
    shot_diffs_by_file: dict[str, dict[str, float | int]] = {}
    prev_valid_path: Path | None = None
    for s in selected_shots:
        p = Path(s["path"])
        existing_diff = s.get("pixel_diff_vs_prev")
        if isinstance(existing_diff, dict):
            shot_diffs_by_file[str(s.get("file") or "")] = existing_diff
        elif prev_valid_path is not None:
            computed = _compute_image_pixel_diff(prev_valid_path, p)
            if computed is not None:
                shot_diffs_by_file[str(s.get("file") or "")] = computed
        prev_valid_path = p

    def _fmt_shot_entry(s: dict[str, Any]) -> str:
        base = f"{s['file']}(f={s['frame']}, {s['label']})"
        d = shot_diffs_by_file.get(str(s.get("file") or ""))
        if d:
            return f"{base}[diff={d['changed_pct']}%/mae={d['mae']}]"
        return base

    shot_manifest = ", ".join(_fmt_shot_entry(s) for s in selected_shots)

    async def _judge_subbatch(sub_aids: list[str]) -> dict[str, dict[str, Any]]:
        sub_results: dict[str, dict[str, Any]] = {}
        for aid in sub_aids:
            if missing_prompt_context(atoms_map[aid]):
                sub_results[aid] = _missing_reference_verdict(pack["scenario_id"])
        sub_aids = [aid for aid in sub_aids if aid not in sub_results]
        if not sub_aids:
            return sub_results
        if not shot_paths:
            active_aids: list[str] = []
            for aid in sub_aids:
                if atoms_map[aid].get("has_visual"):
                    sub_results[aid] = {
                        "scenario_id": pack["scenario_id"],
                        "status": "UNKNOWN",
                        "reason": "missing_visual_evidence",
                        "reasoning": "host fail-closed gate: visual atom requires valid screenshots",
                        "slots": [],
                        "agreed": False,
                    }
                else:
                    active_aids.append(aid)
            if not active_aids:
                return sub_results
        else:
            active_aids = list(sub_aids)

        need_imgs = any(atoms_map[aid].get("has_visual") for aid in active_aids)
        use_imgs = shot_paths if need_imgs else []
        manifest_line = shot_manifest if use_imgs else "(none attached)"

        def _build_prompt(aids_subset: list[str]) -> str:
            sub_block = "\n".join(
                format_atom_requirement(atoms_map[aid])
                for aid in aids_subset
            )
            return (
                f"Scenario: {pack['scenario_id']} — {pack.get('description', '')}\n"
                f"Attached screenshots ({len(use_imgs)} chronological): {manifest_line}\n\n"
                f"=== HOST-RECORDED TIMELINE (100% GENUINE PLAYWRIGHT INPUTS) ===\n{timeline_txt}\n\n"
                + (f"=== HOST-READ SOURCE EXCERPTS ===\n{src_txt}\n\n" if src_txt else "")
                + f"=== ATOMS TO JUDGE ===\n{sub_block}"
            )

        async def _slot(slot_idx: int, aids_subset: list[str]) -> dict[str, dict[str, Any]]:
            try:
                parsed, _ = await call_llm(
                    DUAL_JUDGE_SYSTEM,
                    _build_prompt(aids_subset),
                    use_imgs,
                    judge_effort,
                    420,
                    24576,
                    True,
                )
                raw = parsed.get("results") if isinstance(parsed, dict) else {}
                if not isinstance(raw, dict):
                    raw = {}
                out: dict[str, dict[str, Any]] = {}
                for aid in aids_subset:
                    row = raw.get(aid) or raw.get(f"atom_id={aid}")
                    if not isinstance(row, dict):
                        out[aid] = {
                            "slot": slot_idx,
                            "status": "UNKNOWN",
                            "unknown_reason": "invalid_judge_answer",
                            "reasoning": "missing row",
                            "confidence": None,
                            "precondition_verified": None,
                        }
                        continue
                    ans = str(row.get("answer") or "").strip().lower()
                    conf = _norm_conf(row.get("confidence"))
                    pv = bool(row.get("precondition_verified")) if isinstance(row.get("precondition_verified"), bool) else None
                    ec = bool(row.get("evidence_complete")) if isinstance(row.get("evidence_complete"), bool) else None
                    ev = str(row.get("evidence") or "")[:360]
                    miss = str(row.get("missing") or "")[:300]
                    if blocked_rubric(atoms_map[aid]):
                        st, ur, rsn = "UNKNOWN", "rubric_conflict", "Unresolved rubric conflict"
                    elif ec is False and ans in {"yes", "no"}:
                        st, ur, rsn = "UNKNOWN", "insufficient_evidence", miss or ev
                    elif ans == "yes":
                        st, ur, rsn = "PASS", None, ev
                    elif ans == "no":
                        st, ur, rsn = "FAIL", None, ev
                    else:
                        st, ur, rsn = "UNKNOWN", "insufficient_evidence", miss or ev
                    out[aid] = {
                        "slot": slot_idx,
                        "status": st,
                        "unknown_reason": ur,
                        "reasoning": rsn,
                        "confidence": conf,
                        "precondition_verified": pv,
                        **({"evidence_complete": ec} if ec is not None else {}),
                    }
                return out
            except Exception as exc:
                return {
                    aid: {
                        "slot": slot_idx,
                        "status": "UNKNOWN",
                        "unknown_reason": "judge_error",
                        "reasoning": f"{type(exc).__name__}: {exc}"[:240],
                        "confidence": None,
                        "precondition_verified": None,
                    }
                    for aid in aids_subset
                }

        def _slot_needs_mech_retry(s: dict[str, Any]) -> bool:
            ur = s.get("unknown_reason")
            if ur == "invalid_judge_answer":
                return True
            if ur == "judge_error" and "TimeoutError" not in str(s.get("reasoning") or ""):
                return True
            if s.get("status") in {"PASS", "FAIL"} and _norm_conf(s.get("confidence")) is None:
                return True
            return False

        s1_map, s2_map = await asyncio.gather(_slot(1, active_aids), _slot(2, active_aids))
        retry1 = [aid for aid in active_aids if _slot_needs_mech_retry(s1_map[aid])]
        retry2 = [aid for aid in active_aids if _slot_needs_mech_retry(s2_map[aid])]
        if retry1 or retry2:
            r1_map, r2_map = await asyncio.gather(
                _slot(1, retry1) if retry1 else asyncio.sleep(0, result={}),
                _slot(2, retry2) if retry2 else asyncio.sleep(0, result={}),
            )
            s1_map.update(r1_map)
            s2_map.update(r2_map)

        def _is_hard_pv_blocker(s: dict[str, Any]) -> bool:
            # True precondition failure (not merely evidence_complete=False truncation/framing uncertainty)
            return s.get("precondition_verified") is False and s.get("evidence_complete") is not False

        need_tie: list[str] = []
        need_fail_confirm: list[str] = []
        for aid in active_aids:
            s1, s2 = s1_map[aid], s2_map[aid]
            if any(s.get("unknown_reason") in {"judge_error", "invalid_judge_answer"} for s in (s1, s2)):
                continue
            sts = [s1["status"], s2["status"]]
            if set(sts) == {"PASS", "UNKNOWN"} and not any(_is_hard_pv_blocker(s) for s in (s1, s2)):
                need_tie.append(aid)
            elif (
                sts == ["FAIL", "FAIL"]
                and all(s.get("precondition_verified") is True for s in (s1, s2))
                and all(_norm_conf(s.get("confidence")) in {"high", "medium"} for s in (s1, s2))
                and not all(_norm_conf(s.get("confidence")) == "high" for s in (s1, s2))
            ):
                need_fail_confirm.append(aid)

        slot3_targets = list(dict.fromkeys(need_tie + need_fail_confirm))
        tie_map = await _slot(3, slot3_targets) if slot3_targets else {}
        _pk_events = pack.get("events") or []
        _is_static_only_pack = (
            len(_pk_events) <= 3
            and not (pack.get("shots") or [])
            and bool(pack.get("source_snippets"))
            and all(ev.get("op") == "inspect" for ev in _pk_events if isinstance(ev, dict))
        )
        _replay_evs = [ev for ev in _pk_events if isinstance(ev, dict) and ev.get("op") == "replay_compare"]
        _replay_missing_visual = bool(_replay_evs) and not any(ev.get("shots_compared") for ev in _replay_evs)
        for aid in active_aids:
            if atoms_map[aid].get("has_visual") and not use_imgs:
                sub_results[aid] = {
                    "scenario_id": pack["scenario_id"],
                    "status": "UNKNOWN",
                    "reason": "missing_visual_evidence",
                    "reasoning": "host fail-closed gate: visual atom requires valid screenshots",
                    "slots": [s1_map[aid], s2_map[aid]],
                    "agreed": False,
                }
                continue
            if atoms_map[aid].get("bucket") == "pure_visual" and _replay_missing_visual:
                sub_results[aid] = {
                    "scenario_id": pack["scenario_id"],
                    "status": "UNKNOWN",
                    "reason": "missing_replay_visual_comparison",
                    "reasoning": "host fail-closed gate: pure_visual replay_compare requires paired sub-run screenshots",
                    "slots": [s1_map[aid], s2_map[aid]],
                    "agreed": False,
                }
                continue
            slots = [s1_map[aid], s2_map[aid]]
            psts = [s["status"] for s in slots]
            if psts[0] == psts[1] and psts[0] in {"PASS", "FAIL"}:
                confs = [_norm_conf(s.get("confidence")) for s in slots]
                all_pv = all(s.get("precondition_verified") is True for s in slots)
                all_ev = all(bool(str(s.get("reasoning") or "").strip()) for s in slots)
                if not all(c in {"high", "medium"} for c in confs):
                    res = {
                        "status": "UNKNOWN",
                        "reason": "low_or_missing_confidence",
                        "reasoning": f"invalid/low confidence: {confs}",
                        "slots": slots,
                        "agreed": False,
                    }
                elif not all_ev:
                    res = {
                        "status": "UNKNOWN",
                        "reason": "missing_judge_evidence",
                        "reasoning": "decisive verdict requires non-empty evidence",
                        "slots": slots,
                        "agreed": False,
                    }
                elif psts[0] == "FAIL" and not (all_pv and all(c == "high" for c in confs)):
                    if aid in need_fail_confirm and aid in tie_map:
                        t = tie_map[aid]
                        slots3 = slots + [t]
                        if (
                            sum(s.get("confidence") == "high" for s in slots3) >= 2
                            and t.get("status") == "FAIL"
                            and t.get("precondition_verified") is True
                            and _norm_conf(t.get("confidence")) == "high"
                            and bool(str(t.get("reasoning") or "").strip())
                        ):
                            res = {
                                "status": "FAIL",
                                "reason": None,
                                "reasoning": t["reasoning"],
                                "slots": slots3,
                                "agreed": True,
                                "arbitrated": True,
                            }
                        else:
                            res = {
                                "status": "UNKNOWN",
                                "reason": "fail_requires_verified_high",
                                "reasoning": slots[0]["reasoning"],
                                "slots": slots3,
                                "agreed": False,
                            }
                    else:
                        res = {
                            "status": "UNKNOWN",
                            "reason": "fail_requires_verified_high",
                            "reasoning": slots[0]["reasoning"],
                            "slots": slots,
                            "agreed": False,
                        }
                elif psts[0] == "PASS" and not all_pv:
                    res = {
                        "status": "UNKNOWN",
                        "reason": "pass_requires_verified_precondition",
                        "reasoning": slots[0]["reasoning"],
                        "slots": slots,
                        "agreed": False,
                    }
                else:
                    res = {"status": psts[0], "reason": None, "reasoning": slots[0]["reasoning"], "slots": slots, "agreed": True}
            elif aid in tie_map:
                t = tie_map[aid]
                slots = slots + [t]
                has_blocker = any(s.get("status") == "FAIL" or _is_hard_pv_blocker(s) for s in slots)
                if t["status"] == "PASS" and not has_blocker:
                    ws = [s for s in slots if s["status"] == "PASS"]
                    confs = [_norm_conf(s.get("confidence")) for s in ws]
                    ok = (
                        len(ws) >= 2
                        and all(s.get("precondition_verified") is True for s in ws)
                        and all(bool(str(s.get("reasoning") or "").strip()) for s in ws)
                        and all(c in {"high", "medium"} for c in confs)
                        and any(c == "high" for c in confs)
                    )
                    if ok:
                        best = next((s for s in ws if _norm_conf(s.get("confidence")) == "high"), ws[0])
                        res = {
                            "status": "PASS",
                            "reason": None,
                            "reasoning": best["reasoning"],
                            "slots": slots,
                            "agreed": True,
                            "arbitrated": True,
                        }
                    else:
                        res = {
                            "status": "UNKNOWN",
                            "reason": "repeat_disagreement",
                            "reasoning": f"tie-break insufficient: {[s['status'] for s in slots]}",
                            "slots": slots,
                            "agreed": False,
                        }
                else:
                    res = {
                        "status": "UNKNOWN",
                        "reason": "repeat_disagreement",
                        "reasoning": f"tie-break blocked/unknown: {[s['status'] for s in slots]}",
                        "slots": slots,
                        "agreed": False,
                    }
            else:
                if set(psts) == {"PASS", "FAIL"} or (len({s for s in psts if s in {"PASS", "FAIL"}}) == 1 and "UNKNOWN" in psts):
                    ur = "repeat_disagreement"
                else:
                    ur = slots[0].get("unknown_reason") or "insufficient_evidence"
                res = {"status": "UNKNOWN", "reason": ur, "reasoning": slots[0].get("reasoning") or "", "slots": slots, "agreed": False}
            if _is_static_only_pack and atoms_map[aid].get("bucket") == "state_only" and res.get("status") == "PASS":
                res = {
                    "status": "UNKNOWN",
                    "reason": "static_only_no_runtime_action",
                    "reasoning": "host fail-closed gate: state_only PASS requires runtime action beyond boot-only inspect",
                    "slots": res.get("slots") or slots,
                    "agreed": False,
                }
            from app.services.lean_assertion.run_discovery import is_valid_route_a_verdict
            if res["status"] == "PASS" and exact_frame_conflict(atoms_map[aid], _pk_events):
                res.update(status="UNKNOWN", reason="conflicting_pixel_evidence", agreed=False)
            if res["status"] in {"PASS", "FAIL"} and is_valid_route_a_verdict(res) == "UNKNOWN":
                res.update(status="UNKNOWN", reason="insufficient_verified_votes", agreed=False)
            sub_results[aid] = {"scenario_id": pack["scenario_id"], **res}
        return sub_results

    subbatches = [target_aids[start : start + 6] for start in range(0, len(target_aids), 6)]
    parts = await asyncio.gather(*(_judge_subbatch(sb) for sb in subbatches))
    results_all: dict[str, dict[str, Any]] = {}
    for part in parts:
        results_all.update(part)
    return results_all


def merge_scenario_verdicts(per_sc_verdicts: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Merge per-scenario atom verdicts; keep conflicts permanently sticky AND preserve all conflicting verdicts."""
    merged: dict[str, dict[str, Any]] = {}
    for vmap in per_sc_verdicts:
        for aid, v in vmap.items():
            prev = merged.get(aid)
            if prev is None:
                merged[aid] = v
            elif prev.get("reason") == "cross_scenario_conflict":
                # Permanent fail-closed sticky conflict, but keep auditing record of extra decisive votes
                if v.get("status") in {"PASS", "FAIL"}:
                    confs = list(prev.get("conflicting_verdicts") or [])
                    confs.append({"scenario_id": v.get("scenario_id"), "status": v.get("status"), "reasoning": v.get("reasoning")})
                    merged[aid] = {**prev, "conflicting_verdicts": confs}
                continue
            elif prev["status"] == "UNKNOWN" and v["status"] in {"PASS", "FAIL"}:
                merged[aid] = v
            elif prev["status"] in {"PASS", "FAIL"} and v["status"] in {"PASS", "FAIL"} and prev["status"] != v["status"]:
                merged[aid] = {
                    **v,
                    "status": "UNKNOWN",
                    "reason": "cross_scenario_conflict",
                    "agreed": False,
                    "conflicting_verdicts": [
                        {"scenario_id": prev.get("scenario_id"), "status": prev.get("status"), "reasoning": prev.get("reasoning")},
                        {"scenario_id": v.get("scenario_id"), "status": v.get("status"), "reasoning": v.get("reasoning")},
                    ],
                }
    return merged


_STEP1_CACHE_LOCKS: dict[str, asyncio.Lock] = {}


async def run_task_cartographer(
    model_name: str,
    tid: str,
    atoms: list[dict[str, Any]],
    out_root: Path,
    call_llm: LLMCallable,
    *,
    step1_effort: str = "max",
    cartographer_effort: str = "xhigh",
    repair_effort: str = "max",
    judge_effort: str = "xhigh",
    scenario_concurrency: int = 3,
    force: bool = False,
    original_total_atoms: int | None = None,
    skipped_legacy_pass_ids: list[str] | None = None,
    browser_sem: asyncio.Semaphore | None = None,
    step1_cache_dir: Path | None = None,
    max_traj_repairs: int = 12,
    max_ev_repairs: int = 3,
) -> dict[str, Any]:
    """Run full 3-stage Route A evaluation for one `(model_name, tid)`."""
    t0 = time.monotonic()
    entry_str = (atoms[0].get("models") or {}).get(model_name)
    assert entry_str and Path(entry_str).is_file(), f"Missing entry HTML for {model_name} {tid}"
    entry_path = Path(entry_str)
    source_sha256 = _file_sha256(entry_path)
    atoms_sha256 = hashlib.sha256(
        json.dumps(sorted(it["atom_id"] for it in atoms), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    # A corrected or newly supplied reference must invalidate plans and judgments keyed by ID.
    requirements = sorted((it["atom_id"], format_atom_requirement(it), blocked_rubric(it)) for it in atoms)
    provenance = {
        "evaluator_sha256": LOADED_EVALUATOR_SHA256,
        "source_sha256": source_sha256,
        "atoms_sha256": atoms_sha256,
        "requirements_sha256": hashlib.sha256(json.dumps(requirements, ensure_ascii=False).encode()).hexdigest(),
        "judge_model": getattr(call_llm, "_judge_model", None),
        "step1_effort": step1_effort,
        "cartographer_effort": cartographer_effort,
        "repair_effort": repair_effort,
        "judge_effort": judge_effort,
    }
    task_dir = out_root / _safe(model_name) / _safe(tid)
    task_dir.mkdir(parents=True, exist_ok=True)
    from app.services.lean_assertion.run_discovery import verify_scenario_sources
    verify_scenario_sources(task_dir, source_sha256)
    summary_file = task_dir / "summary.json"
    if summary_file.is_file() and not force:
        existing = json.loads(summary_file.read_text(encoding="utf-8"))
        ex_prov = existing.get("provenance") or {}
        if (
            all(ex_prov.get(k) == v for k, v in provenance.items())
            and ex_prov.get("evaluator_sha256") == LOADED_EVALUATOR_SHA256
            and ex_prov.get("atoms_sha256") == atoms_sha256
        ):
            print(f"[SKIP {model_name} {tid}] Already completed (provenance match): {existing.get('status_counts')}", flush=True)
            return existing

    atoms_map = {it["atom_id"]: it for it in atoms}
    clean_src = _prepare_clean_source(entry_path)

    plan_file = task_dir / "cartographer_plan.json"
    plan: dict[str, Any] | None = None
    if plan_file.is_file() and not force:
        cand_plan = json.loads(plan_file.read_text(encoding="utf-8"))
        p_prov = cand_plan.get("provenance") or {}
        if all(p_prov.get(k) == v for k, v in provenance.items()):
            plan = cand_plan
            print(f"[CARTOGRAPHER {model_name} {tid}] Loaded cached plan ({len(plan.get('scenarios') or [])} scenarios)", flush=True)
    if plan is None:
        bp: dict[str, Any] | None = None
        bp_usage: dict[str, Any] = {}
        cache_hit = False
        if step1_cache_dir is not None and not force:
            step1_cache_dir.mkdir(parents=True, exist_ok=True)
            s1_cache_file = step1_cache_dir / f"{source_sha256}.json"
            s1_lock = _STEP1_CACHE_LOCKS.setdefault(source_sha256, asyncio.Lock())
            async with s1_lock:
                if s1_cache_file.is_file():
                    try:
                        cached_bp = json.loads(s1_cache_file.read_text(encoding="utf-8"))
                        if isinstance(cached_bp, dict) and cached_bp.get("readonly_inspect_js"):
                            bp = cached_bp
                            cache_hit = True
                            print(f"[CARTOGRAPHER {model_name} {tid}] Step 1/2 cache HIT ({source_sha256[:10]})", flush=True)
                    except Exception:
                        bp = None
                if bp is None:
                    print(f"[CARTOGRAPHER {model_name} {tid}] Step 1/2: Reverse-engineering inspect_js from {len(clean_src)} chars...", flush=True)
                    bp, bp_usage = await call_llm(
                        INSPECT_SYSTEM,
                        f"Task: {tid} ({atoms[0].get('title', '')})\n\n=== GAME SOURCE ({entry_path.name}) ===\n{clean_src}",
                        None,
                        step1_effort,
                        420,
                        24576,
                        True,
                    )
                    r_ins_tmp = str(bp.get("readonly_inspect_js") or "").strip()
                    r_err_tmp = _check_probe_js_readonly(r_ins_tmp) if r_ins_tmp else "empty"
                    if r_err_tmp is not None:
                        print(f"[CARTOGRAPHER {model_name} {tid}] Step 1 inspect_js rejected ({r_err_tmp}); auto-fixing...", flush=True)
                        fix_bp, _ = await call_llm(
                            "Rewrite `readonly_inspect_js` so it is 100% read-only with NO mutating `=` assignments. Return JSON `{\"readonly_inspect_js\": \"...\"}` only.",
                            f"Rejected error: {r_err_tmp}\nOriginal:\n{r_ins_tmp}",
                            None,
                            step1_effort,
                            180,
                            16384,
                            True,
                        )
                        cand = str(fix_bp.get("readonly_inspect_js") or "").strip()
                        if cand and _check_probe_js_readonly(cand) is None:
                            bp = {**bp, "readonly_inspect_js": cand}
                    try:
                        _atomic_write_json(s1_cache_file, {
                            "source_sha256": source_sha256,
                            "game_summary": str(bp.get("game_summary") or ""),
                            "control_paradigm": str(bp.get("control_paradigm") or "other"),
                            "boot_steps": _sanitize_scenario_steps(bp.get("boot_steps") or []),
                            "readonly_inspect_js": str(bp.get("readonly_inspect_js") or "").strip(),
                        })
                    except Exception:
                        pass
        if bp is None:
            print(f"[CARTOGRAPHER {model_name} {tid}] Step 1/2: Reverse-engineering inspect_js from {len(clean_src)} chars...", flush=True)
            bp, bp_usage = await call_llm(
                INSPECT_SYSTEM,
                f"Task: {tid} ({atoms[0].get('title', '')})\n\n=== GAME SOURCE ({entry_path.name}) ===\n{clean_src}",
                None,
                step1_effort,
                420,
                24576,
                True,
            )
        g_summary = str(bp.get("game_summary") or "")
        control_paradigm = str(bp.get("control_paradigm") or "other")
        boot_steps = _sanitize_scenario_steps(bp.get("boot_steps") or [])
        r_inspect = str(bp.get("readonly_inspect_js") or "").strip()
        if not cache_hit:
            r_err = _check_probe_js_readonly(r_inspect) if r_inspect else "empty"
            if r_err is not None:
                print(f"[CARTOGRAPHER {model_name} {tid}] Step 1 inspect_js rejected ({r_err}); auto-fixing...", flush=True)
                fix_bp, _ = await call_llm(
                    "Rewrite `readonly_inspect_js` so it is 100% read-only with NO mutating `=` assignments. Return JSON `{\"readonly_inspect_js\": \"...\"}` only.",
                    f"Rejected error: {r_err}\nOriginal:\n{r_inspect}",
                    None,
                    step1_effort,
                    180,
                    16384,
                    True,
                )
                cand = str(fix_bp.get("readonly_inspect_js") or "").strip()
                if cand and _check_probe_js_readonly(cand) is None:
                    r_inspect = cand
            print(
                f"[CARTOGRAPHER {model_name} {tid}] Step 1 done in {time.monotonic()-t0:.1f}s "
                f"(paradigm={control_paradigm}, in={bp_usage.get('prompt_tokens')}, out={bp_usage.get('completion_tokens')})",
                flush=True,
            )

        batches = batch_atoms_by_parent(atoms, max_batch_size=6)

        async def _plan_batch(b_tag: str, b_atoms: list[dict[str, Any]], total_b: int) -> list[dict[str, Any]]:
            b_txt = "\n".join(
                format_atom_requirement(it)
                for it in b_atoms
            )
            prompt = (
                f"Task: {tid}\n"
                f"Game summary: {g_summary}\n"
                f"Control paradigm: {control_paradigm}\n"
                f"Verified boot_steps: {json.dumps(boot_steps, ensure_ascii=False)}\n"
                f"readonly_inspect_js (populates S.__probe): {r_inspect}\n\n"
                f"=== FILTERED GAME SOURCE ===\n{clean_src}\n\n"
                f"Batch {b_tag}/{total_b} ({len(b_atoms)} atoms)\n"
                f"=== ATOMS TO COVER IN THIS BATCH ===\n{b_txt}\n\n"
                f"IMPORTANT: Inside JSON string values (like `expr`, `control_js`), use single quotes `'` "
                f"(never unescaped double quotes `\"`) so the JSON is 100% valid."
            )
            try:
                res, _ = await call_llm(SCENARIO_BATCH_SYSTEM, prompt, None, cartographer_effort, 420, 24576, True)
            except Exception as exc:
                print(f"[CARTOGRAPHER-BATCH-ERR {model_name} {tid} {b_tag}] {type(exc).__name__}: {exc}", flush=True)
                return []
            scs = res.get("scenarios") or []
            for j, sc in enumerate(scs):
                if isinstance(sc, dict):
                    sc["id"] = f"{b_tag}_{sc.get('id') or f'S{j+1}'}"
            return [sc for sc in scs if isinstance(sc, dict)]

        batch_scs = await asyncio.gather(*(_plan_batch(f"B{i+1}", b, len(batches)) for i, b in enumerate(batches)))
        all_scenarios = [sc for sub in batch_scs for sc in sub]

        # Coverage-gap passes (up to 2 rounds, halving batch size to 3 to prevent length truncation)
        for gap_round in (1, 2):
            covered_ids = {aid for sc in all_scenarios for aid in (sc.get("atom_ids") or [])}
            uncovered = [it for it in atoms if it["atom_id"] not in covered_ids]
            if not uncovered:
                break
            gap_bs = 3 if gap_round == 1 else 2
            gap_batches = batch_atoms_by_parent(uncovered, max_batch_size=gap_bs)
            print(
                f"[CARTOGRAPHER {model_name} {tid}] Coverage-gap pass {gap_round}/2 for {len(uncovered)} uncovered atoms "
                f"across {len(gap_batches)} batch(es) (bs={gap_bs})...",
                flush=True,
            )
            gap_scs = await asyncio.gather(
                *(_plan_batch(f"G{gap_round}_{i+1}", b, len(gap_batches)) for i, b in enumerate(gap_batches))
            )
            all_scenarios.extend(sc for sub in gap_scs for sc in sub)

        if not all_scenarios:
            raise RuntimeError(f"All scenario planning batches failed for {model_name} {tid} (0 scenarios generated)")
        plan = {
            "provenance": provenance,
            "game_summary": g_summary,
            "control_paradigm": control_paradigm,
            "boot_steps": boot_steps,
            "readonly_inspect_js": r_inspect,
            "scenarios": all_scenarios,
        }
        _atomic_write_json(plan_file, plan)
        print(
            f"[CARTOGRAPHER {model_name} {tid}] Generated {len(all_scenarios)} scenarios across {len(batches)} batches "
            f"in {time.monotonic()-t0:.1f}s",
            flush=True,
        )

    raw_html = entry_path.read_text(encoding="utf-8", errors="ignore")
    patched_html, _ = _inject_closure_bridge_html(raw_html)
    inspect_js = str(plan.get("readonly_inspect_js") or "").strip()
    g_summary = str(plan.get("game_summary") or "")
    control_paradigm = str(plan.get("control_paradigm") or "other")
    boot_steps = _sanitize_scenario_steps(plan.get("boot_steps") or [])
    scenarios = plan.get("scenarios") or []

    if browser_sem is not None:
        await browser_sem.acquire()
    pool = LeanBrowserPool(entry_path)
    sem_sc = asyncio.Semaphore(max(1, int(scenario_concurrency)))

    async def _run_sc(sc: dict[str, Any]) -> dict[str, Any]:
        async with sem_sc:
            try:
                return await asyncio.wait_for(
                    execute_scenario(pool, patched_html, entry_path, inspect_js, sc, task_dir),
                    timeout=240.0,
                )
            except asyncio.TimeoutError:
                sid = _safe(sc.get("id") or "S00")
                s_dir = task_dir / "scenarios" / sid
                s_dir.mkdir(parents=True, exist_ok=True)
                pack = {
                    "scenario_id": sid,
                    "description": sc.get("description") or "",
                    "atom_ids": sc.get("atom_ids") or [],
                    "elapsed_s": 240.0,
                    "events": [],
                    "shots": [],
                    "screenshots_skipped": 0,
                    "source_snippets": [],
                    "errors": ["scenario_exception: TimeoutError: scenario hard timeout (240s)"],
                    "evaluator_sha256": LOADED_EVALUATOR_SHA256,
                    "source_sha256": source_sha256,
                }
                _atomic_write_json(s_dir / "evidence_pack.json", pack)
                return pack

    try:
        # Pre-flight smoke check on inspect_js BEFORE running all scenarios
        smoke = await _smoke_check_inspect_and_boot(pool, patched_html, inspect_js, boot_steps)
        if not smoke.get("ok"):
            print(f"[SMOKE-REPAIR {model_name} {tid}] Pre-flight inspect_js failed ({smoke.get('error')}); repairing...", flush=True)
            rep_prompt = (
                f"Pre-flight browser test of `readonly_inspect_js` failed with:\n{smoke.get('error')}\n\n"
                f"Original readonly_inspect_js:\n{inspect_js}\n\n"
                f"Return JSON `{{\"readonly_inspect_js\": \"...\"}}` fixing the error (100% read-only, use `typeof x !== 'undefined'` guards)."
            )
            try:
                rep, _ = await call_llm(
                    "Fix the read-only JS inspect expression. Return JSON with key `readonly_inspect_js` only.",
                    rep_prompt,
                    None,
                    repair_effort,
                    180,
                    8192,
                    True,
                )
                cand = str(rep.get("readonly_inspect_js") or "").strip()
                if cand and _check_probe_js_readonly(cand) is None:
                    re_smoke = await _smoke_check_inspect_and_boot(pool, patched_html, cand, boot_steps)
                    if re_smoke.get("ok"):
                        inspect_js = cand
                        plan["readonly_inspect_js"] = inspect_js
                        _atomic_write_json(plan_file, plan)
                    else:
                        print(f"[SMOKE-REPAIR-VERIFY-FAIL {model_name} {tid}] {re_smoke.get('error')}", flush=True)
            except Exception as exc:
                print(f"[SMOKE-REPAIR-ERR {model_name} {tid}] {type(exc).__name__}: {exc}", flush=True)

        packs = list(await asyncio.gather(*(_run_sc(sc) for sc in scenarios)))

        # Self-repair 1: trigger on any inspect() / inspect_rejected error
        inspect_errs = [
            e for pk in packs for e in (pk.get("errors") or []) if "inspect(" in e or "inspect_rejected:" in e
        ]
        if inspect_errs:
            print(f"[SELF-REPAIR {model_name} {tid}] Found {len(inspect_errs)} inspect errors; repairing inspect_js...", flush=True)
            rep_prompt = (
                f"Your `readonly_inspect_js` failed in the browser with errors:\n"
                + "\n".join(inspect_errs[:8])
                + f"\n\nOriginal readonly_inspect_js:\n{inspect_js}\n\n"
                f"Return JSON `{{\"readonly_inspect_js\": \"...\"}}` fixing the ReferenceError/TypeError "
                f"(use `typeof x !== 'undefined'` guards and exact names from the game source)."
            )
            try:
                rep, _ = await call_llm(
                    "Fix the read-only JS inspect expression. Return JSON with key `readonly_inspect_js` only.",
                    rep_prompt,
                    None,
                    repair_effort,
                    180,
                    8192,
                    True,
                )
                new_inspect = str(rep.get("readonly_inspect_js") or "").strip()
                if new_inspect and _check_probe_js_readonly(new_inspect) is None:
                    inspect_js = new_inspect
                    plan["readonly_inspect_js"] = inspect_js
                    plan_file.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
                    failed_idx = [
                        i
                        for i, pk in enumerate(packs)
                        if any("inspect(" in e or "inspect_rejected:" in e for e in (pk.get("errors") or []))
                    ]
                    re_packs = list(await asyncio.gather(*(_run_sc(scenarios[i]) for i in failed_idx)))
                    for i, pk in zip(failed_idx, re_packs):
                        packs[i] = pk
            except Exception as exc:
                print(f"[SELF-REPAIR-ERR {model_name} {tid}] {type(exc).__name__}: {exc}", flush=True)

        # Self-repair 2: focused trajectory repair on top-N scenarios with missed goals
        missed_indices = [
            i for i, pk in enumerate(packs)
            if _scenario_missed_goals(pk) and len(pk.get("atom_ids") or []) >= 1
        ]
        missed_indices.sort(key=lambda i: len(packs[i].get("atom_ids") or []), reverse=True)
        missed_indices = missed_indices[:max(0, int(max_traj_repairs))]
        if missed_indices:
            print(
                f"[TRAJ-REPAIR {model_name} {tid}] Repairing {len(missed_indices)} scenarios with missed steer/step_until goals...",
                flush=True,
            )

            async def _repair_one(idx: int) -> tuple[int, dict[str, Any] | None]:
                sc = scenarios[idx]
                pk = packs[idx]
                misses = _scenario_missed_goals(pk)
                rep_prompt = (
                    f"Task: {tid} — Scenario {sc.get('id')}\n"
                    f"Game summary: {g_summary}\n"
                    f"Control paradigm: {control_paradigm}\n"
                    f"Verified boot_steps: {json.dumps(boot_steps, ensure_ascii=False)}\n"
                    f"readonly_inspect_js (populates S.__probe): {inspect_js}\n\n"
                    f"Missed goals: {'; '.join(misses)}\n\n"
                    f"=== ORIGINAL SCENARIO ===\n{json.dumps(sc, ensure_ascii=False)[:4000]}\n\n"
                    f"=== ACTUAL BROWSER TIMELINE ===\n{_compact_events_for_repair(pk)}\n\n"
                    f"Return JSON `{{\"steps\": [...]}}` fixing the genuine-input trajectory."
                )
                try:
                    rep, _ = await call_llm(TRAJECTORY_REPAIR_SYSTEM, rep_prompt, None, repair_effort, 420, 24576, True)
                    new_steps = rep.get("steps")
                    if isinstance(new_steps, list) and any(isinstance(s, dict) for s in new_steps):
                        sc2 = {**sc, "id": f"{sc.get('id')}_r2", "steps": new_steps}
                        pk2 = await _run_sc(sc2)
                        return idx, pk2
                except Exception as exc:
                    print(f"[TRAJ-REPAIR-ERR {sc.get('id')}] {type(exc).__name__}: {exc}", flush=True)
                return idx, None

            rep_results = await asyncio.gather(*(_repair_one(i) for i in missed_indices))
            improved = 0
            for idx, pk2 in rep_results:
                if pk2 is None:
                    continue
                m1 = _scenario_missed_goal_labels(packs[idx])
                m2 = _scenario_missed_goal_labels(pk2)
                if len(m2) < len(m1):
                    packs[idx] = pk2
                    improved += 1
                elif bool(m1 - m2):
                    # Resolved at least one previously missed goal even if another appeared -> union merge
                    packs.append(pk2)
                    improved += 1
                # Otherwise discard non-improved _r2 instead of burning duplicate Stage 3 judge calls!
            print(f"[TRAJ-REPAIR {model_name} {tid}] Done: {improved}/{len(missed_indices)} improved", flush=True)
    finally:
        try:
            await pool.aclose()
        finally:
            if browser_sem is not None:
                browser_sem.release()

    print(
        f"[BROWSER DONE {model_name} {tid}] {len(packs)} scenarios executed in {time.monotonic()-t0:.1f}s "
        f"(total shots={sum(len(p['shots']) for p in packs)}, errors={sum(len(p['errors']) for p in packs)})",
        flush=True,
    )

    per_sc_verdicts = list(
        await asyncio.gather(
            *(
                judge_scenario_atoms(
                    pk,
                    atoms_map,
                    call_llm,
                    judge_effort=judge_effort,
                    allowed_shot_dir=task_dir / "scenarios" / _safe(pk.get("scenario_id") or "S00") / "shots",
                )
                for pk in packs
            )
        )
    )
    merged = merge_scenario_verdicts(per_sc_verdicts)

    # Self-repair 3 (Tier A3): targeted evidence re-capture for pv=True, ec=False near-miss UNKNOWNs
    ev_target_aids = {aid for aid, v in merged.items() if _is_pv_true_ec_false_unknown(v)}
    if ev_target_aids:
        sc_by_id = {_safe(sc.get("id") or "S00"): sc for sc in scenarios}
        ev_by_base: dict[str, tuple[dict[str, Any], dict[str, Any], list[str], bool]] = {}
        for pk in packs:
            pk_aids = [aid for aid in (pk.get("atom_ids") or []) if aid in ev_target_aids]
            if not pk_aids:
                continue
            pk_sid = str(pk.get("scenario_id") or "")
            is_r2 = pk_sid.endswith("_r2")
            base_sid = pk_sid[:-3] if is_r2 else pk_sid
            orig_sc = sc_by_id.get(pk_sid) or sc_by_id.get(base_sid)
            if orig_sc is not None:
                prev = ev_by_base.get(base_sid)
                if prev is None or (is_r2 and not prev[3]) or (is_r2 == prev[3] and len(pk_aids) > len(prev[2])):
                    ev_by_base[base_sid] = (orig_sc, pk, pk_aids, is_r2)
        ev_candidates: list[tuple[dict[str, Any], dict[str, Any], list[str]]] = [
            (orig_sc, pk, pk_aids) for orig_sc, pk, pk_aids, _ in ev_by_base.values()
        ]
        ev_candidates.sort(key=lambda x: len(x[2]), reverse=True)
        ev_candidates = ev_candidates[:max(0, int(max_ev_repairs))]
        if ev_candidates:
            print(
                f"[EV-REPAIR {model_name} {tid}] Re-capturing missing evidence for {len(ev_target_aids)} pv=True/ec=False atom(s) "
                f"across {len(ev_candidates)} scenario(s)...",
                flush=True,
            )
            if browser_sem is not None:
                await browser_sem.acquire()
            ev_pool = LeanBrowserPool(entry_path)
            ev_sem = asyncio.Semaphore(max(1, int(scenario_concurrency)))

            async def _run_ev_repair(orig_sc: dict[str, Any], pk: dict[str, Any], target_aids: list[str]) -> dict[str, dict[str, Any]]:
                missing_lines = []
                for aid in target_aids[:6]:
                    v = merged.get(aid) or {}
                    reasons = [str(s.get("reasoning") or "").strip() for s in (v.get("slots") or []) if str(s.get("reasoning") or "").strip()]
                    chk = str((atoms_map.get(aid, {}).get("atom") or {}).get("check") or "")[:220]
                    missing_lines.append(f'- "{aid}" ({chk}): {(" | ".join(reasons[:2]))[:320]}')
                rep_prompt = (
                    f"Task: {tid} — Evidence-Completeness Repair for Scenario {orig_sc.get('id')}\n"
                    f"Game summary: {g_summary}\n"
                    f"Control paradigm: {control_paradigm}\n"
                    f"Verified boot_steps: {json.dumps(boot_steps, ensure_ascii=False)}\n"
                    f"readonly_inspect_js (populates S.__probe): {inspect_js}\n\n"
                    f"The precondition WAS reached in the prior run, but judges marked evidence_complete=false for:\n"
                    + "\n".join(missing_lines)
                    + f"\n\n=== ORIGINAL SCENARIO ===\n{json.dumps(orig_sc, ensure_ascii=False)[:4000]}\n\n"
                    f"=== PRIOR BROWSER TIMELINE ===\n{_compact_events_for_repair(pk)}\n\n"
                    f"Keep the working genuine-input path to the precondition, and add targeted `screenshot`, `burst`, "
                    f"`inspect`, or `sample_60hz` steps (BEFORE and AFTER the key transition) to capture the exact missing evidence. "
                    f"Return JSON `{{\"steps\": [...]}}`."
                )
                try:
                    rep, _ = await call_llm(TRAJECTORY_REPAIR_SYSTEM, rep_prompt, None, repair_effort, 420, 24576, True)
                    new_steps = rep.get("steps")
                    if not (isinstance(new_steps, list) and any(isinstance(s, dict) for s in new_steps)):
                        return {}
                    sc_ev = {**orig_sc, "id": f"{orig_sc.get('id')}_evrep", "atom_ids": target_aids, "steps": new_steps}
                    async with ev_sem:
                        pk_ev = await asyncio.wait_for(
                            execute_scenario(ev_pool, patched_html, entry_path, inspect_js, sc_ev, task_dir),
                            timeout=240.0,
                        )
                    return await judge_scenario_atoms(
                        pk_ev,
                        atoms_map,
                        call_llm,
                        judge_effort=judge_effort,
                        allowed_shot_dir=task_dir / "scenarios" / _safe(pk_ev.get("scenario_id") or "S00") / "shots",
                    )
                except Exception as exc:
                    print(f"[EV-REPAIR-ERR {orig_sc.get('id')}] {type(exc).__name__}: {exc}", flush=True)
                    return {}

            try:
                ev_verdicts = list(await asyncio.gather(*(_run_ev_repair(sc, pk, aids) for sc, pk, aids in ev_candidates)))
            finally:
                try:
                    await ev_pool.aclose()
                finally:
                    if browser_sem is not None:
                        browser_sem.release()
            ev_resolved = sum(1 for vm in ev_verdicts for v in vm.values() if v.get("status") in {"PASS", "FAIL"})
            if any(ev_verdicts):
                merged = merge_scenario_verdicts(per_sc_verdicts + [vm for vm in ev_verdicts if vm])
            print(f"[EV-REPAIR {model_name} {tid}] Done: resolved {ev_resolved}/{len(ev_target_aids)} atom(s)", flush=True)

    final_cnt: Counter[str] = Counter()
    for it in atoms:
        aid = it["atom_id"]
        v = merged.get(aid) or {
            "status": "UNKNOWN",
            "reason": "not_covered_by_scenario",
            "reasoning": "no scenario covered this atom",
            "slots": [],
            "agreed": False,
        }
        if missing_prompt_context(it):
            v = _missing_reference_verdict(v.get("scenario_id"))
        final_cnt[v["status"]] += 1
        safe_aid = _safe(aid)
        rf = task_dir / "atoms" / safe_aid / "result.json"
        rec = {
            "task_id": tid,
            "model": model_name,
            "atom_id": aid,
            "parent_id": it["parent_id"],
            "bucket": it["bucket"],
            "check": (it["atom"].get("check") or it["atom"].get("text") or "").strip(),
            "route_a_v1": True,
            "route_a_version": "v5",
            "provenance": provenance,
            **v,
        }
        _atomic_write_json(rf, rec)

    wall = round(time.monotonic() - t0, 1)
    dec = final_cnt["PASS"] + final_cnt["FAIL"]
    orig_total = int(original_total_atoms) if original_total_atoms is not None else len(atoms)
    skipped_ids = list(skipped_legacy_pass_ids or [])
    summary = {
        "task_id": tid,
        "model": model_name,
        "route_a_version": "v5",
        "provenance": provenance,
        "total_atoms": orig_total,
        "evaluated_atoms": len(atoms),
        "skipped_legacy_pass_count": len(skipped_ids),
        "skipped_legacy_pass_ids": skipped_ids,
        "scenarios": len(packs),
        "wall_seconds": wall,
        "status_counts": dict(final_cnt),
        "decided_pct": round(dec / max(1, len(atoms)) * 100, 1),
        "unknown_pct": round(final_cnt["UNKNOWN"] / max(1, len(atoms)) * 100, 1),
    }
    _atomic_write_json(summary_file, summary)
    print(
        f"=== ROUTE-A DONE {model_name} {tid}: {len(atoms)} atoms in {wall}s | "
        f"P={final_cnt['PASS']} F={final_cnt['FAIL']} U={final_cnt['UNKNOWN']} | "
        f"decided={summary['decided_pct']}% (UNKNOWN={summary['unknown_pct']}%) ===",
        flush=True,
    )
    return summary
