"""Inspect source facts and compare exported state across repeated runs.

Static checks record file properties. Determinism checks replay the same
inputs with controlled seeds and report the state paths that differ.
An unavailable state snapshot leaves the result UNKNOWN.
"""
from __future__ import annotations

from app.services.lean_assertion.state_pass import settle
import hashlib
import json
import re
from pathlib import Path

from app.services.lean_assertion import STEPPED_CLOCK_JS

# ---------------------------------------------------------------------------- static

REFERENCE_PATTERNS = {
    "single_html_script": r"<script[^>]*src\s*=",
    "importmap": r'<script[^>]*type\s*=\s*["\']importmap',
    "es_module": r'<script[^>]*type\s*=\s*["\']module',
    "local_three": r"assets/_shared/three",
    "arena_state": r"__arena_state",
    "math_random": r"Math\.random\s*\(",
    "date_now": r"Date\.now\s*\(",
    "performance_now": r"performance\.now\s*\(",
    "crypto_random": r"getRandomValues\s*\(",
    "request_animation_frame": r"requestAnimationFrame\s*\(",
    "audio_context": r"AudioContext",
    "shader_material": r"ShaderMaterial",
}


# Flag requirements that a literal source search cannot establish.
_RUNTIME_TELLTALES = (
    "伤害", "血量", "HP", "位置", "速度", "录像", "采样", "逐帧", "复活", "天气",
    "距离", "坐标", "播放", "显示", "可见", "画面", "HUD", "读取",
    "damage", "health", "position", "velocity", "frame", "video", "visible", "playback",
    "read ", "__arena_state", "respawn", "weather",
)


def describes_runtime_behaviour(atom: dict) -> str | None:
    """The runtime word that makes a source-only label unable to decide this atom, or None.

    This guards the ATOM, not the search: it says "no source search can settle this", which holds
    whatever terms the model proposes.
    """
    contract = atom.get("contract") or {}
    template = atom.get("template") or {}
    text = " ".join(str(value or "") for value in (
        contract.get("expected"), contract.get("input_or_trigger"),
        template.get("observable"), template.get("property")))
    lowered = text.lower()
    for word in _RUNTIME_TELLTALES:
        if word.lower() in lowered:
            return word
    return None


def static_facts(entry: Path) -> dict:
    """Mechanical facts about the deliverable; no judgment about whether they are good."""
    text = entry.read_text(encoding="utf-8", errors="replace")
    facts = {"bytes": len(text.encode("utf-8")), "sha1": hashlib.sha1(text.encode()).hexdigest()[:12]}
    for name, pattern in REFERENCE_PATTERNS.items():
        facts[name] = len(re.findall(pattern, text))
    facts["external_urls"] = sorted(set(re.findall(r"https?://[^\s\"'<>)]+", text)))[:10]
    # Non-ASCII runs are a cheap proxy for "UI text is not English" when the atom asks that.
    facts["cjk_chars"] = len(re.findall(r"[\u4e00-\u9fff]", text))
    facts["src_files"] = sorted(set(re.findall(r'<script[^>]*src\s*=\s*["\']([^"\']+)["\']', text)))[:20]
    return facts


SOURCE_SEARCH_PROMPT = """Decide one source-level requirement by searching the game's source text.

You are given the requirement and a mechanical fact sheet about the file (counts, referenced
paths). You may also be given a list of matches for terms the requirement names.

Answer with a verdict ONLY when a search of the source is decisive. Otherwise answer unknown and
say what a search cannot establish.

Reply with JSON only:
{"verdict": "PASS" | "FAIL" | "unknown",
 "terms": ["literal substrings to search for"],
 "must_be_absent": true | false,
 "reasoning": "one sentence tied to the search result"}
For "must_be_absent": PASS means none of the terms occur; FAIL means at least one does.
A term that is merely plausible is not enough: name substrings the requirement itself implies."""


def static_search_prompt(atom: dict, facts: dict, source_text: str = "", budget: int = 40000) -> str:
    """Supply the search planner with file facts and a bounded source excerpt."""
    import json as _json
    if not source_text:
        body = "(source not supplied -- answer unknown)"
    elif len(source_text) <= budget:
        body = source_text
    else:
        head = source_text[: budget // 3]
        tail = source_text[-(budget - budget // 3):]
        body = (head + "\n\n/* … middle omitted for length … */\n\n" + tail)
    return (SOURCE_SEARCH_PROMPT + "\n\n=== ATOM ===\n" + _json.dumps(atom, ensure_ascii=False) +
            "\n\n=== FILE FACTS ===\n" + _json.dumps(
                {k: facts.get(k) for k in ("bytes", "math_random", "cjk_chars", "local_three",
                                           "arena_state", "src_files", "external_urls")},
                ensure_ascii=False) +
            "\n\n=== SOURCE TEXT (search this) ===\n" + body)


def apply_static_search(verdict: dict, source_text: str, *, atom: dict | None = None) -> dict:
    """Search the file for literal terms and defer checks requiring runtime evidence."""
    if atom is not None:
        runtime = describes_runtime_behaviour(atom)
        if runtime:
            return {"status": "UNKNOWN", "unknown_reason": "runtime_behaviour_not_source",
                    "reasoning": ("the atom's expected text describes runtime behaviour ("
                                  + repr(runtime) + "), which a source search cannot establish; "
                                  "its source-only evidence label cannot decide it")}
    status = verdict.get("verdict")
    terms = [t for t in (verdict.get("terms") or []) if isinstance(t, str) and t.strip()]
    # Use the search terms even when the planner declined to predict a verdict.
    if not terms:
        return {"status": "UNKNOWN", "unknown_reason": "no_static_rule",
                "reasoning": verdict.get("reasoning") or "the requirement needs more than a source search"}
    hits = {t: source_text.count(t) for t in terms}
    any_hit = any(v > 0 for v in hits.values())
    if verdict.get("must_be_absent"):
        # PASS = absent, FAIL = present. The search result decides, not the model's claim.
        decided = "PASS" if not any_hit else "FAIL"
    else:
        decided = "PASS" if any_hit else "FAIL"
    return {"status": decided,
            "reasoning": f"{verdict.get('reasoning','')} | searched {terms[:4]} -> {hits}",
            "search_hits": hits}


def judge_static(atom: dict, facts: dict) -> dict:
    """Decide a static atom from the facts, or say why it cannot be decided this way."""
    from app.services.lean_assertion import atom_text
    check = atom_text(atom).lower()
    status, reason = "UNKNOWN", "no static rule matches this atom"
    if "math.random" in check:
        # The requirement is about the game's own source, so a hit anywhere is decisive only
        # when the file is self-contained; the count is reported either way.
        status = "FAIL" if facts["math_random"] else "PASS"
        reason = f"Math.random( occurrences in the deliverable: {facts['math_random']}"
    elif "单文件" in check or "single file" in check or "single html" in check:
        status = "PASS" if not facts["src_files"] else "FAIL"
        reason = f"external script sources: {facts['src_files'] or 'none'}"
    elif "three" in check and ("local" in check or "shared" in check or "本地" in check):
        status = "PASS" if facts["local_three"] else "FAIL"
        reason = f"local three.js references: {facts['local_three']}"
    elif "英文" in check or "english" in check:
        # Only decisive when the file contains no CJK at all; a single hit is reported, not judged,
        # because a comment or a locale string is not proof of non-English UI.
        if facts["cjk_chars"] == 0:
            status, reason = "PASS", "no CJK characters in the deliverable"
        else:
            reason = f"{facts['cjk_chars']} CJK characters present; needs a rendered check to know if it is UI"
    elif "__arena_state" in check:
        # An export reference alone cannot verify a runtime value.
        status, reason = "UNKNOWN", (
            f"__arena_state is referenced {facts['arena_state']} time(s) in the source, but the "
            f"requirement is a runtime reading with a value comparison; a source search cannot "
            f"establish it")
    return {"status": status, "reasoning": reason, "facts": {k: facts[k] for k in
            ("bytes", "math_random", "cjk_chars", "local_three", "arena_state", "src_files")}}


# ---------------------------------------------------------------------- determinism

SEED_A, SEED_B = 0x2F6E2B1, 0x7C4D1A9E
SCRIPT = [(10, None), (0, "press:Enter"), (90, None), (0, "down:KeyW"), (45, None),
          (0, "up:KeyW"), (0, "down:KeyD"), (30, None), (0, "up:KeyD"), (60, None)]


def _seeded_clock(seed: int) -> str:
    """The stepped clock with a specific seed for Math.random."""
    import re as _re
    return _re.sub(r"let seed = 0x[0-9A-Fa-f]+;", f"let seed = {seed};", STEPPED_CLOCK_JS, count=1)


async def _sample(context, url, snapshot_js):
    page = await context.new_page()
    try:
        await page.goto(url, wait_until="load", timeout=30000)
        await settle(page)
        await page.evaluate("window.__step(20)")
        for frames, event in SCRIPT:
            if event:
                kind, key = event.split(":")
                if kind == "press":
                    await page.keyboard.press(key)
                elif kind == "down":
                    await page.keyboard.down(key)
                else:
                    await page.keyboard.up(key)
            if frames:
                await page.evaluate(f"window.__step({frames})")
        return await page.evaluate(snapshot_js)
    finally:
        await page.close()


def _flatten(value, prefix=""):
    out = {}
    if isinstance(value, dict):
        for key, child in value.items():
            out.update(_flatten(child, f"{prefix}{key}."))
    else:
        out[prefix.rstrip(".")] = value
    return out


async def evaluate_determinism(*, entry: Path, snapshot_js: str) -> dict:
    """Same seed twice must agree; a different seed must not change the exported state."""
    from playwright.async_api import async_playwright
    from app.config import browser_launch_args
    from app.services.lean_assertion.state_pass import _serve

    server, url = _serve(entry)
    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
            results = {}
            for label, seed in (("a1", SEED_A), ("a2", SEED_A), ("b1", SEED_B)):
                context = await browser.new_context(viewport={"width": 1280, "height": 720})
                await context.add_init_script(_seeded_clock(seed))
                results[label] = await _sample(context, url, snapshot_js)
                await context.close()
            await browser.close()
    finally:
        server.shutdown()
        server.server_close()
    if not all(isinstance(v, dict) and v for v in results.values()):
        return {"status": "UNKNOWN", "unknown_reason": "state_field_missing",
                "reasoning": "at least one run produced no readable exported state"}
    a1, a2, b1 = (_flatten(results[k]) for k in ("a1", "a2", "b1"))
    unstable_same_seed = sorted(k for k in set(a1) | set(a2) if a1.get(k) != a2.get(k))
    unstable_across_seed = sorted(k for k in set(a1) | set(b1) if a1.get(k) != b1.get(k))
    if unstable_same_seed:
        return {"status": "UNKNOWN", "unknown_reason": "irreproducible",
                "reasoning": f"the same seed produced different state at: {unstable_same_seed[:8]}",
                "unstable_same_seed": unstable_same_seed[:20]}
    if unstable_across_seed:
        return {"status": "FAIL",
                "reasoning": f"changing the seed changed exported state at: {unstable_across_seed[:8]}",
                "unstable_across_seed": unstable_across_seed[:20]}
    return {"status": "PASS",
            "reasoning": f"reproducible across runs and independent of the seed ({len(a1)} state leaves)"}


def diagnostic_for(atom: dict, outcome: dict) -> dict:
    status = outcome["status"]
    return {
        "id": f"{atom.get('atom_id')}/mechanical",
        "scenario_id": "mechanical",
        "criterion_id": atom.get("parent_id"),
        "atom_id": atom.get("atom_id"),
        "case_id": "mechanical",
        "case_text": atom.get("check"),
        "status": status,
        "reasoning": outcome.get("reasoning", ""),
        "judgment_completed": status in ("PASS", "FAIL"),
        "unknown_reason": outcome.get("unknown_reason"),
        "evidence_refs": ([{"scenario_id": "mechanical", "kind": "state", "record": "mechanical-log"}]
                          if status in ("PASS", "FAIL") else []),
        "mechanical": {k: v for k, v in outcome.items() if k not in ("status", "reasoning")},
    }


__all__ = ["static_facts", "judge_static", "evaluate_determinism", "diagnostic_for",
           "describes_runtime_behaviour"]
