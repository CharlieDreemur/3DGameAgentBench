#!/usr/bin/env python
"""Check how a game checkpoint loads and which evidence a browser can capture.

Read the HTML and optionally launch Chromium to check the rendered page, input
bindings and exported window.__arena_state. These checks provide diagnostics.
They do not assign a score.

    python scripts/preflight_game_runtime.py <index.html> [--json out.json] [--no-browser]
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

# Exported-state read that never triggers getters further than one level and reports the shape.
STATE_PROBE = r"""
(() => {
  const out = {present: false, kind: null, leaves: 0, samples: {}, frozen: null, error: null};
  let state;
  try { state = window.__arena_state; } catch (e) { out.error = 'accessor threw: ' + String(e); return out; }
  if (state === undefined || state === null) { out.kind = typeof state; return out; }
  out.present = true;
  out.kind = Array.isArray(state) ? 'array' : typeof state;
  try { out.frozen = Object.isFrozen(state); } catch (e) {}
  const walk = (node, prefix, depth) => {
    if (depth > 3 || node === null || typeof node !== 'object') return;
    let keys;
    try { keys = Object.keys(node); } catch (e) { out.error = 'enumerate threw: ' + String(e); return; }
    for (const key of keys.slice(0, 80)) {
      out.leaves += 1;
      let value;
      try { value = node[key]; } catch (e) { out.samples[prefix + key] = 'getter-threw'; continue; }
      if (value === null || typeof value !== 'object') {
        const text = String(value);
        out.samples[prefix + key] = typeof value + ':' + (text.length > 40 ? text.slice(0, 40) + '…' : text);
      } else if (Array.isArray(value)) {
        out.samples[prefix + key] = 'array(' + value.length + ')';
      } else {
        walk(value, prefix + key + '.', depth + 1);
      }
    }
  };
  walk(state, '', 0);
  return out;
})()
"""

BINDING = re.compile(r"""(?:key|code)\s*(?:===?|\.includes\()\s*['"]([A-Za-z0-9]{1,20})['"]""")


class AssetFallbackHandler(SimpleHTTPRequestHandler):
    """Same rule as the scene harness: a missing /assets/* resolves inside the checkpoint."""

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


def static_facts(entry: Path) -> dict:
    text = entry.read_text(encoding="utf-8", errors="replace")
    keys = sorted(set(BINDING.findall(text)))
    return {
        "bytes": len(text.encode("utf-8")),
        "lines": text.count("\n") + 1,
        "arena_state_mentions": len(re.findall(r"__arena_state", text)),
        "bound_keys": keys[:40],
        "uses_math_random": bool(re.search(r"Math\.random\s*\(", text)),
        "uses_es_modules": bool(re.search(r"<script[^>]*type\s*=\s*[\"']module", text)),
        "uses_importmap": bool(re.search(r"<script[^>]*type\s*=\s*[\"']importmap", text)),
        "external_urls": sorted(set(re.findall(r"https?://[^\s\"'<>)]+", text)))[:10],
    }


def browser_facts(entry: Path, *, args: list[str], wait_ms: int) -> dict:
    from playwright.sync_api import sync_playwright

    root, entry_dir = entry.parents[2], entry.parent
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
        AssetFallbackHandler, directory=str(root), entry_directory=str(entry_dir)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/{entry.relative_to(root).as_posix()}"
    errors, failed = [], []
    out = {"url": url}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=args)
            context = browser.new_context(viewport={"width": 1280, "height": 720})
            page = context.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)[:200]))
            page.on("requestfailed", lambda r: failed.append(urlsplit(r.url).path[-80:]))
            try:
                page.goto(url, wait_until="load", timeout=25000)
                out["load"] = "ok"
            except Exception as error:  # noqa: BLE001 - the point is to report it
                out["load"] = "error: " + str(error)[:200]
            page.wait_for_timeout(wait_ms)
            out["state_ready"] = page.evaluate(STATE_PROBE)
            page.keyboard.press("Enter")
            page.wait_for_timeout(1200)
            after_enter = page.evaluate(STATE_PROBE)
            out["state_after_enter"] = after_enter
            out["state_changed_after_enter"] = (
                out["state_ready"].get("samples") != after_enter.get("samples"))
            out["frames_during_actions"] = page.evaluate(
                """() => new Promise(resolve => {
                     let n = 0; const t0 = performance.now();
                     const tick = () => { n += 1; if (performance.now() - t0 < 800) requestAnimationFrame(tick);
                                          else resolve(n); };
                     requestAnimationFrame(tick); })""")
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    out["pageerrors"] = errors[:5]
    out["request_failed"] = sorted(set(failed))[:8]
    return out


def route_advice(facts: dict) -> dict:
    """Which evidence channels this artifact can actually support."""
    static, browser = facts["static"], facts.get("browser") or {}
    state = browser.get("state_ready") or {}
    state_ok = bool(state.get("present")) and state.get("kind") in ("object", "array")
    advanced = bool(browser.get("state_changed_after_enter"))
    advice = {
        "state_route": "available" if state_ok else "unavailable",
        "state_route_note": (
            "window.__arena_state is readable data" if state_ok else
            "no readable window.__arena_state: state/event atoms cannot use a deterministic assertion pass"),
        "state_tracks_input": advanced if state_ok else False,
        "visual_route": "available" if browser.get("load") == "ok" else "unavailable",
        "source_route": "available",
        "blocking_findings": [],
    }
    if browser.get("load") != "ok":
        advice["blocking_findings"].append(
            "entry did not load in headless Chromium; runtime evidence is impossible: " + str(browser.get("load")))
    if state_ok and not advanced:
        advice["blocking_findings"].append(
            "exported state did not change after Enter: either the game does not respond to that key or "
            "the exported fields do not track gameplay; verify key bindings before planning state assertions")
    if static["external_urls"]:
        advice["blocking_findings"].append(
            "source references external URLs (offline evaluation will fail to load them): "
            + ", ".join(static["external_urls"][:3]))
    if facts.get("browser") is None:
        advice["state_route"] = "unknown"
        advice["visual_route"] = "unknown"
    return advice


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--wait-ms", type=int, default=1500)
    args = parser.parse_args(argv)
    entry = args.entry.resolve()
    if not entry.is_file():
        parser.error(f"not a file: {entry}")
    facts = {"entry": str(entry), "static": static_facts(entry)}
    if not args.no_browser:
        from app.config import browser_launch_args

        facts["browser"] = browser_facts(entry, args=browser_launch_args(), wait_ms=args.wait_ms)
    facts["advice"] = route_advice(facts)
    text = json.dumps(facts, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
