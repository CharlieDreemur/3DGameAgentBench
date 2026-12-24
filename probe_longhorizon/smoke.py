"""Check whether an archived build loads and renders before scoring."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# A running animation loop can still produce a blank canvas. Count draw calls too.
MIN_FRAMES = 1
MIN_DRAW_CALLS = 1
SETTLE_MS = 2500          # allow time for asset loading and the first frames


async def smoke_check(url: str, *, settle_ms: int = SETTLE_MS,
                      timeout_ms: int = 30000, require_draw: bool = True) -> dict:
    """Load `url` and report whether it came alive. Never raises on a dead page.

    Returns {alive, reason, http_status, http_ok, frames, draw_calls, errors,
             blocking_overlay, console_errors}. `reason` is empty iff alive.
    """
    from playwright.async_api import async_playwright

    from app.services.browser_liveness_js import DOM_DIAG_JS, PROBE_INIT_SCRIPT, PROBE_READ_JS

    out: dict = {"alive": False, "reason": "unknown", "http_status": None, "http_ok": None,
                 "frames": None, "draw_calls": None, "errors": [], "console_errors": [],
                 "blocking_overlay": None}
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(args=["--use-gl=angle", "--enable-unsafe-swiftshader"])
        try:
            page = await (await browser.new_context(viewport={"width": 1280, "height": 720})).new_page()
            await page.add_init_script(PROBE_INIT_SCRIPT)
            page.on("console", lambda m: m.type == "error"
                    and out["console_errors"].append(m.text[:300]))
            page.on("pageerror", lambda e: out["errors"].append(f"[pageerror] {str(e)[:300]}"))

            try:
                resp = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            except Exception as e:                       # nav timeout / connection refused
                out["reason"] = f"navigation failed: {type(e).__name__}: {e}"[:300]
                return out

            # Distinguish an HTTP error page from a renderer failure.
            if resp is not None:
                out["http_status"], out["http_ok"] = resp.status, resp.ok
                if not resp.ok:
                    out["reason"] = f"HTTP {resp.status} -- artifact not served, nothing to judge"
                    return out

            await page.wait_for_timeout(settle_ms)
            probe = await page.evaluate(PROBE_READ_JS) or {}
            dom = await page.evaluate(DOM_DIAG_JS) or {}
            out["frames"] = probe.get("frames")
            out["draw_calls"] = probe.get("draw_calls")
            out["errors"] += (probe.get("errors") or [])
            out["blocking_overlay"] = dom.get("blocking_overlay")

            reasons = []
            if (out["frames"] or 0) < MIN_FRAMES:
                reasons.append(f"no rAF ticks (frames={out['frames']}) -- game loop never ran")
            if require_draw and (out["draw_calls"] or 0) < MIN_DRAW_CALLS:
                reasons.append(f"no draw calls (draw_calls={out['draw_calls']}) "
                               f"-- renderer never drew a frame")
            if out["blocking_overlay"]:
                bo = out["blocking_overlay"]
                reasons.append(f"blocking overlay covers {bo.get('coverage_pct')}% "
                               f"({str(bo.get('text'))[:60]!r})")
            out["reason"] = "; ".join(reasons)
            out["alive"] = not reasons
            return out
        finally:
            await browser.close()


def label_chain(checkpoints: list[dict]) -> list[dict]:
    """Mark the first unresponsive checkpoint and any consecutive failures.

    A responsive build resets the sequence. An untested build has no label.
    """
    dead_since = None
    for cp in checkpoints:
        sm = cp.get("smoke") or {}
        if sm.get("alive"):
            dead_since = None
            cp["dead_from_here"] = cp["inherited_dead"] = False
            continue
        if not sm:                                  # never smoke-checked -> assert nothing
            cp["dead_from_here"] = cp["inherited_dead"] = None
            continue
        if dead_since is None:
            dead_since = cp["checkpoint"]
            cp["dead_from_here"], cp["inherited_dead"] = True, False
        else:
            cp["dead_from_here"], cp["inherited_dead"] = False, True
        cp["dead_since_checkpoint"] = dead_since
    return checkpoints


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urls", nargs="+", help="Local game URLs to check")
    args = parser.parse_args()

    async def main():
        for target in args.urls:
            r = await smoke_check(target)
            print(f"{'ALIVE' if r['alive'] else 'DEAD ':5s}  http={r['http_status']}  "
                  f"frames={r['frames']}  draws={r['draw_calls']}  {target.split('/')[-2:]}")
            if not r["alive"]:
                print(f"         reason: {r['reason']}")
            for e in (r["errors"] + r["console_errors"])[:3]:
                print(f"         {e}")

    asyncio.run(main())
