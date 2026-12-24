"""Classify infrastructure errors separately from browser startup failures."""
from __future__ import annotations

import re

PROBE_INFRA_PATTERNS = [
    ("quota", r"credit usage limit|upgrade your subscription|reached your .{0,20}limit"),
    ("stream_idle", r"model stream idle timeout|ModelStreamIdleTimeoutError|ETIMEDOUT"
                    r"|first payload timeout"),
]


def classify_infra(*texts: str | None) -> tuple[str, str] | None:
    """Infra-vs-model triage on generation output. Extends the shipped detector."""
    from app.services.scoring import detect_infra_failure

    blob = "\n".join(t for t in texts if t)
    hit = detect_infra_failure(blob)
    if hit:
        return hit
    for kind, pat in PROBE_INFRA_PATTERNS:
        m = re.search(pat, blob, re.IGNORECASE)
        if m:
            s = blob.rfind("\n", 0, m.start()) + 1
            e = blob.find("\n", m.end())
            return kind, blob[s: e if e != -1 else None].strip()[:300]
    return None


def crash_report(sm: dict) -> str:
    """Turn a failed smoke check into actionable feedback for multi-round generation."""
    bar = "=" * 70
    out = [
        f"\n{bar}",
        "STOP. The index.html currently in this directory DOES NOT RUN.",
        "This was verified in a real headless browser just now, after your last edit:",
        bar,
        f"  {sm['reason']}",
    ]
    errs = (sm.get("errors") or []) + (sm.get("console_errors") or [])
    if errs:
        out.append("\nExact runtime errors, with stack traces (file:line refers to YOUR file):")
        for e in errs[:5]:
            out += [f"  {ln}" for ln in str(e).splitlines()[:6]]
    out += [
        "",
        "FIX THIS BEFORE ADDING ANYTHING NEW. Nothing renders until it is fixed, so any",
        "further feature work lands on a page that shows a black screen.",
        "",
        "Then VERIFY IT YOURSELF rather than assuming: load the page in a headless browser",
        "and confirm BOTH that requestAnimationFrame is ticking AND that WebGL draw calls are",
        "non-zero. A rAF loop that ticks while the renderer never draws is still a black",
        "screen, so check both numbers. Do not report success until you have seen them.",
        bar,
        "",
    ]
    return "\n".join(out)
