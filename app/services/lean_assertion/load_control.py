"""Adaptive OOM-guard concurrency control for parallel lean evaluation channels.

Provides:
- ``compute_next_concurrency``: pure OOM-only backoff/recovery state transition.
- ``write_limits_atomic``: crash-safe JSON persistence for ``runtime_limits.json``.
- ``DynamicConcurrencyGate``: async context manager that live-reads ``runtime_limits.json``
  so running evaluation workers scale concurrency without restarts.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RESULTS_DIR = Path(os.environ.get("ARENA_RESULTS_DIR", "results")).expanduser()
DEFAULT_LIMITS_FILE = DEFAULT_RESULTS_DIR / "runtime_limits.json"


def read_memory_free_pct() -> int:
    """Return free memory percentage on macOS/Linux, falling back to 50 on unsupported platforms."""
    try:
        if Path("/usr/bin/memory_pressure").is_file():
            out = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=5)
            m = re.search(r"free percentage:\s*(\d+)%", out, re.I)
            if m:
                return int(m.group(1))
    except Exception:  # noqa: BLE001
        pass
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            txt = meminfo.read_text(encoding="utf-8", errors="ignore")
            m_tot = re.search(r"MemTotal:\s+(\d+)", txt)
            m_avail = re.search(r"MemAvailable:\s+(\d+)", txt)
            if m_tot and m_avail and int(m_tot.group(1)) > 0:
                return int(round(int(m_avail.group(1)) * 100.0 / int(m_tot.group(1))))
    except Exception:  # noqa: BLE001
        pass
    return 50


def count_chromium_processes() -> int:
    """Best-effort count of Chromium/Chrome renderer processes."""
    try:
        out = subprocess.check_output(["/bin/ps", "-ax", "-o", "comm="], text=True, timeout=5)
        return sum(1 for line in out.splitlines() if "chrom" in line.lower())
    except Exception:  # noqa: BLE001
        return 0


def compute_next_concurrency(
    *,
    current: int,
    mem_free_pct: int,
    min_conc: int = 4,
    max_conc: int = 12,
    calm_streak: int = 0,
    critical_mem_pct: int = 10,
    guard_mem_pct: int = 16,
    recover_mem_pct: int = 22,
    recover_ticks: int = 2,
) -> tuple[int, int, str]:
    """Pure OOM-guard step function returning ``(next_conc, next_calm_streak, mode)``."""
    lo = max(1, int(min_conc))
    hi = max(lo, int(max_conc))
    cur = max(lo, min(hi, int(current)))

    if mem_free_pct < critical_mem_pct:
        return max(lo, cur - 3), 0, "oom_critical"
    if mem_free_pct < guard_mem_pct:
        return max(lo, cur - 1), 0, "oom_guard"
    if mem_free_pct >= recover_mem_pct:
        streak = calm_streak + 1
        if cur < hi and streak >= recover_ticks:
            return min(hi, cur + 1), 0, "scaling_up"
        return cur, (0 if cur == hi else streak), ("full" if cur == hi else "recovering")
    return cur, 0, "steady"


def write_limits_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class DynamicConcurrencyGate:
    """Async concurrency gate that tracks ``per_channel_concurrency`` in ``runtime_limits.json``."""

    def __init__(
        self,
        max_limit: int,
        limits_file: Path | str | None = None,
        *,
        poll_interval_s: float = 2.0,
    ):
        self.max_limit = max(1, int(max_limit))
        self.limits_file = Path(limits_file) if limits_file else None
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self._active = 0
        self._cached_limit = self.max_limit
        self._cached_at = 0.0
        self._cond = asyncio.Condition()

    def current_limit(self) -> int:
        if self.limits_file is None:
            return self.max_limit
        now = time.monotonic()
        if now - self._cached_at >= self.poll_interval_s:
            self._cached_at = now
            try:
                if self.limits_file.is_file():
                    data = json.loads(self.limits_file.read_text(encoding="utf-8"))
                    raw = int(data.get("per_channel_concurrency") or self.max_limit)
                    self._cached_limit = max(1, min(self.max_limit, raw))
            except Exception:  # noqa: BLE001
                pass
        return self._cached_limit

    async def __aenter__(self):
        async with self._cond:
            while self._active >= self.current_limit():
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=min(self.poll_interval_s, 2.0))
                except asyncio.TimeoutError:
                    pass
            self._active += 1
        return self

    async def __aexit__(self, exc_type, exc, tb):
        async with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify_all()


def snapshot_host_limits(
    *,
    per_channel_concurrency: int,
    mode: str,
    mem_free_pct: int,
    chromium_procs: int,
) -> dict:
    try:
        load1, load5, _ = os.getloadavg()
    except (AttributeError, OSError):
        load1, load5 = 0.0, 0.0
    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "cpu_cores": os.cpu_count() or 1,
        "load1": round(load1, 2),
        "load5": round(load5, 2),
        "mem_free_pct": int(mem_free_pct),
        "chromium_procs": int(chromium_procs),
        "per_channel_concurrency": int(per_channel_concurrency),
        "mode": mode,
    }


__all__ = [
    "DEFAULT_RESULTS_DIR",
    "DEFAULT_LIMITS_FILE",
    "read_memory_free_pct",
    "count_chromium_processes",
    "compute_next_concurrency",
    "write_limits_atomic",
    "DynamicConcurrencyGate",
    "snapshot_host_limits",
]
