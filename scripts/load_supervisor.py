#!/usr/bin/env python3
"""Adjust evaluation concurrency based on available host resources."""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime_module"))
sys.path.insert(0, str(ROOT / "authoring_module"))

from app.services.lean_assertion.load_control import (
    DEFAULT_LIMITS_FILE,
    compute_next_concurrency,
    count_chromium_processes,
    read_memory_free_pct,
    snapshot_host_limits,
    write_limits_atomic,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="OOM-guard adaptive concurrency supervisor")
    ap.add_argument("--limits-file", type=Path, default=DEFAULT_LIMITS_FILE)
    ap.add_argument("--min-conc", type=int, default=4)
    ap.add_argument("--max-conc", type=int, default=12)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--once", action="store_true", help="Write one snapshot and exit (useful for smoke tests)")
    args = ap.parse_args()

    cur = max(args.min_conc, args.max_conc)
    calm_streak = 0
    tick = 0
    print(
        f"[SUPERVISOR START] range=[{args.min_conc}, {args.max_conc}] initial={cur} limits_file={args.limits_file}",
        flush=True,
    )
    while True:
        tick += 1
        mem_free = read_memory_free_pct()
        chrom = count_chromium_processes()
        prev = cur
        cur, calm_streak, mode = compute_next_concurrency(
            current=cur,
            mem_free_pct=mem_free,
            min_conc=args.min_conc,
            max_conc=args.max_conc,
            calm_streak=calm_streak,
        )
        payload = snapshot_host_limits(
            per_channel_concurrency=cur,
            mode=mode,
            mem_free_pct=mem_free,
            chromium_procs=chrom,
        )
        write_limits_atomic(args.limits_file, payload)
        if cur != prev or tick % 6 == 1 or args.once:
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] mode={mode:12s} per_ch={cur:2d} (prev={prev:2d}) | "
                f"load1={payload['load1']:5.2f}/{payload['cpu_cores']} mem_free={mem_free:2d}% chromium={chrom:3d}",
                flush=True,
            )
        if args.once:
            return 0
        time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
