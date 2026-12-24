#!/usr/bin/env python3
"""Revisit unresolved checks using game source and captured runtime evidence."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime_module"))
sys.path.insert(0, str(ROOT / "authoring_module"))

from app.services.lean_assertion.cartographer import (
    make_openai_llm_caller,
)
from app.services.lean_assertion.run_discovery import (
    discover_model_entries,
    inject_model_entries,
    load_decided_atoms_from_dirs,
)

from scripts.hardbench_release.source_evidence import judge_smart_batch


async def main_async(args: argparse.Namespace) -> int:
    base_url = os.environ.get("JUDGE_BASE_URL", "").strip()
    api_key = os.environ.get("JUDGE_API_KEY", "").strip()
    model = os.environ.get("JUDGE_MODEL", "").strip()
    if not base_url or not api_key or not model:
        raise SystemExit("JUDGE_BASE_URL, JUDGE_API_KEY, and JUDGE_MODEL env vars are required.")
    judge_effort = os.environ.get("JUDGE_REASONING_EFFORT", "xhigh").strip()

    call_llm = make_openai_llm_caller(
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_concurrency=args.api_concurrency,
        max_rpm=args.max_rpm,
    )

    all_items = json.loads(Path(args.atoms_file).read_text(encoding="utf-8"))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.runs_dir:
        runs_root = Path(args.runs_dir)
        for m in models:
            entries = discover_model_entries(runs_root, model_name=m)
            injected = inject_model_entries(all_items, m, entries)
            print(f"[RUNS-DISCOVERY {m}] discovered {len(entries)} tasks, injected {injected} atom entries from {runs_root}", flush=True)
    by_key = {(it["task_id"], it["atom_id"]): it for it in all_items}
    matrix = json.loads(Path(args.matrix_file).read_text(encoding="utf-8")) if args.matrix_file else None
    tasks_filter = {t.strip() for t in args.tasks.split(",") if t.strip()}
    tiers_filter = {t.strip() for t in args.tiers.split(",") if t.strip()}
    subtiers_filter = {s.strip() for s in args.subtiers.split(",") if s.strip()}
    skip_dirs = [Path(d.strip()) for d in args.skip_decided_dirs.split(",") if d.strip()]
    out_root = Path(args.out_dir)
    route_a_roots: list[Path] = []
    if args.route_a_v5_dir:
        for d in args.route_a_v5_dir.split(","):
            d = d.strip()
            if d:
                route_a_roots.append(Path(d))
    if args.route_a_dir:
        route_a_roots.append(Path(args.route_a_dir))
    out_root.mkdir(parents=True, exist_ok=True)

    # Select target atoms: UNKNOWN for this model (optionally filtered by prior stage dirs / matrix)
    jobs: list[tuple[str, str, list[dict[str, Any]], Path]] = []
    for m in models:
        already_decided = load_decided_atoms_from_dirs(skip_dirs, m) if skip_dirs else set()
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if matrix is not None:
            for row in matrix:
                tid = row["task_id"]
                aid = row["atom_id"]
                if tasks_filter and tid not in tasks_filter:
                    continue
                if tiers_filter and row.get("tier") not in tiers_filter:
                    continue
                if subtiers_filter and row.get("subtier") not in subtiers_filter:
                    continue
                verdicts = row.get("verdicts") or {}
                st = verdicts.get(m)
                if st is not None and st != "UNKNOWN":
                    continue
                if (tid, aid) in already_decided:
                    continue
                it = by_key.get((tid, aid))
                if not it:
                    continue
                evk = set(it.get("evidence_kinds") or [])
                if not args.include_non_code and args.code_only and "code" not in evk:
                    continue
                by_task[tid].append(it)
        else:
            for it in all_items:
                tid = it["task_id"]
                aid = it["atom_id"]
                if tasks_filter and tid not in tasks_filter:
                    continue
                if (tid, aid) in already_decided:
                    continue
                evk = set(it.get("evidence_kinds") or [])
                if not args.include_non_code and args.code_only and "code" not in evk:
                    continue
                by_task[tid].append(it)

        for tid in sorted(by_task):
            t_atoms = by_task[tid]
            entry_str = (t_atoms[0].get("models") or {}).get(m)
            if not entry_str or not Path(entry_str).is_file():
                continue
            entry_path = Path(entry_str)
            for i in range(0, len(t_atoms), args.batch_size):
                jobs.append((m, tid, t_atoms[i : i + args.batch_size], entry_path))

    print(
        f"[HYBRID-CODE] Queued {len(jobs)} batches ({sum(len(j[2]) for j in jobs)} atom-evals) "
        f"for models={models}, effort={judge_effort}, conc={args.api_concurrency}",
        flush=True,
    )
    t0 = time.monotonic()
    agg: Counter[str] = Counter()
    done_b = 0

    async def _run_job(m: str, tid: str, b_atoms: list[dict[str, Any]], ep: Path) -> None:
        nonlocal done_b
        st_map = await judge_smart_batch(
            m, tid, b_atoms, ep, route_a_roots, out_root, call_llm, judge_effort=judge_effort, force=args.force
        )
        c = Counter(st_map.values())
        agg.update(c)
        done_b += 1
        if done_b % 10 == 0 or done_b == len(jobs):
            print(
                f"[HYBRID-CODE {done_b}/{len(jobs)} {time.monotonic()-t0:.1f}s] {m} {tid} -> {dict(c)} | total={dict(agg)}",
                flush=True,
            )

    await asyncio.gather(*(_run_job(*j) for j in jobs))
    print(f"=== HYBRID-CODE DONE in {time.monotonic()-t0:.1f}s | {dict(agg)} ===", flush=True)
    return 1 if agg["ERROR_RETRY"] else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atoms-file", required=True)
    ap.add_argument("--matrix-file", default="", help="Optional matrix/manifest JSON; omit to target all atoms in --atoms-file")
    ap.add_argument("--runs-dir", default="", help="Optional directory containing new model run artifacts")
    ap.add_argument("--skip-decided-dirs", default="", help="Optional comma-separated Stage 1 dirs whose PASS/FAIL atoms will be skipped")
    ap.add_argument("--route-a-dir", default="", help="Optional fallback Route A dir for captured runtime evidence")
    ap.add_argument("--route-a-v5-dir", default="", help="Optional Route A v5 dir(s) checked ahead of --route-a-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--tiers", default="", help="Comma-separated tier labels from --matrix-file")
    ap.add_argument("--subtiers", default="", help="Comma-separated subtier labels from --matrix-file")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--api-concurrency", type=int, default=12)
    ap.add_argument("--max-rpm", type=float, default=0.0)
    ap.add_argument("--code-only", action="store_true", default=True)
    ap.add_argument("--include-non-code", action="store_true", help="Include non-code-tagged UNKNOWN atoms using source + captured runtime/screenshots")
    ap.add_argument("--force", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
