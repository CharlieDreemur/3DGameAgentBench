#!/usr/bin/env python3
"""CLI runner for Task-Level Full-Source Cartographer + Real-Input Playwright Evaluator (Route A).

Secrets are read strictly from environment variables (`JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`).
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime_module"))
sys.path.insert(0, str(ROOT / "authoring_module"))

from app.services.evidence_contract import canonical_hash
from app.services.lean_assertion.cartographer import (
    _exact_frame_required,
    _safe,
    blocked_rubric,
    format_atom_requirement,
    judge_scenario_atoms,
    make_openai_llm_caller,
    merge_scenario_verdicts,
    missing_prompt_context,
    run_task_cartographer,
)
from app.services.lean_assertion.run_discovery import (
    discover_model_entries,
    inject_model_entries,
)


def prepare_batch(items, model_name, tid, out_root, *, retry_unknown=False, retry_reasons=()):
    """Apply Route A requirements before either fallback worker reuses a verdict."""
    pending, finished, fingerprints = [], [], {}
    for item in items:
        aid = item["atom_id"]
        path = out_root / model_name / tid / re.sub(r"[^A-Za-z0-9._-]+", "_", aid) / "result.json"
        reason = None
        if blocked_rubric(item):
            reason = "missing_prompt_context" if missing_prompt_context(item) else "blocked_rubric"
        elif _exact_frame_required(item):
            # Neither screenshots judged by eye nor a state ledger compare decoded pixels.
            reason = "exact_frame_comparison_unavailable"
        if reason:
            result = {
                "task_id": tid, "model": model_name, "atom_id": aid, "parent_id": item["parent_id"],
                "bucket": item["bucket"], "status": "UNKNOWN", "reason": reason,
                "agreed": False, "slots": [],
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            finished.append(result)
            continue

        # A verdict made before references were supplied or with a different tolerance is stale.
        fingerprints[aid] = canonical_hash({
            "task_id": tid, "model": model_name, "requirement": batch_context([item]),
        })
        if path.is_file():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record = None
            if isinstance(record, dict) and record.get("requirement_sha256") == fingerprints[aid]:
                status = record.get("status")
                if status in {"PASS", "FAIL"} or (
                    status == "UNKNOWN" and not retry_unknown and record.get("reason") not in retry_reasons
                ):
                    finished.append(record)
                    continue
        pending.append(item)
    return pending, finished, fingerprints


def batch_context(items):
    """Keep full requirements outside the short per-item summaries used by the agents."""
    lines = [
        "Frozen requirements for this group. Use only the IDs requested in this call. These full "
        "conditions, actions, references and tolerances take precedence over abbreviated summaries.",
    ]
    for item in items:
        requirement = format_atom_requirement(item)
        if item["atom"].get("tolerance") == 0:
            requirement += " | tolerance=0"
        lines.append(requirement)
        parent = item.get("parent_text") or item["atom"].get("source_quote")
        if parent:
            lines.append(f"Parent for {item['atom_id']}: {parent}")
    return "\n".join(lines)


def load_legacy_pass_ids(eval_dir: Path, model_name: str, tid: str) -> set[str]:
    """Return atom_ids already decisively PASS in prior result buckets (including flat state_pass JSONs)."""
    passed: set[str] = set()
    # Flat state_pass/<model>/<tid>.json (diagnostics[] format)
    sp_file = eval_dir / "state_pass" / model_name / f"{tid}.json"
    if sp_file.is_file():
        try:
            doc = json.loads(sp_file.read_text(encoding="utf-8"))
            for row in doc.get("diagnostics") or []:
                if isinstance(row, dict) and row.get("status") == "PASS":
                    aid = row.get("atom_id") or row.get("id")
                    if aid:
                        passed.add(str(aid))
        except Exception:
            pass
    # Per-atom result.json directories
    for bucket_dir in ("state_pass", "pure_visual", "visual_hybrid", "state_geom_v2"):
        d = eval_dir / bucket_dir / model_name / tid
        if not d.is_dir():
            continue
        for rf in d.rglob("result.json"):
            try:
                obj = json.loads(rf.read_text(encoding="utf-8"))
                if obj.get("status") == "PASS" and obj.get("atom_id"):
                    passed.add(str(obj["atom_id"]))
            except Exception:
                continue
    return passed


async def rejudge_existing_task(
    model_name: str,
    tid: str,
    atoms: list[dict],
    src_root: Path,
    out_root: Path,
    call_llm,
    *,
    judge_effort: str = "high",
    force: bool = False,
) -> dict | None:
    """Zero-browser re-judge of already-captured `evidence_pack.json` files from `src_root` into `out_root`."""
    t0 = time.monotonic()
    src_sc_dir = src_root / model_name / tid / "scenarios"
    if not src_sc_dir.is_dir():
        return None
    task_dir = out_root / model_name / tid
    task_dir.mkdir(parents=True, exist_ok=True)
    summary_file = task_dir / "summary.json"
    if summary_file.is_file() and not force:
        existing = json.loads(summary_file.read_text(encoding="utf-8"))
        print(f"[SKIP-REJUDGE {model_name} {tid}] Already completed: {existing.get('status_counts')}", flush=True)
        return existing

    packs: list[tuple[Path, dict]] = []
    for p in sorted(src_sc_dir.glob("*/evidence_pack.json")):
        try:
            pk = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(pk, dict) and isinstance(pk.get("events"), list):
                packs.append((p.parent / "shots", pk))
        except Exception:
            continue
    if not packs:
        return None

    atoms_map = {it["atom_id"]: it for it in atoms}
    per_sc_verdicts = list(
        await asyncio.gather(
            *(
                judge_scenario_atoms(
                    pk,
                    atoms_map,
                    call_llm,
                    judge_effort=judge_effort,
                    allowed_shot_dir=shots_dir if shots_dir.is_dir() else p_parent_fallback,
                )
                for shots_dir, pk in packs
                for p_parent_fallback in [shots_dir.parent]
            )
        )
    )
    merged = merge_scenario_verdicts(per_sc_verdicts)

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
        final_cnt[v["status"]] += 1
        rf = task_dir / "atoms" / _safe(aid) / "result.json"
        rf.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "task_id": tid,
            "model": model_name,
            "atom_id": aid,
            "parent_id": it["parent_id"],
            "bucket": it["bucket"],
            "check": (it["atom"].get("check") or it["atom"].get("text") or "").strip(),
            "route_a_v1": True,
            "route_a_version": "v4_rejudge",
            **v,
        }
        rf.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    wall = round(time.monotonic() - t0, 1)
    dec = final_cnt["PASS"] + final_cnt["FAIL"]
    summary = {
        "task_id": tid,
        "model": model_name,
        "route_a_version": "v4_rejudge",
        "total_atoms": len(atoms),
        "scenarios": len(packs),
        "wall_seconds": wall,
        "status_counts": dict(final_cnt),
        "decided_pct": round(dec / max(1, len(atoms)) * 100, 1),
        "unknown_pct": round(final_cnt["UNKNOWN"] / max(1, len(atoms)) * 100, 1),
    }
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"=== REJUDGE DONE {model_name} {tid}: {len(atoms)} atoms ({len(packs)} packs) in {wall}s | "
        f"P={final_cnt['PASS']} F={final_cnt['FAIL']} U={final_cnt['UNKNOWN']} | "
        f"decided={summary['decided_pct']}% ===",
        flush=True,
    )
    return summary


async def main_async(args: argparse.Namespace) -> int:
    base_url = os.environ.get("JUDGE_BASE_URL", "").strip()
    api_key = os.environ.get("JUDGE_API_KEY", "").strip()
    model = os.environ.get("JUDGE_MODEL", "").strip()
    if not base_url or not api_key or not model:
        raise SystemExit("JUDGE_BASE_URL, JUDGE_API_KEY, and JUDGE_MODEL env vars are required.")

    step1_effort = os.environ.get("STEP1_REASONING_EFFORT", "max").strip()
    cartographer_effort = os.environ.get("CARTOGRAPHER_REASONING_EFFORT", "xhigh").strip()
    repair_effort = os.environ.get("REPAIR_REASONING_EFFORT", "max").strip()
    judge_effort = os.environ.get("JUDGE_REASONING_EFFORT", "xhigh").strip()
    call_llm = make_openai_llm_caller(
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_concurrency=args.api_concurrency,
        max_rpm=args.max_rpm,
    )

    all_items = json.loads(Path(args.atoms_file).read_text(encoding="utf-8"))
    tasks = list(dict.fromkeys(t.strip() for t in args.tasks.split(",") if t.strip()))
    models = list(dict.fromkeys(m.strip() for m in args.models.split(",") if m.strip()))
    if args.runs_dir:
        runs_root = Path(args.runs_dir)
        for m in models:
            entries = discover_model_entries(runs_root, model_name=m)
            injected = inject_model_entries(all_items, m, entries)
            print(f"[RUNS-DISCOVERY {m}] discovered {len(entries)} tasks, injected {injected} atom entries from {runs_root}", flush=True)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    legacy_root = Path(args.skip_legacy_pass_dir) if args.skip_legacy_pass_dir else None
    rejudge_root = Path(args.rejudge_from_dir) if args.rejudge_from_dir else None
    unknown_by_model: dict[str, set[tuple[str, str]]] | None = None
    if args.subset_manifest:
        sub_mat = json.loads(Path(args.subset_manifest).read_text(encoding="utf-8"))
        unknown_by_model = defaultdict(set)
        for row in sub_mat:
            aid = row.get("atom_id")
            rtid = row.get("task_id") or ""
            if aid:
                for m_name in models:
                    unknown_by_model[m_name].add((rtid, aid))
    elif args.only_unknown_matrix:
        mat = json.loads(Path(args.only_unknown_matrix).read_text(encoding="utf-8"))
        subtier_filter = {s.strip() for s in args.only_unknown_subtiers.split(",") if s.strip()}
        tier_filter = {t.strip() for t in args.only_unknown_tiers.split(",") if t.strip()}
        unknown_by_model = defaultdict(set)
        for row in mat:
            aid = row.get("atom_id")
            rtid = row.get("task_id") or ""
            if not aid:
                continue
            if subtier_filter and row.get("subtier") not in subtier_filter:
                continue
            if tier_filter and row.get("tier") not in tier_filter:
                continue
            verdicts = row.get("verdicts") or {}
            for m_name in models:
                st = verdicts.get(m_name)
                if st is None or st == "UNKNOWN":
                    unknown_by_model[m_name].add((rtid, aid))

    by_task: dict[str, list[dict]] = defaultdict(list)
    for it in all_items:
        if not tasks or it["task_id"] in tasks:
            by_task[it["task_id"]].append(it)

    task_sem = asyncio.Semaphore(max(1, int(args.task_concurrency)))
    failed_jobs: list[tuple[str, str, str]] = []

    async def _run_one(m: str, tid: str) -> None:
        orig_atoms = by_task[tid]
        target_atoms = orig_atoms
        skipped_ids: list[str] = []
        if args.runs_dir:
            entry_str = (orig_atoms[0].get("models") or {}).get(m)
            if not entry_str or not Path(entry_str).is_file():
                print(
                    f"[SKIP-MISSING-HTML {m} {tid}] No discovered HTML checkpoint under {args.runs_dir} (fail-closed UNKNOWN)",
                    flush=True,
                )
                return
        if unknown_by_model is not None:
            unk_set = unknown_by_model.get(m, set())
            filtered = [it for it in target_atoms if (tid, it["atom_id"]) in unk_set or ("", it["atom_id"]) in unk_set]
            if not filtered:
                print(f"[SKIP {m} {tid}] 0 remaining UNKNOWN atoms in matrix", flush=True)
                return
            print(
                f"[ONLY-UNKNOWN {m} {tid}] Targeting {len(filtered)}/{len(target_atoms)} remaining UNKNOWN atoms",
                flush=True,
            )
            target_atoms = filtered
        elif legacy_root is not None:
            already_pass = load_legacy_pass_ids(legacy_root, m, tid)
            skipped_ids = [it["atom_id"] for it in target_atoms if it["atom_id"] in already_pass]
            filtered = [it for it in target_atoms if it["atom_id"] not in already_pass]
            if not filtered:
                print(f"[SKIP {m} {tid}] All {len(target_atoms)} atoms already PASS in legacy", flush=True)
                return
            if len(filtered) < len(target_atoms):
                print(
                    f"[FILTER {m} {tid}] Skipping {len(target_atoms)-len(filtered)} legacy PASS atoms "
                    f"-> running {len(filtered)}/{len(target_atoms)}",
                    flush=True,
                )
            target_atoms = filtered
        async with task_sem:
            try:
                if rejudge_root is not None:
                    await rejudge_existing_task(
                        m,
                        tid,
                        target_atoms,
                        rejudge_root,
                        out_root,
                        call_llm,
                        judge_effort=judge_effort,
                        force=args.force,
                    )
                else:
                    await run_task_cartographer(
                        m,
                        tid,
                        target_atoms,
                        out_root,
                        call_llm,
                        step1_effort=step1_effort,
                        cartographer_effort=cartographer_effort,
                        repair_effort=repair_effort,
                        judge_effort=judge_effort,
                        scenario_concurrency=args.scenario_concurrency,
                        force=args.force,
                        original_total_atoms=len(orig_atoms),
                        skipped_legacy_pass_ids=skipped_ids,
                    )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                failed_jobs.append((m, tid, err_msg))
                print(f"[TASK-ERR {m} {tid}] {err_msg}", flush=True)

    jobs = [(m, tid) for m in models for tid in (tasks or sorted(by_task)) if tid in by_task]
    await asyncio.gather(*(_run_one(m, tid) for m, tid in jobs))
    if failed_jobs:
        print(f"[RUN-SUMMARY] {len(failed_jobs)}/{len(jobs)} task(s) failed: {failed_jobs[:10]}", flush=True)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Route A Full-Source Cartographer + Real-Input Playwright Evaluator")
    ap.add_argument("--atoms-file", required=True, help="Path to the frozen atom manifest JSON")
    ap.add_argument("--out-dir", required=True, help="Permanent output directory for Route A artifacts and verdicts")
    ap.add_argument("--models", required=True, help="Comma-separated model names")
    ap.add_argument("--tasks", default="", help="Optional comma-separated task IDs (default: all tasks in index)")
    ap.add_argument("--api-concurrency", type=int, default=8, help="Max concurrent LLM/VLM API calls")
    ap.add_argument("--max-rpm", type=float, default=0.0, help="Optional sliding-window RPM cap (0 = unlimited)")
    ap.add_argument("--task-concurrency", type=int, default=3, help="Concurrent tasks to overlap browser & API stages")
    ap.add_argument("--scenario-concurrency", type=int, default=3, help="Concurrent Playwright scenarios per task")
    ap.add_argument("--skip-legacy-pass-dir", default="", help="Optional prior eval dir to skip already-PASS atoms")
    ap.add_argument("--runs-dir", default="", help="Optional directory containing new model run artifacts (auto-discovers highest cpN index.html per task)")
    ap.add_argument("--subset-manifest", default="", help="Optional frozen subset manifest JSON (runs all listed (task_id, atom_id) pairs for every requested model)")
    ap.add_argument("--only-unknown-matrix", default="", help="Optional matrix JSON to run ONLY atoms currently UNKNOWN (or absent for a new model)")
    ap.add_argument("--only-unknown-subtiers", default="", help="Comma-separated subtier labels from --only-unknown-matrix")
    ap.add_argument("--only-unknown-tiers", default="", help="Comma-separated tier labels from --only-unknown-matrix")
    ap.add_argument("--rejudge-from-dir", default="", help="Optional existing Route A dir for zero-browser re-judging")
    ap.add_argument("--force", action="store_true", help="Re-run tasks even if summary.json already exists")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
