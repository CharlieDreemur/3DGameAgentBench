#!/usr/bin/env python3
"""Evaluate a submitted model against a frozen manifest.

Collect browser evidence, check unresolved items against source files and
captured evidence, run specialized visual and state checks, then score the
saved verdicts. Configure JUDGE_BASE_URL, JUDGE_API_KEY and JUDGE_MODEL in
the environment.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime_module"))
sys.path.insert(0, str(ROOT / "authoring_module"))

from app.services.lean_assertion.run_discovery import discover_model_entries


def _run_step(cmd: list[str], env: dict[str, str], label: str) -> None:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    rc = subprocess.run(cmd, env=env).returncode
    if rc != 0:
        raise SystemExit(f"[{label}] failed with exit code {rc}")


def _preflight(manifest_path: Path, runs_dir: Path, model: str, *, skip_browser_check: bool = False) -> list[str]:
    missing_env = [k for k in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL") if not os.environ.get(k, "").strip()]
    if missing_env:
        raise SystemExit(f"Missing required environment variables: {', '.join(missing_env)}")
    if not manifest_path.is_file():
        raise SystemExit(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    req_tasks = sorted({str(r["task_id"]) for r in manifest if r.get("task_id")})
    discovered = discover_model_entries(runs_dir, model_name=model)
    covered = [t for t in req_tasks if t in discovered]
    missing_tasks = [t for t in req_tasks if t not in discovered]
    print(
        f"[PREFLIGHT] model={model} manifest_atoms={len(manifest)} required_tasks={len(req_tasks)} "
        f"discovered={len(covered)}/{len(req_tasks)}",
        flush=True,
    )
    if missing_tasks:
        print(f"[PREFLIGHT WARN] Missing checkpoints for {len(missing_tasks)} task(s): {missing_tasks[:15]}", flush=True)
    if not covered:
        raise SystemExit(f"No matching task HTML checkpoints discovered under {runs_dir} for model={model}")
    if not skip_browser_check:
        chk = subprocess.run(
            [sys.executable, "-c", "from playwright.sync_api import sync_playwright; p=sync_playwright().start(); b=p.chromium.launch(headless=True); b.close(); p.stop()"],
            capture_output=True,
            text=True,
        )
        if chk.returncode != 0:
            raise SystemExit(
                "Playwright Chromium preflight failed. Run `playwright install chromium` first.\n"
                + (chk.stderr or chk.stdout)[:500]
            )
    return covered


def main() -> int:
    ap = argparse.ArgumentParser(description="One-command 3-stage HardBench-Core evaluator for a new model")
    ap.add_argument("--model", required=True, help="New model identifier (e.g. my_model_v1)")
    ap.add_argument("--runs-dir", type=Path, required=True, help="Directory containing the new model's generated game checkpoints")
    ap.add_argument("--manifest", type=Path, required=True, help="Frozen self-contained HardBench-Core manifest JSON")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument("--api-concurrency", type=int, default=15)
    ap.add_argument("--max-rpm", type=float, default=0.0)
    ap.add_argument("--task-concurrency", type=int, default=12)
    ap.add_argument("--scenario-concurrency", type=int, default=2)
    ap.add_argument("--legacy-concurrency", type=int, default=6)
    ap.add_argument("--play-hints-file", type=Path, default=None)
    ap.add_argument("--skip-stage3", action="store_true", help="Only run Stages 1 + 2 + scoring")
    ap.add_argument("--dry-run-preflight", action="store_true", help="Run preflight checks only and exit")
    args = ap.parse_args()

    covered_tasks = _preflight(args.manifest, args.runs_dir, args.model, skip_browser_check=args.dry_run_preflight)
    if args.dry_run_preflight:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stage1_dir = args.out_dir / "stage1_route_a_v5"
    stage2_dir = args.out_dir / "stage2_hybrid_v2"
    stage3_vis_dir = args.out_dir / "stage3_visual_hybrid"
    stage3_st_dir = args.out_dir / "stage3_state_geom"
    score_dir = args.out_dir / "final_scores"
    limits_file = args.out_dir / "runtime_limits.json"

    env = os.environ.copy()
    py_paths = [str(ROOT), str(ROOT / "runtime_module"), str(ROOT / "authoring_module")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env.setdefault("STEP1_REASONING_EFFORT", "max")
    env.setdefault("CARTOGRAPHER_REASONING_EFFORT", "xhigh")
    env.setdefault("REPAIR_REASONING_EFFORT", "max")
    env.setdefault("JUDGE_REASONING_EFFORT", "xhigh")

    sup_proc = subprocess.Popen(
        [
            sys.executable, "-u", str(ROOT / "scripts" / "load_supervisor.py"),
            "--limits-file", str(limits_file),
            "--min-conc", "4",
            "--max-conc", str(max(4, args.task_concurrency)),
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Stage 1: Browser evidence
        _run_step(
            [
                sys.executable, "-u", str(ROOT / "scripts" / "run_route_a_cartographer.py"),
                "--atoms-file", str(args.manifest),
                "--subset-manifest", str(args.manifest),
                "--runs-dir", str(args.runs_dir),
                "--out-dir", str(stage1_dir),
                "--models", args.model,
                "--tasks", ",".join(covered_tasks),
                "--api-concurrency", str(args.api_concurrency),
                "--max-rpm", str(args.max_rpm),
                "--task-concurrency", str(args.task_concurrency),
                "--scenario-concurrency", str(args.scenario_concurrency),
            ],
            env,
            "STAGE 1: Browser evidence",
        )

        # Stage 2: Source and runtime evidence (on Stage 1 UNKNOWNs)
        _run_step(
            [
                sys.executable, "-u", str(ROOT / "scripts" / "run_hybrid_code_unlock.py"),
                "--atoms-file", str(args.manifest),
                "--matrix-file", str(args.manifest),
                "--runs-dir", str(args.runs_dir),
                "--route-a-v5-dir", str(stage1_dir),
                "--skip-decided-dirs", str(stage1_dir),
                "--out-dir", str(stage2_dir),
                "--models", args.model,
                "--tasks", ",".join(covered_tasks),
                "--include-non-code",
                "--api-concurrency", str(args.api_concurrency),
                "--max-rpm", str(args.max_rpm),
            ],
            env,
            "STAGE 2: Source and runtime evidence",
        )

        if not args.skip_stage3:
            skip_12 = f"{stage1_dir},{stage2_dir}"
            vis_cmd = [
                sys.executable, "-u", str(ROOT / "scripts" / "run_visual_hybrid_batched.py"),
                "--bucket", "visual_all",
                "--models", args.model,
                "--tasks", ",".join(covered_tasks),
                "--atoms-file", str(args.manifest),
                "--runs-dir", str(args.runs_dir),
                "--skip-decided-dirs", skip_12,
                "--limits-file", str(limits_file),
                "--out-dir", str(stage3_vis_dir),
                "--concurrency", str(args.legacy_concurrency),
                "--api-concurrency", str(max(4, args.api_concurrency // 2)),
            ]
            if args.play_hints_file:
                vis_cmd += ["--play-hints-file", str(args.play_hints_file)]
            _run_step(vis_cmd, env, "STAGE 3A: Visual checks")

            st_cmd = [
                sys.executable, "-u", str(ROOT / "scripts" / "run_state_geom_batched.py"),
                "--buckets", "state_only,geometry,audio",
                "--models", args.model,
                "--tasks", ",".join(covered_tasks),
                "--atoms-file", str(args.manifest),
                "--runs-dir", str(args.runs_dir),
                "--skip-decided-dirs", skip_12,
                "--limits-file", str(limits_file),
                "--out-dir", str(stage3_st_dir),
                "--concurrency", str(args.legacy_concurrency),
                "--api-concurrency", str(max(4, args.api_concurrency // 2)),
            ]
            if args.play_hints_file:
                st_cmd += ["--play-hints-file", str(args.play_hints_file)]
            _run_step(st_cmd, env, "STAGE 3B: State, geometry and audio checks")

        # Stage 4: Frozen-baseline scoring
        score_cmd = [
            sys.executable, "-u", str(ROOT / "scripts" / "score_new_model_hardbench.py"),
            "--manifest", str(args.manifest),
            "--model", args.model,
            "--stage1-dir", str(stage1_dir),
            "--stage2-dir", str(stage2_dir),
            "--out-dir", str(score_dir),
        ]
        if not args.skip_stage3:
            score_cmd += ["--stage3-visual-dir", str(stage3_vis_dir), "--stage3-state-dir", str(stage3_st_dir)]
        _run_step(score_cmd, env, "STAGE 4: Score Against Frozen Baseline")
    finally:
        sup_proc.terminate()
        try:
            sup_proc.wait(timeout=5)
        except Exception:
            sup_proc.kill()

    print(f"\n=== ALL STAGES COMPLETE! Reports written to {score_dir} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
