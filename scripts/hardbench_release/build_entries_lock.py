#!/usr/bin/env python3
"""Record the supplied manifest, model entries and captured evidence for reproducible rejudging."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "runtime_module"))
sys.path.insert(0, str(REPO_ROOT / "authoring_module"))

from app.services.lean_assertion.cartographer import (  # noqa: E402
    LOADED_EVALUATOR_SHA256,
    _file_sha256,
    _safe,
)
from app.services.lean_assertion.run_discovery import discover_model_entries  # noqa: E402


def source_file_hashes(entry_path: Path) -> dict[str, str]:
    """Bind the HTML and local scripts made available to the source judge."""
    from scripts.hardbench_release.source_evidence import smart_source_workspace
    return {name: _file_sha256(path) for name, path in smart_source_workspace(entry_path).items()}


def verify_locked_source(info: dict[str, Any]) -> None:
    expected = info.get("source_files_sha256")
    if expected is not None and source_file_hashes(Path(info["entry_html"])) != expected:
        raise ValueError(f"Source file drift for {info['entry_html']}")


def compute_evidence_fingerprint(evidence_packs: list[dict[str, Any]]) -> str:
    """Deterministic SHA256 over sorted frozen Stage 1 evidence packs and their screenshots."""
    canonical = [
        {
            "scenario_id": p["scenario_id"],
            "evidence_pack_sha256": p["evidence_pack_sha256"],
            "shots": p.get("shots") or [],
        }
        for p in sorted(evidence_packs, key=lambda x: x["scenario_id"])
    ]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def collect_stage1_evidence_manifest(
    evidence_roots: list[str], model_name: str, tid: str
) -> tuple[str, list[dict[str, Any]]]:
    """Discover frozen Stage 1 evidence_pack.json files and compute cryptographic evidence_sha256."""
    found: dict[str, dict[str, Any]] = {}
    for r_str in evidence_roots:
        r = Path(r_str)
        for cand in (r / model_name / tid / "scenarios", r / _safe(model_name) / _safe(tid) / "scenarios"):
            if not cand.is_dir():
                continue
            for ep in sorted(cand.glob("*/evidence_pack.json")):
                try:
                    pk = json.loads(ep.read_text(encoding="utf-8"))
                except Exception:
                    continue
                sid = str(pk.get("scenario_id") or ep.parent.name)
                if sid in found:
                    continue
                shots_dir = ep.parent / "shots"
                shot_entries: list[dict[str, str]] = []
                if shots_dir.is_dir():
                    for sp in sorted(shots_dir.iterdir()):
                        if sp.is_file() and sp.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                            shot_entries.append({"file": sp.name, "sha256": _file_sha256(sp)})
                found[sid] = {
                    "scenario_id": sid,
                    "evidence_pack_path": str(ep),
                    "evidence_pack_sha256": _file_sha256(ep),
                    "shots_dir": str(shots_dir),
                    "shot_count": len(shot_entries),
                    "shots": shot_entries,
                }
    packs = [found[k] for k in sorted(found)]
    return compute_evidence_fingerprint(packs), packs


def load_manual_overrides(path: str) -> dict[str, dict[str, str]]:
    """Load optional JSON mapping {model_name: {task_id: entry_html_path}}."""
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_lock(
    *,
    manifest_path: Path,
    runs_dir: Path,
    stage1_dirs: list[Path],
    lock_out: Path,
    manual_overrides: dict[str, dict[str, str]] | None = None,
    models_filter: set[str] | None = None,
) -> dict[str, Any]:
    manifest_path, runs_dir = manifest_path.resolve(), runs_dir.resolve()
    if not stage1_dirs or any(not path.is_dir() for path in stage1_dirs):
        raise ValueError("Supply an existing Route A output directory with --stage1-dir")
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not rows or len({(r["task_id"], r["atom_id"]) for r in rows}) != len(rows):
        raise ValueError("The manifest must contain unique task and atom pairs")
    by_tid: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_tid.setdefault(r["task_id"], []).append(r)

    tasks_lock: dict[str, Any] = {}
    for tid in sorted(by_tid):
        aids = sorted(r["atom_id"] for r in by_tid[tid])
        atoms_sha = hashlib.sha256(json.dumps(aids, ensure_ascii=False).encode("utf-8")).hexdigest()
        tasks_lock[tid] = {
            "atom_count": len(aids),
            "atoms_sha256": atoms_sha,
            "atom_ids": aids,
        }

    official_tids = set(tasks_lock)
    model_names = sorted(models_filter) if models_filter else sorted(
        p.name
        for p in runs_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    overrides = manual_overrides or {}

    models_lock: dict[str, Any] = {}
    for m in model_names:
        entries = discover_model_entries(runs_dir, model_name=m)
        for tid, override_path in overrides.get(m, {}).items():
            if not Path(override_path).is_file():
                raise FileNotFoundError(f"Missing overridden entry for {m}/{tid}: {override_path}")
            entries[tid] = str(Path(override_path).resolve())
        s1_roots = [str(root.resolve()) for root in stage1_dirs]
        official_entries: dict[str, dict[str, Any]] = {}
        for tid in sorted(set(entries) & official_tids):
            hp = Path(entries[tid])
            source_sha = _file_sha256(hp)
            ev_sha, ev_packs = collect_stage1_evidence_manifest(s1_roots, m, tid)
            # Never bind new HTML to frozen browser evidence from a different entry.
            summaries = {Path(p["evidence_pack_path"]).parents[2] / "summary.json" for p in ev_packs}
            from app.services.lean_assertion.run_discovery import verify_scenario_sources
            for summary in sorted(summaries):
                verify_scenario_sources(summary.parent, source_sha)
            official_entries[tid] = {
                "entry_html": str(hp),
                "source_sha256": source_sha,
                "source_files_sha256": source_file_hashes(hp),
                "evidence_sha256": ev_sha,
                "evidence_scenario_count": len(ev_packs),
                "evidence_shot_count": sum(p["shot_count"] for p in ev_packs),
                "evidence_packs": ev_packs,
            }
        if not official_entries:
            raise ValueError(f"No matching task entries for {m}. Check --runs-dir and --models.")
        if not any(entry["evidence_scenario_count"] for entry in official_entries.values()):
            raise ValueError(f"No saved Route A scenarios for {m}. Check --stage1-dir.")
        missing = sorted(official_tids - set(official_entries))
        models_lock[m] = {
            "covered_tasks": len(official_entries),
            "missing_tasks": missing,
            "stage1_evidence_roots": s1_roots,
            "entries": official_entries,
        }

    lock = {
        "schema_version": "hardbench_entries_lock_v2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _file_sha256(manifest_path),
        "evaluator_repo_root": str(REPO_ROOT),
        "evaluator_sha256": LOADED_EVALUATOR_SHA256,
        "total_tasks": len(tasks_lock),
        "total_atoms": len(rows),
        "tasks": tasks_lock,
        "models": models_lock,
    }
    lock_out.parent.mkdir(parents=True, exist_ok=True)
    lock_out.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    return lock


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--runs-dir", required=True, type=Path)
    ap.add_argument("--stage1-dir", required=True, type=Path, action="append",
                    help="Route A output root containing <model>/<task>/scenarios. Repeat for multiple roots.")
    ap.add_argument("--output", type=Path, default=Path("entries_lock.json"))
    ap.add_argument("--overrides-json", default="", help="Optional JSON file mapping {model: {task_id: index.html}}")
    ap.add_argument("--models", required=True, help="Comma-separated submitted model names")
    args = ap.parse_args()

    models_filter = {m.strip() for m in args.models.split(",") if m.strip()} or None
    lock = build_lock(
        manifest_path=Path(args.manifest),
        runs_dir=Path(args.runs_dir),
        stage1_dirs=args.stage1_dir,
        lock_out=Path(args.output),
        manual_overrides=load_manual_overrides(args.overrides_json),
        models_filter=models_filter,
    )
    print(f"Wrote {args.output}")
    print(f"  schema_version  : {lock['schema_version']}")
    print(f"  evaluator_sha256: {lock['evaluator_sha256']}")
    print(f"  manifest_sha256 : {lock['manifest_sha256']}")
    print(f"  models locked   : {len(lock['models'])}")
    for m, info in lock["models"].items():
        tot_sc = sum(e.get("evidence_scenario_count", 0) for e in info["entries"].values())
        tot_sh = sum(e.get("evidence_shot_count", 0) for e in info["entries"].values())
        print(
            f"    {m:22s}: {info['covered_tasks']:2d}/{lock['total_tasks']} tasks "
            f"| s1_roots={len(info['stage1_evidence_roots'])} | sc={tot_sc:3d} shots={tot_sh:4d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
