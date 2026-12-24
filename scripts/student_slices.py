"""Partition tasks into disjoint student slices, pack portable bundles, and merge/verify handbacks.

Usage:
    # 1) Generate disjoint 10-task slice manifests from a prepared spec root
    python scripts/student_slices.py split /path/to/specs --size 10 --out /path/to/slices

    # 2) Rewrite hardcoded absolute game `root` paths in a slice's specs to a new local runs root
    python scripts/student_slices.py relocate /path/to/specs --runs-root /path/to/local/runs

    # 3) Merge returned handback_*.tar.gz archives into a target spec root and check consistency
    python scripts/student_slices.py merge /path/to/specs handback_*.tar.gz --report /path/to/merge_report.json
"""
from __future__ import annotations

import argparse
import collections
import json
import tarfile
from pathlib import Path

FINAL_STATUSES = {"completed", "unmeasurable", "failed", "cancelled"}


def discover_tasks(spec_root: Path) -> list[str]:
    return sorted(
        p.name for p in spec_root.iterdir()
        if p.is_dir() and not p.name.startswith("_") and any(p.glob("*/parent_shards/*/prepared/trajectory.json"))
    )


def split_tasks(tasks: list[str], size: int) -> list[list[str]]:
    if size <= 0:
        raise ValueError("slice size must be positive")
    return [tasks[i:i + size] for i in range(0, len(tasks), size)]


def write_slices(spec_root: Path, size: int, out_dir: Path) -> list[dict]:
    tasks = discover_tasks(spec_root)
    groups = split_tasks(tasks, size)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, group in enumerate(groups, 1):
        name = f"slice_{idx:02d}"
        slice_file = out_dir / f"{name}.txt"
        slice_file.write_text("\n".join(group) + "\n", encoding="utf-8")
        manifest.append({"slice": name, "count": len(group), "tasks": group, "file": str(slice_file)})
    (out_dir / "slices_manifest.json").write_text(
        json.dumps({"total_tasks": len(tasks), "slice_size": size, "slices": manifest},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def _safe_extract_member(member: tarfile.TarInfo, dest_root: Path) -> Path | None:
    rel = Path(member.name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe archive member path: {member.name}")
    if not rel.parts or rel.parts[0] != "specs":
        return None
    target = (dest_root / Path(*rel.parts[1:])).resolve()
    if not target.is_relative_to(dest_root.resolve()):
        raise ValueError(f"Archive path escapes target root: {member.name}")
    return target


def merge_handbacks(spec_root: Path, archives: list[Path]) -> dict:
    spec_root.mkdir(parents=True, exist_ok=True)
    extracted_files = 0
    conflicts: list[str] = []
    identities: list[dict] = []

    for archive in archives:
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name == "meta/evaluator_identity.json" and member.isfile():
                    raw = tar.extractfile(member)
                    if raw is not None:
                        identities.append({"archive": archive.name, **json.loads(raw.read().decode("utf-8"))})
                    continue
                target = _safe_extract_member(member, spec_root)
                if target is None:
                    continue
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    data = tar.extractfile(member).read()  # type: ignore[union-attr]
                    if target.exists() and target.read_bytes() != data:
                        conflicts.append(str(target.relative_to(spec_root)))
                    target.write_bytes(data)
                    extracted_files += 1

    fingerprints: collections.Counter[str] = collections.Counter()
    harnesses: collections.Counter[str] = collections.Counter()
    statuses: collections.Counter[str] = collections.Counter()
    for report in sorted(spec_root.glob("*/*/parent_shards/*/report_*/*.json")):
        if ".specifications" in report.as_posix():
            continue
        try:
            doc = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            statuses["corrupt"] += 1
            continue
        if doc.get("evaluator_sha256"):
            fingerprints[doc["evaluator_sha256"]] += 1
        if doc.get("judge_harness"):
            harnesses[doc["judge_harness"]] += 1
        rounds = doc.get("rounds") or []
        status = rounds[-1].get("task_status") if rounds else "unknown"
        statuses[status or "unknown"] += 1

    completed = statuses["completed"]
    unmeasurable = statuses["unmeasurable"]
    terminal = completed + unmeasurable
    return {
        "archives": [str(a) for a in archives],
        "extracted_files": extracted_files,
        "conflicts": conflicts,
        "identities": identities,
        "evaluator_sha256_counts": dict(fingerprints),
        "judge_harness_counts": dict(harnesses),
        "status_counts": dict(statuses),
        "unmeasurable_rate": round(unmeasurable / terminal, 4) if terminal else None,
        "consistent_evaluator": len(fingerprints) <= 1,
        "consistent_harness": len(harnesses) <= 1,
    }


def _find_relocated_root(old_root: str, runs_root: Path) -> Path | None:
    """Locate the matching checkpoint game directory under a teammate's ``runs_root``."""
    parts = Path(old_root).parts
    # Match suffix starting from `<TaskDir>/<model>/...` under runs_root
    for idx in range(len(parts) - 1, -1, -1):
        candidate = runs_root.joinpath(*parts[idx:])
        if candidate.is_dir():
            return candidate.resolve()
    return None


def relocate_roots(spec_root: Path, runs_root: Path, tasks: list[str] | None = None) -> dict:
    """Rewrite machine-specific `root` paths in prepared trajectory.json files to ``runs_root``."""
    runs_root = runs_root.resolve()
    selected = set(tasks) if tasks else None
    updated, already_valid, missing = 0, 0, []
    for traj in sorted(spec_root.glob("*/*/parent_shards/*/prepared*/trajectory.json")):
        task_id = traj.parents[4].name
        if selected is not None and task_id not in selected:
            continue
        doc = json.loads(traj.read_text(encoding="utf-8"))
        old_root = doc.get("root")
        if not isinstance(old_root, str) or not old_root:
            continue
        if Path(old_root).is_dir():
            already_valid += 1
            continue
        new_root = _find_relocated_root(old_root, runs_root)
        if new_root is None:
            missing.append({"trajectory": str(traj.relative_to(spec_root)), "old_root": old_root})
            continue
        doc["root"] = str(new_root)
        traj.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        updated += 1
    return {"updated": updated, "already_valid": already_valid, "missing": missing}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_split = sub.add_parser("split", help="Split tasks under spec_root into disjoint N-task slices")
    p_split.add_argument("spec_root", type=Path)
    p_split.add_argument("--size", type=int, default=10)
    p_split.add_argument("--out", type=Path, required=True)

    p_reloc = sub.add_parser("relocate", help="Rewrite hardcoded `root` paths in prepared trajectories")
    p_reloc.add_argument("spec_root", type=Path)
    p_reloc.add_argument("--runs-root", type=Path, required=True)
    p_reloc.add_argument("--only", nargs="*")

    p_merge = sub.add_parser("merge", help="Merge handback_*.tar.gz archives and audit consistency")
    p_merge.add_argument("spec_root", type=Path)
    p_merge.add_argument("archives", nargs="+", type=Path)
    p_merge.add_argument("--report", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "split":
        summary = write_slices(args.spec_root.resolve(), args.size, args.out.resolve())
        print(json.dumps({"slices": summary}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "relocate":
        summary = relocate_roots(args.spec_root.resolve(), args.runs_root.resolve(), args.only)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if not summary["missing"] else 1
    result = merge_handbacks(args.spec_root.resolve(), [p.resolve() for p in args.archives])
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
