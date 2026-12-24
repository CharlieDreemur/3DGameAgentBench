"""Evaluate submitted games against a frozen HardBench v5 pack.

Supply --runs-dir and --pack-dir. Use --prepare-only for an offline check of
the data and submissions. The launcher assigns one final-checkpoint shard to
each parent criterion and writes a resumable run with JSON and Markdown reports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from app.services import evaluation_policy, terra_judge  # noqa: E402
from app.services.evaluation_copy import copy_evaluation_file  # noqa: E402
from app.services.judge_provenance import atomic_write_json  # noqa: E402
from app.services.scene_harness import HARDBENCH_V5_XHIGH_JUDGE_HARNESS  # noqa: E402
from app.services.trajectory_eval import FINAL_CHECKPOINT_SCOPE  # noqa: E402
from scripts import submission_reader as hb  # noqa: E402
from scripts import prepare_final_only_shards as shard_prep  # noqa: E402
from scripts import pack_reader as hb_prep  # noqa: E402
from scripts import run_student_eval as student_eval  # noqa: E402

TASK_ID_RE = re.compile(r"\b([TU]\d{3})\b", re.I)

# Built-in provider presets (credentials are ALWAYS read from env or --env-file, never hardcoded).
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "codex": {
        "harness": HARDBENCH_V5_XHIGH_JUDGE_HARNESS,
    },
    "minimax": {
        "harness": "deepseek-api+MiniMax-M3.1-Flash",
        "JUDGE_API_PROTOCOL": "anthropic",
        "JUDGE_BASE_URL": "https://api.minimax.cn/anthropic",
        "JUDGE_REASONING_EFFORT": "high",
    },
    "stepfun": {
        "harness": "deepseek-api+step-5-preview",
        "JUDGE_API_PROTOCOL": "openai",
        "JUDGE_BASE_URL": "https://api.stepfun.com/step_plan/v1",
        "JUDGE_REASONING_EFFORT": "high",
        "JUDGE_MAX_OUTPUT_TOKENS": "64000",
    },
    "kimi": {
        "harness": "deepseek-api+k3.1-pro-highspeed",
        "JUDGE_API_PROTOCOL": "openai",
        "JUDGE_BASE_URL": "https://api.kimi.com/coding/v1",
        "JUDGE_REASONING_EFFORT": "xhigh",
    },
    "kimi-fast": {
        "harness": "deepseek-api+kimi-for-coding",
        "JUDGE_API_PROTOCOL": "openai",
        "JUDGE_BASE_URL": "https://api.kimi.com/coding/v1",
        "JUDGE_REASONING_EFFORT": "high",
    },
    "glm": {
        "harness": "deepseek-api+glm-5.4",
        "JUDGE_API_PROTOCOL": "anthropic",
        "JUDGE_BASE_URL": "https://open.bigmodel.cn/api/anthropic",
        "JUDGE_REASONING_EFFORT": "high",
    },
    "glm-flash": {
        "harness": "deepseek-api+GLM-5.3-Flash",
        "JUDGE_API_PROTOCOL": "anthropic",
        "JUDGE_BASE_URL": "https://open.bigmodel.cn/api/anthropic",
        "JUDGE_REASONING_EFFORT": "high",
    },
}


@dataclass(frozen=True)
class TaskSpecEntry:
    task_id: str
    title: str
    rounds: int
    package_dir: Path
    task_dir: Path
    spec_json: Path
    package_index: dict[str, Any] | None
    projection_file: Path | None
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class DiscoveredRun:
    task_id: str
    model_label: str
    submission_dir: Path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_pack_task_hashes(task_id: str, task_dir: Path, hashes: Any) -> None:
    """Verify SHA-256 digests declared in package.json for a task before accepting it."""
    if hashes is None:
        return
    if not isinstance(hashes, dict):
        raise ValueError(f"Rubric pack manifest for {task_id} has invalid hashes field")
    for rel_path, expected in hashes.items():
        if not isinstance(rel_path, str) or not isinstance(expected, str):
            raise ValueError(f"Rubric pack manifest for {task_id} has invalid hash entry: {rel_path!r}")
        rel = Path(rel_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Rubric pack manifest for {task_id} has unsafe relative path: {rel_path!r}")
        target = (task_dir / rel).resolve()
        if not target.is_relative_to(task_dir.resolve()):
            raise ValueError(f"Rubric pack manifest path escapes task dir for {task_id}: {rel_path!r}")
        if not target.is_file():
            raise ValueError(f"Rubric pack file missing for {task_id}: {rel_path}")
        actual = _sha256(target)
        if actual.lower() != expected.strip().lower():
            raise ValueError(
                f"Rubric pack hash mismatch for {task_id}/{rel_path}: "
                f"expected {expected}, got {actual}"
            )


def _acquire_output_lock(lock_path: Path):
    """Acquire a non-blocking cross-platform exclusive lock covering prepare -> summary."""
    if lock_path.parent.is_symlink() or lock_path.is_symlink():
        raise SystemExit(f"ERROR: refusing to use symlinked lock path {lock_path}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt" and hasattr(os, "O_NOFOLLOW"):
        flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
        try:
            raw_fd = os.open(str(lock_path), flags, 0o600)
        except OSError as exc:
            raise SystemExit(f"ERROR: refusing to open unsafe lock file {lock_path}: {exc}") from exc
        lock_fd = os.fdopen(raw_fd, "r+", encoding="utf-8")
    else:
        lock_fd = lock_path.open("a+", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt
            lock_fd.seek(0)
            msvcrt.locking(lock_fd.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock_fd.close()
        raise SystemExit(
            f"ERROR: another launch_eval_from_pack.py instance is already running for "
            f"{lock_path.parent} ({lock_path})"
        ) from exc
    lock_fd.seek(0)
    lock_fd.truncate()
    lock_fd.write(f"{os.getpid()}\n")
    lock_fd.flush()
    return lock_fd


def _release_output_lock(lock_fd) -> None:
    if lock_fd is None:
        return
    try:
        if os.name == "nt":
            import msvcrt
            lock_fd.seek(0)
            msvcrt.locking(lock_fd.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        lock_fd.close()
    except OSError:
        pass


def discover_pack_tasks(pack_dir: Path, *, verify_hashes: bool = True) -> dict[str, TaskSpecEntry]:
    """Index all tasks in a HardBench-v5 pack root (multi-group, single-group, or bare task dir)."""
    pack_dir = pack_dir.resolve()
    if not pack_dir.is_dir():
        raise FileNotFoundError(f"Rubric pack directory does not exist: {pack_dir}")

    entries: dict[str, TaskSpecEntry] = {}

    # Case 1: One or more `package.json` manifests
    pkg_files: list[Path] = []
    if (pack_dir / "package.json").is_file():
        pkg_files.append(pack_dir / "package.json")
    else:
        pkg_files.extend(sorted(pack_dir.glob("*/package.json")))

    for pkg_file in pkg_files:
        index = _read_json(pkg_file)
        if index.get("format") != "hardbench-evaluator-pack/v1":
            continue
        pkg_root = pkg_file.parent
        proj = pkg_root / "blind-projections.json"
        projection_file = proj if proj.is_file() else None
        for task_id, meta in (index.get("tasks") or {}).items():
            norm_id = task_id.upper()
            if not re.fullmatch(r"[TU]\d{3}", norm_id):
                raise ValueError(f"Invalid pack task ID: {task_id!r}")
            if norm_id in entries:
                raise ValueError(
                    f"Duplicate task ID {norm_id} found across rubric pack manifests: "
                    f"{entries[norm_id].package_dir} and {pkg_root}"
                )
            task_dir = pkg_root / task_id
            spec_json = task_dir / f"{task_id}.json"
            if not spec_json.is_file():
                raise ValueError(f"Rubric pack task spec missing for {norm_id}: {spec_json}")
            if verify_hashes and isinstance(meta, dict) and "hashes" in meta:
                _verify_pack_task_hashes(norm_id, task_dir, meta.get("hashes"))
            entries[norm_id] = TaskSpecEntry(
                task_id=norm_id,
                title=str(meta.get("title") or task_id),
                rounds=int(meta.get("rounds") or 0),
                package_dir=pkg_root,
                task_dir=task_dir,
                spec_json=spec_json,
                package_index=index,
                projection_file=projection_file,
                aliases=tuple(str(a) for a in (meta.get("aliases") or [task_id])),
            )

    # Case 2: Fallback scan for standalone `Txxx/Txxx.json` or `Uxxx/Uxxx.json` directories
    if not entries:
        for spec_json in sorted(pack_dir.rglob("*.json")):
            stem = spec_json.stem.upper()
            if not re.fullmatch(r"[TU]\d{3}", stem):
                continue
            if spec_json.parent.name.upper() != stem:
                continue
            try:
                doc = _read_json(spec_json)
            except (OSError, ValueError):
                continue
            if doc.get("schema_version") != "rubric-decomposition/v1":
                continue
            if stem in entries:
                raise ValueError(
                    f"Duplicate standalone task ID {stem} found: {entries[stem].spec_json} and {spec_json}"
                )
            rounds = len(doc.get("rounds") or [])
            title = str(doc.get("title") or stem)
            proj = spec_json.parent.parent / "blind-projections.json"
            entries[stem] = TaskSpecEntry(
                task_id=stem,
                title=title,
                rounds=rounds,
                package_dir=spec_json.parent.parent,
                task_dir=spec_json.parent,
                spec_json=spec_json,
                package_index=None,
                projection_file=proj if proj.is_file() else None,
                aliases=(stem, title),
            )

    if not entries:
        raise ValueError(f"No HardBench-v5 task specs found under {pack_dir}")
    return entries


def parse_task_selection(tasks_arg: str | None, task_file: Path | None, available: dict[str, TaskSpecEntry]) -> list[str]:
    selected: list[str] = []
    if task_file is not None:
        for raw in task_file.read_text(encoding="utf-8").splitlines():
            token = raw.split("#", 1)[0].strip()
            if token:
                selected.extend(part.strip().upper() for part in re.split(r"[,\s]+", token) if part.strip())
    if tasks_arg:
        if tasks_arg.strip().lower() == "all":
            return sorted(available.keys())
        selected.extend(part.strip().upper() for part in re.split(r"[,\s]+", tasks_arg) if part.strip())
    selected = list(dict.fromkeys(selected))
    if not selected:
        return sorted(available.keys())
    missing = [tid for tid in selected if tid not in available]
    if missing:
        raise ValueError(
            f"Requested task(s) not found in rubric pack: {missing}. "
            f"Available ({len(available)}): {sorted(available.keys())[:15]}..."
        )
    return selected


def _is_submission_dir(path: Path) -> bool:
    if not path.is_dir() or path.is_symlink():
        return False
    if any((path / name).is_dir() for name in ("checkpoints", "rounds", "每轮快照")):
        return True
    if (path / "index.html").is_file() and not (path / "index.html").is_symlink():
        return True
    if (path / "manifest.json").is_file() and (path / "builds").is_dir():
        return True
    return False


def _infer_task_id_from_dir(sub_dir: Path, available: dict[str, TaskSpecEntry], forced_task: str | None = None) -> str | None:
    # 1. Structured metadata inside submission dir
    try:
        receipt = hb.model_binding(sub_dir, final_round_only=True)
    except Exception:
        receipt = {}
    candidates: list[str] = []
    if isinstance(receipt, dict) and receipt.get("game_name"):
        candidates.append(str(receipt["game_name"]))
    candidates.extend([p.name for p in (sub_dir, *list(sub_dir.parents)[:3])])

    matched: set[str] = set()
    for text in candidates:
        for tid, entry in available.items():
            if text in entry.aliases:
                matched.add(tid)
        for m in TASK_ID_RE.findall(text):
            tok = m.upper()
            if tok in available:
                matched.add(tok)
    if len(matched) == 1:
        return next(iter(matched))
    if not matched and forced_task:
        return forced_task.upper()
    return None


def _infer_model_label(sub_dir: Path, runs_dir: Path, task_id: str) -> str:
    try:
        receipt = hb.model_binding(sub_dir, final_round_only=True)
        if isinstance(receipt, dict):
            model = receipt.get("model") or receipt.get("adapter_id")
            if model:
                return re.sub(r"[^A-Za-z0-9._-]+", "_", str(model)).strip("_")
    except Exception:
        pass
    try:
        rel = sub_dir.relative_to(runs_dir)
        parts = [p for p in rel.parts if p.upper() != task_id and not p.upper().startswith(task_id + "_")]
        if parts:
            return re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(parts[-2:])).strip("_") or "submission"
    except ValueError:
        pass
    return re.sub(r"[^A-Za-z0-9._-]+", "_", sub_dir.name).strip("_") or "submission"


def discover_submissions(
    runs_dir: Path,
    available: dict[str, TaskSpecEntry],
    selected_tasks: list[str],
    *,
    model_filter: list[str] | None = None,
) -> list[DiscoveredRun]:
    """Find all runnable game submission folders under `runs_dir` matching `selected_tasks`."""
    runs_dir = runs_dir.resolve()
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Submissions directory does not exist: {runs_dir}")

    wanted = set(selected_tasks)
    single_forced = selected_tasks[0] if len(selected_tasks) == 1 else None
    found_dirs: list[Path] = []

    if _is_submission_dir(runs_dir):
        if (runs_dir / "manifest.json").is_file() and (runs_dir / "builds").is_dir():
            builds = sorted(p for p in (runs_dir / "builds").iterdir() if p.is_dir())
            found_dirs.extend(builds or [runs_dir])
        else:
            found_dirs.append(runs_dir)
    else:
        skip_names = {".git", ".venv", "__pycache__", "node_modules", "game", "assets", "evidence", "tools", "code"}
        stack = [runs_dir]
        while stack:
            cur = stack.pop()
            if cur != runs_dir and _is_submission_dir(cur):
                if (cur / "manifest.json").is_file() and (cur / "builds").is_dir():
                    builds = sorted(p for p in (cur / "builds").iterdir() if p.is_dir())
                    found_dirs.extend(builds or [cur])
                else:
                    found_dirs.append(cur)
                continue
            try:
                children = sorted((p for p in cur.iterdir() if p.is_dir() and not p.is_symlink()), reverse=True)
            except OSError:
                continue
            for child in children:
                if child.name in skip_names or child.name.startswith("."):
                    continue
                if child.name in ("checkpoints", "rounds", "每轮快照"):
                    continue
                stack.append(child)

    results: list[DiscoveredRun] = []
    seen_labels: dict[tuple[str, str], int] = {}
    model_filter_lower = {m.strip().lower() for m in (model_filter or []) if m.strip()}

    for sub_dir in sorted(found_dirs):
        tid = _infer_task_id_from_dir(sub_dir, available, forced_task=single_forced if len(found_dirs) == 1 else None)
        if tid is None or tid not in wanted:
            continue
        label = _infer_model_label(sub_dir, runs_dir, tid)
        if model_filter_lower and not any(f in label.lower() or f in str(sub_dir).lower() for f in model_filter_lower):
            continue
        if label in {"", ".", ".."}:
            raise ValueError(f"Invalid model label for submission: {sub_dir}")
        key = (tid, label)
        seen_labels[key] = seen_labels.get(key, 0) + 1
        final_label = label if seen_labels[key] == 1 else f"{label}_{seen_labels[key]}"
        results.append(DiscoveredRun(task_id=tid, model_label=final_label, submission_dir=sub_dir))
    return results


def _compute_prep_identity(
    spec_entry: TaskSpecEntry,
    outputs: list[tuple[int, str, dict[Path, Path]]],
    *,
    harness: str,
    resolved_policy: Any,
    only_parents: list[str] | None,
    record_video: bool,
    final_only_submission: bool,
    evaluator_sha256: str | None,
) -> dict[str, Any]:
    """Deterministic identity for prepared shards so stale outputs are never reused silently."""
    file_hashes: dict[str, str] = {}
    for _, _, mapping in outputs:
        for dest, original in sorted(mapping.items(), key=lambda kv: str(kv[0])):
            file_hashes[Path(dest).as_posix()] = _sha256(Path(original))
    # Hash per-round prompt/rubric files referenced by spec.json so edits invalidate stale shards.
    round_doc_hashes: dict[str, str] = {}
    spec_doc = _read_json(spec_entry.spec_json)
    for cp, row in enumerate(spec_doc["rounds"], 1):
        for field in ("prompt_path", "rubric_path"):
            rel = row[field]
            p = hb.relative_file(spec_entry.task_dir, rel)
            round_doc_hashes[f"cp{cp}/{field}:{rel}"] = _sha256(p)
    identity = {
        "schema": "launcher-shard-prep-identity/v1",
        "task_id": spec_entry.task_id,
        "spec_sha256": _sha256(spec_entry.spec_json),
        "projection_sha256": _sha256(spec_entry.projection_file) if spec_entry.projection_file else None,
        "round_docs_sha256": round_doc_hashes,
        "harness": harness,
        "judge_api": (
            terra_judge.DirectJudge.configured(harness).identity
            if harness in terra_judge.HARNESSES else None
        ),
        "evaluation_policy": resolved_policy,
        "only_parents": sorted(only_parents) if only_parents else None,
        "record_video": bool(record_video),
        "final_only_submission": bool(final_only_submission),
        "evaluator_sha256": evaluator_sha256,
        "submission_files_sha256": file_hashes,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"identity_sha256": digest, "fields": identity}


def prepare_submission_shards(
    spec_entry: TaskSpecEntry,
    run: DiscoveredRun,
    workspace_specs_root: Path,
    *,
    harness: str,
    policy_name: str | None = None,
    evaluation_rounds: int | None = None,
    only_parents: list[str] | None = None,
    record_video: bool = True,
    rebuild_shards: bool = False,
) -> list[Path]:
    """Bind one `(task, submission)` and split its final round into per-parent shards."""
    target_base = workspace_specs_root / run.task_id / run.model_label
    shards_dir = target_base / "parent_shards"
    identity_path = target_base / "prep_identity.json"
    existing_shards = sorted(p.parent.parent for p in shards_dir.glob("parent_shard_*/prepared/trajectory.json"))

    doc = _read_json(spec_entry.spec_json)
    rows = doc["rounds"]
    n_rounds = len(rows)

    authoring = hb._authoring_package_binding(run.submission_dir, final_round_only=True)
    selected = authoring[1] if authoring else run.submission_dir
    archive_hashes = None
    if not authoring and (selected / "build.json").is_file():
        archive_hashes = hb.model_binding(selected, final_round_only=True).get("checkpoint_hashes")
    outputs = list(hb.game_files(selected, n_rounds, archive_hashes, authoring=authoring, final_round_only=True))
    outputs_by_cp = {cp: entry for cp, entry, _ in outputs}
    final_only_submission = bool(len(outputs) == 1 and n_rounds > 1)

    origin = evaluation_policy.resolve(
        spec_entry.task_id,
        package=spec_entry.package_index or {},
        requested=policy_name,
        rounds=evaluation_rounds,
    )
    resolved_policy = evaluation_policy.bindable(origin)
    expected_identity = _compute_prep_identity(
        spec_entry,
        outputs,
        harness=harness,
        resolved_policy=resolved_policy,
        only_parents=only_parents,
        record_video=record_video,
        final_only_submission=final_only_submission,
        evaluator_sha256=_local_evaluator_sha256(),
    )

    if existing_shards:
        recorded_sha: str | None = None
        if identity_path.is_file():
            try:
                recorded_sha = _read_json(identity_path).get("identity_sha256")
            except (OSError, ValueError):
                recorded_sha = None
        if recorded_sha == expected_identity["identity_sha256"] and not rebuild_shards:
            return existing_shards
        if not rebuild_shards:
            raise ValueError(
                f"Existing shards under {shards_dir} do not match the current preparation identity "
                f"(recorded={recorded_sha or 'missing'}, expected={expected_identity['identity_sha256']}). "
                "Use a fresh --output-dir or pass --rebuild-shards to regenerate."
            )
        shutil.rmtree(shards_dir)

    bound_work = target_base / "_bound"
    if bound_work.exists():
        shutil.rmtree(bound_work)
    bound_work.mkdir(parents=True, exist_ok=True)
    game_root = bound_work / "game"

    for _, _, mapping in outputs:
        for dest, original in mapping.items():
            path = game_root / dest
            path.parent.mkdir(parents=True, exist_ok=True)
            copy_evaluation_file(original, path)

    bindings: dict[str, Any] = {
        "judge_harness": harness,
        "progress_harness": harness,
        "evaluation_scope": FINAL_CHECKPOINT_SCOPE,
        **({"final_checkpoint_only_submission": True} if final_only_submission else {}),
        "record_video": bool(record_video),
        "root": str(game_root),
        "isolated_checkpoints": True,
        "evaluation_policy": resolved_policy,
        "evaluation_policy_source": origin["source"],
        "rounds": [
            {
                "checkpoint": cp,
                "entry": outputs_by_cp.get(cp),
                "prompt_file": str(spec_entry.task_dir / row["prompt_path"]),
                "rubric_file": str(spec_entry.task_dir / row["rubric_path"]),
            }
            for cp, row in enumerate(rows, 1)
        ],
    }
    if spec_entry.projection_file is not None:
        bindings["projection_file"] = str(spec_entry.projection_file)
    if harness in terra_judge.HARNESSES:
        bindings["judge_api"] = terra_judge.DirectJudge.configured(harness).identity

    bindings_path = bound_work / "bindings.json"
    atomic_write_json(bindings_path, bindings)
    prepared_dir = bound_work / "inputs"
    hb_prep.prepare_trajectory(spec_entry.spec_json, bindings_path, prepared_dir)

    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_prep.prepare(prepared_dir, shards_dir, only=only_parents, round_index=-1, harness=harness)

    # Restore record_video setting on generated shards (prepare_final_only_shards hardcodes False).
    generated = sorted(p.parent.parent for p in shards_dir.glob("parent_shard_*/prepared/trajectory.json"))
    if record_video:
        for shard in generated:
            tj = shard / "prepared" / "trajectory.json"
            data = _read_json(tj)
            data["record_video"] = True
            atomic_write_json(tj, data)
    atomic_write_json(identity_path, expected_identity)
    return generated


def _git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        sha = (proc.stdout or "").strip()
        return sha if proc.returncode == 0 and sha else None
    except Exception:
        return None


def _local_evaluator_sha256() -> str | None:
    try:
        from app.services.trajectory_evaluator import evaluator_sha256
        return evaluator_sha256()
    except Exception:
        return None


def summarize_results(
    specs_root: Path,
    provider_tag: str,
    *,
    git_sha: str | None = None,
    evaluator_sha256: str | None = None,
    attested_evaluator_sha256: str | None = None,
    harness: str | None = None,
) -> dict[str, Any]:
    """Aggregate per-task and per-parent verdicts from shard reports."""
    by_task: dict[str, dict[str, Any]] = {}
    totals = {
        "shards_total": 0, "completed": 0, "unmeasurable": 0,
        "failed": 0, "cancelled": 0, "corrupt": 0, "pending": 0,
        "atoms_pass": 0, "atoms_fail": 0, "atoms_unknown": 0, "atoms_blocked": 0,
    }
    suffix = f"_{provider_tag}" if provider_tag else ""
    for traj in sorted(specs_root.glob("*/*/parent_shards/parent_shard_*/prepared/trajectory.json")):
        shard = traj.parent.parent
        model_dir = shard.parent.parent
        task_dir = model_dir.parent
        task_key = f"{task_dir.name}/{model_dir.name}"
        bucket = by_task.setdefault(task_key, {
            "task": task_dir.name, "model": model_dir.name,
            "shards_total": 0, "completed": 0, "unmeasurable": 0,
            "failed": 0, "cancelled": 0, "corrupt": 0, "pending": 0,
            "atoms_pass": 0, "atoms_fail": 0, "atoms_unknown": 0, "atoms_blocked": 0,
            "parents": [],
        })
        totals["shards_total"] += 1
        bucket["shards_total"] += 1
        import re as _re
        safe_id = _re.sub(r"[^A-Za-z0-9_-]+", "_", f"{shard.name}{suffix}").strip("_") or "shard"
        rep_path = shard / f"report{suffix}" / f"{safe_id}.json"
        if not rep_path.is_file():
            totals["pending"] += 1
            bucket["pending"] += 1
            bucket["parents"].append({"shard": shard.name, "task_status": "pending"})
            continue
        try:
            rep = _read_json(rep_path)
        except ValueError:
            totals["corrupt"] += 1
            bucket["corrupt"] += 1
            bucket["parents"].append({"shard": shard.name, "task_status": "corrupt"})
            continue
        rnd = (rep.get("rounds") or [{}])[-1]
        ts = rnd.get("task_status") or "pending"
        if ts == "completed":
            totals["completed"] += 1
            bucket["completed"] += 1
        elif ts == "unmeasurable":
            totals["unmeasurable"] += 1
            bucket["unmeasurable"] += 1
        elif ts == "failed":
            totals["failed"] += 1
            bucket["failed"] += 1
        elif ts == "cancelled":
            totals["cancelled"] += 1
            bucket["cancelled"] += 1
        else:
            totals["pending"] += 1
            bucket["pending"] += 1
        run_obj = rnd.get("run") or {}
        metrics = run_obj.get("metrics") or run_obj.get("metrics_json") or {}
        se = metrics.get("scene_evidence") or {}
        results = se.get("results") or run_obj.get("judge_results") or []
        p_pass = p_fail = p_unk = p_blk = 0
        for row in results:
            diags = row.get("diagnostics") or (row.get("fusion") or {}).get("diagnostics") or []
            for d in diags:
                st = d.get("status")
                if st == "PASS":
                    p_pass += 1
                elif st == "FAIL":
                    p_fail += 1
                elif st == "BLOCKED_ADAPTER":
                    p_blk += 1
                else:
                    p_unk += 1
        totals["atoms_pass"] += p_pass
        totals["atoms_fail"] += p_fail
        totals["atoms_unknown"] += p_unk
        totals["atoms_blocked"] += p_blk
        bucket["atoms_pass"] += p_pass
        bucket["atoms_fail"] += p_fail
        bucket["atoms_unknown"] += p_unk
        bucket["atoms_blocked"] += p_blk
        bucket["parents"].append({
            "shard": shard.name, "task_status": ts,
            "pass": p_pass, "fail": p_fail, "unknown": p_unk, "blocked": p_blk,
            "error": run_obj.get("unmeasurable_reason") or run_obj.get("error"),
        })
    provenance = {
        "git_sha": git_sha if git_sha is not None else _git_sha(),
        "evaluator_sha256": evaluator_sha256 if evaluator_sha256 is not None else _local_evaluator_sha256(),
        "attested_evaluator_sha256": attested_evaluator_sha256,
        "harness": harness,
        "provider_tag": provider_tag,
        "note": "Operational shard/atom execution summary (not weighted formal ranking score).",
    }
    return {"provenance": provenance, "totals": totals, "by_task": list(by_task.values())}


def render_summary_markdown(summary: dict[str, Any]) -> str:
    t = summary["totals"]
    lines = [
        "# Evaluation Run Summary",
        "",
        f"- **Shards**: {t['completed']} completed / {t['unmeasurable']} unmeasurable / "
        f"{t.get('failed', 0)} failed / {t.get('cancelled', 0)} cancelled / "
        f"{t.get('corrupt', 0)} corrupt / {t['pending']} pending (total {t['shards_total']})",
        f"- **Atoms**: {t['atoms_pass']} PASS / {t['atoms_fail']} FAIL / {t['atoms_unknown']} UNKNOWN / {t['atoms_blocked']} BLOCKED_ADAPTER",
        "",
        "| Task | Model | Completed | Unmeasurable | Failed | Cancelled | Pending | PASS | FAIL | UNKNOWN | BLOCKED |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["by_task"]:
        lines.append(
            f"| {row['task']} | {row['model']} | {row['completed']}/{row['shards_total']} | "
            f"{row['unmeasurable']} | {row.get('failed', 0)} | {row.get('cancelled', 0)} | "
            f"{row['pending']} | {row['atoms_pass']} | "
            f"{row['atoms_fail']} | {row['atoms_unknown']} | {row['atoms_blocked']} |"
        )
    lines.append("")
    return "\n".join(lines)


DEFAULT_RESULTS_ROOT = Path("results")


def _default_output_dir(prefix: str = "eval") -> Path:
    """Use a timestamped run directory."""
    import datetime as _dt
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RESULTS_ROOT / f"{prefix}_{stamp}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="One-command launcher to evaluate game submissions against HardBench-v5 rubric packs.",
    )
    p.add_argument("--runs-dir", required=True, type=Path,
                   help="Directory containing game submissions (single run, multi-model, or multi-task tree).")
    p.add_argument("--pack-dir", required=True, type=Path,
                   help="HardBench-v5 rubric pack root or group dir.")
    p.add_argument("--tasks", default=None,
                   help="Comma/space-separated task IDs to evaluate (e.g. 'T901,T902,T903') or 'all'.")
    p.add_argument("--task-file", type=Path, default=None,
                   help="Optional file with one task ID per line.")
    p.add_argument("--models", default=None,
                   help="Optional comma-separated model substring filter (e.g. 'model_a,model_b').")
    p.add_argument("--only-parents", default=None,
                   help="Optional comma-separated parent criterion IDs to evaluate (e.g. 'C9#1,H01').")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Working & output directory (kept outside runs-dir and pack-dir). "
                        "Defaults to results/eval_<timestamp>. Reuse the directory to resume.")
    p.add_argument("--preset", choices=sorted(PROVIDER_PRESETS.keys()), default="codex",
                   help="Judge provider preset (default: codex -> codex+gpt-6.1-terra@xhigh).")
    p.add_argument("--harness", default=None,
                   help="Explicit judge harness override (overrides --preset harness).")
    p.add_argument("--provider-tag", default=None,
                   help="Report suffix tag (default: preset name).")
    p.add_argument("--env-file", type=Path, default=None,
                   help="Optional KEY=VALUE file providing JUDGE_API_KEY / JUDGE_BASE_URL / etc.")
    p.add_argument("--workers", type=int, default=2,
                   help="Parallel parent shard workers (default: 2).")
    p.add_argument("--api", default=None,
                   help="Attach to an already-running Arena API URL instead of starting an isolated server.")
    p.add_argument("--port", type=int, default=8490,
                   help="Preferred local port for the isolated Arena server (auto-increments if busy).")
    p.add_argument("--policy", default=None, help="Optional evaluation policy name override.")
    p.add_argument("--evaluation-rounds", type=int, choices=range(1, 6), default=None,
                   help="Optional write-plan budget override (1..5).")
    p.add_argument("--no-video", action="store_true",
                   help="Disable Playwright video recording (video recording is ON by default).")
    p.add_argument("--prepare-only", action="store_true",
                   help="Discover runs, validate specs, and generate shards without starting Arena or calling judge.")
    p.add_argument("--probe-codex", action="store_true",
                   help="Run a 1-turn Codex connectivity probe before launching.")
    p.add_argument("--allow-drift", action="store_true", default=False,
                   help="Explicitly set ARENA_EVALUATOR_DRIFT=warn (default: strict / False).")
    p.add_argument("--allow-partial-tasks", action="store_true", default=False,
                   help="Allow proceeding when some requested --tasks have no matched submissions (marks output partial).")
    p.add_argument("--rebuild-shards", action="store_true", default=False,
                   help="Rebuild existing prepared shards when inputs/policy/harness identity changed.")
    return p


def _derive_provider_tag(explicit_tag: str | None, preset_name: str, harness: str, preset_harness: str) -> str:
    if explicit_tag:
        return re.sub(r"[^A-Za-z0-9_-]+", "_", explicit_tag).strip("_") or preset_name
    if harness == preset_harness:
        return preset_name
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", harness).strip("_")
    return slug or preset_name


def _behavioral_env_snapshot(runtime_env: dict[str, str]) -> dict[str, str]:
    keys = (
        "ARENA_EVALUATOR_DRIFT",
        "ARENA_LEAN_ROUTE_RECOVERY",
        "ARENA_LEAN_VISUAL_AGENT",
        "ARENA_LEAN_RECOVER_BLOCKED_ADAPTER",
        "ARENA_LEAN_VISUAL_ARBITRATION_REPEATS",
        "ARENA_LEAN_PRESPLIT_DIRECT_VISUAL",
        "ARENA_LEAN_SHARED_BROWSER_POOL",
        "ARENA_LEAN_ATOM_CONCURRENCY",
        "ARENA_PARALLEL_INDEPENDENT_JUDGMENTS",
        "ARENA_JUDGE_IMAGE_MAX_WIDTH",
        "ARENA_JUDGE_PROMPT_CACHE",
        "ARENA_SKIP_REVIEW_FOR_NATIVE_ONLY_PLAN",
        "ARENA_TRUNCATION_EFFORT_STEPDOWN",
        "ARENA_MAX_CONCURRENT_BROWSERS",
        "ARENA_ADAPTIVE_MIN_DECISION_TIMEOUT_S",
        "JUDGE_API_PROTOCOL",
        "JUDGE_REASONING_EFFORT",
        "JUDGE_MAX_OUTPUT_TOKENS",
    )
    snapshot = {k: runtime_env[k] for k in keys if k in runtime_env}
    if endpoint := runtime_env.get("JUDGE_BASE_URL"):
        snapshot["JUDGE_ENDPOINT_SHA256"] = hashlib.sha256(endpoint.encode()).hexdigest()
    return snapshot


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    env = dict(os.environ)
    preset = PROVIDER_PRESETS[args.preset]
    for k, v in preset.items():
        if k != "harness":
            env.setdefault(k, v)
    if args.env_file:
        env.update(student_eval.load_env_file(args.env_file))

    harness = args.harness or preset["harness"]
    provider_tag = _derive_provider_tag(args.provider_tag, args.preset, harness, preset["harness"])

    available = discover_pack_tasks(args.pack_dir)
    selected_tasks = parse_task_selection(args.tasks, args.task_file, available)
    model_filter = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    only_parents = [p.strip() for p in args.only_parents.split(",") if p.strip()] if args.only_parents else None

    discovered = discover_submissions(args.runs_dir, available, selected_tasks, model_filter=model_filter)
    if not discovered:
        print(json.dumps({
            "error": "No matching submissions discovered",
            "runs_dir": str(args.runs_dir),
            "selected_tasks": selected_tasks,
            "model_filter": model_filter,
        }, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    matched_task_ids = {r.task_id for r in discovered}
    missing_tasks = [tid for tid in selected_tasks if tid not in matched_task_ids]
    if missing_tasks and not args.allow_partial_tasks:
        print(json.dumps({
            "error": "Missing submissions for requested task(s)",
            "missing_tasks": missing_tasks,
            "matched_tasks": sorted(matched_task_ids),
            "hint": "Supply the missing submissions, narrow --tasks, or pass --allow-partial-tasks.",
        }, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    out_dir = (args.output_dir or _default_output_dir(f"eval_{provider_tag}")).expanduser().resolve()
    if out_dir.is_relative_to(args.runs_dir.resolve()) or out_dir.is_relative_to(args.pack_dir.resolve()):
        print("Error: --output-dir must be outside --runs-dir and --pack-dir", file=sys.stderr)
        return 2
    _tmp_roots = (Path("/tmp").resolve(),)
    if any(out_dir.is_relative_to(tr) for tr in _tmp_roots):
        print(
            f"Warning: --output-dir {out_dir} is under /tmp (wiped on reboot); "
            f"prefer {DEFAULT_RESULTS_ROOT}",
            file=sys.stderr,
        )
    specs_root = out_dir / "specs"
    runtime_dir = out_dir / "arena_runtime"
    specs_root.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    # Acquire single-instance output lock BEFORE writing shards/plan/preflight and hold until summary flush.
    lock_fd = _acquire_output_lock(runtime_dir / "runner.lock")
    prev_sigterm = None
    if os.name != "nt":
        prev_sigterm = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    arena_proc: subprocess.Popen | None = None
    driver_proc: subprocess.Popen | None = None
    arena_log_fh = None
    attested_eval_sha: str | None = None
    rc = 0
    try:
        all_shards: list[Path] = []
        manifest_rows: list[dict[str, Any]] = []
        for run in discovered:
            spec_entry = available[run.task_id]
            shards = prepare_submission_shards(
                spec_entry, run, specs_root,
                harness=harness,
                policy_name=args.policy,
                evaluation_rounds=args.evaluation_rounds,
                only_parents=only_parents,
                record_video=not args.no_video,
                rebuild_shards=args.rebuild_shards,
            )
            all_shards.extend(shards)
            manifest_rows.append({
                "task_id": run.task_id,
                "title": spec_entry.title,
                "model_label": run.model_label,
                "submission_dir": str(run.submission_dir),
                "shard_count": len(shards),
            })

        shard_list_path = out_dir / "shard_list.txt"
        shard_list_path.write_text("\n".join(str(s) for s in all_shards) + "\n", encoding="utf-8")
        git_sha = _git_sha()
        local_eval_sha = _local_evaluator_sha256()
        preview_runtime_env = student_eval.build_runtime_env(
            env, runtime_dir=runtime_dir, server_port=args.port,
            preview_port=args.port + 100, allow_drift=args.allow_drift,
        )
        preview_runtime_env.setdefault("ARENA_LEAN_SHARED_BROWSER_POOL", "true")
        preview_runtime_env.setdefault("ARENA_TRUNCATION_EFFORT_STEPDOWN", "true")
        plan_doc = {
            "git_sha": git_sha,
            "evaluator_sha256": local_eval_sha,
            "harness": harness,
            "preset": args.preset,
            "provider_tag": provider_tag,
            "allow_drift": bool(args.allow_drift),
            "effective_drift": preview_runtime_env.get("ARENA_EVALUATOR_DRIFT", "strict"),
            "partial_scope": bool(missing_tasks),
            "missing_tasks": missing_tasks,
            "behavioral_env": _behavioral_env_snapshot(preview_runtime_env),
            "tasks_requested": selected_tasks,
            "submissions_matched": manifest_rows,
            "total_shards": len(all_shards),
            "specs_root": str(specs_root),
            "shard_list": str(shard_list_path),
        }
        atomic_write_json(out_dir / "launch_plan.json", plan_doc)
        print(json.dumps(plan_doc, ensure_ascii=False, indent=2), flush=True)

        if args.prepare_only:
            return 0

        student_eval.validate_harness_and_env(harness, env)
        if args.probe_codex:
            probe_fn = getattr(student_eval, "probe_codex_connectivity", None)
            if probe_fn is None:
                ok, msg = True, "probe helper unavailable"
            else:
                ok, msg = probe_fn(harness, env)
            print(json.dumps({"codex_probe": {"ok": ok, "detail": msg}}, ensure_ascii=False), flush=True)
            if not ok:
                return 2

        try:
            if args.api:
                api_url = args.api.rstrip("/")
                runtime_env = student_eval.build_runtime_env(
                    env, runtime_dir=runtime_dir, server_port=args.port,
                    preview_port=args.port + 100, allow_drift=args.allow_drift,
                )
                identity = student_eval.wait_for_arena(api_url, timeout_s=30)
                attested_eval_sha = identity.get("evaluator_sha256")
            else:
                server_port = student_eval.pick_free_port(args.port)
                preview_port = student_eval.pick_free_port(server_port + 100, avoid={server_port})
                runtime_env = student_eval.build_runtime_env(
                    env, runtime_dir=runtime_dir, server_port=server_port,
                    preview_port=preview_port, allow_drift=args.allow_drift,
                )
                runtime_env.setdefault("ARENA_LEAN_SHARED_BROWSER_POOL", "true")
                runtime_env.setdefault("ARENA_TRUNCATION_EFFORT_STEPDOWN", "true")
                runtime_env.setdefault("ARENA_MAX_CONCURRENT_RUNS", str(max(2, args.workers + 1)))
                api_url = f"http://127.0.0.1:{server_port}"
                arena_log_path = runtime_dir / "arena.log"
                arena_log_fh = arena_log_path.open("a", encoding="utf-8")
                arena_proc = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(server_port)],
                    cwd=str(REPO),
                    env=runtime_env,
                    stdout=arena_log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=(os.name != "nt"),
                )
                identity = student_eval.wait_for_arena(
                    api_url, timeout_s=90, arena_proc=arena_proc, arena_log_path=arena_log_path,
                )
                attested_eval_sha = identity.get("evaluator_sha256")
                print(json.dumps({"arena_started": api_url, "evaluator_sha256": attested_eval_sha},
                                 ensure_ascii=False), flush=True)

            driver_cmd = [
                sys.executable, str(REPO / "scripts/run_final_only_shards.py"),
                str(specs_root),
                "--api", api_url,
                "--workers", str(max(1, args.workers)),
                "--provider", provider_tag,
                "--harness", harness,
                "--shard-list", str(shard_list_path),
                "--no-heal",
            ]
            driver_proc = subprocess.Popen(
                driver_cmd,
                cwd=str(REPO),
                env=runtime_env,
                start_new_session=(os.name != "nt"),
            )
            rc = driver_proc.wait()
        finally:
            student_eval.stop_process_tree(driver_proc)
            student_eval.stop_process_tree(arena_proc)
            if arena_log_fh is not None:
                arena_log_fh.close()

        summary = summarize_results(
            specs_root, provider_tag,
            git_sha=git_sha,
            evaluator_sha256=local_eval_sha,
            attested_evaluator_sha256=attested_eval_sha,
            harness=harness,
        )
        summary["partial_scope"] = bool(missing_tasks)
        summary["missing_tasks"] = missing_tasks
        totals = summary["totals"]
        summary["complete"] = (
            not missing_tasks
            and totals["shards_total"] > 0
            and totals["completed"] == totals["shards_total"]
            and totals["failed"] == 0
            and totals["corrupt"] == 0
            and totals["pending"] == 0
        )
        atomic_write_json(out_dir / "summary.json", summary)
        (out_dir / "summary.md").write_text(render_summary_markdown(summary), encoding="utf-8")
        print(render_summary_markdown(summary), flush=True)
        if rc == 0 and (
            totals["failed"] > 0
            or totals["corrupt"] > 0
            or totals["pending"] > 0
            or totals.get("unmeasurable", 0) > 0
            or not summary["complete"]
        ):
            rc = 1
        return rc
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        _release_output_lock(lock_fd)


if __name__ == "__main__":
    raise SystemExit(main())
