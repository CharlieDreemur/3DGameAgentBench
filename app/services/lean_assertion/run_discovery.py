"""Portable model-run discovery and shared fail-closed verdict helpers for HardBench-Core."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def safe_dir_name(name: str) -> str:
    raw = str(name or "x")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).lstrip(".")
    if not cleaned or cleaned in {".", ".."}:
        cleaned = "x"
    if len(cleaned) > 48 or cleaned != raw:
        digest = hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
        return f"{cleaned[:48]}_{digest}"
    return cleaned


def resolve_model_dirs(root: Path, model_name: str) -> list[Path]:
    """Return existing deduplicated model subdirectories matching raw or `_safe` name."""
    cands: list[Path] = []
    for name in (model_name, safe_dir_name(model_name)):
        p = root / name
        if p.is_dir() and p not in cands:
            cands.append(p)
    return cands


def entry_rounds(hp: Path) -> tuple[int, ...]:
    """Return outer-to-inner round numbers, including game/codex/cpN."""
    return tuple(
        int(match.group(1)) for part in hp.parent.parts
        if (match := re.fullmatch(r"(?:cp|round[-_]?)(\d+)", part, re.I))
    )


def verified_single_checkpoint(entry: Path, expected: str) -> bool:
    """Some verified exports renumber the single retained final build to cp1."""
    if not expected or not entry.is_file() or hashlib.sha256(entry.read_bytes()).hexdigest() != expected:
        return False
    game = entry.parent
    cp = game.parent if game.name == "game" else game
    if cp.name != "cp1" or cp.parent.name != "checkpoints":
        return False
    if any(p != cp and p.is_dir() for p in cp.parent.glob("cp*")):
        return False
    try:
        meta = json.loads((cp.parent.parent / "build.json").read_bytes())
    except (OSError, ValueError):
        return False
    return (isinstance(meta, dict) and meta.get("last_round_verified") is True
            and meta.get("checkpoints_retained") == "final_only")


def html_entry_rank(hp: Path) -> tuple[int, int, int, bool, bool, bool, int, str]:
    """Prefer a final nested game to an outer launcher, never by path length alone."""
    rounds = entry_rounds(hp) or (-1,)
    return (
        rounds[0], rounds[-1], len(rounds),
        hp.name == "index.html", hp.parent.name == "game", "dist" in hp.parts,
        -len(hp.parts), hp.as_posix(),
    )


def game_html_files(root: Path) -> list[Path]:
    excluded = {"vendor", "assets", "_shared", "node_modules", "__macosx"}
    for glob in ("index.html", "*.html"):
        files = [p for p in root.rglob(glob) if p.is_file()
                 and not any(s.lower() in excluded for s in p.relative_to(root).parts)]
        if files:
            return files
    return []


_BATCH_GUIDANCE = (
    "Use a separate --runs-dir for each batch, keeping one completed "
    "<task>/<adapter>/<batch>/run.json and its checkpoints per task and adapter."
)


def _native_document(path: Path) -> dict:
    try:
        if not path.is_symlink():
            document = json.loads(path.read_bytes())
            if isinstance(document, dict):
                return document
    except (ValueError, OSError):
        pass
    raise ValueError(f"Invalid native metadata at {path}. {_BATCH_GUIDANCE}")


def _native_checkpoint(batch: Path, number: int) -> Path:
    """Use the publisher's entry precedence within this exact round."""
    cp = batch / "checkpoints" / f"cp{number}"
    candidates = ("index.html", f"rounds/cp{number}/index.html", f"cp{number}/index.html", "game/index.html")
    entry = next((cp / name for name in candidates if (cp / name).is_file()), None)
    if entry is None or entry.resolve() != batch.resolve() / entry.relative_to(batch):
        raise ValueError(f"Missing or linked native checkpoint {cp}. {_BATCH_GUIDANCE}")
    manifest = cp / ".manifest.json"
    if manifest.exists() or manifest.is_symlink():
        doc = _native_document(manifest)
        relative = entry.relative_to(cp).as_posix()
        if doc.get("round_position") != number or doc.get("entry_path") != relative:
            raise ValueError(f"Native checkpoint entry mismatch at {manifest}. {_BATCH_GUIDANCE}")
        files = doc.get("files")
        rows = [row for row in files if isinstance(row, dict) and row.get("path") == relative] if isinstance(files, list) else []
        if len(rows) != 1 or rows[0].get("sha256") != hashlib.sha256(entry.read_bytes()).hexdigest():
            raise ValueError(f"Native checkpoint entry hash mismatch at {manifest}. {_BATCH_GUIDANCE}")
    return entry


def _native_target(task: Path, receipts: list[Path], model_name: str | None) -> tuple[str, Path] | None:
    """Once native receipts exist, never fall back to unrelated HTML below this task."""
    matches = []
    for receipt in receipts:
        if any(part.startswith(".") for part in receipt.relative_to(task).parts):
            continue  # Atomic export in progress.
        if receipt.parent.is_symlink() or receipt.parent.parent.is_symlink():
            raise ValueError(f"Linked native batch at {receipt}. {_BATCH_GUIDANCE}")
        doc = _native_document(receipt)
        adapter = doc.get("adapter_id")
        if not isinstance(adapter, str) or not adapter.strip():
            raise ValueError(f"Missing adapter_id at {receipt}. {_BATCH_GUIDANCE}")
        if model_name is None or adapter == model_name:
            matches.append((receipt, doc))
    if not matches:
        return None
    if len(matches) != 1:
        names = ", ".join(str(path.parent.relative_to(task)) for path, _ in matches)
        raise ValueError(f"Multiple native batches for {task.name} ({names}). "
                         f"Choose an exact adapter_id with --model. {_BATCH_GUIDANCE}")
    receipt, doc = matches[0]
    batch = receipt.parent
    if doc.get("game_name", task.name) != task.name or doc.get("batch_id", batch.name) != batch.name:
        raise ValueError(f"Native task or batch identity mismatch at {receipt}. {_BATCH_GUIDANCE}")
    total, rounds = doc.get("total_rounds"), doc.get("completed_rounds")
    if (doc.get("status") != "completed" or type(total) is not int or total < 1
            or not isinstance(rounds, list) or len(rounds) != total
            or any(type(value) is not int or value != i for i, value in enumerate(rounds, 1))):
        raise ValueError(f"Incomplete native batch at {receipt}. {_BATCH_GUIDANCE}")
    for number in range(1, total + 1):
        entry = _native_checkpoint(batch, number)
    return doc["adapter_id"], entry


def discover_model_entries(runs_dir: Path, model_name: str | None = None) -> dict[str, str]:
    """Select each task's final game from native run receipts or historical HTML archives.

    Native exports use <task>/<adapter>/<batch>/run.json. Only the exact adapter_id
    is eligible, and a selected task must have one complete batch.
    Supports both flat (`<runs_dir>/<task_id>/.../index.html`) and grouped
    (`<runs_dir>/<group>/<model>/<task_id>/.../index.html` or
    `<runs_dir>/<model>/<task_id>/.../index.html`) directory layouts.
    """
    entries: dict[str, list[Path]] = {}
    native: dict[str, str] = {}
    task_pat = re.compile(r"^[TU]\d{3}$")
    if not runs_dir.is_dir():
        return {}

    def _rank(path: Path):
        return html_entry_rank(path.relative_to(runs_dir))

    def _collect_task(task: Path) -> None:
        tid = task.name
        # Do not interpret files from a game's own checkpoint tree as batch receipts.
        receipts = sorted(p for p in task.glob("*/*/run.json")
                          if p.parent.parent.name not in {"checkpoints", "rounds", "builds", "assets", "game", "final"}
                          and not re.fullmatch(r"(?:cp|round[-_]?)\d+", p.parent.parent.name, re.I))
        if receipts:
            target = _native_target(task, receipts, model_name)
            if target is None:
                return
            adapter, entry = target
            if any(previous != adapter for previous in native.values()):
                raise ValueError("Mixed native adapters. Choose an exact adapter_id with --model.")
            if tid in entries:
                raise ValueError(f"Multiple run locations for {tid}. {_BATCH_GUIDANCE}")
            native[tid] = adapter
            entries[tid] = [entry]
        else:
            htmls = game_html_files(task)
            if htmls:
                if tid in native:
                    raise ValueError(f"Multiple run locations for {tid}. {_BATCH_GUIDANCE}")
                entries.setdefault(tid, []).extend(htmls)

    def _collect_under(parent: Path) -> None:
        for child in sorted(parent.iterdir()):
            if child.is_dir() and task_pat.match(child.name):
                _collect_task(child)

    # 1. Flat layout: <runs_dir>/<task_id>/...
    _collect_under(runs_dir)

    # 2. Model-scoped layout: <runs_dir>/<model>/<task_id>/... (or <runs_dir>/<model>/<group>/<task_id>/...)
    if model_name and (runs_dir / model_name).is_dir():
        model_root = runs_dir / model_name
        _collect_under(model_root)
        for sub in sorted(model_root.iterdir()):
            if sub.is_dir() and not sub.name.startswith(".") and not task_pat.match(sub.name):
                _collect_under(sub)
        return {tid: str(max(cands, key=_rank)) for tid, cands in sorted(entries.items())}

    # 3. Grouped layout: <runs_dir>/<group>/<model>/<task_id>/... or <runs_dir>/<group>/<task_id>/...
    group_dirs = [
        gdir
        for gdir in sorted(runs_dir.iterdir())
        if gdir.is_dir() and not gdir.name.startswith(".") and not task_pat.match(gdir.name)
    ]
    if model_name:
        matched_group_model = [gdir / model_name for gdir in group_dirs if (gdir / model_name).is_dir()]
        for mdir in matched_group_model:
            _collect_under(mdir)
    else:
        for gdir in group_dirs:
            for sub in sorted(gdir.iterdir()):
                if sub.is_dir() and not sub.name.startswith("."):
                    if task_pat.match(sub.name):
                        _collect_task(sub)
                    else:
                        _collect_under(sub)

    return {tid: str(max(cands, key=_rank)) for tid, cands in sorted(entries.items())}


def verify_scenario_sources(task_dir: Path, expected: str) -> None:
    """Reject unbound or stale scenario packs, including interrupted reruns."""
    packs = list((task_dir / "scenarios").glob("*/evidence_pack.json"))
    if not packs:
        return
    summary = task_dir / "summary.json"
    if summary.is_file():
        sha = (json.loads(summary.read_bytes()).get("provenance") or {}).get("source_sha256")
        if not expected or sha != expected:
            raise ValueError(f"Stage 1 source mismatch at {summary}")
    for path in packs:
        pack = json.loads(path.read_bytes())
        if not expected or pack.get("source_sha256") != expected:
            raise ValueError(f"Unverified or stale scenario at {path}. Rebuild from the locked source.")


def verify_reused_source(
    root: Path, model: str, tid: str, entry: Path, *,
    judge_models: set[str] | None = None, judge_effort: str | None = None,
) -> None:
    """Reject any cached evidence produced from another round before resuming."""
    base = root / model
    route = base / "stage1_route_a_v5" / model / tid
    hybrid = base / "stage2_hybrid_v2" / model / tid
    from app.services.trajectory_evaluator import LOADED_EVALUATOR_SHA256
    safe_route = base / "stage1_route_a_v5" / safe_dir_name(model) / safe_dir_name(tid)
    expected = hashlib.sha256(entry.read_bytes()).hexdigest()
    files = list(hybrid.glob("*/result.json"))
    for task_dir in {route, safe_route}:
        verify_scenario_sources(task_dir, expected)
        files.extend([task_dir / "summary.json", *task_dir.glob("atoms/*/result.json")])
    for file in files:
        if not file.is_file():
            continue
        record = json.loads(file.read_bytes())
        prov = record.get("provenance") or {}
        if (prov.get("source_sha256") != expected or prov.get("evaluator_sha256") != LOADED_EVALUATOR_SHA256
                or (judge_models is not None and (not prov.get("judge_model")
                    or prov.get("judge_model") not in judge_models))
                or (judge_effort is not None and prov.get("judge_effort") != judge_effort)
                or record.get("model") != model or record.get("task_id") != tid
                or (file.name == "result.json" and (not record.get("atom_id")
                    or safe_dir_name(record["atom_id"]) != file.parent.name))):
            raise ValueError(f"Stale or unverified evidence at {file}; use a fresh output directory")


def inject_model_entries(
    items: list[dict[str, Any]],
    model_name: str,
    entries: dict[str, str],
) -> int:
    """Inject discovered entry HTML paths into atom items in memory for `model_name`."""
    injected = 0
    for it in items:
        tid = it.get("task_id")
        if tid and tid in entries:
            models_map = it.setdefault("models", {})
            if isinstance(models_map, dict):
                models_map[model_name] = entries[tid]
                injected += 1
    return injected


def is_valid_route_a_verdict(rec: dict[str, Any]) -> str:
    """Fail-closed validator for Route A v5.x and Hybrid v2 verdict records."""
    st = rec.get("status")
    if st not in {"PASS", "FAIL"}:
        return "UNKNOWN"
    slots = rec.get("slots") or []
    if (not isinstance(slots, list) or len(slots) not in {2, 3}
            or any(not isinstance(v, dict) or type(v.get("slot")) is not int for v in slots)
            or {v["slot"] for v in slots} != set(range(1, len(slots) + 1))):
        return "UNKNOWN"
    if any(v.get("unknown_reason") in {"invalid_judge_answer", "judge_error"} for v in slots):
        return "UNKNOWN"
    if st == "FAIL":
        # Allow two high votes with an inconclusive third slot, but not two
        # medium votes promoted by a single high or a positive counterexample.
        if len(slots) not in {2, 3} or any(
            v.get("status") == "PASS"
            or (v.get("precondition_verified") is False and v.get("evidence_complete") is not False)
            for v in slots
        ):
            return "UNKNOWN"
        high = sum(
            v.get("status") == "FAIL" and v.get("precondition_verified") is True
            and v.get("evidence_complete") is True
            and str(v.get("confidence") or "").lower().strip() == "high"
            and bool(str(v.get("reasoning") or "").strip()) for v in slots
        )
        return "FAIL" if high >= 2 else "UNKNOWN"
    # Use the same PASS blockers as _is_hard_pv_blocker in cartographer.py.
    has_blocker = any(
        s.get("status") == "FAIL"
        or (s.get("precondition_verified") is False and s.get("evidence_complete") is not False)
        for s in slots
    )
    if has_blocker:
        return "UNKNOWN"
    valid_pass = [
        s
        for s in slots
        if s.get("status") == "PASS"
        and s.get("evidence_complete") is True
        and s.get("precondition_verified") is True
        and str(s.get("confidence") or "").strip().lower() in {"high", "medium"}
        and bool(str(s.get("reasoning") or "").strip())
    ]
    if len(slots) == 2:
        return "PASS" if len(valid_pass) == 2 else "UNKNOWN"
    if len(slots) == 3:
        has_high = any(str(s.get("confidence") or "").strip().lower() == "high" for s in valid_pass)
        return "PASS" if (len(valid_pass) >= 2 and has_high) else "UNKNOWN"
    return "UNKNOWN"


def is_valid_legacy_verdict(rec: dict[str, Any]) -> str:
    """Strict fail-closed validator for Legacy visual_hybrid / pure_visual / state_geom_v2 records."""
    st = rec.get("status")
    if st not in {"PASS", "FAIL"}:
        return "UNKNOWN"
    if st == "FAIL":
        if rec.get("used_precondition_hook") is True:
            return "UNKNOWN"
        if str(rec.get("explorer_status") or "").strip().upper() in {"UNKNOWN", "FAIL"}:
            return "UNKNOWN"
    slots = rec.get("slots") or []
    if len(slots) == 3:
        sts = [s.get("status") for s in slots]
        if "PASS" in sts and "FAIL" in sts:
            return "UNKNOWN"
        if st == "FAIL" and sts.count("FAIL") < 3:
            return "UNKNOWN"
        if any(s.get("precondition_verified") is False for s in slots):
            return "UNKNOWN"
    elif len(slots) == 2:
        sts = [s.get("status") for s in slots]
        if sts != [st, st]:
            return "UNKNOWN"
        if any(s.get("precondition_verified") is False for s in slots):
            return "UNKNOWN"
    if st == "FAIL" and slots:
        fail_slots = [s for s in slots if s.get("status") == "FAIL"]
        if not fail_slots or any(str(s.get("confidence") or "").strip().lower() != "high" for s in fail_slots):
            return "UNKNOWN"
    return st


def load_decided_atoms_from_dirs(
    dirs: list[Path],
    model_name: str,
    *,
    legacy_mode: bool = False,
) -> set[tuple[str, str]]:
    """Return `(task_id, atom_id)` pairs already decisively PASS/FAIL in prior stage directories."""
    decided: set[tuple[str, str]] = set()
    validator = is_valid_legacy_verdict if legacy_mode else is_valid_route_a_verdict
    for root in dirs:
        for mdir in resolve_model_dirs(root, model_name):
            for rf in mdir.rglob("result.json"):
                if any(part.startswith("_archive") or part.endswith(".fp_audit_bak") for part in rf.parts):
                    continue
                try:
                    rec = json.loads(rf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                tid = rec.get("task_id")
                aid = rec.get("atom_id")
                if tid and aid and validator(rec) in {"PASS", "FAIL"}:
                    decided.add((str(tid), str(aid)))
    return decided
