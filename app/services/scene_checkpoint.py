"""Small checkpoint helpers shared without importing the scene harness."""
from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

from app.services.evaluation_copy import copy_evaluation_file


class ContinuationRefused(ValueError):
    """Continuing would mix evidence from incompatible attempts or inputs."""


def file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def write_json_atomic(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContinuationRefused(f"Missing or invalid scene checkpoint: {path}") from error


def _file_record(path):
    if path.is_symlink() or not path.is_file():
        raise ContinuationRefused(f"Missing or unsafe scene checkpoint file: {path}")
    return {"size": path.stat().st_size, "sha256": file_sha256(path)}


def _tree_records(root):
    if not root.is_dir() or root.is_symlink():
        raise ContinuationRefused(f"Missing frozen capture tree: {root}")
    paths = sorted(root.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ContinuationRefused(f"Frozen capture tree contains a symlink: {root}")
    return {path.relative_to(root).as_posix(): _file_record(path)
            for path in paths if path.is_file()}


def _verified_path(root, name, record):
    if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ContinuationRefused("Unsafe scene evidence path")
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or _file_record(path) != record:
        raise ContinuationRefused(f"Scene evidence changed: {name}")
    return path


def _write_new(path, value):
    if path.exists():
        raise ContinuationRefused(f"Scene checkpoint is immutable: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, value)


class SceneCheckpointStore:
    """Whole scenes; the caller owns its output lock and retry authorization.

    ``identity`` must recompute the caller's *verified* build/review provenance and
    runner configuration, including optional safe-subplan identities. This module
    additionally binds the actual full plan, frozen files, execution code/config,
    source and game. A receipt grants no candidate, provider, actor or epoch budget.
    An adaptive scene interrupted before its receipt is never continued: it restarts
    whole in a new run, which names the retained interrupted runs in run.json.
    Existing partial captures without this format are deliberately not imported.
    """

    def __init__(self, work: Path, *, identity):
        if not callable(identity):
            raise TypeError("identity must recompute verified capture provenance")
        self.work, self.identity = Path(work), identity
        self.manifest = self.work / "scene-capture-identity.json"

    def _current_identity(self):
        from app.config import browser_launch_args
        from app.services import scene_harness
        from app.services.browser_keys import canonical_browser_key

        provenance = self.identity()
        if not isinstance(provenance, dict) or not provenance:
            raise ContinuationRefused("Verified capture provenance is required")
        names = ["request.json", "plan.json", "review.json", "interventions.json",
                 "adapter-syntax.json"]
        optional = ["candidate-plan.json", "blocked-adapter.json", "review-request.json", "actor-binding.json"]
        frozen_plan = _read(self.work / "plan.json")
        # Keep the reviewed file intact. Historical plans can spell named native
        # keys differently from Action's canonical casing without changing input.
        if isinstance(frozen_plan, dict):
            for scenario in frozen_plan.get("scenarios", []):
                for action in scenario.get("actions", []):
                    if isinstance(action.get("key"), str):
                        action["key"] = canonical_browser_key(action["key"])
        if frozen_plan != self.plan.model_dump(mode="json"):
            raise ContinuationRefused("Full frozen plan differs from execution")
        app = Path(__file__).resolve().parent.parent
        code = ["services/scene_harness.py", "services/scene_checkpoint.py",
                "services/scene_source_acquisition.py",
                "services/frame_state_observer.py", "services/browser_keys.py",
                "services/action_timing.py", "services/input_timing.py", "config.py"]
        adaptive = {}
        if any(scene.acquisition_mode == "adaptive" for scene in self.plan.scenarios):
            from app.services.scene_adaptive import _model_settings

            code.extend(["services/scene_adaptive.py", "services/judge_provenance.py",
                         "services/local_judge_record.py", "services/judge_request_parameters.py",
                         "services/deepseek_judge.py"])
            adaptive["adaptive_models"] = {
                scene.id: _model_settings(scene.adaptive_policy.harness_id)
                for scene in self.plan.scenarios if scene.acquisition_mode == "adaptive"}
        return {
            "schema": "arena-scene-capture-identity/v1",
            "provenance": provenance,
            "inputs": {name: _file_record(self.work / name) for name in names},
            "optional_inputs": {name: _file_record(self.work / name)
                                if (self.work / name).exists() else None for name in optional},
            "plan": self.plan.model_dump(mode="json"),
            "source": _tree_records(self.work / "source"),
            "game": _tree_records(self.root),
            "capture": {"entry": self.entry, "record_video": self.record_video,
                        "viewport": {"width": 1280, "height": 720},
                        "browser_launch_args": browser_launch_args(),
                        "frame_observer_sha256": scene_harness.FRAME_STATE_SOURCE_SHA256,
                        "code": {name: _file_record(app / name) for name in code}, **adaptive},
        }

    def _verify_identity(self):
        current = self._current_identity()
        if current != _read(self.manifest) or _json_hash(current) != self.identity_sha256:
            raise ContinuationRefused("Frozen scene capture identity changed")

    def prepare(self, root, entry, plan, record_video):
        """Verify prior commits and return pending scenes in the full plan's order."""
        if any(scene.acquisition_mode not in {"fixed", "source", "adaptive"} for scene in plan.scenarios):
            raise ContinuationRefused("Unsupported scene checkpoint acquisition mode")
        ids = [scene.id.casefold() for scene in plan.scenarios]
        if len(set(ids)) != len(ids):
            raise ContinuationRefused("Scene checkpoint IDs must be unique ignoring case")
        self.root, self.entry, self.plan = Path(root), entry, plan
        self.record_video = record_video
        if self.root.resolve() != (self.work / "game").resolve():
            raise ContinuationRefused("Scene checkpoints require the candidate's frozen game")
        current = self._current_identity()
        if self.manifest.exists():
            if _read(self.manifest) != current:
                raise ContinuationRefused("Frozen scene capture identity changed")
        else:
            if any((self.work / name).exists() for name in
                   ("runtime.json", "screenshots", "videos", "acquisition",
                    "capture-runs", "scene-assembly.json")):
                raise ContinuationRefused("Partial capture has no scene completion identity")
            _write_new(self.manifest, current)
        self.identity_sha256 = _json_hash(current)
        self.completed = self._load_completed()
        pending = [scene for scene in plan.scenarios if scene.id not in self.completed]
        adaptive_pending = {scene.id for scene in pending if scene.acquisition_mode == "adaptive"}
        self.restarts = {}
        if adaptive_pending:
            for run in sorted((self.work / "capture-runs").glob("*")):
                rows = _read(run / "runtime.json") if (run / "runtime.json").exists() else []
                if not isinstance(rows, list):
                    raise ContinuationRefused("Invalid interrupted scene runtime")
                started = {row.get("id") for row in rows if isinstance(row, dict) and "acquisition" in row}
                for scene_id in sorted(adaptive_pending):
                    actor = run / "acquisition" / scene_id
                    if scene_id in started or actor.exists():
                        # A live browser session cannot be continued. The scene
                        # restarts whole; the interrupted run keeps its paid
                        # decisions and is named in the new run's identity.
                        self.restarts.setdefault(scene_id, []).append({
                            "run_id": run.name, "run_sha256": file_sha256(run / "run.json"),
                            "acquisition": _tree_records(actor) if actor.exists() else {}})
        return pending

    def new_run(self, scenarios):
        """Allocate a new clock domain; never reuse a failed run directory."""
        self._verify_identity()
        self.run_id = uuid.uuid4().hex
        self.run_work = self.work / "capture-runs" / self.run_id
        self.run_work.mkdir(parents=True, exist_ok=False)
        restarts = {scene.id: self.restarts[scene.id] for scene in scenarios if scene.id in self.restarts}
        _write_new(self.run_work / "run.json", {
            "schema": "arena-scene-capture-run/v1", "run_id": self.run_id,
            "identity_sha256": self.identity_sha256,
            "scenario_ids": [scene.id for scene in scenarios],
            "clock": "monotonic_ms since this execute_plan invocation; separate runs are not continuous",
            **({"restarted_adaptive_scenes": restarts,
                "restart_scope": ("Interrupted adaptive scenes restart whole with a new browser session "
                                  "and actor allowance; no interrupted evidence is reused or judged.")}
               if restarts else {}),
        })
        if any(scene.acquisition_mode == "adaptive" for scene in scenarios):
            copy_evaluation_file(self.work / "request.json", self.run_work / "request.json")
            _verified_path(self.run_work, "request.json", _file_record(self.work / "request.json"))
        return self.run_work

    def _scene_evidence(self, scenario, row, work):
        from app.services.scene_harness import validate_captured_scene

        evidence = validate_captured_scene(scenario, row, work, self.record_video)
        if scenario.acquisition_mode != "source":
            evidence.add((work / "asset-serving.json").resolve())
            if scenario.frame_state_paths:
                evidence.add((work / "frame-state-observer.js").resolve())
        if scenario.acquisition_mode == "adaptive":
            evidence.add(_verified_path(work, "request.json",
                                       _file_record(self.work / "request.json")).resolve())
            actor = work / "acquisition" / scenario.id
            evidence.update((actor / name).resolve() for name in _tree_records(actor))
        return evidence

    def commit(self, scenario, row):
        """Commit a source row, or a native scene after context/video finalization."""
        self._verify_identity()
        if scenario.id in self.completed:
            raise ContinuationRefused(f"Scene already committed: {scenario.id}")
        if row.get("cleanup_errors") or "plugin_preparation" in row:
            raise ContinuationRefused("Scene cleanup/plugin evidence cannot be committed")
        evidence = self._scene_evidence(scenario, row, self.run_work)
        if row.get("events") and row.get("console_error_collection", {}).get("completed") is not True:
            raise ContinuationRefused("Scene console collection did not complete")
        files = {path.relative_to(self.run_work.resolve()).as_posix(): _file_record(path)
                 for path in sorted(evidence)}
        row_name = f"rows/{scenario.id}.json"
        _write_new(self.run_work / row_name, row)
        receipt = {
            "schema": "arena-scene-completed/v1", "scenario_id": scenario.id,
            "run_id": self.run_id, "identity_sha256": self.identity_sha256,
            "run_sha256": file_sha256(self.run_work / "run.json"),
            "row": {"path": row_name, **_file_record(self.run_work / row_name)},
            "evidence": files,
        }
        # Recheck after hashing and write the completion marker last.
        self._verify_identity()
        receipt_path = self.run_work / "completed" / f"{scenario.id}.json"
        _write_new(receipt_path, receipt)
        self.completed[scenario.id] = (self.run_work, receipt_path, receipt, row)

    def _load_completed(self):
        result, scenarios = {}, {scene.id: scene for scene in self.plan.scenarios}
        for path in sorted((self.work / "capture-runs").glob("*/completed/*.json")):
            run = path.parent.parent
            receipt, metadata = _read(path), _read(run / "run.json")
            scene_id = receipt.get("scenario_id")
            if (receipt.get("schema") != "arena-scene-completed/v1"
                    or scene_id not in scenarios or scene_id in result
                    or path.name != f"{scene_id}.json"
                    or receipt.get("identity_sha256") != self.identity_sha256
                    or receipt.get("run_id") != run.name
                    or metadata.get("schema") != "arena-scene-capture-run/v1"
                    or metadata.get("run_id") != run.name
                    or metadata.get("identity_sha256") != self.identity_sha256
                    or scene_id not in metadata.get("scenario_ids", [])
                    or receipt.get("run_sha256") != file_sha256(run / "run.json")):
                raise ContinuationRefused("Invalid, duplicate or incompatible scene receipt")
            record = receipt.get("row", {})
            if record.get("path") != f"rows/{scene_id}.json":
                raise ContinuationRefused("Scene row reference changed")
            row_path = _verified_path(run, record["path"],
                                      {key: record.get(key) for key in ("size", "sha256")})
            row = _read(row_path)
            expected = self._scene_evidence(scenarios[scene_id], row, run)
            files = receipt.get("evidence")
            if (not isinstance(files, dict)
                    or set(files) != {p.relative_to(run.resolve()).as_posix() for p in expected}
                    or row.get("cleanup_errors") or "plugin_preparation" in row):
                raise ContinuationRefused("Scene evidence references changed")
            for name, file_record in files.items():
                _verified_path(run, name, file_record)
            result[scene_id] = (run, path, receipt, row)
        return result

    def assemble(self):
        """Publish exact complete rows/evidence, then retain their run clock provenance."""
        from app.services.scene_harness import validate_captured_runtime

        self._verify_identity()
        completed = self._load_completed()
        if set(completed) != {scene.id for scene in self.plan.scenarios}:
            raise ContinuationRefused("Full plan is not complete; partial judging is forbidden")
        runtime, origins, selected = [], [], {}
        for scene in self.plan.scenarios:
            run, receipt_path, receipt, row = completed[scene.id]
            runtime.append(row)
            origins.append({"scenario_id": scene.id, "run_id": run.name,
                            "receipt": receipt_path.relative_to(self.work).as_posix(),
                            "receipt_sha256": file_sha256(receipt_path),
                            "row_sha256": receipt["row"]["sha256"]})
            for name, record in receipt["evidence"].items():
                if name in selected and selected[name] != record:
                    raise ContinuationRefused(f"Conflicting scene evidence: {name}")
                selected[name] = record
                source = _verified_path(run, name, record)
                target = self.work / name
                if target.exists():
                    _verified_path(self.work, name, record)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(target.name + ".tmp")
                    copy_evaluation_file(source, temporary)
                    temporary.replace(target)
                    _verified_path(self.work, name, record)
        if any(scene.acquisition_mode == "adaptive" for scene in self.plan.scenarios):
            actual = {f"acquisition/{name}": record
                      for name, record in _tree_records(self.work / "acquisition").items()}
            if actual != {name: record for name, record in selected.items()
                          if name.startswith("acquisition/")}:
                raise ContinuationRefused("Assembled adaptive evidence differs from scene receipts")
        runtime_path = self.work / "runtime.json"
        if runtime_path.exists():
            if _read(runtime_path) != runtime:
                raise ContinuationRefused("Assembled runtime changed")
        else:
            _write_new(runtime_path, runtime)
        validate_captured_runtime(self.plan, runtime, self.work, self.record_video)
        self._verify_identity()
        assembly = {
            "schema": "arena-scene-assembly/v1", "identity_sha256": self.identity_sha256,
            "scenes": origins, "evidence": selected, "runtime": _file_record(runtime_path),
            "clock": "Original timestamps are unchanged; different run_id values have separate monotonic origins",
        }
        assembly_path = self.work / "scene-assembly.json"
        if assembly_path.exists():
            if _read(assembly_path) != assembly:
                raise ContinuationRefused("Scene assembly provenance changed")
        else:
            _write_new(assembly_path, assembly)
        return runtime
