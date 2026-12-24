"""Read completed model receipts, verify checkpoint manifests and enumerate game files."""
import hashlib
import json
from pathlib import Path
import re

from app.services.archive_package_v3 import verify_checkpoint
from app.services.folder_eval import scan_folder, web_files
from app.services.judge_provenance import object_sha256


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relative_file(root, name):
    p = Path(name)
    target = root / p
    if (p.is_absolute() or ".." in p.parts or not target.is_file()
            or not target.resolve().is_relative_to(root.resolve())):
        raise ValueError(f"Missing or unsafe input: {name}")
    return target


def _extract_model_from_adapter(harness, adapter):
    models = {adapter[key] for key in ("selected_model_id", "acp_model_id") if adapter.get(key)}
    if len(models) == 1:
        return next(iter(models))
    gen_model = (harness.get("generation_parameters") or {}).get("model")
    if isinstance(gen_model, str) and gen_model.strip():
        return gen_model.strip()
    argv = adapter.get("argv") or []
    for idx, tok in enumerate(argv):
        if tok in ("-m", "--model") and idx + 1 < len(argv) and isinstance(argv[idx + 1], str):
            return argv[idx + 1]
    return harness.get("adapter_id")


def _trimmed_authoring_package_binding(root, explicit_build_dir=None):
    """Bind a trimmed final-round-only arena-authoring-task-package.

    Trimmed archives omit `.arena-task-package.json`, `runtime/`, and earlier rounds'
    `cp1..cp(N-1)/game/` directories while keeping `package.json`, `task.json`, `manifest.json`,
    `builds/<build>/build.json`, `cpN/checkpoint.json`, and `cpN/game/`.
    Integrity of all manifest-listed files under `cpN/game/` is still strictly verified.
    """
    from arena_authoring.services import authoring_packages as packages

    header = root / "package.json"
    if not header.is_file():
        return None
    package = packages._read_json(root, "package.json")
    if package.get("format") != packages.FORMAT_NAME:
        return None
    if not (root / "task.json").is_file() or not (root / packages.MANIFEST_NAME).is_file():
        return None
    if any((p / name).exists() for p in (root, explicit_build_dir or root)
           for name in ("run.json", "批次结果.json")) or (root / "build.json").exists():
        raise ValueError("Ambiguous authoring package metadata")

    task = packages._read_json(root, "task.json")
    builds = {}
    numbers = set()
    for ref in package.get("builds") or []:
        path = ref["path"]
        number = ref["number"]
        if (type(number) is not int or number < 1 or number in numbers
                or not packages._safe_relative(path) or "\\" in path or path in builds
                or len(Path(path).parts) != 2 or Path(path).parts[0] != "builds"):
            raise ValueError("Invalid or duplicate authoring build path")
        builds[path] = ref
        numbers.add(number)
    if not builds:
        raise ValueError("Authoring package lists no builds")
    if explicit_build_dir is not None:
        path = explicit_build_dir.relative_to(root).as_posix()
        if path not in builds:
            raise ValueError("Selected build is not listed in the authoring package")
    elif len(builds) != 1:
        raise ValueError("Authoring package must contain exactly one build, or pass an explicit builds/<build> directory")
    else:
        path = next(iter(builds))

    build_file = f"{path}/build.json"
    if any((root / path / name).exists() for name in ("run.json", "批次结果.json", "task.json")):
        raise ValueError("Ambiguous authoring build metadata")
    doc = packages._read_json(root, build_file)
    ref = builds[path]
    snapshot = doc.get("task_snapshot") or {}
    execution = doc.get("execution") or {}
    harness = doc.get("harness") or {}
    count = int(ref.get("rounds") or snapshot.get("round_count") or len(doc.get("checkpoints") or []))
    if count < 1 or execution.get("status") not in {"succeeded", "completed"}:
        raise ValueError("Incomplete or failed authoring build")
    if not harness.get("adapter_id"):
        raise ValueError("Missing authoring harness identity")
    adapter = harness.get("adapter_snapshot") or {}

    prompts = None
    snap_rounds = snapshot.get("rounds")
    if isinstance(snap_rounds, list) and len(snap_rounds) == count and all(
        isinstance(r.get("prompt"), str) and r["prompt"].strip() for r in snap_rounds
    ):
        prompts = [r["prompt"] for r in snap_rounds]
    elif (root / "rounds.json").is_file() or package.get("rounds") or package.get("rounds_and_scoring"):
        ras = packages.read_package_rounds(root, package)
        ras_rounds = ras.get("rounds")
        if isinstance(ras_rounds, list) and len(ras_rounds) == count and all(
            isinstance(r.get("prompt"), str) and r["prompt"].strip() for r in ras_rounds
        ):
            prompts = [r["prompt"] for r in ras_rounds]

    manifest = packages._read_json(root, packages.MANIFEST_NAME)
    manifest_files = {row["path"]: row for row in manifest.get("files") or []}
    if len(manifest_files) != len(manifest.get("files") or []):
        raise ValueError("Duplicate authoring manifest path")

    build_dir = root / path
    build_parts = Path(path).parts
    final_cp = count
    cp_dir = build_dir / "checkpoints" / f"cp{final_cp}"
    if not cp_dir.is_dir() or cp_dir.is_symlink():
        raise ValueError(f"Missing final checkpoint directory: cp{final_cp}")
    cp_json_rel = f"{path}/checkpoints/cp{final_cp}/checkpoint.json"
    # Verify manifest hashes for task.json / build.json / checkpoint.json when listed in manifest.
    for meta_rel in (
        "task.json",
        f"{path}/build.json",
        cp_json_rel,
    ):
        if meta_rel in manifest_files:
            meta_file = root / meta_rel
            if meta_file.is_symlink() or not meta_file.is_file():
                raise ValueError(f"Trimmed authoring package metadata missing or symlink: {meta_rel}")
            if sha(meta_file) != manifest_files[meta_rel]["sha256"]:
                raise ValueError(f"Trimmed authoring package metadata hash mismatch: {meta_rel}")
    checkpoint = packages._read_json(root, cp_json_rel)
    if checkpoint.get("publish_state") != "ready" or checkpoint.get("round_position") != final_cp:
        raise ValueError(f"Final authoring checkpoint is not ready: cp{final_cp}")

    game_dir = cp_dir / "game"
    if not game_dir.is_dir() or game_dir.is_symlink():
        raise ValueError(f"Missing final checkpoint game directory: cp{final_cp}/game")

    expected_final_hashes = {}
    omitted_non_servable = []
    for name, row in manifest_files.items():
        parts = Path(name).parts
        if (len(parts) > 5 and parts[:2] == build_parts and parts[2] == "checkpoints"
                and parts[3] == f"cp{final_cp}" and parts[4] == "game"):
            rel_parts = parts[5:]
            rel_in_game = Path(*rel_parts).as_posix()
            disk_file = game_dir
            for seg in rel_parts:
                disk_file = disk_file / seg
                if disk_file.is_symlink():
                    # Never silently skip a manifest-listed game file or intermediate dir replaced by a symlink.
                    raise ValueError(f"Trimmed authoring package final game file must not be a symlink: {name}")
            if not disk_file.is_file():
                # Trimmed exports may omit hidden/tool cache paths (e.g. .arena/, .git/, node_modules/)
                # that web_files() never serves anyway.
                if any(p.startswith(".") or p == "node_modules" for p in rel_parts):
                    omitted_non_servable.append(rel_in_game)
                    continue
                raise ValueError(f"Trimmed authoring package missing final game file: {name}")
            if sha(disk_file) != row["sha256"]:
                raise ValueError(f"Trimmed authoring package final game hash mismatch: {name}")
            expected_final_hashes[rel_in_game] = row["sha256"]

    actual_files = web_files(game_dir)
    actual_hashes = {f.relative_to(game_dir).as_posix(): sha(f) for f in actual_files}
    unlisted = sorted(set(actual_hashes) - set(expected_final_hashes))
    if unlisted:
        raise ValueError(f"Trimmed authoring package contains unlisted final game files: {unlisted[:5]}")
    entry = checkpoint.get("entry_path")
    if not entry or entry not in actual_hashes:
        raise ValueError(f"Final authoring checkpoint entry cannot be served: cp{final_cp}/{entry}")

    missing_prior = [
        cp for cp in range(1, final_cp)
        if not (build_dir / "checkpoints" / f"cp{cp}" / "game").is_dir()
    ]

    entries = {final_cp: (entry, actual_hashes)}
    receipt = {
        "kind": "authoring_package_build_final_only",
        "final_checkpoint_only_submission": True,
        "missing_prior_checkpoints": missing_prior,
        "game_name": snapshot.get("title") or task.get("title"),
        "run_id": doc.get("source_lane_id") or package.get("package_id"),
        "lane_set_id": doc.get("source_lane_set_id"),
        "adapter_id": harness["adapter_id"],
        "adapter_version": harness.get("adapter_version"),
        "model": _extract_model_from_adapter(harness, adapter),
        "model_provider": adapter.get("selected_model_provider"),
        "thought_level": adapter.get("acp_thought_level"),
        "build_path": path,
        "package_id": package.get("package_id"),
        "package_manifest_sha256": sha(root / packages.MANIFEST_NAME),
        "metadata_sha256": sha(root / build_file),
        "task_sha256": sha(root / "task.json"),
        "final_checkpoint": final_cp,
        "final_checkpoint_manifest_sha256": checkpoint.get("source_manifest_sha256"),
        "unlisted_final_game_files": unlisted,
    }
    if prompts is not None:
        receipt["frozen_prompt_text_hash_kind"] = "arena_authoring_frozen_task_text_utf8_sha256"
        receipt["frozen_prompt_text_hashes"] = [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in prompts]
    else:
        receipt["prompt_verification"] = "trimmed_submission_without_frozen_prompts"
    return receipt, build_dir, entries, prompts


def _authoring_package_binding(result, *, final_round_only=False):
    try:
        return _read_authoring_package_binding(result, final_round_only=final_round_only)
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError(f"Malformed build or package metadata: {result}") from error


def _read_authoring_package_binding(result, *, final_round_only=False):
    from arena_authoring.services import authoring_checkpoints as checkpoints
    from arena_authoring.services import authoring_exports, authoring_packages as packages

    explicit = result.parent.name == "builds" and not (result / "package.json").is_file()
    root = result.parent.parent if explicit else result
    header = root / "package.json"
    try:
        package = packages._read_json(root, "package.json") if header.is_file() else {}
    except packages.AuthoringPackageError:
        if (root / packages.MARKER_NAME).exists():
            raise
        package = {}  # An unrelated game package.json is not a runner receipt.
    if package.get("format") != packages.FORMAT_NAME and not (root / packages.MARKER_NAME).exists():
        if (result / "build.json").is_file():
            doc = read(relative_file(result, "build.json"))
            if "source_lane_id" in doc or isinstance(doc.get("harness"), dict):
                raise ValueError("Authoring build requires its original package root and manifest")
        return None
    if result.is_symlink():
        raise ValueError(f"Linked authoring input: {result}")
    try:
        verified = packages._verify_package_folder(root)
    except (packages.AuthoringPackageError, ValueError, KeyError):
        if final_round_only:
            return _trimmed_authoring_package_binding(root, result if explicit else None)
        raise
    version = package.get("version")
    if (type(version) is not int or version not in packages.SUPPORTED_VERSIONS
            or (package.get("format"), package.get("package_id"), package.get("task")) != (
                packages.FORMAT_NAME, verified["package_id"], "task.json")):
        raise ValueError("Conflicting authoring package header")
    if any((p / name).exists() for p in (root, result)
           for name in ("run.json", "批次结果.json")) or (root / "build.json").exists():
        raise ValueError("Ambiguous authoring package metadata")
    task = packages._read_json(root, "task.json")
    builds = {}
    numbers = set()
    for ref in package["builds"]:
        path = ref["path"]
        number = ref["number"]
        if (type(number) is not int or number < 1 or number in numbers
                or not packages._safe_relative(path) or "\\" in path or path in builds
                or len(Path(path).parts) != 2 or Path(path).parts[0] != "builds"):
            raise ValueError("Invalid or duplicate authoring build path")
        builds[path] = ref
        numbers.add(number)
    if set(builds) != {p.parent.relative_to(root).as_posix() for p in (root / "builds").glob("*/build.json")}:
        raise ValueError("Authoring package build inventory conflicts with its header")
    if not explicit and len(builds) != 1:
        raise ValueError("Authoring package must contain exactly one build, or pass an explicit builds/<build> directory")
    path = result.relative_to(root).as_posix() if explicit else next(iter(builds))
    if path not in builds:
        raise ValueError("Selected build is not listed in the authoring package")
    build_file = f"{path}/build.json"
    if any((root / path / name).exists() for name in ("run.json", "批次结果.json", "task.json")):
        raise ValueError("Ambiguous authoring build metadata")
    doc = packages._read_json(root, build_file)
    ref, snapshot, execution, harness = builds[path], doc["task_snapshot"], doc["execution"], doc["harness"]
    rounds = snapshot["rounds"]
    count = len(rounds)
    positions = list(range(1, count + 1))
    if (not positions or execution["status"] != "succeeded" or execution["next_round_position"] != count + 1
            or ref["rounds"] != count or ref["checkpoints"] != count
            or snapshot["id"] != task["source_draft_id"] or not snapshot["id"]
            or not snapshot["title"] or snapshot["revision"] != doc["draft_revision"]
            or snapshot["round_count"] != count or not doc["source_lane_id"] or not doc["source_lane_set_id"]):
        raise ValueError("Incomplete or conflicting authoring build identity")
    adapter = harness["adapter_snapshot"]
    if (not harness["adapter_id"] or not harness["adapter_version"]
            or (harness["adapter_id"], harness["adapter_version"]) != (ref["adapter_id"], ref["adapter_version"])
            or adapter["id"] != harness["adapter_id"]
            or (adapter.get("probe") or {}).get("version", harness["adapter_version"]) != harness["adapter_version"]):
        raise ValueError("Conflicting authoring harness identity")
    models = {adapter[key] for key in ("selected_model_id", "acp_model_id") if adapter.get(key)}
    if len(models) > 1:
        raise ValueError("Conflicting authoring model identity")
    prompts = [row["prompt"] for row in rounds]
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("Missing authoring frozen prompt")
    manifest = packages._read_json(root, packages.MANIFEST_NAME)
    manifest_files = {row["path"]: row for row in manifest["files"]}
    if len(manifest_files) != len(manifest["files"]):
        raise ValueError("Duplicate authoring manifest path")
    if sha(root / packages.MANIFEST_NAME) != verified["manifest_sha256"]:
        raise ValueError("Authoring package manifest changed during verification")
    build_dir = root / path
    expected_games = {}
    build_parts = Path(path).parts
    for name, row in manifest_files.items():
        parts = Path(name).parts
        if len(parts) > 5 and parts[:2] == build_parts and parts[2] == "checkpoints" and parts[4] == "game":
            expected_games.setdefault(parts[3], []).append({**row, "path": Path(*parts[5:]).as_posix()})
    attempts = {row["id"]: row for row in doc["attempts"]}
    if len(attempts) != len(doc["attempts"]):
        raise ValueError("Duplicate authoring attempt identity")
    if [item["round_position"] for item in doc["checkpoints"]] != positions:
        raise ValueError("Authoring build must cover each round exactly once")
    entries, execution_hashes, checkpoint_ids = {}, [], set()
    predecessor = None
    for cp, item in zip(positions, doc["checkpoints"], strict=True):
        prefix = f"{path}/checkpoints/cp{cp}"
        if item["path"] != f"{prefix}/checkpoint.json":
            raise ValueError("Conflicting authoring checkpoint path")
        checkpoint = packages._read_json(root, item["path"])
        checkpoint_id = checkpoint["source_checkpoint_id"]
        attempt = attempts[checkpoint["source_attempt_id"]]
        prompt_hash = checkpoint["prompt_sha256"]
        if (not checkpoint_id or checkpoint_id in checkpoint_ids or checkpoint["publish_state"] != "ready"
                or attempt["status"] != "succeeded" or checkpoint["round_position"] != cp
                or attempt["round_position"] != cp or not re.fullmatch(r"[0-9a-f]{64}", prompt_hash)
                or attempt["prompt_sha256"] != prompt_hash
                or checkpoint["source_predecessor_checkpoint_id"] != predecessor
                or attempt["predecessor_checkpoint_id"] != predecessor
                or any(attempt[key] != harness[key] for key in (
                    "adapter_id", "adapter_version", "generation_parameters", "environment_policy_id"))):
            raise ValueError(f"Conflicting authoring checkpoint or attempt: cp{cp}")
        files = list(expected_games.get(f"cp{cp}", []))
        game_hashes = {row["path"]: row["sha256"] for row in files}
        for excluded in checkpoint["excluded"]:
            name = excluded["path"]
            if not packages._safe_relative(name) or name in game_hashes or (
                    excluded["reason"] != authoring_exports._excluded_reason(name) or not excluded["reason"]):
                raise ValueError(f"Invalid authoring checkpoint exclusion: cp{cp}")
            files.append({key: excluded[key] for key in ("path", "size", "sha256")})
        files.sort(key=lambda row: row["path"])
        paths = {row["path"] for row in files}
        entry = checkpoint["entry_path"]
        # The export splits the original file inventory into game/ and exclusions.
        source_manifest = {"version": checkpoints.MANIFEST_VERSION, "checkpoint_id": checkpoint_id,
                           "attempt_id": attempt["id"], "lane_id": doc["source_lane_id"], "round_position": cp,
                           "predecessor_checkpoint_id": predecessor, "prompt_sha256": prompt_hash,
                           "entry_path": entry, "files": files}
        if (entry not in game_hashes or entry != checkpoints._resolve_entry_path(paths, cp)
                or len(paths) != len(files) or len(files) != checkpoint["file_count"]
                or checkpoints._artifact_sha256(files) != checkpoint["source_artifact_sha256"]
                or object_sha256(source_manifest) != checkpoint["source_manifest_sha256"]):
            raise ValueError(f"Authoring game differs from its source checkpoint: cp{cp}")
        entries[cp] = (entry, game_hashes)
        execution_hashes.append(prompt_hash)
        checkpoint_ids.add(checkpoint_id)
        predecessor = checkpoint_id
    receipt = {"kind": "authoring_package_build", "game_name": snapshot["title"], "run_id": doc["source_lane_id"],
               "lane_set_id": doc["source_lane_set_id"], "adapter_id": harness["adapter_id"],
               "adapter_version": harness["adapter_version"], "model": next(iter(models), None),
               "model_provider": adapter.get("selected_model_provider"),
               "thought_level": adapter.get("acp_thought_level"), "build_path": path,
               "package_id": verified["package_id"], "package_manifest_sha256": verified["manifest_sha256"],
               "metadata_sha256": manifest_files[build_file]["sha256"],
               "task_sha256": manifest_files["task.json"]["sha256"],
               "execution_prompt_hashes": execution_hashes,
               "execution_prompt_hash_kind": "arena_authoring_base_prompt_utf8_sha256",
               "frozen_prompt_text_hash_kind": "arena_authoring_frozen_task_text_utf8_sha256",
               "frozen_prompt_text_hashes": [hashlib.sha256(prompt.encode("utf-8")).hexdigest() for prompt in prompts]}
    return receipt, build_dir, entries, prompts


def model_binding(result, *, final_round_only=False):
    authoring = _authoring_package_binding(result, final_round_only=final_round_only)
    if authoring:
        return authoring[0]
    # Only structured runner receipts supply model identity. A directory name never does.
    files = [p for p in (result / "run.json", result / "批次结果.json", result / "build.json") if p.is_file()]
    if len(files) > 1:
        raise ValueError("Ambiguous run metadata")
    if not files:
        return {"kind": "unattributed_snapshot"}
    file = relative_file(result, files[0].name)
    doc = read(file)
    if file.name == "build.json":
        task = read(relative_file(result, "task.json"))
        if doc.get("status") != "complete" or not doc.get("harness") or not doc.get("build_id"):
            raise ValueError("Incomplete archive build receipt")
        if not doc["rounds"] or any(r.get("status") != "complete" for r in doc["rounds"]):
            raise ValueError("Incomplete archive round receipt")
        return {"kind": "archive_build", "game_name": task["task"], "run_id": doc["build_id"],
                "adapter_id": doc["harness"], "metadata_sha256": sha(file),
                "task_sha256": sha(result / "task.json"),
                "checkpoint_hashes": [r["checkpoint"]["manifest_sha256"] for r in doc["rounds"]],
                "prompt_hashes": [p["sha256"] for p in task["prompts"]]}
    if doc.get("status") != "completed" or not doc.get("run_id") or not doc.get("adapter_id"):
        raise ValueError("Incomplete authoring run receipt; supply one completed target directory")
    harness = doc.get("harness_run") or {}
    return {"kind": "authoring_target", "game_name": doc["game_name"], "run_id": doc["run_id"],
            "target_id": doc.get("target_id"), "adapter_id": doc["adapter_id"],
            "model": harness.get("model") or harness.get("acp_model_id"),
            "thought_level": harness.get("acp_thought_level"), "metadata_sha256": sha(file),
            "total_rounds": doc["total_rounds"], "completed_rounds": doc["completed_rounds"],
            "prompt_verification": "authoring_receipt_has_no_per_round_prompt_hashes"}


def game_files(result, n, archive_hashes=None, *, authoring=None, final_round_only=False):
    authoring = authoring or _authoring_package_binding(result, final_round_only=final_round_only)
    trimmed_authoring = False
    if authoring:
        receipt_a, result, authoring_entries, _ = authoring
        trimmed_authoring = bool(receipt_a.get("final_checkpoint_only_submission"))
        if archive_hashes is not None:
            raise ValueError("Authoring build cannot be combined with archive checkpoint hashes")
        if trimmed_authoring:
            if not final_round_only or set(authoring_entries) != {n}:
                raise ValueError("Trimmed authoring build requires --final-round-only and must contain the final round")
        elif len(authoring_entries) != n:
            raise ValueError("Authoring build does not cover the requested rounds")
    else:
        authoring_entries = {}
    containers = [p for p in (result / "checkpoints", result / "rounds", result / "每轮快照") if p.is_dir()]
    if not containers and final_round_only and not authoring_entries and archive_hashes is None:
        # Allow a bare final-round game directory (no cp1..cpN-1 checkpoints required).
        if result.is_symlink():
            raise ValueError(f"Linked game root: {result}")
        files = web_files(result)
        if (result / "index.html") in files:
            entry = "index.html"
        else:
            entries = scan_folder(str(result))["entries"]
            if len(entries) != 1:
                raise ValueError(f"{result}: cannot select a unique game entry: {entries}")
            entry = entries[0]
        prefix = Path(f"cp{n:02d}")
        mapping = {prefix / f.relative_to(result): f for f in files}
        yield n, (prefix / entry).as_posix(), mapping
        return
    if len(containers) != 1:
        raise ValueError("Expected exactly one checkpoints/, rounds/ or 每轮快照/ directory in the result")
    container, = containers
    if container.is_symlink():
        raise ValueError(f"Linked checkpoint container: {container}")
    rounds = {}
    for p in container.iterdir():
        match = re.fullmatch(r"(?:cp|round-?)(\d+)", p.name, re.I)
        if match:
            cp = int(match[1])
            if cp in rounds or p.is_symlink() or not p.is_dir():
                raise ValueError(f"Ambiguous or invalid checkpoint: {p}")
            rounds[cp] = p
    if final_round_only:
        if n not in rounds:
            raise ValueError(f"Expected final checkpoint cp{n}; found {sorted(rounds)}.")
        # Keep all 1..n rounds when every prior round also has game files; otherwise yield only cp{n}.
        if trimmed_authoring:
            selected_cps = [n]
        elif set(rounds) == set(range(1, n + 1)) and all(
            ((rounds[cp] / "game").is_dir() or bool(scan_folder(str(rounds[cp]))["entries"]))
            for cp in range(1, n)
        ):
            selected_cps = list(range(1, n + 1))
        else:
            selected_cps = [n]
    else:
        if set(rounds) != set(range(1, n + 1)):
            raise ValueError(f"Expected checkpoints 1..{n}; found {sorted(rounds)}. Never substitute final/.")
        selected_cps = list(range(1, n + 1))
    for cp in selected_cps:
        p = rounds[cp]
        game = p / "game" if (p / "game").is_dir() else p
        if game.is_symlink():
            raise ValueError(f"Linked game root: {game}")
        prefix = Path(f"cp{cp:02d}")
        # Legacy archive HTML uses ../../assets/ as well as /assets/. Retain both URLs.
        layout = p.relative_to(result) if container.name == "rounds" and game == p else Path()
        files = web_files(game)
        if archive_hashes is not None:
            verified = verify_checkpoint(game)
            if len(archive_hashes) != n or verified["manifest_sha256"] != archive_hashes[cp - 1]:
                raise ValueError(f"{game}: checkpoint differs from the accepted archive receipt")
            entry = verified["entry_path"]
            if game / entry not in files:
                raise ValueError(f"{game}: recorded entry cannot be served")
        elif authoring_entries:
            entry, hashes = authoring_entries[cp]
            if game != p / "game" or game / entry not in files:
                raise ValueError(f"{game}: recorded authoring entry cannot be served")
            if any(sha(f) != hashes.get(f.relative_to(game).as_posix()) for f in files):
                raise ValueError(f"{game}: authoring game changed after manifest verification")
        elif (game / "index.html") in files:
            entry = "index.html"
        else:
            entries = scan_folder(str(game))["entries"]
            if len(entries) != 1:
                raise ValueError(f"{game}: cannot select a unique game entry: {entries}")
            entry = entries[0]
        mapping = {prefix / layout / f.relative_to(game): f for f in files
                   if not (archive_hashes is not None and f == game / "checkpoint.json")}
        assets = result / "assets"
        if layout != Path() and assets.is_dir() and not assets.is_symlink():
            mapping.update({prefix / f.relative_to(result): f for f in web_files(assets)})
        yield cp, (prefix / layout / entry).as_posix(), mapping
