"""Tests for final-round-only trimmed submission support without regressing full trajectories."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import submission_reader as hb
from scripts import launch_eval_from_pack as lep


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_trimmed_authoring_submission(
    root: Path,
    *,
    rounds: int = 3,
    build_status: str = "completed",
    include_adapter_version: bool = False,
    include_hidden_manifest_entry: bool = True,
) -> Path:
    """A minimal package with only the final game files."""
    root.mkdir(parents=True, exist_ok=True)
    build_rel = "builds/001-codex-test-model"
    build_dir = root / build_rel
    cp_dir = build_dir / "checkpoints" / f"cp{rounds}"
    game_dir = cp_dir / "game"
    game_dir.mkdir(parents=True, exist_ok=True)

    # Prior checkpoints contain only checkpoint.json (no game/)
    for cp in range(1, rounds):
        prior_cp = build_dir / "checkpoints" / f"cp{cp}"
        prior_cp.mkdir(parents=True, exist_ok=True)
        (prior_cp / "checkpoint.json").write_text(
            json.dumps({"round_position": cp, "publish_state": "ready", "entry_path": "index.html"}),
            encoding="utf-8",
        )

    index_bytes = b"<!doctype html><html><body><canvas id='c'></canvas><script src='app.js'></script></body></html>"
    app_bytes = b"console.log('ready');"
    (game_dir / "index.html").write_bytes(index_bytes)
    (game_dir / "app.js").write_bytes(app_bytes)

    cp_json = {
        "round_position": rounds,
        "publish_state": "ready",
        "entry_path": "index.html",
        "source_manifest_sha256": _sha256_bytes(index_bytes),
    }
    (cp_dir / "checkpoint.json").write_text(json.dumps(cp_json), encoding="utf-8")

    harness = {
        "adapter_id": "codex+test-model",
        "generation_parameters": {"model": "test-model-v1"},
        "adapter_snapshot": {"binary": "codex", "argv": []},
    }
    if include_adapter_version:
        harness["adapter_version"] = "codex-cli 0.1.0"

    build_doc = {
        "source_lane_id": "lane-123",
        "execution": {"status": build_status},
        "harness": harness,
        "task_snapshot": {
            "title": "Trimmed Test Game",
            "round_count": rounds,
            "rounds": [{"round": i, "prompt": f"Round {i} prompt"} for i in range(1, rounds + 1)],
        },
        "checkpoints": [
            {"round_position": i, "path": f"{build_rel}/checkpoints/cp{i}/checkpoint.json"}
            for i in range(1, rounds + 1)
        ],
    }
    (build_dir / "build.json").write_text(json.dumps(build_doc), encoding="utf-8")
    (root / "task.json").write_text(json.dumps({"title": "Trimmed Test Game"}), encoding="utf-8")
    (root / "package.json").write_text(
        json.dumps({
            "format": "arena-authoring-task-package",
            "package_id": "pkg-1",
            "builds": [{"number": 1, "path": build_rel, "rounds": rounds}],
        }),
        encoding="utf-8",
    )

    manifest_files = [
        {"path": f"{build_rel}/checkpoints/cp1/game/index.html", "sha256": "0" * 64},
        {"path": f"{build_rel}/checkpoints/cp{rounds}/game/index.html", "sha256": _sha256_bytes(index_bytes)},
        {"path": f"{build_rel}/checkpoints/cp{rounds}/game/app.js", "sha256": _sha256_bytes(app_bytes)},
    ]
    if include_hidden_manifest_entry:
        manifest_files.append(
            {"path": f"{build_rel}/checkpoints/cp{rounds}/game/.arena/chrome-for-testing", "sha256": "f" * 64}
        )
    (root / "manifest.json").write_text(json.dumps({"files": manifest_files}), encoding="utf-8")
    return root


def _build_minimal_pack(pack_root: Path, task_id: str = "T901", rounds: int = 3) -> Path:
    task_dir = pack_root / task_id
    (task_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (task_dir / "criteria").mkdir(parents=True, exist_ok=True)
    round_rows = []
    for i in range(1, rounds + 1):
        (task_dir / "prompts" / f"round-{i:02d}.md").write_text(f"# Round {i}\nBuild step {i}.\n", encoding="utf-8")
        (task_dir / "criteria" / f"round-{i:02d}.md").write_text(
            f"# Round {i}\n\n## C{i}: Step {i} works\n- weight: 1\n",
            encoding="utf-8",
        )
        round_rows.append({
            "round": i,
            "prompt_path": f"prompts/round-{i:02d}.md",
            "rubric_path": f"criteria/round-{i:02d}.md",
            "parents": [
                {
                    "parent_id": f"C{i}#1",
                    "source_point_id": f"C{i}#1",
                    "parent_name": f"Step {i}",
                    "parent_text": f"Step {i} works.",
                    "origin": "public",
                    "weight": 1.0,
                    "atoms": [
                        {
                            "atom_id": f"{task_id}.cp{i}.C{i}#1.a01",
                            "parent_id": f"C{i}#1",
                            "text": f"Step {i} visible",
                            "check": f"Observe canvas for step {i}.",
                            "when": "on start",
                            "do": "observe",
                            "expect": f"step {i} visible",
                            "evidence": ["state"],
                            "tolerance": "strict",
                            "source_quote": f"Step {i} works.",
                            "notes": "",
                        }
                    ],
                }
            ],
            "hidden_parents": [],
        })
    task_doc = {
        "schema_version": "rubric-decomposition/v1",
        "task_key": task_id,
        "title": "Trimmed Test Game",
        "rounds": round_rows,
    }
    (task_dir / f"{task_id}.json").write_text(json.dumps(task_doc), encoding="utf-8")
    (pack_root / "package.json").write_text(
        json.dumps({"format": "hardbench-evaluator-pack/v1", "tasks": {task_id: {"title": "Trimmed Test Game"}}}),
        encoding="utf-8",
    )
    return pack_root


def test_trimmed_authoring_package_rejected_in_full_mode_but_accepted_in_final_round_only(tmp_path):
    sub = _build_trimmed_authoring_submission(tmp_path / "T901", rounds=3)

    # Strict default full-trajectory mode must still reject trimmed packages missing .arena-task-package.json
    with pytest.raises(Exception):
        hb._authoring_package_binding(sub, final_round_only=False)

    # Final-round-only mode binds cleanly and verifies cpN/game hashes
    auth = hb._authoring_package_binding(sub, final_round_only=True)
    assert auth is not None
    receipt, build_dir, entries, prompts = auth
    assert receipt["kind"] == "authoring_package_build_final_only"
    assert receipt["final_checkpoint_only_submission"] is True
    assert receipt["missing_prior_checkpoints"] == [1, 2]
    assert receipt["model"] == "test-model-v1"
    assert list(entries.keys()) == [3]
    assert len(prompts) == 3

    outputs = list(hb.game_files(build_dir, 3, authoring=auth, final_round_only=True))
    assert len(outputs) == 1
    cp, entry, files = outputs[0]
    assert cp == 3
    assert entry == "cp03/index.html"
    assert Path("cp03/index.html") in files and Path("cp03/app.js") in files


def test_trimmed_authoring_package_still_rejects_tampered_final_game_file(tmp_path):
    sub = _build_trimmed_authoring_submission(tmp_path / "T901", rounds=3)
    # Tamper with cp3/game/app.js after manifest was written
    (sub / "builds/001-codex-test-model/checkpoints/cp3/game/app.js").write_text("console.log('tampered');", encoding="utf-8")

    with pytest.raises(ValueError, match="hash mismatch"):
        hb._authoring_package_binding(sub, final_round_only=True)


def test_bare_final_game_folder_supported_only_in_final_round_only_mode(tmp_path):
    bare = tmp_path / "bare_game"
    bare.mkdir()
    (bare / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

    with pytest.raises(ValueError, match="checkpoints/"):
        list(hb.game_files(bare, 3, final_round_only=False))

    outputs = list(hb.game_files(bare, 3, final_round_only=True))
    assert len(outputs) == 1
    cp, entry, files = outputs[0]
    assert cp == 3
    assert entry == "cp03/index.html"
    assert Path("cp03/index.html") in files


def test_prepare_trajectory_and_launcher_shards_for_trimmed_submission(tmp_path):
    pack = _build_minimal_pack(tmp_path / "pack", task_id="T901", rounds=3)
    runs_dir = tmp_path / "runs"
    _build_trimmed_authoring_submission(runs_dir / "test_model" / "T901", rounds=3)

    tasks = lep.discover_pack_tasks(pack)
    discovered = lep.discover_submissions(runs_dir, tasks, ["T901"])
    assert len(discovered) == 1
    assert discovered[0].task_id == "T901"
    assert discovered[0].model_label == "test-model-v1"

    specs_root = tmp_path / "specs"
    shards = lep.prepare_submission_shards(
        tasks["T901"],
        discovered[0],
        specs_root,
        harness="codex+gpt-5.4@xhigh",
        record_video=True,
    )
    assert len(shards) == 1
    target_base = specs_root / "T901" / "test-model-v1"
    traj = json.loads((target_base / "_bound" / "inputs" / "trajectory.json").read_text(encoding="utf-8"))
    assert traj["evaluation_scope"] == "final_checkpoint"
    assert traj["final_checkpoint_only_submission"] is True
    assert len(traj["rounds"]) == 3
    assert traj["rounds"][0]["entry"] is None
    assert traj["rounds"][1]["entry"] is None
    assert traj["rounds"][2]["entry"] == "cp03/index.html"
    # Only cp03 game files materialized on disk, while all 3 rounds' prompts are preserved
    assert not (target_base / "_bound" / "game" / "cp01").exists()
    assert (target_base / "_bound" / "game" / "cp03" / "index.html").is_file()
    assert all(r["prompt"].strip() for r in traj["rounds"])


@pytest.mark.parametrize("rounds_field", [None, "rounds", "rounds_and_scoring"])
def test_trimmed_package_reads_round_prompts_without_snapshot(tmp_path, rounds_field):
    sub = _build_trimmed_authoring_submission(tmp_path / "T901")
    build = next((sub / "builds").glob("*/build.json"))
    document = json.loads(build.read_text())
    rounds = document["task_snapshot"].pop("rounds")
    build.write_text(json.dumps(document))
    filename = "rounds.json" if not rounds_field else "metadata.json"
    if rounds_field:
        package = sub / "package.json"
        package.write_text(json.dumps({**json.loads(package.read_text()), rounds_field: filename}))
    (sub / filename).write_text(json.dumps({"rounds": rounds}))
    _, _, _, prompts = hb._authoring_package_binding(sub, final_round_only=True)
    assert prompts == [r["prompt"] for r in rounds]
