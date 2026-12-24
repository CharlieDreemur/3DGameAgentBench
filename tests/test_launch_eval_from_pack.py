"""Unit tests for scripts/launch_eval_from_pack.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import launch_eval_from_pack as launcher


def _make_mini_pack(root: Path, task_id: str = "T903", rounds: int = 2) -> Path:
    grp = root / "group-a"
    tdir = grp / task_id
    src_dir = tdir / "source" / f"{task_id}_demo_game"
    (src_dir / "prompts").mkdir(parents=True)
    (src_dir / "criteria").mkdir(parents=True)

    round_rows = []
    hashes = {}
    for i in range(1, rounds + 1):
        p_rel = f"source/{task_id}_demo_game/prompts/round-{i:02d}.md"
        r_rel = f"source/{task_id}_demo_game/criteria/round-{i:02d}.md"
        (tdir / p_rel).write_text(f"Round {i} prompt: player presses Space to jump.", encoding="utf-8")
        (tdir / r_rel).write_text(f"Round {i} rubric.", encoding="utf-8")
        hashes[p_rel] = launcher._sha256(tdir / p_rel)
        hashes[r_rel] = launcher._sha256(tdir / r_rel)
        round_rows.append({
            "round": i,
            "prompt_path": p_rel,
            "rubric_path": r_rel,
            "parents": [{
                "parent_id": f"C{i}#1",
                "source_point_id": f"C{i}#1",
                "parent_name": "Jump",
                "parent_text": "Pressing Space makes the player jump.",
                "origin": "public",
                "weight": 1.0,
                "atoms": [{
                    "atom_id": f"{task_id}.cp{i}.C{i}#1.a01",
                    "parent_id": f"C{i}#1",
                    "text": "Pressing Space makes the player jump.",
                    "check": "Press Space and verify player y increases.",
                    "when": "on ground",
                    "do": "press Space",
                    "expect": "player.y increases",
                    "evidence": ["state"],
                    "tolerance": "strict",
                    "source_quote": "Pressing Space makes the player jump.",
                    "notes": "",
                }],
            }],
            "hidden_parents": [],
        })

    spec_doc = {
        "schema_version": "rubric-decomposition/v1",
        "task_key": task_id,
        "group": "group-a",
        "title": "Demo Jump 3D",
        "models": ["demo"],
        "rounds": round_rows,
    }
    spec_path = tdir / f"{task_id}.json"
    spec_path.write_text(json.dumps(spec_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    hashes[f"{task_id}.json"] = launcher._sha256(spec_path)

    pkg = {
        "format": "hardbench-evaluator-pack/v1",
        "tasks": {
            task_id: {
                "title": "Demo Jump 3D",
                "aliases": [task_id, "Demo Jump 3D", f"{task_id}_demo_game"],
                "rounds": rounds,
                "hashes": hashes,
            }
        },
    }
    (grp / "package.json").write_text(json.dumps(pkg, ensure_ascii=False, indent=2), encoding="utf-8")
    return root


def _make_mini_submission(runs_root: Path, task_id: str = "T903", model: str = "model_a", rounds: int = 2) -> Path:
    sub = runs_root / task_id / model
    for i in range(1, rounds + 1):
        g = sub / "checkpoints" / f"cp{i}" / "game"
        g.mkdir(parents=True)
        (g / "index.html").write_text(f"<html><body>Round {i}</body></html>", encoding="utf-8")
    return sub


def test_discover_pack_tasks_and_parse_selection(tmp_path):
    pack = _make_mini_pack(tmp_path / "pack", task_id="T903", rounds=2)
    entries = launcher.discover_pack_tasks(pack)
    assert "T903" in entries
    assert entries["T903"].rounds == 2
    assert launcher.parse_task_selection("t903", None, entries) == ["T903"]
    assert launcher.parse_task_selection("all", None, entries) == ["T903"]
    with pytest.raises(ValueError, match="not found"):
        launcher.parse_task_selection("T999", None, entries)


def test_prepare_only_end_to_end_generates_shards_and_keeps_video_enabled(tmp_path):
    pack = _make_mini_pack(tmp_path / "pack", task_id="T903", rounds=2)
    runs = tmp_path / "runs"
    _make_mini_submission(runs, task_id="T903", model="model_a", rounds=2)
    out = tmp_path / "eval_out"

    rc = launcher.main([
        "--runs-dir", str(runs),
        "--pack-dir", str(pack),
        "--tasks", "T903",
        "--output-dir", str(out),
        "--preset", "minimax",
        "--prepare-only",
    ])
    assert rc == 0

    plan = json.loads((out / "launch_plan.json").read_text(encoding="utf-8"))
    assert plan["total_shards"] == 1
    assert plan["harness"] == "deepseek-api+MiniMax-M3.1-Flash"
    assert plan["submissions_matched"][0]["task_id"] == "T903"

    shard_lines = [line.strip() for line in (out / "shard_list.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(shard_lines) == 1
    traj = json.loads((Path(shard_lines[0]) / "prepared" / "trajectory.json").read_text(encoding="utf-8"))
    assert traj["evaluation_scope"] == "final_checkpoint"
    assert traj["record_video"] is True
    assert traj["judge_harness"] == "deepseek-api+MiniMax-M3.1-Flash"


def test_summarize_results_counts_completed_and_atoms(tmp_path):
    specs = tmp_path / "specs"
    shard = specs / "T903" / "model_a" / "parent_shards" / "parent_shard_C2_1"
    (shard / "prepared").mkdir(parents=True)
    (shard / "prepared" / "trajectory.json").write_text("{}", encoding="utf-8")
    (shard / "report_minimax").mkdir(parents=True)
    (shard / "report_minimax" / "parent_shard_C2_1_minimax.json").write_text(json.dumps({
        "rounds": [{
            "task_status": "completed",
            "run": {
                "metrics": {
                    "scene_evidence": {
                        "results": [{
                            "diagnostics": [
                                {"status": "PASS"},
                                {"status": "FAIL"},
                                {"status": "UNKNOWN"},
                            ]
                        }]
                    }
                }
            },
        }]
    }), encoding="utf-8")

    summary = launcher.summarize_results(specs, "minimax")
    assert summary["totals"]["completed"] == 1
    assert summary["totals"]["atoms_pass"] == 1
    assert summary["totals"]["atoms_fail"] == 1
    assert summary["totals"]["atoms_unknown"] == 1
    md = launcher.render_summary_markdown(summary)
    assert "| T903 | model_a | 1/1 |" in md


@pytest.fixture
def prepared_trajectory(tmp_path):
    pack = _make_mini_pack(tmp_path / "pack")
    runs = tmp_path / "runs"
    _make_mini_submission(runs)
    out = tmp_path / "results"
    assert launcher.main([
        "--runs-dir", str(runs), "--pack-dir", str(pack), "--tasks", "T903",
        "--output-dir", str(out), "--prepare-only",
    ]) == 0
    shard = Path((out / "shard_list.txt").read_text().splitlines()[0])
    return shard / "prepared" / "trajectory.json"


def test_trajectory_binding_checks_frozen_fingerprint(prepared_trajectory):
    from scripts.run_folder_trajectory import prepare, check_frozen_specification

    item, = prepare(prepared_trajectory)["rounds"]
    check_frozen_specification(item)
    item["rubric_specification_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint changed"):
        check_frozen_specification(item)


def test_trajectory_requires_supplied_specification(prepared_trajectory):
    from scripts.run_folder_trajectory import prepare

    doc = json.loads(prepared_trajectory.read_text())
    del doc["rounds"][-1]["rubric_candidate_file"]
    prepared_trajectory.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="supplied pack or frozen specification"):
        prepare(prepared_trajectory)
