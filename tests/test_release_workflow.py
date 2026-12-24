"""Offline integration checks for the documented runner-to-evaluator workflow."""
import json
from pathlib import Path

from scripts import launch_eval_from_pack
from scripts.score_new_model_hardbench import score_new_model

ROOT = Path(__file__).resolve().parents[1]


def test_example_submission_uses_the_last_round_and_matching_prompts(tmp_path):
    pack = ROOT / "examples/evaluation"
    task = ROOT / "examples/tasks/T001"
    run = tmp_path / "runs/T001/demo/one"
    for i in (1, 2):
        name = f"round{i}_prompt.md"
        assert (task / name).read_bytes() == (pack / "T001" / name).read_bytes()
        checkpoint = run / "checkpoints" / f"cp{i}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "index.html").write_text(f"<html>snapshot {i}</html>")
    (run / "run.json").write_text(json.dumps({
        "game_name": "T001", "adapter_id": "demo", "batch_id": "one", "run_id": "one",
        "status": "completed", "completed_rounds": [1, 2], "total_rounds": 2,
    }))
    out = tmp_path / "plan"
    assert launch_eval_from_pack.main([
        "--runs-dir", str(tmp_path / "runs"), "--tasks", "T001", "--pack-dir", str(pack),
        "--output-dir", str(out), "--prepare-only",
    ]) == 0
    plan = json.loads((out / "launch_plan.json").read_text())
    assert plan["total_shards"] == 1
    assert plan["submissions_matched"][0]["model_label"] == "demo"
    shard = Path((out / "shard_list.txt").read_text().strip())
    trajectory = json.loads((shard / "prepared/trajectory.json").read_text())
    assert trajectory["evaluation_scope"] == "final_checkpoint"
    assert "Reset" in json.dumps(trajectory)
    entry = Path(trajectory["root"]) / trajectory["rounds"][0]["entry"]
    assert entry.read_text() == "<html>snapshot 2</html>"


def test_rescore_rejects_legacy_match_when_pixels_are_required(tmp_path):
    items = []
    for label, exact in (("exact", True), ("ordinary", False)):
        items.append({"task_id": "T001", "atom_id": label, "atom": {"exact_frame_match": exact}})
        path = tmp_path / "visual/demo/T001" / label / "result.json"
        path.parent.mkdir(parents=True)
        slot = {"status": "PASS", "precondition_verified": True, "evidence_complete": True,
                "reasoning": "visible", "confidence": "high"}
        path.write_text(json.dumps({"task_id": "T001", "atom_id": label, "status": "PASS",
                                    "slots": [slot] * 3}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(items))
    out = tmp_path / "scores"
    score_new_model(manifest, "demo", stage3_visual_dir=tmp_path / "visual", out_dir=out)
    rows = json.loads((out / "hardbench_rows_demo.json").read_text())
    assert [row["verdicts"]["demo"] for row in rows] == ["UNKNOWN", "PASS"]
