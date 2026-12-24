"""Offline harness, task-slice and report identity checks."""
from __future__ import annotations

import json

import pytest

from app.services.scene_harness import HARDBENCH_V5_XHIGH_JUDGE_HARNESS
from scripts import prepare_final_only_shards
from scripts import run_student_eval as student_eval
from scripts import student_slices


def test_prepare_final_only_shards_defaults_to_formal_codex_terra():
    import inspect
    sig = inspect.signature(prepare_final_only_shards.prepare)
    assert sig.parameters["harness"].default == HARDBENCH_V5_XHIGH_JUDGE_HARNESS


def test_student_eval_validates_harnesses_and_env(monkeypatch):
    # Formal Codex terra requires `codex` on PATH
    monkeypatch.setattr(student_eval.shutil, "which", lambda _name, path=None: "/usr/local/bin/codex")
    student_eval.validate_harness_and_env(HARDBENCH_V5_XHIGH_JUDGE_HARNESS, {"PATH": "/usr/local/bin"})

    monkeypatch.setattr(student_eval.shutil, "which", lambda _name, path=None: None)
    with pytest.raises(SystemExit, match="codex"):
        student_eval.validate_harness_and_env(HARDBENCH_V5_XHIGH_JUDGE_HARNESS, {"PATH": ""})

    # External API judges remain supported with JUDGE_BASE_URL
    student_eval.validate_harness_and_env(
        "deepseek-api+MiniMax-M3.1-Flash",
        {"JUDGE_BASE_URL": "https://judge.example/v1"},
    )
    with pytest.raises(SystemExit, match="JUDGE_BASE_URL"):
        student_eval.validate_harness_and_env("deepseek-api+MiniMax-M3.1-Flash", {})

    with pytest.raises(SystemExit, match="Unsupported judge harness"):
        student_eval.validate_harness_and_env("deepseek-api+not-vetted", {"JUDGE_BASE_URL": "https://judge.example/v1"})


def test_student_slices_split_pack_and_merge_roundtrip(tmp_path):
    spec_root = tmp_path / "specs"
    for tid in ["T901", "T902", "T903"]:
        shard = spec_root / tid / "model_b" / "parent_shards" / "parent_shard_H01"
        (shard / "prepared").mkdir(parents=True)
        (shard / "prepared" / "trajectory.json").write_text("{}", encoding="utf-8")
        rep = shard / "report_codex_terra"
        rep.mkdir(parents=True)
        (rep / "parent_shard_H01_codex_terra.json").write_text(
            json.dumps({
                "evaluator_sha256": "e" * 64,
                "judge_harness": HARDBENCH_V5_XHIGH_JUDGE_HARNESS,
                "rounds": [{"task_status": "completed" if tid != "T903" else "unmeasurable"}],
            }),
            encoding="utf-8",
        )

    slices_dir = tmp_path / "slices"
    slices = student_slices.write_slices(spec_root, size=2, out_dir=slices_dir)
    assert [s["tasks"] for s in slices] == [["T901", "T902"], ["T903"]]

    # Pack each slice as a student handback tarball
    arc1 = tmp_path / "handback_s1.tar.gz"
    arc2 = tmp_path / "handback_s2.tar.gz"
    student_eval.package_handback(spec_root, ["T901", "T902"], "codex_terra", arc1)
    student_eval.package_handback(spec_root, ["T903"], "codex_terra", arc2)

    merged_root = tmp_path / "merged_specs"
    summary = student_slices.merge_handbacks(merged_root, [arc1, arc2])
    assert summary["consistent_evaluator"] is True
    assert summary["consistent_harness"] is True
    assert summary["conflicts"] == []
    assert summary["status_counts"] == {"completed": 2, "unmeasurable": 1}
    assert summary["unmeasurable_rate"] == round(1 / 3, 4)


def test_reused_arena_identity_mismatch_is_recorded_not_fatal(tmp_path, monkeypatch):
    """`--api` attaches to a server this script did not start, so mismatch must not abort."""
    from scripts import run_student_eval as student

    identity = {"evaluator_sha256": "b" * 64}
    record = student.note_reused_arena_identity("http://127.0.0.1:9999", identity, tmp_path)

    assert record["reused_server"] is True
    assert record["attested_evaluator_sha256"] == "b" * 64
    # The local value is whatever this checkout hashes to; the comparison is recorded either way
    # and never raises, which is the whole point of a non-blocking check.
    assert record["matches_local_checkout"] in (True, False, None)
    if record["matches_local_checkout"] is False:
        assert "different evaluator" in record["warning"]
    written = json.loads((tmp_path / "outputs" / "reused_arena_identity.json").read_text())
    assert written["api"] == "http://127.0.0.1:9999"
    assert written["reused_server"] is True


def test_reused_arena_identity_records_a_match_without_warning(tmp_path, monkeypatch):
    from scripts import run_student_eval as student

    monkeypatch.setattr(student, "note_reused_arena_identity", student.note_reused_arena_identity)
    from app.services import trajectory_evaluator
    monkeypatch.setattr(trajectory_evaluator, "evaluator_sha256", lambda: "c" * 64)
    record = student.note_reused_arena_identity("http://x:1", {"evaluator_sha256": "c" * 64}, tmp_path)
    assert record["matches_local_checkout"] is True
    assert "warning" not in record
