from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import pytest

from app.services.lean_assertion.cartographer import (
    LOADED_EVALUATOR_SHA256,
    _atomic_write_json,
    _break_cycles,
    _safe,
)

from scripts.hardbench_release import build_entries_lock
from scripts.hardbench_release import rejudge_fixed_evidence_v31 as rj


def test_break_cycles_and_atomic_write_json(tmp_path: Path) -> None:
    nested: dict[str, object] = {"a": 1}
    nested["self"] = nested
    arr: list[object] = [1]
    arr.append(arr)
    nested["arr"] = arr

    cleaned = _break_cycles(nested)
    assert cleaned["a"] == 1
    assert cleaned["self"] == "[Circular]"
    assert cleaned["arr"] == [1, "[Circular]"]

    out_file = tmp_path / "cyclic.json"
    _atomic_write_json(out_file, nested)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["self"] == "[Circular]"
    assert loaded["arr"] == [1, "[Circular]"]


def test_parse_effort_map_and_temperature() -> None:
    assert rj.parse_effort_map("passthrough") == {}
    assert rj.parse_effort_map("none") == {"*": None}
    assert rj.parse_effort_map("xhigh=high,max=none") == {"xhigh": "high", "max": None}
    assert rj.parse_temperature("0.0") == 0.0
    assert rj.parse_temperature("none") is None
    assert rj._step_down_effort("max") == "xhigh"
    assert rj._step_down_effort("xhigh") == "high"


def test_build_chat_payload_plain_text_and_gateway_options(tmp_path: Path) -> None:
    # No images -> plain string content; response_format & temperature omitted when disabled
    p_plain = rj.build_chat_payload(
        model="judge_demo",
        system_prompt="sys",
        user_text="hello",
        images=[],
        effort="xhigh",
        effort_map={"*": None},
        temperature=None,
        max_tokens=4096,
        use_response_format=False,
    )
    assert p_plain["messages"][1]["content"] == "hello"
    assert "response_format" not in p_plain
    assert "temperature" not in p_plain
    assert "reasoning_effort" not in p_plain

    # With image -> multipart content list
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    p_vis = rj.build_chat_payload(
        model="judge_demo",
        system_prompt="sys",
        user_text="check image",
        images=[img],
        effort="xhigh",
        effort_map={"xhigh": "high"},
        temperature=0.0,
        max_tokens=4096,
        use_response_format=True,
    )
    assert isinstance(p_vis["messages"][1]["content"], list)
    assert p_vis["messages"][1]["content"][1]["type"] == "image_url"
    assert p_vis["reasoning_effort"] == "high"
    assert p_vis["response_format"] == {"type": "json_object"}
    assert p_vis["temperature"] == 0.0


def test_build_lock_binds_manifest_entries_evidence_and_evaluator(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {"task_id": "T951", "atom_id": "T951.cp1.H01.a1", "bucket": "visual_hybrid", "has_visual": True},
                {"task_id": "T951", "atom_id": "T951.cp1.H01.a2", "bucket": "state_only", "has_visual": False},
            ]
        ),
        encoding="utf-8",
    )
    runs_dir = tmp_path / "runs"
    html = runs_dir / "model_a" / "T951" / "result" / "index.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    html.write_text("<html><body>ok</body></html>", encoding="utf-8")

    js = html.with_name("game.js")
    js.write_text("function start() {}")
    run_root = tmp_path / "results"
    sc_dir = run_root / "model_a" / "stage1_route_a_v5" / "model_a" / "T951" / "scenarios" / "S01"
    shots_dir = sc_dir / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    (shots_dir / "001.png").write_bytes(b"\x89PNG\r\n\x1a\nshot1")
    (sc_dir / "evidence_pack.json").write_text(
        json.dumps({"scenario_id": "S01", "source_sha256": build_entries_lock._file_sha256(html),
                    "atom_ids": ["T951.cp1.H01.a1"], "events": [], "shots": []}),
        encoding="utf-8",
    )
    lock_out = tmp_path / "entries_lock.json"

    lock = build_entries_lock.build_lock(
        manifest_path=manifest_path,
        runs_dir=runs_dir,
        stage1_dirs=[run_root / "model_a" / "stage1_route_a_v5"],
        lock_out=lock_out,
    )
    assert lock["schema_version"] == "hardbench_entries_lock_v2"
    assert lock["evaluator_sha256"] == LOADED_EVALUATOR_SHA256
    assert lock["total_tasks"] == 1
    assert lock["total_atoms"] == 2
    entry = lock["models"]["model_a"]["entries"]["T951"]
    assert entry["entry_html"] == str(html)
    assert len(entry["source_sha256"]) == 64
    assert len(entry["evidence_sha256"]) == 64
    assert entry["evidence_scenario_count"] == 1
    assert entry["evidence_shot_count"] == 1

    build_entries_lock.verify_locked_source(entry)
    assert entry["source_files_sha256"]["game.js"] == build_entries_lock._file_sha256(js)
    js.write_text("function changed() {}")
    with pytest.raises(ValueError, match="Source file drift"):
        build_entries_lock.verify_locked_source(entry)

    # Mutating a frozen screenshot must trigger evidence_sha256 drift error
    (shots_dir / "001.png").write_bytes(b"\x89PNG\r\n\x1a\nmutated")
    with pytest.raises(SystemExit, match="Evidence SHA256 drift"):
        rj.load_locked_evidence_packs(entry, lock["models"]["model_a"]["stage1_evidence_roots"], "model_a", "T951")


def test_s1_health_and_s2_single_slot_judge_error_retry(tmp_path: Path) -> None:
    # Stage 1 unhealthy when an atom has judge_error in a slot
    tdir = tmp_path / "s1" / "m" / "T951"
    (tdir / "atoms" / "a1").mkdir(parents=True)
    (tdir / "summary.json").write_text(json.dumps({"provenance": {"evidence_sha256": "ev1"}}), encoding="utf-8")
    (tdir / "atoms" / "a1" / "result.json").write_text(
        json.dumps({"status": "UNKNOWN", "slots": [{"status": "PASS"}, {"status": "UNKNOWN", "unknown_reason": "judge_error"}]}),
        encoding="utf-8",
    )
    assert not rj.is_healthy_s1_task(tdir, expected_evidence_sha256="ev1")

    # Fixing the slot makes Stage 1 healthy, unless evidence_sha256 mismatches
    (tdir / "atoms" / "a1" / "result.json").write_text(
        json.dumps({"status": "PASS", "provenance": {"evidence_sha256": "ev1"},
                    "slots": [{"status": "PASS"}, {"status": "PASS"}]}),
        encoding="utf-8",
    )
    assert rj.is_healthy_s1_task(tdir, expected_evidence_sha256="ev1")
    assert not rj.is_healthy_s1_task(tdir, expected_evidence_sha256="ev2")

    # Stage 2 single-slot judge_error or empty slots must NOT be skipped
    s2_err = tmp_path / "s2_err.json"
    s2_err.write_text(
        json.dumps({"status": "UNKNOWN", "slots": [{"status": "FAIL"}, {"status": "UNKNOWN", "unknown_reason": "judge_error"}]}),
        encoding="utf-8",
    )
    assert not rj.is_valid_s2_result(s2_err)

    s2_empty = tmp_path / "s2_empty.json"
    s2_empty.write_text(json.dumps({"status": "UNKNOWN", "slots": []}), encoding="utf-8")
    assert not rj.is_valid_s2_result(s2_empty)

    s2_ok = tmp_path / "s2_ok.json"
    s2_ok.write_text(
        json.dumps(
            {
                "status": "PASS",
                "provenance": {"evidence_sha256": "ev1"},
                "slots": [{"status": "PASS"}, {"status": "PASS"}],
            }
        ),
        encoding="utf-8",
    )
    assert rj.is_valid_s2_result(s2_ok, expected_evidence_sha256="ev1")
    assert not rj.is_valid_s2_result(s2_ok, expected_evidence_sha256="ev2")


def test_rejudge_stage1_task_with_mock_llm(tmp_path: Path) -> None:
    shots_dir = tmp_path / "shots"
    shots_dir.mkdir()
    pack = {
        "scenario_id": "S01",
        "description": "Check HUD",
        "atom_ids": ["T951.cp1.H01.a1"],
        "events": [
            {"frame": 10, "op": "inspect", "arena_state": {"score": 0}},
            {"frame": 20, "op": "key_press", "key": "Space"},
            {"frame": 30, "op": "inspect", "arena_state": {"score": 1}},
        ],
        "shots": [],
        "errors": [],
    }
    atoms = [
        {
            "atom_id": "T951.cp1.H01.a1",
            "parent_id": "H01",
            "bucket": "state_only",
            "atom": {"check": "Score increments to 1"},
        }
    ]

    async def mock_llm(system_prompt, user_text, images=None, effort="high", timeout=420, max_tokens=16384, allow_effort_fallback=False):
        return (
            {
                "results": {
                    "T951.cp1.H01.a1": {
                        "answer": "yes",
                        "confidence": "high",
                        "precondition_verified": True,
                        "evidence_complete": True,
                        "evidence": "Score is 1 in arena_state.",
                    }
                }
            },
            {"prompt_tokens": 100, "completion_tokens": 40},
        )

    mock_llm._judge_model = "mock-judge_b"  # type: ignore[attr-defined]
    out_s1 = tmp_path / "out_s1"
    summ = asyncio.run(
        rj.rejudge_stage1_task(
            "model_a",
            "T951",
            atoms,
            [(shots_dir, pack)],
            source_sha256="src_sha_dummy",
            evidence_sha256="ev_sha_dummy",
            out_s1_root=out_s1,
            call_llm=mock_llm,
        )
    )
    assert summ["status_counts"] == {"PASS": 1}
    assert summ["provenance"]["judge_model"] == "mock-judge_b"
    assert summ["provenance"]["evidence_sha256"] == "ev_sha_dummy"
    assert summ["provenance"]["evaluator_sha256"] == LOADED_EVALUATOR_SHA256
    rf = out_s1 / _safe("model_a") / "T951" / "atoms" / _safe("T951.cp1.H01.a1") / "result.json"
    rec = json.loads(rf.read_text(encoding="utf-8"))
    assert rec["status"] == "PASS"
    assert rec["provenance"]["evidence_sha256"] == "ev_sha_dummy"


def test_run_compare_metrics_and_disagreements_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {"task_id": "T951", "atom_id": "a1", "bucket": "state_only", "frozen_irt_beta": 0.0, "frozen_scheme_weight": 1.0, "irt_calibration_reg": 0.5},
                {"task_id": "T951", "atom_id": "a2", "bucket": "visual_hybrid", "frozen_irt_beta": 0.5, "frozen_scheme_weight": 1.0, "irt_calibration_reg": 0.5},
            ]
        ),
        encoding="utf-8",
    )
    lock_path = tmp_path / "entries_lock.json"
    lock_path.write_text(json.dumps({"manifest_path": str(manifest_path)}), encoding="utf-8")
    sha12 = LOADED_EVALUATOR_SHA256[:12]
    cmp_root = tmp_path / "cmp"

    def _write_rec(jtag: str, model: str, stage: str, aid: str, st: str, rsn: str) -> None:
        rf = cmp_root / sha12 / jtag / model / stage / model / "T951" / aid / "result.json"
        _atomic_write_json(
            rf,
            {
                "task_id": "T951",
                "atom_id": aid,
                "status": st,
                "reasoning": rsn,
                "slots": [{"status": st}, {"status": st}],
                "provenance": {
                    "evaluator_sha256": LOADED_EVALUATOR_SHA256,
                    "judge_model": jtag,
                    "evidence_sha256": "ev_same_123456",
                },
            },
        )

    # Model 1: a1 agrees (PASS/PASS), a2 flips (PASS vs FAIL)
    _write_rec("judge_a", "m1", "stage1_rejudge", "a1", "PASS", "ok")
    _write_rec("judge_a", "m1", "stage2_rejudge", "a2", "PASS", "judge_a pass")
    _write_rec("judge_b", "m1", "stage1_rejudge", "a1", "PASS", "ok")
    _write_rec("judge_b", "m1", "stage2_rejudge", "a2", "FAIL", "ds fail")
    # Model 2: both FAIL
    _write_rec("judge_a", "m2", "stage1_rejudge", "a1", "FAIL", "no")
    _write_rec("judge_a", "m2", "stage2_rejudge", "a2", "FAIL", "no")
    _write_rec("judge_b", "m2", "stage1_rejudge", "a1", "FAIL", "no")
    _write_rec("judge_b", "m2", "stage2_rejudge", "a2", "FAIL", "no")

    args = argparse.Namespace(
        lock_file=str(lock_path),
        cmp_root=str(cmp_root),
        compare=["judge_a", "judge_b"],
        models="m1,m2",
        evaluator_sha12=sha12,
    )
    assert rj.run_compare(args) == 0
    out = capsys.readouterr().out
    assert "Spearman rho=1.000" in out
    assert "Stage1 :" in out and "Stage2 :" in out

    dis_file = cmp_root / sha12 / "compare_judge_a_vs_judge_b" / "disagreements.json"
    dis = json.loads(dis_file.read_text(encoding="utf-8"))
    assert len(dis) == 1
    assert dis[0]["atom_id"] == "a2"
    assert dis[0]["verdict_a"] == "PASS" and dis[0]["verdict_b"] == "FAIL"


def test_repeated_atom_names_stay_in_their_own_task(tmp_path):
    for tid, status in (("T986", "FAIL"), ("T922", "PASS")):
        folder = tmp_path / tid / "H03.A1"
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(json.dumps(
            {"task_id": tid, "atom_id": "H03.A1", "status": status}))
    recs = rj._load_stage_records(tmp_path)[0]
    assert recs["T986", "H03.A1"]["status"] == "FAIL"
    assert recs["T922", "H03.A1"]["status"] == "PASS"


def test_left_and_right_shift_keep_independent_key_codes():
    from app.services.lean_assertion import agent_loop, state_pass
    for fn in (agent_loop.normalise_key, state_pass.normalise_key):
        assert fn("ShiftLeft") == "ShiftLeft"
        assert fn("ShiftRight") == "ShiftRight"
        assert fn("Shift") == "Shift"


def test_strict_child_requires_decoded_pixel_identity():
    from app.services.lean_assertion.cartographer import exact_frame_conflict
    replay = [{"op": "replay_compare", "shots_compared": True, "shots_render_equivalent": True,
               "shot_pixel_diff": [{"diff_px": 1}]}]
    assert exact_frame_conflict({"atom_id": "demo","atom":{"exact_frame_match":True}}, replay)
    assert not exact_frame_conflict({"atom_id": "relaxed"}, replay)
    replay[0]["shot_pixel_diff"] = [{"diff_px": 0}]
    assert not exact_frame_conflict({"atom_id": "demo","atom":{"exact_frame_match":True}}, replay)


def test_only_distinct_verified_complete_votes_count():
    from app.services.lean_assertion.run_discovery import is_valid_route_a_verdict
    vote = dict(slot=1, status="PASS", precondition_verified=True, reasoning="observed",
                confidence="high", evidence_complete=True)
    result = dict(status="PASS", slots=[vote, dict(vote)])
    assert is_valid_route_a_verdict(result) == "UNKNOWN"
    result["slots"][1]["slot"] = 2
    assert is_valid_route_a_verdict(result) == "PASS"
    for flag in ("false", False, None, 1):
        result["slots"][1]["evidence_complete"] = flag
        assert is_valid_route_a_verdict(result) == "UNKNOWN"


def test_unbound_or_changed_scenario_is_not_reusable(tmp_path):
    from app.services.lean_assertion.run_discovery import verify_scenario_sources
    p = tmp_path / "scenarios" / "S1" / "evidence_pack.json"
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    with pytest.raises(ValueError):
        verify_scenario_sources(tmp_path, "new")
    p.write_text(json.dumps({"source_sha256": "new"}))
    verify_scenario_sources(tmp_path, "new")
    with pytest.raises(ValueError):
        verify_scenario_sources(tmp_path, "another")


def test_single_renumbered_final_requires_matching_lock_and_export_metadata(tmp_path):
    from app.services.lean_assertion.run_discovery import verified_single_checkpoint
    p = tmp_path / "checkpoints" / "cp1" / "game" / "index.html"
    p.parent.mkdir(parents=True)
    p.write_text("final")
    digest = build_entries_lock._file_sha256(p)
    assert not verified_single_checkpoint(p, digest)
    (tmp_path / "build.json").write_text(json.dumps(
        dict(checkpoints_retained="final_only", last_round_verified=True)))
    assert verified_single_checkpoint(p, digest)
    assert not verified_single_checkpoint(p, "wrong")
    (tmp_path / "checkpoints" / "cp2").mkdir()
    assert not verified_single_checkpoint(p, digest)


def test_resume_checks_judge_and_effort_even_for_same_html(tmp_path):
    import hashlib
    import pytest
    from app.services.lean_assertion.run_discovery import verify_reused_source
    from app.services.trajectory_evaluator import LOADED_EVALUATOR_SHA256
    entry = tmp_path / "index.html"
    entry.write_bytes(b"game")
    folder = tmp_path / "m" / "stage1_route_a_v5" / "m" / "T901"
    folder.mkdir(parents=True)
    record = {"model": "m", "task_id": "T901", "provenance": {
        "source_sha256": hashlib.sha256(b"game").hexdigest(),
        "evaluator_sha256": LOADED_EVALUATOR_SHA256,
        "judge_model": "judge-test", "judge_effort": "max"}}
    (folder / "summary.json").write_text(json.dumps(record))
    args = tmp_path, "m", "T901", entry
    verify_reused_source(*args, judge_models={"judge-test"}, judge_effort="max")
    with pytest.raises(ValueError):
        verify_reused_source(*args, judge_models={"old-judge"}, judge_effort="max")
    with pytest.raises(ValueError):
        verify_reused_source(*args, judge_models={"judge-test"}, judge_effort="xhigh")
