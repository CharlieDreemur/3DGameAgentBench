"""Offline dry-run tests for the new-model 3-stage HardBench-Core cascade & scorer."""
from __future__ import annotations

import json
from pathlib import Path

from app.services.lean_assertion.run_discovery import (
    discover_model_entries,
    inject_model_entries,
    is_valid_legacy_verdict,
    is_valid_route_a_verdict,
    load_decided_atoms_from_dirs,
)
from scripts.score_new_model_hardbench import score_new_model


def _make_slot(status: str, *, slot: int = 1, pv: bool = True, conf: str = "high", reasoning: str = "verified"):
    return {
        "status": status, "slot": slot, "evidence_complete": True,
        "precondition_verified": pv,
        "confidence": conf,
        "reasoning": reasoning,
    }


def test_discover_and_inject_highest_checkpoint(tmp_path: Path):
    cp2 = tmp_path / "T908" / "builds" / "checkpoints" / "cp2" / "game" / "index.html"
    cp9 = tmp_path / "T908" / "builds" / "checkpoints" / "cp9" / "game" / "index.html"
    cp2.parent.mkdir(parents=True)
    cp9.parent.mkdir(parents=True)
    cp2.write_text("<html>cp2</html>", encoding="utf-8")
    cp9.write_text("<html>cp9</html>", encoding="utf-8")

    entries = discover_model_entries(tmp_path, model_name="new_model_x")
    assert entries == {"T908": str(cp9)}

    items = [{"task_id": "T908", "atom_id": "A1"}, {"task_id": "T999", "atom_id": "A2"}]
    assert inject_model_entries(items, "new_model_x", entries) == 1
    assert items[0]["models"]["new_model_x"] == str(cp9)
    assert "models" not in items[1]


def test_fail_closed_validators_and_skip_decided(tmp_path: Path):
    # Route A PASS/FAIL validators
    assert is_valid_route_a_verdict({"status": "PASS", "slots": [_make_slot("PASS"), _make_slot("PASS", slot=2)]}) == "PASS"
    assert is_valid_route_a_verdict({"status": "FAIL", "slots": [_make_slot("FAIL", conf="medium"), _make_slot("FAIL", slot=2, conf="high")]}) == "UNKNOWN"
    assert is_valid_route_a_verdict({"status": "FAIL", "slots": [_make_slot("FAIL"), _make_slot("FAIL", slot=2)]}) == "FAIL"

    # Legacy validator rejects hook FAIL and non-unanimous 3-slot FAIL
    assert is_valid_legacy_verdict({"status": "FAIL", "used_precondition_hook": True, "slots": [_make_slot("FAIL")] * 3}) == "UNKNOWN"
    assert is_valid_legacy_verdict({"status": "FAIL", "slots": [_make_slot("FAIL"), _make_slot("FAIL", slot=2), _make_slot("UNKNOWN")]}) == "UNKNOWN"
    assert is_valid_legacy_verdict({"status": "FAIL", "slots": [_make_slot("FAIL")] * 3}) == "FAIL"

    # load_decided_atoms_from_dirs skips archived/UNKNOWN and picks decided PASS/FAIL
    s1 = tmp_path / "stage1"
    rf_ok = s1 / "new_m" / "T908" / "atoms" / "A1" / "result.json"
    rf_ok.parent.mkdir(parents=True)
    rf_ok.write_text(json.dumps({"task_id": "T908", "atom_id": "A1", "status": "PASS", "slots": [_make_slot("PASS"), _make_slot("PASS", slot=2)]}), encoding="utf-8")

    rf_unk = s1 / "new_m" / "T908" / "atoms" / "A2" / "result.json"
    rf_unk.parent.mkdir(parents=True)
    rf_unk.write_text(json.dumps({"task_id": "T908", "atom_id": "A2", "status": "UNKNOWN", "slots": []}), encoding="utf-8")

    decided = load_decided_atoms_from_dirs([s1], "new_m")
    assert decided == {("T908", "A1")}


def test_score_new_model_preserves_frozen_tiers(tmp_path: Path):
    manifest = [
        {
            "bench_tier": "T1_disc_5of5",
            "task_id": "T908",
            "atom_id": "A1",
            "bucket": "visual_hybrid",
            "verdicts": {"model_a": "PASS", "model_b": "FAIL"},
            "sources": {"model_a": ["route_a_v5"], "model_b": ["route_a_v5"]},
        },
        {
            "bench_tier": "T1_disc_5of5",
            "task_id": "T908",
            "atom_id": "A2",
            "bucket": "state_only",
            "verdicts": {"model_a": "PASS", "model_b": "PASS"},
            "sources": {"model_a": ["route_a_v5"], "model_b": ["route_a_v5"]},
        },
        {
            "bench_tier": "T2_disc_4of5",
            "task_id": "T919",
            "atom_id": "B1",
            "bucket": "visual_hybrid",
            "verdicts": {"model_a": "FAIL", "model_b": "UNKNOWN"},
            "sources": {"model_a": ["route_a_v5"], "model_b": []},
        },
    ]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    s1 = tmp_path / "s1"
    s2 = tmp_path / "s2"
    s3_vis = tmp_path / "s3_vis"

    # A1 decided in Stage 1 (PASS)
    p1 = s1 / "m6" / "T908" / "atoms" / "A1" / "result.json"
    p1.parent.mkdir(parents=True)
    p1.write_text(json.dumps({"task_id": "T908", "atom_id": "A1", "status": "PASS", "slots": [_make_slot("PASS"), _make_slot("PASS", slot=2)]}), encoding="utf-8")

    # A2 decided in Stage 2 (FAIL)
    p2 = s2 / "m6" / "T908" / "A2" / "result.json"
    p2.parent.mkdir(parents=True)
    p2.write_text(json.dumps({"task_id": "T908", "atom_id": "A2", "status": "FAIL", "slots": [_make_slot("FAIL"), _make_slot("FAIL", slot=2)]}), encoding="utf-8")

    # B1 decided in Stage 3 visual (PASS)
    p3 = s3_vis / "m6" / "T919" / "B1" / "result.json"
    p3.parent.mkdir(parents=True)
    p3.write_text(json.dumps({"task_id": "T919", "atom_id": "B1", "status": "PASS", "slots": [_make_slot("PASS")] * 3}), encoding="utf-8")

    out_dir = tmp_path / "scores"
    rep = score_new_model(
        manifest_path,
        "m6",
        stage1_dir=s1,
        stage2_dir=s2,
        stage3_visual_dir=s3_vis,
        out_dir=out_dir,
    )
    assert rep["tier_counts"] == {"T1": 2, "T1+T2": 3, "T1+T2+T3": 3}
    assert rep["new_model_source_breakdown"] == {"route_a_v5": 1, "hybrid_v2": 1, "legacy_visual": 1}
    m6_t1 = next(r for r in rep["leaderboards"]["T1"] if r["model"] == "m6")
    assert (m6_t1["PASS"], m6_t1["FAIL"], m6_t1["UNKNOWN"]) == (1, 1, 0)
    assert (out_dir / "HARDBENCH_LEADERBOARD_m6.md").is_file()


def test_discover_model_entries_isolates_missing_tasks_across_sibling_models(tmp_path: Path):
    m1_t1 = tmp_path / "model_a" / "T908" / "cp5" / "index.html"
    m2_t1 = tmp_path / "model_b" / "T908" / "cp5" / "index.html"
    m2_t2 = tmp_path / "model_b" / "T913" / "cp5" / "index.html"
    for p in (m1_t1, m2_t1, m2_t2):
        p.parent.mkdir(parents=True)
        p.write_text("<html></html>", encoding="utf-8")

    entries_a = discover_model_entries(tmp_path, model_name="model_a")
    assert entries_a == {"T908": str(m1_t1)}
    assert "T913" not in entries_a

    # Nonexistent/misspelled model_name must fail closed with empty dict (zero cross-model leak)
    assert discover_model_entries(tmp_path, model_name="nonexistent_typo") == {}


def test_duplicate_results_keep_conflict_after_third_verdict(tmp_path):
    from scripts.score_new_model_hardbench import _load_channel_map

    for i, status in enumerate(["PASS", "FAIL", "PASS"]):
        path = tmp_path / "demo" / "T901" / str(i) / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "task_id": "T901", "atom_id": "A1", "status": status,
            "slots": [_make_slot(status), _make_slot(status, slot=2)],
        }))
    assert _load_channel_map(tmp_path, "demo") == {("T901", "A1"): "CONFLICT"}


def test_source_discovery_limits_files_to_submitted_game(tmp_path):
    from scripts.hardbench_release.source_evidence import _discover_local_js_files

    game = tmp_path / "game"
    game.mkdir()
    outside = tmp_path / "other.js"
    outside.write_text("const outside = 1")
    (game / "linked.js").symlink_to(outside)
    source = game / "game.js"
    source.write_text("const inside = 1")
    entry = game / "index.html"
    entry.write_text('<script src="../other.js"></script><script src="linked.js"></script>')
    assert _discover_local_js_files(entry, entry.read_text()) == [source.resolve()]
