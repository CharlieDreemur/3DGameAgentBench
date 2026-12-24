"""Stage-2 runtime context: every atom of a batch gets its own Stage-1 scenario timeline and screenshots."""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import pytest

from scripts.hardbench_release import source_evidence as s2v31


def _png() -> bytes:
    raw = b"\x00\xff\x00\x00"
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _scenario(task_dir: Path, sid: str, atom_ids: list[str], n_shots: int, n_events: int = 3) -> None:
    sc = task_dir / "scenarios" / sid
    (sc / "shots").mkdir(parents=True)
    shots = []
    for i in range(n_shots):
        name = f"{i + 1:02d}-{sid}-frame.png"
        (sc / "shots" / name).write_bytes(_png())
        shots.append({"file": name, "frame": i * 10, "label": f"{sid} {i}", "path": str(sc / "shots" / name)})
    events = [{"frame": i * 10, "op": "inspect", "label": f"{sid}_{i}",
               "arena_state": {"step": i, "note": f"{sid}-{i}-" + "x" * 400}} for i in range(n_events)]
    pack = {"scenario_id": sid, "description": sid, "atom_ids": atom_ids, "events": events, "shots": shots, "errors": []}
    (sc / "evidence_pack.json").write_text(json.dumps(pack), encoding="utf-8")


def _atom_result(task_dir: Path, atom_id: str, sid: str) -> None:
    d = task_dir / "atoms" / s2v31._safe(atom_id)
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"atom_id": atom_id, "scenario_id": sid, "status": "UNKNOWN"}), encoding="utf-8")


def _task_dir(tmp_path: Path) -> Path:
    return tmp_path / "stage1_route_a_v5" / "model_a" / "T963"


def test_a_visual_atom_gets_its_own_screenshots_when_another_scenario_sorts_first(tmp_path):
    td = _task_dir(tmp_path)
    _scenario(td, "B1_S_first", ["T963.cp10.H04.a01"], n_shots=17)
    _scenario(td, "B1_S_second", ["T963.cp10.C10#1.a01"], n_shots=5)
    _scenario(td, "B1_S_second_r2", ["T963.cp10.C10#1.a01"], n_shots=5)
    _atom_result(td, "T963.cp10.C10#1.a01", "B1_S_second_r2")
    atoms = [{"atom_id": "T963.cp10.C10#1.a01", "parent_id": "C10#1", "has_visual": True},
             {"atom_id": "T963.cp10.H04.a01", "parent_id": "H04", "has_visual": True}]

    text, paths, manifest, tier = s2v31.load_runtime_context_clean([td], atoms)

    dirs = [p.parent.parent.name for p in paths]
    assert tier == "exact_or_parent"
    assert dirs.count("B1_S_second_r2") == 3 and dirs.count("B1_S_first") == 3
    assert dirs[0] == "B1_S_second_r2"  # the scenario the atom's own Stage-1 verdict came from
    assert len(paths) == 6 and "B1_S_second_r2 0" in manifest
    assert "Scenario B1_S_second_r2" in text and "Scenario B1_S_first" in text


def test_every_atom_keeps_its_own_complete_timeline_under_the_character_cap(tmp_path):
    td = _task_dir(tmp_path)
    for sid in ("A1_S_big", "A2_S_big", "A3_S_big", "A4_S_big"):
        _scenario(td, sid, ["T963.cp10.H01.a01"], n_shots=0, n_events=30)
    _scenario(td, "Z9_S_own", ["T963.cp10.H09.a01"], n_shots=0, n_events=30)
    atoms = [{"atom_id": "T963.cp10.H01.a01", "parent_id": "H01", "has_visual": False},
             {"atom_id": "T963.cp10.H09.a01", "parent_id": "H09", "has_visual": False}]

    text, paths, _, _ = s2v31.load_runtime_context_clean([td], atoms)

    assert paths == []
    own = text.index("Scenario Z9_S_own")
    assert "Z9_S_own_29" in text[own:]  # the last event of the late scenario survives the 36,000-character cap
    assert text.index("Scenario A1_S_big") < own < text.index("Scenario A2_S_big")


def test_a_batch_that_already_carries_its_own_evidence_is_left_unchanged(tmp_path, monkeypatch):
    td = _task_dir(tmp_path)
    _scenario(td, "B1_S_hud", ["T963.cp10.H02.a01"], n_shots=9)
    _scenario(td, "B2_S_menu", ["T963.cp10.H03.a01"], n_shots=2)
    atoms = [{"atom_id": "T963.cp10.H02.a01", "parent_id": "H02", "has_visual": True},
             {"atom_id": "T963.cp10.H03.a01", "parent_id": "H03", "has_visual": False}]

    def _never(*a, **k):
        raise AssertionError("fair rebuild must not run when nothing is starved")

    monkeypatch.setattr(s2v31, "_fair_runtime_context", _never)
    text, paths, _, _ = s2v31.load_runtime_context_clean([td], atoms)

    assert [p.name for p in paths] == [f"{i:02d}-B1_S_hud-frame.png" for i in (1, 3, 4, 6, 7, 9)]
    assert text.index("Scenario B1_S_hud") < text.index("Scenario B2_S_menu")


@pytest.mark.parametrize("n_visual, expected", [(3, 9), (4, 12)])
def test_several_visual_atoms_with_different_scenarios_get_three_frames_each(tmp_path, n_visual, expected):
    td = _task_dir(tmp_path)
    _scenario(td, "A0_S_first", ["T963.cp10.H00.a01"], n_shots=12)
    atoms = [{"atom_id": "T963.cp10.H00.a01", "parent_id": "H00", "has_visual": True}]
    for i in range(1, n_visual):
        _scenario(td, f"B{i}_S_scene", [f"T963.cp10.H0{i}.a01"], n_shots=8)
        atoms.append({"atom_id": f"T963.cp10.H0{i}.a01", "parent_id": f"H0{i}", "has_visual": True})

    _, paths, _, _ = s2v31.load_runtime_context_clean([td], atoms)

    dirs = [p.parent.parent.name for p in paths]
    assert len(paths) == expected
    assert all(dirs.count(d) == 3 for d in set(dirs)) and len(set(dirs)) == n_visual
