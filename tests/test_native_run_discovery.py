"""Ensure a native result is identified by its receipt and exact completed rounds."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.services.lean_assertion.run_discovery import discover_model_entries


def _page(entry: Path) -> Path:
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text("<html>game</html>", encoding="utf-8")
    return entry


def _batch(root, adapter="tool+alpha", batch="batch-a", task="T901", rounds=2, **fields):
    target = root / task / adapter / batch
    target.mkdir(parents=True)
    receipt = {
        "schema_version": 1, "batch_id": batch, "run_id": batch, "game_name": task,
        "adapter_id": adapter, "status": "completed", "total_rounds": rounds,
        "completed_rounds": list(range(1, rounds + 1)), **fields,
    }
    (target / "run.json").write_text(json.dumps(receipt))
    for number in range(1, rounds + 1):
        _page(target / "checkpoints" / f"cp{number}" / "index.html")
    return target


def test_native_task_matches_adapter_receipt_and_ignores_other_games(tmp_path):
    chosen = _batch(tmp_path)
    other = _batch(tmp_path, adapter="tool+beta", rounds=4)
    _batch(tmp_path, adapter="tool+gamma", status="failed")
    _page(chosen / "final" / "cp100" / "index.html")
    _page(chosen / "checkpoints" / "cp2" / "rounds" / "cp9" / "index.html")
    _page(tmp_path / "T901" / "old" / "cp999" / "index.html")
    for name, target, cp in [("tool+alpha", chosen, 2), ("tool+beta", other, 4)]:
        assert discover_model_entries(tmp_path, name) == {
            "T901": str(target / "checkpoints" / f"cp{cp}" / "index.html")}
    assert discover_model_entries(tmp_path, "alpha") == {}
    with pytest.raises(ValueError, match="adapter_id"):
        discover_model_entries(tmp_path)


def test_directory_name_is_not_an_adapter_receipt(tmp_path):
    _batch(tmp_path, adapter_id="tool+other")
    assert discover_model_entries(tmp_path, "tool+alpha") == {}


@pytest.mark.parametrize("status", ["failed", "completed"])
def test_multiple_batches_must_be_separated_by_run_root(tmp_path, status):
    _batch(tmp_path)
    _batch(tmp_path, batch="batch-b", status=status)
    with pytest.raises(ValueError, match="Multiple native batches.*separate --runs-dir"):
        discover_model_entries(tmp_path, "tool+alpha")


@pytest.mark.parametrize("fields", [
    {"status": "failed"}, {"status": "running"}, {"status": "partial"},
    {"completed_rounds": [2]}, {"completed_rounds": [1, 1]}, {"completed_rounds": [True, 2]},
    {"total_rounds": 3}, {"total_rounds": True}, {"game_name": "T902"}, {"batch_id": "other"},
])
def test_incomplete_or_misplaced_batch_is_never_scored(tmp_path, fields):
    _batch(tmp_path, **fields)
    with pytest.raises(ValueError, match="separate --runs-dir"):
        discover_model_entries(tmp_path, "tool+alpha")


@pytest.mark.parametrize("number", [1, 2])
def test_missing_checkpoint_cannot_fall_back_to_final_or_another_round(tmp_path, number):
    target = _batch(tmp_path)
    cp = target / "checkpoints" / f"cp{number}"
    (cp / "index.html").unlink()
    _page(target / "final" / "index.html")
    _page(cp / "rounds" / "cp9" / "index.html")
    with pytest.raises(ValueError, match="checkpoint.*separate --runs-dir"):
        discover_model_entries(tmp_path, "tool+alpha")


@pytest.mark.parametrize("relative", ["rounds/cp2/index.html", "cp2/index.html", "game/index.html"])
def test_native_nested_final_with_manifest(tmp_path, relative):
    target = _batch(tmp_path)
    cp = target / "checkpoints" / "cp2"
    (cp / "index.html").unlink()
    entry = _page(cp / relative)
    (cp / ".manifest.json").write_text(json.dumps({
        "round_position": 2, "entry_path": relative,
        "files": [{"path": relative, "sha256": hashlib.sha256(entry.read_bytes()).hexdigest()}],
    }))
    assert discover_model_entries(tmp_path, "tool+alpha") == {"T901": str(entry)}
    entry.write_text("replaced")
    with pytest.raises(ValueError, match="hash mismatch"):
        discover_model_entries(tmp_path, "tool+alpha")


def test_legacy_layouts_keep_checkpoint_ranking(tmp_path):
    _page(tmp_path / "T901" / "builds" / "checkpoints" / "cp1" / "game" / "index.html")
    final = _page(tmp_path / "T901" / "builds" / "checkpoints" / "cp3" / "game" / "index.html")
    model = _page(tmp_path / "demo" / "U901" / "checkpoints" / "cp1" / "index.html")
    model.with_name("run.json").write_text("{}")
    _page(tmp_path / "other" / "U901" / "checkpoints" / "cp9" / "index.html")
    assert discover_model_entries(tmp_path, "demo") == {"T901": str(final), "U901": str(model)}


def test_invalid_json_cannot_fall_back_to_recursive_html_search(tmp_path):
    target = _batch(tmp_path)
    (target / "run.json").write_text("{")
    with pytest.raises(ValueError, match="Invalid native metadata"):
        discover_model_entries(tmp_path, "tool+alpha")
