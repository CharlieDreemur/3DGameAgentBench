"""Offline checks for supplied packs and the public scoring API."""
import asyncio
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.routers import eval_router, folder_eval_router
from app.services import orchestrator, scene_evaluation
from app.services.lean_assertion import cartographer
from app.services.rubric_specification import (
    CANDIDATE_SCHEMA,
    bind_frozen_pack,
    select_parents,
    specification_hash,
    validate_rubric_specification,
)
from app.services.trajectory_evaluator import LOADED_EVALUATOR_SHA256, evaluator_files


@pytest.fixture
def supplied_pack():
    request = {
        "checkpoint": 1, "task_prompt": "Show the counter.", "history": [],
        "rubrics": [{"id": "p", "text": "Counter visible", "weight": 2.0}],
    }
    criteria = [{"id": "p", "description": "Counter visible", "weight": 2.0, "rubric_track": "public"}]
    atom = {
        "id": "p.1", "requirement_id": "r", "dimension": "VISUAL", "category": "UI",
        "template": {"property": "visibility", "observable": "counter", "numeric_mode": None,
                     "temporal_mode": None, "throughout": False},
        "role": "NEW", "role_reason": "First round", "shared_execution_id": None, "open_questions": [],
        "source_refs": [{"kind": "rubric", "checkpoint": 1, "criterion_id": "p",
                         "quote": "Counter visible", "purpose": "requirement", "supports": "visibility"}],
        "contract": {
            "target": {"description": "counter", "identity_rule": "counter label"},
            "conditions": [], "input_or_trigger": "open", "expected": "visible",
            "evidence": [{"kind": "image", "requirement": "initial frame"}],
            "observation": {"start": "open", "end": "ready", "clock": None, "sampling": None},
            "tolerance": {"value": None, "basis": "qualitative"}, "cases": [],
        },
    }
    row = {
        "criterion_id": "p", "original_text": "Counter visible", "weight": 2.0,
        "requirements": [{"id": "r", "source_quote": "Counter visible", "observable": "counter"}],
        "atoms": [atom], "unresolved": [],
    }
    candidate = {
        "schema": CANDIDATE_SCHEMA,
        "source": {"schema": "rubric-decomposition/v1", "task": "local", "sha256": "1" * 64},
        "input_sha256": specification_hash({"request": request, "parent_tracks": {"p": "public"}}),
        "detailed_rubrics": {"checkpoint": 1, "rubrics": [row]},
    }
    return candidate, request, criteria


def test_binding_preserves_supplied_rows_and_has_no_review(supplied_pack):
    candidate, request, criteria = supplied_pack
    spec = bind_frozen_pack(candidate, request, criteria)
    assert spec["assurance_mode"] == "frozen_pack"
    assert spec["candidate_sha256"] == specification_hash(candidate)
    assert spec["detailed_rubrics"] == candidate["detailed_rubrics"]
    assert not {"semantic_review", "semantic_audit", "joint_audit", "harness"} & spec.keys()
    request["task_prompt"] = "Modified"
    candidate["detailed_rubrics"]["rubrics"].clear()
    assert spec["input"]["task_prompt"] == "Show the counter."
    assert validate_rubric_specification(spec, criteria) == spec


@pytest.mark.parametrize("key", ["input", "scope", "track", "atom", "source", "audit", "weight"])
def test_binding_rejects_drift_and_false_review_claims(supplied_pack, key):
    candidate, request, criteria = supplied_pack
    spec = bind_frozen_pack(candidate, request, criteria)
    if key == "input":
        spec["input"]["task_prompt"] = "Replaced"
    elif key == "scope":
        criteria.clear()
    elif key == "track":
        spec["parent_tracks"]["p"] = "hidden"
    elif key == "atom":
        spec["detailed_rubrics"]["rubrics"][0]["atoms"][0]["contract"]["expected"] = "absent"
    elif key == "source":
        spec["source"]["sha256"] = "2" * 64
    elif key == "audit":
        spec["semantic_review"] = {"rubrics": []}
    elif key == "weight":
        criteria[0]["weight"] = 7
    with pytest.raises(ValueError):
        validate_rubric_specification(spec, criteria)


def test_parent_worker_keeps_the_full_scoring_denominator(supplied_pack):
    candidate, request, criteria = supplied_pack
    request["rubrics"].append({**request["rubrics"][0], "id": "q"})
    criteria.append({**criteria[0], "id": "q", "rubric_track": "hidden"})
    row = deepcopy(candidate["detailed_rubrics"]["rubrics"][0])
    row["criterion_id"] = "q"
    row["atoms"][0]["id"] = "q.1"
    row["atoms"][0]["source_refs"][0]["criterion_id"] = "q"
    candidate["detailed_rubrics"]["rubrics"].append(row)
    candidate["input_sha256"] = specification_hash({
        "request": request, "parent_tracks": {"p": "public", "q": "hidden"},
    })
    spec = bind_frozen_pack(candidate, request, criteria)
    selected = select_parents(spec, ["q"])
    assert selected["source_specification_sha256"] == specification_hash(spec)
    assert selected["input"] == spec["input"]
    assert selected["detailed_rubrics"]["rubrics"] == [row]
    assert validate_rubric_specification(selected, criteria) == selected


def test_context_is_bound_to_one_atom_and_missing_context_blocks_judgment():
    item = {"atom_id": "a", "bucket": "state_only", "atom": {"requires_prompt_context": True}}
    pack = {"atom_ids": ["a"], "events": [], "scenario_id": "s"}

    async def no_model(*args):
        pytest.fail("Missing required context must be handled before voting")

    verdict = asyncio.run(cartographer.judge_scenario_atoms(pack, {"a": item}, no_model))["a"]
    assert (verdict["status"], verdict["reason"]) == ("UNKNOWN", "missing_prompt_context")
    assert cartographer.blocked_rubric(item)
    item["atom"].update(prompt_context="Use the first frame.", notes="private note")
    prompt = cartographer.format_atom_requirement(item)
    assert "Use the first frame." in prompt and "private note" not in prompt
    assert not cartographer.blocked_rubric(item)


def test_frame_comparison_accepts_an_explicit_exact_match_flag():
    events = [{"op": "replay_compare", "shots_compared": True, "shot_pixel_diff": [{"diff_px": 1}]}]
    assert cartographer.exact_frame_conflict({"atom": {"exact_frame_match": True}}, events)
    assert not cartographer.exact_frame_conflict({"atom": {}}, events)


def test_public_api_can_score_and_rejudge_without_a_model(tmp_path, monkeypatch, supplied_pack):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'arena.db'}")
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def setup():
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    async def session():
        async with factory() as db:
            yield db

    async def background(task_id, *, allow_legacy=False):
        await orchestrator.run_rejudge(task_id, factory, allow_legacy=allow_legacy)

    calls = []

    async def evaluate(**kwargs):
        calls.append(kwargs["rubric_specification"])
        return [{
            "criterion_id": "p", "passed": True, "evidence_type": "scene_harness", "scene_status": "PASS",
            "diagnostics": [{"id": "p.1", "status": "PASS"}], "judgments_completed": True,
            "judge_reasoning": "Local mock result",
        }], {"directory": "test"}

    asyncio.run(setup())
    monkeypatch.setattr(settings, "sandbox_dir", tmp_path / "sandbox")
    monkeypatch.setattr(settings, "api_token", None)
    monkeypatch.delenv("ARENA_JUDGE_TRANSPORT", raising=False)
    monkeypatch.setitem(app.dependency_overrides, get_db, session)
    monkeypatch.setattr(folder_eval_router, "_rejudge_in_background", background)
    monkeypatch.setattr(eval_router, "_rejudge_in_background", background)
    monkeypatch.setattr(scene_evaluation, "evaluate_scenes", evaluate)
    game = tmp_path / "game"
    game.mkdir()
    (game / "index.html").write_text("<p>Counter</p>", encoding="utf-8")
    spec = bind_frozen_pack(*supplied_pack)
    body = {
        "root": str(game), "entries": ["index.html"], "criteria": supplied_pack[2],
        "prompt": spec["input"]["task_prompt"], "scoring_mode": "scene_harness",
        "rubric_specification": spec, "evaluator_sha256": LOADED_EVALUATOR_SHA256,
    }
    client = TestClient(app)
    try:
        root = Path(__file__).resolve().parents[1]
        assert all((root / file).is_file() for file in evaluator_files())
        response = client.get("/api/folder-eval/evaluator")
        assert response.json() == {"evaluator_sha256": LOADED_EVALUATOR_SHA256}
        assert client.post("/api/folder-eval/bound", json={**body, "unknown_option": True}).status_code == 422
        assert client.post("/api/folder-eval/bound", json={**body, "prompt": "changed"}).status_code == 400
        response = client.post("/api/folder-eval/bound", json=body)
        assert response.status_code == 200, response.text
        result_url = f"/api/eval/{response.json()['id']}"
        result = client.get(result_url).json()
        assert result["status"] == "completed"
        assert result["rubric_specification_sha256"] == specification_hash(spec)
        assert result["runs"][0]["score"] == 1.0
        assert client.post(f"{result_url}/rejudge").status_code == 200
        assert calls == [spec, spec]
    finally:
        client.close()
        asyncio.run(engine.dispose())


def test_cartographer_source_is_limited_to_bundled_game_files(tmp_path):
    game = tmp_path / "game"
    game.mkdir()
    entry = game / "index.html"
    entry.write_text('<script src="../other.js"></script>', encoding="utf-8")
    (tmp_path / "other.js").write_text("const unrelated = 1", encoding="utf-8")
    (game / "bundled.js").write_text("const counter = 1", encoding="utf-8")
    source = cartographer._prepare_clean_source(entry)
    assert "unrelated" not in source
    assert "const counter = 1" in source
