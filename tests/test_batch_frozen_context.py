"""Exercise both fallback workers with a simulated browser and local judge."""
import asyncio
import json
import os
from unittest.mock import AsyncMock, patch

import pytest

from scripts.score_new_model_hardbench import score_new_model

with patch.dict(os.environ):
    from scripts import run_state_geom_batched as state
    from scripts import run_visual_hybrid_batched as visual


@pytest.fixture(params=[state, visual], ids=["state", "visual"])
def worker(request):
    return request.param


@pytest.fixture
def item(worker, tmp_path):
    entry = tmp_path / "index.html"
    entry.write_text("<html></html>")
    return {
        "atom_id": "a", "task_id": "T901", "parent_id": "p",
        "bucket": "state_only" if worker is state else "pure_visual",
        "evidence_kinds": ["state" if worker is state else "image"],
        "models": {"demo": str(entry)},
        "parent_text": "parent " * 150 + "parent-end",
        "atom": {
            "check": "check " * 60 + "check-end", "when": "start",
            "expect": "counter " * 50 + "expected-end", "do": "press the blue button",
            "tolerance": "one tick", "requires_prompt_context": True,
            "prompt_context": "reference " * 300 + "reference-end",
        },
    }


async def evaluate(worker, root, *items):
    pool = AsyncMock()
    rows = await worker.eval_group("T901", "p", 0, list(items), "demo", root, 4, False, pool)
    pool.release.assert_awaited_once_with("demo", "T901")
    return {row["atom_id"]: row for row in rows}


async def test_frozen_context_survives_explorer_and_judge_summaries(worker, item, tmp_path, monkeypatch):
    prompts = []

    def local_call(prompt, *args, **kwargs):
        prompts.append(prompt)
        answer = {"results": {"a": {"answer": "yes", "confidence": "high", "precondition_verified": True}}}
        return (answer, {}) if worker is state else (answer, {}, 0.0)

    async def explore(**kwargs):
        await kwargs["model_call"]("Explore the page", "demo", 1, call_role="explorer")
        shot = kwargs["shot_dir"] / "after.png"
        shot.write_bytes(b"fixture")
        return {"status": "PASS", "ledger": [
            {"kind": "action", "id": "input", "frame": 1, "payload": {"keys": ["Space"]}},
            {"kind": "screenshot", "id": "image", "frame": 2, "payload": {"path": str(shot)}},
        ]}

    monkeypatch.setattr(worker, "_API_SEM", asyncio.Semaphore(2))
    monkeypatch.setattr(worker, "_call_openai_sync", local_call)
    monkeypatch.setattr(worker.agent_loop, "run_agent", explore)
    strict = {**item, "atom_id": "b", "atom": {"exact_frame_match": True}}
    rows = await evaluate(worker, tmp_path, item, strict)
    assert rows["a"]["status"] == "PASS"
    assert rows["a"]["group"] == rows["a"]["title"] == ""
    assert rows["b"]["status"] == "UNKNOWN"
    assert len(prompts) == 3
    for prompt in prompts:
        for field in ("check", "expect", "when", "do", "prompt_context", "tolerance"):
            assert item["atom"][field] in prompt
        assert item["parent_text"] in prompt
        assert '"b"' not in prompt

    # Unchanged requirements reuse the cache. Changing a reference must invalidate it.
    prompts.clear()
    assert (await evaluate(worker, tmp_path, item))["a"]["status"] == "PASS"
    assert not prompts
    item["atom"]["prompt_context"] = "corrected reference"
    await evaluate(worker, tmp_path, item)
    assert len(prompts) == 3 and all("corrected reference" in prompt for prompt in prompts)
    prompts.clear()
    item["atom"]["tolerance"] = 0
    await evaluate(worker, tmp_path, item)
    assert len(prompts) == 3 and all("tolerance=0" in prompt for prompt in prompts)


@pytest.mark.parametrize(("atom", "reason"), [
    ({"requires_prompt_context": True}, "missing_prompt_context"),
    ({"exact_frame_match": True}, "exact_frame_comparison_unavailable"),
    ({"notes": "阻塞：fixture"}, "blocked_rubric"),
])
async def test_unsupported_requirement_supersedes_stale_pass(worker, item, tmp_path, monkeypatch, atom, reason):
    path = tmp_path / "demo/T901/a/result.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"status": "PASS"}')
    explore = AsyncMock()
    monkeypatch.setattr(worker.agent_loop, "run_agent", explore)
    item["atom"] = atom
    row = (await evaluate(worker, tmp_path, item))["a"]
    assert row["status"] == "UNKNOWN" and row["reason"] == reason
    assert json.loads(path.read_text()) == row
    explore.assert_not_awaited()


def test_offline_scoring_cannot_revive_an_unverified_pixel_match(worker, item, tmp_path):
    item["atom"]["exact_frame_match"] = True
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([item]))
    path = tmp_path / "legacy/demo/T901/a/result.json"
    path.parent.mkdir(parents=True)
    slot = {"status": "PASS", "precondition_verified": True, "confidence": "high"}
    path.write_text(json.dumps({
        "task_id": "T901", "atom_id": "a", "status": "PASS", "slots": [slot, slot],
    }))
    key = "stage3_state_dir" if worker is state else "stage3_visual_dir"
    report = score_new_model(manifest, "demo", **{key: tmp_path / "legacy"})
    assert report["new_model_source_breakdown"] == {"UNKNOWN": 1}
