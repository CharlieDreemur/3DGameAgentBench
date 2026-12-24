import hashlib
import json
from copy import deepcopy

import pytest

from app.services import folder_eval
from app.services.atomic_scene import _evidence_gap
from scripts.evidence_routing import NATIVE_EVENT_LOG_REQUIREMENT, STATE_TRANSITION_EVENT_REQUIREMENT
from scripts.pack_reader import PROJECTION_SCHEMA, prepare_trajectory


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "game"
    source = {"schema_version": "rubric-decomposition/v1", "task_key": "T901",
              "title": "Game", "rounds": []}
    bindings = {"root": "game", "isolated_checkpoints": True, "rounds": []}
    for cp, entry in [(1, "cp01/index.html"), (2, "cp02/rounds/cp2/index.html")]:
        page = root / entry
        page.parent.mkdir(parents=True)
        page.write_text("<html></html>", encoding="utf-8")
        prompt = tmp_path / f"prompt-{cp}.txt"
        prompt.write_text("Player is visible.", encoding="utf-8")
        pid = f"C{cp}#1"
        atom = {"atom_id": f"T901.cp{cp}.{pid}.a01", "parent_id": pid,
                "text": "Player is visible.", "check": "Look for the player.", "when": "After loading.",
                "do": "Open the game.", "expect": "Player is visible.", "evidence": ["image"],
                "source_quote": "Player is visible."}
        source["rounds"].append({"round": cp, "parents": [
            {"parent_id": pid, "parent_text": "Player is visible.", "weight": 2, "atoms": [atom]}
        ], "hidden_parents": []})
        bindings["rounds"].append({"checkpoint": cp, "entry": entry, "prompt_file": prompt.name})
    return write_json(tmp_path / "source.json", source), root, bindings


def test_isolated_checkpoints_apply_resource_cap_per_checkpoint(tmp_path, package, monkeypatch):
    source, root, bindings = package
    monkeypatch.setattr(folder_eval, "MAX_BYTES", len("<html></html>"))
    path = write_json(tmp_path / "bindings.json", bindings)
    output = tmp_path / "inputs"

    manifest = json.loads(prepare_trajectory(source, path, output).read_text(encoding="utf-8"))

    assert manifest["isolated_checkpoints"] is True
    assert manifest["root"] == str(root)
    assert [item["entry"] for item in manifest["rounds"]] == [
        item["entry"] for item in bindings["rounds"]]
    assert all((output / item["rubric_candidate_file"]).is_file() for item in manifest["rounds"])
    report = json.loads((output / "import-audit.json").read_text(encoding="utf-8"))
    assert report["semantic_review"] == report["evidence_capture"] == "NOT_RUN"
    assert report["formal_ranking"] is False

    del bindings["isolated_checkpoints"]
    write_json(path, bindings)
    with pytest.raises(ValueError, match="2 GiB"):
        prepare_trajectory(source, path, tmp_path / "shared-inputs")

    (root / "cp01" / "asset.js").write_text("0", encoding="utf-8")
    bindings["isolated_checkpoints"] = True
    write_json(path, bindings)
    with pytest.raises(ValueError, match="2 GiB"):
        prepare_trajectory(source, path, tmp_path / "oversized-inputs")


@pytest.mark.parametrize(("entry", "message"), [
    ("cp02/rounds/cp2/index.html", "own cp01/"),
    ("cp01/../cp02/rounds/cp2/index.html", "missing actual game entry"),
    ("cp01/missing.html", "missing actual game entry"),
])
def test_isolated_checkpoints_require_entry_inside_own_directory(tmp_path, package, entry, message):
    source, _, bindings = package
    bindings["rounds"][0]["entry"] = entry
    path = write_json(tmp_path / "bindings.json", bindings)
    output = tmp_path / "inputs"

    with pytest.raises(ValueError, match=message):
        prepare_trajectory(source, path, output)
    assert not output.exists()


def test_isolated_checkpoints_do_not_follow_symlinked_checkpoint_root(tmp_path, package):
    source, root, bindings = package
    original = root / "cp01"
    outside = original.rename(tmp_path / "outside")
    original.symlink_to(outside, target_is_directory=True)
    path = write_json(tmp_path / "bindings.json", bindings)

    with pytest.raises(ValueError, match="own cp01/"):
        prepare_trajectory(source, path, tmp_path / "inputs")


def test_shared_checkpoint_root_remains_default(tmp_path, package):
    source, root, bindings = package
    del bindings["isolated_checkpoints"]
    (root / "index.html").write_text("<html></html>", encoding="utf-8")
    for item in bindings["rounds"]:
        item["entry"] = "index.html"
    path = write_json(tmp_path / "bindings.json", bindings)

    manifest = json.loads(prepare_trajectory(source, path, tmp_path / "inputs").read_text(encoding="utf-8"))
    assert "isolated_checkpoints" not in manifest
    assert [item["entry"] for item in manifest["rounds"]] == ["index.html", "index.html"]


@pytest.mark.parametrize("defect", [None, "missing", "digest", "history", "field", "clean", "unknown"])
def test_pack_projection_only_rewrites_bound_historical_fields(tmp_path, package, defect):
    source, _, bindings = package
    original = json.loads(source.read_text(encoding="utf-8"))
    atom = original["rounds"][0]["parents"][0]["atoms"][0]
    atom["do"] = "Synthetic historical entry: GPT-99 would_fail."
    if defect == "clean":
        atom["do"] = "Open the page."
    write_json(source, original)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    replacement = {"do": "Open the page."}
    if defect == "history":
        replacement["do"] = "GPT-99 scored it."
    if defect == "field":
        replacement["expect"] = "Some other outcome."
    replacements = {atom["atom_id"]: replacement}
    if defect == "unknown":
        replacements["inactive.fixture.atom"] = {"do": "Open the page."}
    projection = write_json(tmp_path / "blind-projections.json", {
        "schema": PROJECTION_SCHEMA, "tasks": {
            "T901": {"source_sha256": "mismatch" if defect == "digest" else source_sha,
                     "replacements": replacements},
        },
    })
    if defect != "missing":
        bindings["projection_file"] = projection.name
    path = write_json(tmp_path / "bindings.json", bindings)
    output = tmp_path / "inputs"

    if defect:
        with pytest.raises(ValueError):
            prepare_trajectory(source, path, output)
        assert not output.exists()
        return
    manifest = json.loads(prepare_trajectory(source, path, output).read_text(encoding="utf-8"))
    assert "projection_file" not in manifest
    candidate = (output / manifest["rounds"][0]["rubric_candidate_file"]).read_text(encoding="utf-8")
    assert "GPT-99" not in candidate
    assert '"input_or_trigger": "Open the page."' in candidate
    audit = json.loads((output / "import-audit.json").read_text(encoding="utf-8"))
    assert audit["projection_sha256"] == hashlib.sha256(projection.read_bytes()).hexdigest()
    assert audit["rounds"][0]["atoms"][0]["rewritten_fields"] == ["do"]


@pytest.mark.parametrize(("notes", "reason"), [
    ("判负须附代码佐证", "Conditional source proof for FAIL"),
    ("proposed method: source-only, awaiting authorization", "Source-only method is explicitly proposed"),
])
def test_unresolved_evidence_policy_keeps_parent_and_atom_accountable(tmp_path, package, notes, reason):
    source, _, bindings = package
    original = json.loads(source.read_text(encoding="utf-8"))
    parent = original["rounds"][0]["parents"].pop()
    original["rounds"][0]["hidden_parents"].append(parent)
    atom = parent["atoms"][0]
    atom["notes"] = notes
    write_json(source, original)

    path = write_json(tmp_path / "bindings.json", bindings)
    output = tmp_path / "inputs"
    manifest = json.loads(prepare_trajectory(source, path, output).read_text(encoding="utf-8"))
    round_spec = manifest["rounds"][0]
    assert round_spec["criteria"] == [{
        "id": parent["parent_id"], "description": parent["parent_text"],
        "weight": parent["weight"], "rubric_track": "hidden",
    }]
    candidate = json.loads((output / round_spec["rubric_candidate_file"]).read_text(encoding="utf-8"))
    rubric = candidate["detailed_rubrics"]["rubrics"][0]
    assert rubric["atoms"] == rubric["requirements"] == []
    assert len(rubric["unresolved"]) == 1
    assert rubric["unresolved"][0]["reason"].startswith(f"{atom['atom_id']}: {reason}")
    audit = json.loads((output / "import-audit.json").read_text(encoding="utf-8"))
    assert audit["rounds"][0]["counts"] == {"UNRESOLVED_EVIDENCE_POLICY": 1}
    assert audit["rounds"][0]["atoms"][0]["atom_id"] == atom["atom_id"]


@pytest.mark.parametrize(("declared", "common"), [
    (["event", "state"], {"kind": "state", "requirement": "Collect the declared state evidence for this check."}),
    (["event"], {"kind": "state",
                 "requirement": "Actual runtime observations carrying the selected route's event evidence."}),
])
def test_dataset_event_is_decidable_by_native_log_or_timed_state_route(tmp_path, package, declared, common):
    source, _, bindings = package
    original = json.loads(source.read_text(encoding="utf-8"))
    atom = original["rounds"][0]["parents"][0]["atoms"][0]
    atom.update(evidence=declared, expect="Player respawns after the crash.")
    write_json(source, original)
    output = tmp_path / "inputs"
    manifest = json.loads(prepare_trajectory(source, write_json(tmp_path / "bindings.json", bindings),
                                             output).read_text(encoding="utf-8"))
    candidate = json.loads((output / manifest["rounds"][0]["rubric_candidate_file"]).read_text(encoding="utf-8"))
    converted = candidate["detailed_rubrics"]["rubrics"][0]["atoms"][0]
    assert converted["dimension"] == "LOGIC"
    assert converted["contract"]["evidence"] == [common]
    assert converted["contract"]["evidence_any_of"] == [
        [{"kind": "event", "requirement": NATIVE_EVENT_LOG_REQUIREMENT}],
        [{"kind": "state", "requirement": STATE_TRANSITION_EVENT_REQUIREMENT}]]
    audit = json.loads((output / "import-audit.json").read_text(encoding="utf-8"))
    assert audit["rounds"][0]["atoms"][0]["event_evidence"] == "evidence_any_of: native_event_log | state_transition"

    press = {"kind": "press", "key": "w"}
    runtime = {"actions": [{"action_index": 0, "action": press, "input_edges": [{"kind": "press", "key": "w"}]}]}
    crash = {"stage": "action", "t_ms": 100, "action_index": 0, "action": press, "state": {"phase": "crashed"}}
    respawn = {"stage": "sample", "t_ms": 2100, "state": {"phase": "playing", "respawns": 1}}
    timed = [({"kind": "state", "event_index": 1}, crash), ({"kind": "state", "sample_index": 0}, respawn)]
    over = [timed[0], ({"kind": "state", "sample_index": 0}, {**respawn, "state": {"phase": "game_over"}})]
    proof = {"basis": "observed_counterexample", "contract_quote": "Player respawns",
             "observed_violation": "The crash with respawns left ends in game_over.",
             "preconditions": "A native crash was observed with respawns available.",
             "why_not_pending": "game_over is terminal, so no respawn can still follow."}
    assert _evidence_gap(converted, timed, "PASS", evidence_route=1, runtime=runtime) is None
    assert _evidence_gap(converted, over, "FAIL", evidence_route=1, runtime=runtime,
                         failure_evidence=proof) is None
    assert "two distinct timed" in _evidence_gap(converted, timed[:1], "PASS", evidence_route=1, runtime=runtime)
    assert "evidence_route" in _evidence_gap(converted, timed, "PASS", runtime=runtime)

    # The native route and an ordinary native-event contract still need an actual native record.
    driver = [*timed, ({"kind": "event", "event_index": 1}, crash)]
    native = deepcopy(converted)
    native["contract"]["evidence"] = [common, {"kind": "event", "requirement": "native game crash and respawn events"}]
    del native["contract"]["evidence_any_of"]
    for contract, route in ((converted, 0), (native, None)):
        gap = _evidence_gap(contract, driver, "PASS", evidence_route=route, runtime=runtime)
        assert gap.startswith("Native game event evidence")
    logged = {**crash, "state": {"phase": "crashed", "events": [{"kind": "crash"}, {"kind": "respawn"}]}}
    assert _evidence_gap(converted, [({"kind": "state", "event_index": 1}, logged),
                                     ({"kind": "event", "event_index": 1}, logged)],
                         "PASS", evidence_route=0, runtime=runtime) is None

    # The first input can cause the only transition; don't require a second action.
    runtime["preparation"] = {"validated": True, "expression": "null"}
    after = ({"kind": "state", "event_index": 2}, {**crash, "state": respawn["state"]})
    before = ({"kind": "state", "event_index": 0},
              {"stage": "original", "t_ms": 0, "state": crash["state"]})
    assert _evidence_gap(converted, [before, after], "PASS", evidence_route=1, runtime=runtime) is None
    prepared = ({"kind": "state", "event_index": 1}, {**before[1], "stage": "prepared", "t_ms": 10})
    assert _evidence_gap(converted, [prepared, after], "PASS", evidence_route=1, runtime=runtime) is None
    assert _evidence_gap(converted, [before, prepared], "PASS", evidence_route=1, runtime=runtime)
    for invalid_after in ({**after[1], "t_ms": 0}, {**after[1], "page_clock": {"time_origin_ms": 5, "now_ms": 10}}):
        assert _evidence_gap(converted, [before, (after[0], invalid_after)], "PASS", evidence_route=1, runtime=runtime)
    for unsafe_runtime in ({**runtime, "plugin_preparation": {"invoked": True}},
                           {**runtime, "preparation": {"validated": True, "expression": "game.respawn()"}}):
        assert _evidence_gap(converted, [before, after], "PASS", evidence_route=1, runtime=unsafe_runtime)
        assert _evidence_gap(converted, [prepared, after], "PASS", evidence_route=1, runtime=unsafe_runtime)


def test_channel_alternatives_require_explicit_declaration(tmp_path, package):
    """Explicit alternatives are required when multiple channels are present."""
    source, _, bindings = package
    original = json.loads(source.read_text(encoding="utf-8"))
    base_atom = deepcopy(original["rounds"][0]["parents"][0]["atoms"][0])
    original["rounds"][0]["parents"][0]["atoms"] = [
        {**deepcopy(base_atom), "atom_id": "a_default", "evidence": ["state", "image"]},
        {**deepcopy(base_atom), "atom_id": "a_opted_in", "evidence": ["state", "image"],
         "notes": "either channel is enough for this atom"},
    ]
    write_json(source, original)
    output = tmp_path / "inputs"
    manifest = json.loads(prepare_trajectory(source, write_json(tmp_path / "bindings.json", bindings),
                                             output).read_text(encoding="utf-8"))
    candidate = json.loads((output / manifest["rounds"][0]["rubric_candidate_file"]).read_text(encoding="utf-8"))
    atoms = {a["id"]: a for a in candidate["detailed_rubrics"]["rubrics"][0]["atoms"]}
    # No marker: both channels stay required, and there are no alternatives.
    assert not atoms["a_default"]["contract"].get("evidence_any_of")
    # Marker present: the channels become alternative routes.
    assert atoms["a_opted_in"]["contract"].get("evidence_any_of")


def test_equivalent_runtime_channels_expand_to_any_of_without_making_source_or_hud_optional(tmp_path, package):
    source, _, bindings = package
    original = json.loads(source.read_text(encoding="utf-8"))
    base_atom = deepcopy(original["rounds"][0]["parents"][0]["atoms"][0])
    specs = [
        ("a_geo_state", ["state", "geometry"], {}, [], [["state"], ["geometry"]]),
        ("a_code_geo_state", ["code", "state", "geometry"], {}, ["source"], [["state"], ["geometry"]]),
        ("a_img_state", ["state", "image"], {}, [], [["state"], ["image"]]),
        ("a_hud_state", ["state", "hud", "image"], {}, ["state", "image"], []),
        ("a_consistency_and", ["state", "image"],
         {"check": "Compare the counter display with the state.", "expect": "The counter matches the state."},
         ["state", "image"], []),
        ("a_appearance_and", ["state", "image"],
         {"check": "Observe the UI.", "expect": "The counter is highlighted."},
         ["state", "image"], []),
    ]
    original["rounds"][0]["parents"][0]["atoms"] = [
        {**deepcopy(base_atom), "atom_id": aid, "evidence": declared, **overrides,
         **({"notes": "either channel is enough for this atom"} if exp_routes else {})}
        for aid, declared, overrides, _, exp_routes in specs
    ]
    write_json(source, original)
    output = tmp_path / "inputs"
    manifest = json.loads(prepare_trajectory(source, write_json(tmp_path / "bindings.json", bindings),
                                             output).read_text(encoding="utf-8"))
    candidate = json.loads((output / manifest["rounds"][0]["rubric_candidate_file"]).read_text(encoding="utf-8"))
    atoms = {a["id"]: a for a in candidate["detailed_rubrics"]["rubrics"][0]["atoms"]}
    for aid, _, _, exp_common, exp_routes in specs:
        contract = atoms[aid]["contract"]
        assert [e["kind"] for e in contract["evidence"]] == exp_common
        assert [[e["kind"] for e in r] for r in contract.get("evidence_any_of", [])] == exp_routes
    audit = json.loads((output / "import-audit.json").read_text(encoding="utf-8"))
    by_id = {row["atom_id"]: row for row in audit["rounds"][0]["atoms"]}
    assert by_id["a_geo_state"]["channel_alternatives"] == {
        "declared": ["state", "geometry"], "routes": ["state", "geometry"],
        "source": "prose_marker"}
    assert "channel_alternatives" not in by_id["a_hud_state"]
    assert "channel_alternatives" not in by_id["a_consistency_and"]
    assert "channel_alternatives" not in by_id["a_appearance_and"]


def _atom_with(tmp_path, package, **extra):
    source, _, bindings = package
    original = json.loads(source.read_text(encoding="utf-8"))
    base = deepcopy(original["rounds"][0]["parents"][0]["atoms"][0])
    original["rounds"][0]["parents"][0]["atoms"] = [{**deepcopy(base), **extra}]
    write_json(source, original)
    output = tmp_path / "inputs"
    manifest = json.loads(prepare_trajectory(source, write_json(tmp_path / "b.json", bindings),
                                             output).read_text(encoding="utf-8"))
    candidate = json.loads((output / manifest["rounds"][0]["rubric_candidate_file"])
                           .read_text(encoding="utf-8"))
    return candidate["detailed_rubrics"]["rubrics"][0]["atoms"][0]["contract"]


def test_structured_routes_are_preserved(tmp_path, package):
    """Preserve every multi-channel branch in the supplied contract."""
    contract = _atom_with(tmp_path, package, evidence=["state", "image", "video"],
                          evidence_any_of=[["state", "image"], ["video"]])
    assert [[e["kind"] for e in r] for r in contract["evidence_any_of"]] == \
        [["state", "image"], ["video"]]


def test_json_notes_do_not_override_declared_evidence(tmp_path, package):
    note = json.dumps({"native_atom_id": "a1",
                       "complete_contract": {"evidence_any_of": [["image"], ["video"]],
                                             "evidence": [{"kind": "state"}]}},
                      ensure_ascii=False)
    contract = _atom_with(tmp_path, package, evidence=["state", "image"], notes=note)
    assert not contract.get("evidence_any_of"), "a serialised contract must not opt the atom in"
    assert [e["kind"] for e in contract["evidence"]] == ["state", "image"]


def test_a_malformed_declaration_is_refused_rather_than_coerced(tmp_path, package):
    source, _, bindings = package
    original = json.loads(source.read_text(encoding="utf-8"))
    base = deepcopy(original["rounds"][0]["parents"][0]["atoms"][0])
    original["rounds"][0]["parents"][0]["atoms"] = [
        {**deepcopy(base), "evidence": ["state", "image"], "evidence_any_of": "no"}]
    write_json(source, original)
    with pytest.raises(ValueError, match="evidence_any_of must be a non-empty list"):
        prepare_trajectory(source, write_json(tmp_path / "b.json", bindings), tmp_path / "inputs")


@pytest.mark.parametrize(("common", "alternatives"), [
    ("state", [["image"], ["geometry"]]),
    ("image", [["state"], ["geometry"]]),
    ("video", [["geometry", "state"], ["image"]]),
    ("geometry", [["video"], ["state", "image"]]),
])
def test_declared_routes_keep_all_unlisted_observations(tmp_path, package, common, alternatives):
    from app.services.evidence_routing import selected_obligations

    kinds = [common, "code", *(k for route in alternatives for k in route)]
    contract = _atom_with(tmp_path, package, evidence=kinds, evidence_any_of=alternatives,
                          notes="either channel is enough")
    assert [e["kind"] for e in contract["evidence"]] == [common, "source"]
    for index, route in enumerate(alternatives):
        assert selected_obligations({"contract": contract}, index) == {common, "source", *route}


def test_event_cross_product_preserves_whole_branches_and_timed_state_gate(tmp_path, package):
    from app.services.evidence_routing import selected_obligations

    contract = _atom_with(tmp_path, package,
                          evidence=["event", "state", "image", "geometry", "video"],
                          evidence_any_of=[["state", "image"], ["geometry"]])
    assert [e["kind"] for e in contract["evidence"]] == ["video"]
    assert [[e["kind"] for e in route] for route in contract["evidence_any_of"]] == [
        ["event", "state", "image"], ["event", "geometry"], ["state", "image"], ["state", "geometry"],
    ]
    assert selected_obligations({"contract": contract}, 2) == {"state", "video", "image"}
    for index, route in enumerate(contract["evidence_any_of"]):
        expected = NATIVE_EVENT_LOG_REQUIREMENT if index < 2 else STATE_TRANSITION_EVENT_REQUIREMENT
        assert route[0]["requirement"] == expected


@pytest.mark.parametrize("position", [0, 1])
def test_event_keeps_custom_state_obligation_at_any_position(tmp_path, package, position):
    from app.services.evidence_routing import selected_evidence_requirements

    branch = ["image"]
    branch.insert(position, {"kind": "state", "requirement": "Observe final score."})
    contract = _atom_with(tmp_path, package,
                          evidence=["event", "state", "image", "geometry"],
                          evidence_any_of=[branch, ["geometry"]])
    entries = selected_evidence_requirements({"contract": contract}, 2)
    assert [e["requirement"] for e in entries if e["kind"] == "state"] == [
        STATE_TRANSITION_EVENT_REQUIREMENT, "Observe final score.",
    ]
    assert any(e["kind"] == "image" for e in entries)


def test_rendered_hud_does_not_substitute_for_common_video(tmp_path, package):
    contract = _atom_with(tmp_path, package, evidence=["hud", "video", "state", "geometry"],
                          evidence_any_of=[["state"], ["geometry"]])
    assert [e["kind"] for e in contract["evidence"]] == ["image", "video"]


def test_timed_transitions_alone_cannot_satisfy_state_image_branch(tmp_path, package):
    contract = _atom_with(tmp_path, package, evidence=["event", "state", "image", "geometry"],
                          evidence_any_of=[["state", "image"], ["geometry"]])
    atom = {"contract": contract, "template": {"throughout": False, "temporal_mode": None}}
    action = {"kind": "press", "key": "w"}
    runtime = {"actions": [{"action_index": 0, "action": action, "input_edges": [action]}]}
    observations = [
        ({"kind": "state", "event_index": 1},
         {"stage": "action", "t_ms": 100, "action_index": 0, "action": action, "state": {"score": 0}}),
        ({"kind": "state", "sample_index": 0},
         {"stage": "sample", "t_ms": 200, "state": {"score": 1}}),
    ]
    gap = _evidence_gap(atom, observations, "PASS", evidence_route=2, runtime=runtime)
    assert "rendered evidence" in gap
