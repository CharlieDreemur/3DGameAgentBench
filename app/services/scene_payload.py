"""Prepare explicit judge transport without changing archived inputs."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from math import isfinite
from os.path import commonprefix

from app.services.frame_state_observer import SOURCE as FRAME_SAMPLE_SOURCE
from app.services.evidence_routing import CODE_KINDS


def _image_only_point(atom):
    template, contract = atom.get("template") or {}, atom.get("contract") or {}
    evidence = contract.get("evidence") or []
    return (bool(evidence) and not contract.get("evidence_any_of") and template.get("throughout") is False
            and "temporal_mode" in template and template["temporal_mode"] is None
            and all(entry.get("kind") == "image" and entry.get("temporal_role") != "context"
                    for entry in evidence))


def _judgment_check_snapshot(specification, atom_id, case_id):
    """Repeat one frozen contract without copying the scene's captured evidence."""
    atoms = [(parent, atom) for parent in specification.get("detailed_rubrics", {}).get("rubrics", [])
             for atom in parent.get("atoms", []) if atom.get("id") == atom_id]
    if len(atoms) != 1:
        return {}
    parent, atom = atoms[0]
    result = {
        "atom_snapshot": deepcopy(atom), "atom_snapshot_sha256": _judgment_material_digest(atom),
        "snapshot_notice": "Judge this exact atom_snapshot and case_id. It is a verbatim copy of the "
            "same atom in the complete specification, not a revised contract. Nearby atoms and other "
            "cases are context; do not substitute their triggers, leg numbers, or expected outcomes.",
    }
    contract = atom.get("contract", {})
    common, routes = contract.get("evidence", []), contract.get("evidence_any_of", [])
    result["evidence_requirements"] = deepcopy({
        key: contract[key] for key in ("evidence", "evidence_any_of") if key in contract})
    result["evidence_requirement_notice"] = (
        "These are this atom's verbatim frozen evidence requirements. Common evidence is mandatory; "
        "if evidence_any_of contains alternatives, choose one existing complete route and report "
        "evidence_route as its zero-based index for an ordinary PASS or FAIL. Satisfy every requirement in the common "
        "evidence and chosen route. No route is selected by this snapshot. Do not borrow another "
        "check's route, references or verdict, or invent a route when none is declared.")
    if not any(entry.get("kind") in CODE_KINDS for group in [common, *routes] for entry in group):
        result["source_evidence_requirement"] = (
            "This frozen contract declares no source/code evidence. Do not cite source in this check's "
            "evidence_refs for PASS or ordinary observed-counterexample FAIL. Source cannot establish appearance "
            "or replace the declared native evidence. The existing source_proven_missing FAIL exception applies "
            "only to a wholly absent target or necessary implementation, with the required verified "
            "original source references and complete path analysis; it cannot judge an implemented "
            "feature's appearance, parameters or timing. Unresolved evidence remains UNKNOWN.")
    if _image_only_point(atom):
        result["image_state_context_notice"] = (
            "This non-temporal contract declares only rendered image evidence. Event and sample "
            "states are supplied unchanged as context: use them to establish the real trigger, the "
            "applicable preconditions (including FAIL preconditions) and the target identity. State, "
            "HUD text fields and source cannot establish or substitute for rendered appearance: PASS "
            "and ordinary FAIL still need cited original screenshots that directly show the expected "
            "result or its violation; otherwise use UNKNOWN.")
    common_video = any(entry.get("kind") == "video" for entry in common)
    video_routes = [index for index, route in enumerate(routes)
                    if any(entry.get("kind") == "video" for entry in route)]
    if common_video or video_routes:
        condition = ("Video PASS" if common_video else
                     f"Only when evidence_route is in {video_routes}, PASS")
        result["video_pass_requirement"] = (
            condition + ", even non-temporal, needs >=2 image references with event_index in "
            "this check's evidence_refs at distinct real times in this scenario. Two frames are "
            "only a structural minimum; judge the full contract window. If insufficient, use "
            "UNKNOWN; never invent or auto-add refs.")
    if "cases" in contract:
        from app.services.atomic_scene import atomic_cases
        cases = atomic_cases({"detailed_rubrics": {"rubrics": [{**parent, "atoms": [atom]}]}})
        selected_cases = [row for row in cases if row["case_id"] == case_id]
        if len(selected_cases) != 1:
            raise ValueError("judgment requires one existing atom/case binding")
        result["case_text"] = selected_cases[0]["case_text"]
    return result


def scope_atomic_judgment_material(material, scenario_id, atom_id, case_id):
    """Select one judgment without changing its archived plan or captured observations."""
    result = deepcopy(scope_judgment_material(material, [scenario_id]))
    scenarios = result["plan.json"]["scenarios"]
    selected = [row for row in scenarios if row["id"] == scenario_id]
    if len(selected) != 1:
        raise ValueError("single-atom judgment requires one existing scenario")
    checks = selected[0].get("atomic_checks", [])
    target = [row for row in checks if (row["atom_id"], row["case_id"]) == (atom_id, case_id)]
    if len(target) != 1:
        raise ValueError("single-atom judgment requires one existing atom/case binding")
    selected[0]["atomic_checks"] = target
    result["judgment_atomic_scope"] = {
        "scenario_id": scenario_id, "atom_id": atom_id, "case_id": case_id,
        "notice": (
            "Return exactly this one atom/case check in its scenario. Other original "
            "rubrics, atoms, capture-time atomic_checks and prerequisite definitions are "
            "context; they have independent judgment calls. No sibling is unplannable "
            "or waived by this transport projection. The full original specification "
            "and the selected scenario's complete ordered events, images, samples and "
            "actions remain unchanged. Use their original indices. The archived plan "
            "is unchanged; only its requested atomic_checks are projected for this call."),
    }
    specification = result.get("request.json", {}).get("rubric_specification", {})
    result["judgment_atomic_scope"].update(_judgment_check_snapshot(specification, atom_id, case_id))
    return result


def scope_check_judgment_material(material, check_scope):
    """Request pending checks together while retaining each selected scene's evidence."""
    if (not isinstance(check_scope, (list, tuple)) or not check_scope
            or any(not isinstance(key, (list, tuple)) or len(key) != 3
                   or any(not isinstance(value, str) or not value for value in key)
                   for key in check_scope)):
        raise ValueError("check_scope requires nonempty scenario/atom/case triples")
    keys = [tuple(key) for key in check_scope]
    if len(set(keys)) != len(keys):
        raise ValueError("check_scope contains duplicate checks")
    scenario_ids = list(dict.fromkeys(key[0] for key in keys))
    scenarios = material.get("plan.json", {}).get("scenarios", [])
    available = [(row["id"], check["atom_id"], check["case_id"])
                 for row in scenarios for check in row.get("atomic_checks", [])]
    if any(available.count(key) != 1 for key in keys):
        raise ValueError("check_scope requires existing unique scenario/atom/case bindings")
    result = deepcopy(scope_judgment_material(material, scenario_ids))
    wanted = set(keys)
    for row in result["plan.json"]["scenarios"]:
        if row["id"] in scenario_ids:
            row["atomic_checks"] = [check for check in row.get("atomic_checks", [])
                                    if (row["id"], check["atom_id"], check["case_id"]) in wanted]
    specification = result.get("request.json", {}).get("rubric_specification", {})
    result["judgment_check_scope"] = {
        "checks": [{"scenario_id": scenario_id, "atom_id": atom_id, "case_id": case_id,
                    **_judgment_check_snapshot(specification, atom_id, case_id)}
                   for scenario_id, atom_id, case_id in keys],
        "notice": (
            "Return every listed check exactly once in its own scenario, with an independent "
            "status, reasoning and evidence_refs for each. A failed check never skips siblings. "
            "Other original obligations and capture-time atomic_checks are context, not waived "
            "or completed by this call. The complete specification and each selected scenario's "
            "ordered events, images, samples and actions remain unchanged. Use their original "
            "indices; never use another scenario's evidence to fill a check. This is one judgment "
            "per listed check, not two independent repeats."),
    }
    return result


def _judgment_material_digest(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _sample_index_bound(row, tables):
    """Original sample count of one runtime row, including table-encoded samples."""
    samples = row.get('samples')
    if isinstance(samples, list):
        return len(samples)
    if not isinstance(samples, dict) or not isinstance(tables, dict):
        return None
    key = tables.get('reference_key')
    if not key or set(samples) != {key}:
        return None
    index, encoded = samples[key], tables.get('tables')
    if type(index) is not int or not isinstance(encoded, list) or not 0 <= index < len(encoded):
        return None
    records = encoded[index].get('records')
    return len(records) if isinstance(records, list) else None


def label_judgment_events(material):
    """Show exact original event indices without changing captured observations."""
    runtime = material.get('runtime.json') or []
    if 'runtime_event_indices' in material or not runtime:
        return material
    events = [event for row in runtime for event in row.get('events', [])]
    if not events:
        return material
    label = '$arena_event_index'
    while any(label in event for event in events):
        label += '_'
    tables = material.get('runtime_sample_tables')
    ranges = [{'scenario_id': row.get('id'), 'events': len(row.get('events') or []),
               'samples': _sample_index_bound(row, tables)} for row in runtime]
    result = deepcopy(material)
    for row in result['runtime.json']:
        if 'events' in row:
            row['events'] = [{label: index, **event} for index, event in enumerate(row['events'])]
    result['runtime_event_indices'] = {
        'schema': 'original-event-index-labels/v1', 'label_key': label,
        'scenario_index_ranges': ranges,
        'notice': 'Each event has an explicit transport-only label containing its ORIGINAL zero-based '
            'runtime.json events index within that scenario. Copy this label into evidence_refs.event_index. '
            'Do not count input actions or use action_index: original/preparation observations also occupy '
            'event indices. The label adds no observation, timing, state or proof. All original event fields '
            'and their order are unchanged; the archived runtime.json has no added labels. '
            'scenario_index_ranges lists the exact original count of events and samples per scenario: '
            'an event_index must be below that scenario\'s events count and a sample_index below its '
            'samples count. Samples carry no label; their zero-based position in the scenario sample '
            'sequence is the sample_index, so never cite an index at or above the stated count.'}
    return result


def _atom_by_id(request, atom_id):
    for parent in request.get('rubric_specification', {}).get('detailed_rubrics', {}).get('rubrics', []):
        for atom in parent.get('atoms', []):
            if atom.get('id') == atom_id:
                return atom
    return None


def _declares_source_evidence(atom):
    contract = (atom or {}).get('contract') or {}
    groups = [contract.get('evidence') or []] + (contract.get('evidence_any_of') or [])
    return any(isinstance(group, list) and any(
        isinstance(entry, dict) and entry.get('kind') in {'code', 'source'} for entry in group)
        for group in groups)


def project_native_evidence_material(material):
    """Withhold implementation source when no check in this judgment batch needs it.

    Source text in the judgment prompt is a known false-PASS channel: a judge that can read the
    code can accept "the code looks right" without any runtime observation. The original gate only
    applied to a single-scenario, single-check, injection-free batch, so the main path never hit it.
    The safe generalisation is evidence-driven: if every atom in the batch is contracted against
    image/state/event observations only, the source cannot be required evidence, so withholding it
    cannot violate any contract. Any atom that says otherwise keeps the material untouched.
    """
    if any(key in material for key in ('evidence_projection', 'runtime_value_pool',
                                      'runtime_sample_tables', 'runtime_row_tables', 'runtime_observation_blocks')):
        return material
    request, plan = material.get('request.json') or {}, material.get('plan.json') or {}
    scenarios = plan.get('scenarios', [])
    runtime = material.get('runtime.json', [])
    if not scenarios or len(scenarios) != len(runtime):
        return material
    if plan.get('insertions') or material.get('interventions.json') or request.get('atomic_plugin'):
        return material
    rows = {row.get('id'): row for row in runtime}
    atom_ids, contracts_ok = [], True
    for scenario in scenarios:
        row = rows.get(scenario.get('id')) or {}
        preparation = row.get('preparation') or {}
        # Preparation and dependency machinery can fabricate the very observation under test, so a
        # batch that uses them keeps the source: only a purely native capture is projected.
        if (row.get('id') != scenario.get('id') or scenario.get('missing_reason')
                or scenario.get('prepare_js') not in (None, 'null')
                or preparation.get('expression') not in (None, 'null')
                or preparation.get('validated') is False
                or scenario.get('depends_on') or row.get('depends_on')
                or any(check.get('action_response') is not None
                       for check in scenario.get('atomic_checks') or [])
                or any(row.get(key) for key in ('plugin_preparation', 'plugin_epoch_allocations',
                                                'errors', 'error_events', 'console_errors',
                                                'acquisition_failure'))):
            return material
        for check in scenario.get('atomic_checks') or []:
            atom = _atom_by_id(request, check.get('atom_id'))
            if atom is None:
                return material
            contract = atom.get('contract') or {}
            groups = [contract.get('evidence') or []] + (contract.get('evidence_any_of') or [])
            if (not any(groups) or any(not isinstance(group, list) for group in groups)
                    or any(not isinstance(entry, dict) or entry.get('kind') not in {'image', 'state', 'event'}
                           for group in groups for entry in group)):
                contracts_ok = False
                break
            if _declares_source_evidence(atom):
                contracts_ok = False
                break
            atom_ids.append(check.get('atom_id'))
        if not contracts_ok:
            break
    if not contracts_ok or not atom_ids:
        return material
    removed = [key for key in ('source_files', 'source_line_references', 'source_projections',
                               'readonly_baseline_sources', 'readonly_baseline_notice') if key in material]
    if not removed:
        return material
    result = deepcopy({key: value for key, value in material.items() if key not in removed})
    for entry in result.get('source_inventory', {}).get('files', {}).values():
        if 'source_text_supplied' in entry:
            if entry['source_text_supplied']:
                entry['omission'] = 'native_evidence_transport'
            entry['source_text_supplied'] = False
    result['evidence_projection'] = {
        'schema': 'batch-native-evidence-source-transport/v1', 'atom_ids': sorted(set(atom_ids)),
        'removed_fields': removed,
        'input_material_sha256': _judgment_material_digest(material),
        'projected_material_sha256': _judgment_material_digest(result),
        'notice': 'Only implementation source text and its display line/projection tables are withheld, '
            'because every contracted atom in this batch requires image/state/event observations and none '
            'requires code evidence. Full source remains archived with inventory/hashes; those are identity '
            'metadata, not supplied code. The complete task/specification/plan, original event states, '
            'samples, images, actions, input edges, capture bounds and errors are unchanged. Judge the '
            'exact contracts using actual runtime observations. Never infer a missing observation from '
            'source labels or constants. This transport projection neither relaxes a contract nor asserts '
            'evidence sufficiency; retain UNKNOWN for its actual unresolved gaps.'}
    return result


def judgment_image_material(work, images):
    """Attach identical PNG bytes once while retaining every original image path."""
    unique, seen, aliases = [], {}, {}
    for image in images:
        path = image.relative_to(work).as_posix()
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in seen:
            aliases[path] = seen[digest]
        else:
            seen[digest] = path
            unique.append(image)
    material = {"screenshot_files": [image.relative_to(work).as_posix() for image in unique]}
    if aliases:
        material.update(screenshot_aliases=aliases, screenshot_alias_notice=(
            "Attached images correspond to screenshot_files in zero-based order. Each "
            "screenshot_aliases key is an original captured path whose complete PNG bytes "
            "are identical to its value's attached image. Resolve either path to that image. "
            "The observations remain distinct: preserve every runtime event, state, timestamp "
            "and original evidence_ref index. Identical images do not prove continuous coverage "
            "or simultaneous state/image capture. Original files remain archived."))
    return material, unique


def drop_judgment_history(material):
    """Withhold earlier-round prompts from the judgment prompt.

    ``rubric_specification.input.history`` carries the task prompt of every earlier round. A
    judgment is about the current checkpoint's contracts and observations; the older prompts are
    context the audit needs (to check requirement lineage) but the judge does not, and they are a
    large, identical block in every judgment call. The frozen specification is untouched: this
    returns a copy for transport only, and the omission is declared in the payload.
    """
    request = material.get("request.json")
    specification = (request or {}).get("rubric_specification")
    source = specification.get("input") if isinstance(specification, dict) else None
    history = (source or {}).get("history")
    if not isinstance(history, list) or not history:
        return material
    copied = deepcopy(material)
    copied["request.json"]["rubric_specification"]["input"]["history"] = []
    copied["judgment_history_omitted"] = {
        "rounds": [row.get("checkpoint") for row in history if isinstance(row, dict)],
        "notice": ("Earlier-round task prompts were removed from this judgment payload only. They are "
                   "context for requirement lineage, not evidence for the current contracts; the frozen "
                   "specification and the full history remain archived unchanged.")}
    return copied


def _compact_request_text(material):
    request = material.get("request.json", {})
    specification = request.get("rubric_specification")
    source = specification.get("input") if isinstance(specification, dict) else None
    text = request.get("task_prompt")
    if (not isinstance(text, str) or not text or not isinstance(source, dict)
            or source.get("task_prompt") != text or "request_text_aliases" in material
            or "request_text_alias_notice" in material):
        return material
    result = {**material, "request.json": {key: value for key, value in request.items() if key != "task_prompt"},
              "request_text_aliases": {"task_prompt": "rubric_specification.input.task_prompt"},
              "request_text_alias_notice": (
                  "Within request.json, the omitted task_prompt is exactly identical to "
                  "rubric_specification.input.task_prompt. Read that complete text as both fields. "
                  "Only this duplicate is shared; the original request and frozen specification "
                  "remain archived unchanged. No requirements have been summarized or removed.")}
    return result if len(json.dumps(result, ensure_ascii=False)) < len(json.dumps(material, ensure_ascii=False)) else material


_REQUEST_ALIAS_AT = "/request.json/rubric_specification/review_origin/original_full_request"
_REQUEST_ALIAS_TARGET = "/request.json/rubric_specification/input"


def _request_value_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def compact_request_material(material):
    """Share only known exact request duplicates, without mutating archived values."""
    request = material.get("request.json", {})
    specification = request.get("rubric_specification")
    if isinstance(specification, dict) and "request_value_aliases" not in material:
        origin = specification.get("review_origin")
        source = specification.get("input")
        if (isinstance(source, dict) and isinstance(origin, dict)
                and "original_full_request" in origin
                and _request_value_text(source) == _request_value_text(origin["original_full_request"])):
            keys = set()
            def collect(value):
                if isinstance(value, dict):
                    keys.update(value)
                    for child in value.values():
                        collect(child)
                elif isinstance(value, list):
                    for child in value:
                        collect(child)
            collect(request)
            key = "$same_value_as"
            while key in keys:
                key += "_"
            candidate = {**material, "request.json": {**request, "rubric_specification": {
                **specification, "review_origin": {
                    **origin, "original_full_request": {key: _REQUEST_ALIAS_TARGET}}}},
                "request_value_aliases": {
                    "encoding": "lossless_exact_request_value_alias_v1", "reference_key": key,
                    "references": [{"at": _REQUEST_ALIAS_AT, "target": _REQUEST_ALIAS_TARGET,
                                    "sha256": hashlib.sha256(_request_value_text(source).encode()).hexdigest()}],
                    "notice": "Within request.json, replace the listed alias object with a copy of "
                              "the complete exact JSON value at its target JSON pointer. The SHA256 "
                              "uses UTF-8 JSON with ensure_ascii=false and compact separators. No "
                              "history, requirements or scoring obligations are omitted. Original "
                              "request.json remains unchanged."}}
            if len(_request_value_text(candidate)) < len(_request_value_text(material)):
                material = candidate
    return _compact_request_text(material)


def restore_request_material(material):
    """Restore request transport aliases; return material with alias metadata removed.

    Supports the historical task_prompt alias and the exact input/original_full_request
    alias. Malformed, changed or unsupported references fail closed with ValueError.
    Other material (including runtime/source projections) is left unchanged.
    """
    if not any(key in material for key in ("request_value_aliases", "request_text_aliases")):
        return material
    result = {**material, "request.json": deepcopy(material.get("request.json", {}))}
    request = result["request.json"]
    try:
        if "request_value_aliases" in result:
            metadata = result["request_value_aliases"]
            references = metadata["references"]
            key = metadata["reference_key"]
            if (metadata["encoding"] != "lossless_exact_request_value_alias_v1"
                    or not isinstance(key, str) or not key or not isinstance(references, list)
                    or len(references) != 1):
                raise ValueError("unsupported request value alias")
            reference = references[0]
            if reference["at"] != _REQUEST_ALIAS_AT or reference["target"] != _REQUEST_ALIAS_TARGET:
                raise ValueError("unsupported request alias path or cycle")
            specification = request["rubric_specification"]
            origin = specification["review_origin"]
            source = specification["input"]
            if (not isinstance(source, dict)
                    or origin["original_full_request"] != {key: _REQUEST_ALIAS_TARGET}
                    or hashlib.sha256(_request_value_text(source).encode()).hexdigest() != reference["sha256"]):
                raise ValueError("request value alias does not match its complete target")
            origin["original_full_request"] = deepcopy(source)
            del result["request_value_aliases"]
        if "request_text_aliases" in result:
            if result["request_text_aliases"] != {"task_prompt": "rubric_specification.input.task_prompt"}:
                raise ValueError("unsupported request text alias")
            text = request["rubric_specification"]["input"]["task_prompt"]
            if not isinstance(text, str) or not text or "task_prompt" in request:
                raise ValueError("request text alias has no unique original value")
            request["task_prompt"] = text
            del result["request_text_aliases"]
            result.pop("request_text_alias_notice", None)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("malformed request transport alias") from error
    return result


def compact_source_inventory(material):
    """Share inventory field names; keep every path/value and the original order."""
    inventory = material.get("source_inventory")
    if not isinstance(inventory, dict) or "files_tables" in inventory:
        return material
    files = inventory.get("files")
    if not isinstance(files, dict) or not files or any(
            not isinstance(path, str) or not isinstance(record, dict)
            or any(not isinstance(key, str) for key in record)
            for path, record in files.items()):
        return material
    tables = []
    for path, record in files.items():
        columns = ["path", *record]
        # Consecutive schemas preserve path and field order without an index map.
        if not tables or tables[-1]["columns"] != columns:
            tables.append({"columns": columns, "rows": []})
        tables[-1]["rows"].append([path, *record.values()])
    metadata = {
        "encoding": "lossless_source_inventory_rows_v1", "tables": tables,
        "notice": "Reconstruct source_inventory.files by reading tables and rows in order. "
                  "Row element 0 is the original file path; zip remaining row values with "
                  "columns[1:] to recover that path's exact record. Column 0 is only the path "
                  "label, even if a later original field is also named path. Different column "
                  "sets preserve absent fields versus explicit null. All paths, hashes, bytes, "
                  "supplied flags, omissions and references are unchanged. This is metadata, "
                  "not source text or proof that a file was inspected or gameplay passes."}
    packed = {"files_tables" if key == "files" else key:
              metadata if key == "files" else value for key, value in inventory.items()}
    if len(_request_value_text(packed)) >= len(_request_value_text(inventory)):
        return material
    return {**material, "source_inventory": packed}


def restore_source_inventory(material):
    """Decode inventory rows; reject ambiguous or malformed transport metadata."""
    inventory = material.get("source_inventory")
    if not isinstance(inventory, dict) or "files_tables" not in inventory:
        return material
    metadata = inventory["files_tables"]
    if ("files" in inventory or not isinstance(metadata, dict)
            or set(metadata) != {"encoding", "tables", "notice"}
            or metadata["encoding"] != "lossless_source_inventory_rows_v1"
            or not isinstance(metadata["notice"], str)
            or not isinstance(metadata["tables"], list) or not metadata["tables"]):
        raise ValueError("malformed source inventory table")
    files = {}
    for table in metadata["tables"]:
        if not isinstance(table, dict) or set(table) != {"columns", "rows"}:
            raise ValueError("malformed source inventory table")
        columns, rows = table["columns"], table["rows"]
        if (not isinstance(columns, list) or not columns or columns[0] != "path"
                or any(not isinstance(key, str) for key in columns)
                or len(set(columns[1:])) != len(columns) - 1
                or not isinstance(rows, list) or not rows):
            raise ValueError("malformed source inventory columns or rows")
        for row in rows:
            if (not isinstance(row, list) or len(row) != len(columns)
                    or not isinstance(row[0], str) or row[0] in files):
                raise ValueError("malformed or duplicate source inventory path")
            files[row[0]] = dict(zip(columns[1:], row[1:]))
    restored = {"files" if key == "files_tables" else key:
                files if key == "files_tables" else value for key, value in inventory.items()}
    return {**material, "source_inventory": restored}


def scope_judgment_material(material, scenario_ids):
    """Keep the scoped plan definitions and their prerequisites, not unrelated plans."""
    result = {**material, 'runtime.json': [row for row in material['runtime.json']
                                          if row['id'] in scenario_ids]}
    plan = material.get('plan.json')
    if not plan:
        return result
    scenarios = {row['id']: row for row in plan['scenarios']}
    included = set(scenario_ids)
    pending = list(scenario_ids)
    while pending:
        for dependency in scenarios[pending.pop()].get('depends_on', []):
            if dependency not in included:
                included.add(dependency)
                pending.append(dependency)
    result['plan.json'] = {**plan, 'scenarios': [row for row in plan['scenarios'] if row['id'] in included]}
    result['judgment_plan_scope'] = {
        'included_ids': sorted(included), 'omitted_unrelated_ids': sorted(scenarios.keys() - included),
        'notice': 'Plan projection only: selected scenario definitions and transitive prerequisites '
            'are unchanged. All insertions, frozen criteria and source remain. Return verdicts only '
            'for judgment_scope. Original plan and full runtime remain archived.'}
    return result


def _compact_runtime_subtrees(material):
    runtime = material.get('runtime.json')
    if not runtime:
        return material
    counts, keys = Counter(), set()

    def serialized(value):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

    def collect(value):
        if isinstance(value, (list, dict)):
            if isinstance(value, dict):
                keys.update(value)
            text = serialized(value)
            if len(text) >= 256:
                counts[text] += 1
            for child in (value.values() if isinstance(value, dict) else value):
                collect(child)

    collect(runtime)
    if not any(count > 1 for count in counts.values()):
        return material
    reference_key = '$arena_runtime_ref'
    while reference_key in keys:
        reference_key += '_'
    values, references = [], {}

    def encode(value):
        if not isinstance(value, (list, dict)):
            return value
        text = serialized(value)
        shared = counts[text] > 1
        if shared and text in references:
            return {reference_key: references[text]}
        encoded = ({key: encode(child) for key, child in value.items()} if isinstance(value, dict)
                   else [encode(child) for child in value])
        if shared:
            references[text] = len(values)
            values.append(encoded)
            return {reference_key: references[text]}
        return encoded

    encoded = encode(runtime)
    result = {**material, 'runtime.json': encoded, 'runtime_value_pool': {
        'encoding': 'lossless_shared_subtrees_v1', 'reference_key': reference_key, 'values': values,
        'instructions': 'Within runtime.json and pool values, an object containing only reference_key '
            'and an integer expands to values[integer], recursively. These are exact shared JSON values, '
            'not missing observations or summaries. All scenarios, events, samples, input records, '
            'timestamps and original indices are preserved. Evidence references still use the original '
            'scenario/event/sample indices. The original runtime.json on disk is unchanged.'}}
    return result if len(serialized(result)) < len(serialized(material)) else material


def _array_object_vector(values, serialized):
    """Encode a column of equal-shaped arrays while retaining list and key order."""
    if len(values) < 2:
        return None
    first = values[0]
    if not isinstance(first, list) or not first:
        return None
    if not isinstance(first[0], dict) or not first[0]:
        return None
    keys = list(first[0])
    if any(not isinstance(row, list) or len(row) != len(first) or
           any(not isinstance(item, dict) or list(item) != keys for item in row)
           for row in values):
        return None
    slots = []
    for index in range(len(first)):
        columns = []
        for key in keys:
            column = [row[index][key] for row in values]
            text = serialized(column[0])
            if all(serialized(item) == text for item in column[1:]):
                columns.append({'value': column[0]})
            else:
                columns.append({'values': column})
        slots.append(columns)
    return {'array_object_columns': {'row_count': len(values), 'keys': keys, 'array_slots': slots}}


def _compact_runtime_rows(material):
    """Share named fixed fields and flat row columns, without dropping observations."""
    if not material.get('runtime.json') or 'runtime_row_tables' in material:
        return material
    serialized = lambda value: json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    keys = set()

    def collect_keys(value):
        if isinstance(value, dict):
            keys.update(value)
            for child in value.values():
                collect_keys(child)
        elif isinstance(value, list):
            for child in value:
                collect_keys(child)

    collect_keys(material['runtime.json'])
    reference_key = '$arena_rows'
    while reference_key in keys:
        reference_key += '_'

    def flatten(value, path=()):
        if isinstance(value, dict) and value:
            return [entry for key, child in value.items() for entry in flatten(child, (*path, key))]
        return [(path, value)]

    def restore(entries):
        result = {}
        for path, value in entries:
            if not path:
                return value
            target = result
            for key in path[:-1]:
                target = target.setdefault(key, {})
            target[path[-1]] = value
        return result

    tables = []
    array_instructions = (
        ' A vector with array_object_columns reconstructs values before applying indices. For each '
        'row from 0 to row_count - 1, build an array in array_slots order. For each slot, zip '
        'keys with the slot columns to build an object in that key order. Read value for a constant '
        'column and values[row_index] otherwise.'
    )

    def encode_rows(rows, *, individual=False):
        if not rows or not all(isinstance(row, dict) for row in rows):
            return rows
        groups, active, records = [], {}, []
        for row in rows:
            entries = flatten(row)
            paths = tuple(path for path, _ in entries)
            values = dict(entries)
            index = active.get(paths)
            if index is None or len(groups[index]['rows']) == 256:
                index = len(groups)
                active[paths] = index
                groups.append({'paths': paths, 'fixed': dict(entries), 'rows': []})
            group = groups[index]
            for path in list(group['fixed']):
                if serialized(group['fixed'][path]) != serialized(values[path]):
                    del group['fixed'][path]
            group['rows'].append(values)
            records.append((index, values))
        schemas, vectors, vector_ids = [], [], {}
        for group in groups:
            columns = [path for path in group['paths'] if path not in group['fixed']]
            refs = []
            for path in columns:
                values = [row[path] for row in group['rows']]
                text = serialized(values)
                if text not in vector_ids:
                    vector_ids[text] = len(vectors)
                    unique, ids, indices = [], {}, []
                    for value in values:
                        key = serialized(value)
                        if key not in ids:
                            ids[key] = len(unique)
                            unique.append(value)
                        indices.append(ids[key])
                    choices = [{'values': values}, {'values': unique, 'indices': indices}]
                    for sequence, extra in [(values, {}), (unique, {'indices': indices})]:
                        if all(type(value) in (int, float) for value in sequence):
                            numbers = [serialized(value) for value in sequence]
                            prefix = commonprefix(numbers)
                            if prefix:
                                choices.append({'number_prefix': prefix,
                                                'suffixes': [value[len(prefix):] for value in numbers], **extra})
                    best = min(choices, key=lambda value: len(serialized(value)))
                    array_columns = _array_object_vector(values, serialized)
                    if array_columns is not None:
                        array_choices = [array_columns]
                        if len(unique) < len(values):
                            indexed_columns = _array_object_vector(unique, serialized)
                            if indexed_columns is not None:
                                array_choices.append({**indexed_columns, 'indices': indices})
                        packed = min(array_choices, key=lambda value: len(serialized(value)))
                        if len(serialized(packed)) + len(array_instructions) < len(serialized(best)):
                            best = packed
                    vectors.append(best)
                refs.append(vector_ids[text])
            schemas.append({'field_order': [list(path) for path in group['paths']],
                            'fixed': restore(list(group['fixed'].items())),
                            'columns': [list(path) for path in columns], 'vector_indices': refs})
        table = {'schemas': schemas, 'record_schemas': [index for index, _ in records],
                 'vectors': vectors}
        index = len(tables)
        replacement = ([{reference_key: [index, i]} for i in range(len(rows))]
                       if individual else {reference_key: index})
        if len(serialized(table)) + len(serialized(replacement)) >= len(serialized(rows)):
            return rows
        tables.append(table)
        return replacement

    runtime = deepcopy(material['runtime.json'])
    for row in runtime:
        if isinstance(row.get('samples'), list):
            row['samples'] = encode_rows(row['samples'])
        events = row.get('events', [])
        for field in ('state', 'capture'):
            selected = [event for event in events if isinstance(event.get(field), dict)]
            encoded = encode_rows([event[field] for event in selected], individual=True)
            for event, value in zip(selected, encoded):
                event[field] = value
        for action in row.get('actions', []):
            wait = action.get('condition_wait')
            if isinstance(wait, dict) and isinstance(wait.get('checks'), list):
                wait['checks'] = encode_rows(wait['checks'])
    if not tables:
        return material
    array_instructions = array_instructions if any(
        'array_object_columns' in vector for table in tables for vector in table['vectors']
    ) else ''
    candidate = {**material, 'runtime.json': runtime, 'runtime_row_tables': {
        'encoding': 'lossless_named_columns_v1', 'reference_key': reference_key,
        'tables': tables,
        'instructions': (
            'Within runtime.json only, an object containing only reference_key and an integer '
            'expands to the entire indexed table; [table_index,row_index] expands to one row. '
            'record_schemas[i] selects the schema for original row i; its row_index is the count of '
            'earlier occurrences of that schema. Its fixed object holds exact common fields; columns '
            'lists literal key paths; vector_indices selects their vectors. If indices is present, '
            'values[indices[row_index]] is its value, otherwise values[row_index]. A numeric vector '
            'may instead contain number_prefix and suffixes: concatenate the prefix and each suffix '
            'as strings, then parse that exact JSON number to obtain values. This is string '
            'factorization, never addition, rounding, interpolation or a time offset. Flatten fixed '
            'by descending nonempty objects only (arrays and empty objects remain literal leaves), '
            'add each column path/value pair, then rebuild all field_order paths in that exact order. '
            'Paths are arrays of literal keys, never dotted expressions. Table values are literal '
            'JSON, never recursively decoded as references. Every original row, sample index, '
            'missing/null distinction, numeric type, timestamp, input, acquisition poll and error '
            'remains exact. No observation is inferred or carried forward. Each storage schema '
            'covers at most256 same-shape rows; it is not a game-state label. '
            'Runtime event/sample indices and screenshot paths are unchanged. Resolve the tables '
            'before applying any separate runtime_value_pool decoder. Original files remain archived.'
            + array_instructions)
    }}
    return candidate if len(serialized(candidate)) < len(serialized(material)) else material


def _compact_readable_runtime(material):
    """Store consecutive equal-shape sample/check rows in directly labelled blocks."""
    if not material.get('runtime.json') or any(key in material for key in (
            'runtime_value_pool', 'runtime_sample_tables', 'runtime_row_tables', 'runtime_observation_blocks')):
        return material
    serialized = lambda value: json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    keys = set()
    def collect_keys(value):
        if isinstance(value, dict):
            keys.update(value)
            for child in value.values():
                collect_keys(child)
        elif isinstance(value, list):
            for child in value:
                collect_keys(child)
    collect_keys(material['runtime.json'])
    reference_key = '$arena_observation_blocks'
    while reference_key in keys:
        reference_key += '_'
    def flatten(value, path=(), record_arrays=False):
        if isinstance(value, dict) and value:
            return [entry for key, child in value.items()
                    for entry in flatten(child, (*path, key), record_arrays)]
        if record_arrays and isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            return [entry for index, child in enumerate(value)
                    for entry in flatten(child, (*path, index), record_arrays)]
        return [(path, value)]
    def restore(entries):
        result = {}
        for path, value in entries:
            if not path:
                return value
            current = result
            for key in path[:-1]:
                current = current.setdefault(str(key), {})
            current[str(path[-1])] = value
        return result
    literal_path_notice = 'Arrays and empty objects are literal leaves. '
    array_path_notice = (
        'String path components are literal object keys; integer components are original zero-based '
        'array indices (never stable entity IDs). Nonempty arrays of objects may be expanded this way; '
        'other arrays and empty objects remain literal leaves. fixed is a nested field lookup: '
        'look up every component as a string, including array indices. It contains only captured '
        'common fields, not padded array elements. For each field_order path, take its exact value '
        'from the aligned columns entry if present, otherwise from fixed. Rebuild paths in order, '
        'creating an array when the next component is an integer and an object otherwise. '
        'Array order, lengths and object field order remain exact; never match entities by ID or '
        'carry values between blocks. ')
    tables = []
    def make_table(rows, record_arrays):
        blocks = []
        for row_index, row in enumerate(rows):
            entries = flatten(row, record_arrays=record_arrays)
            paths, values = tuple(path for path, _ in entries), dict(entries)
            if not blocks or blocks[-1]['paths'] != paths or len(blocks[-1]['rows']) >= 64:
                blocks.append({'first_row': row_index, 'paths': paths, 'fixed': dict(entries), 'rows': []})
            block = blocks[-1]
            for path in list(block['fixed']):
                if serialized(block['fixed'][path]) != serialized(values[path]):
                    del block['fixed'][path]
            block['rows'].append(values)
        encoded = []
        for block in blocks:
            columns = [path for path in block['paths'] if path not in block['fixed']]
            encoded.append({'rows_inclusive': [block['first_row'], block['first_row'] + len(block['rows']) - 1],
                            'field_order': [list(path) for path in block['paths']],
                            'fixed': restore(list(block['fixed'].items())),
                            'columns': [list(path) for path in columns],
                            'rows': [{'row_index': block['first_row'] + index,
                                      'values': [values[path] for path in columns]}
                                     for index, values in enumerate(block['rows'])]})
        return {'row_count': len(rows), 'blocks': encoded}
    def encode(rows):
        if not rows or not all(isinstance(row, dict) for row in rows):
            return rows
        table, indexed = make_table(rows, False), make_table(rows, True)
        # Charge the extra decoding notice before adopting an indexed table.
        if len(serialized(indexed)) + len(array_path_notice) < len(serialized(table)) + len(literal_path_notice):
            table = indexed
        replacement = {reference_key: len(tables)}
        if len(serialized(table)) + len(serialized(replacement)) >= len(serialized(rows)):
            return rows
        tables.append(table)
        return replacement
    runtime = deepcopy(material['runtime.json'])
    for row in runtime:
        if isinstance(row.get('samples'), list):
            row['samples'] = encode(row['samples'])
        for action in row.get('actions', []):
            wait = action.get('condition_wait')
            if isinstance(wait, dict) and isinstance(wait.get('checks'), list):
                wait['checks'] = encode(wait['checks'])
    if not tables:
        return material
    array_paths = any(type(key) is int for table in tables for block in table['blocks']
                      for path in block['field_order'] for key in path)
    path_notice = array_path_notice if array_paths else literal_path_notice
    candidate = {**material, 'runtime.json': runtime, 'runtime_observation_blocks': {
        'encoding': 'literal_numeric_rows_with_fixed_fields_v3' if array_paths else
                    'literal_numeric_rows_with_fixed_fields_v2', 'reference_key': reference_key,
        'tables': tables, 'instructions': 'Only samples and condition_wait.checks are tabled. All events, '
        'event.state, event.capture, input edges and screenshot paths remain directly readable. '
        'Each block declares its original inclusive row-index range. fixed contains exact fields '
        'common to every row in that range; columns lists literal nested key paths for the changing '
        'values. Each rows entry has row_index, the original zero-based index in this table\'s '
        'samples or condition_wait.checks array, and values, the direct JSON values aligned with '
        'columns. Read row_index directly; do not count rows or use action/event indices. '
        'Only samples tables use row_index as an evidence sample_index. No value '
        'dictionary, numeric prefix/suffix, row-schema stream or interpolation is used. Reconstruct '
        'field_order paths from fixed and that one row. ' + path_notice +
        'Missing/null, numeric types/precision, timestamps and every observation are preserved. '
        'Read event states directly first; only inspect the indexed sample blocks needed by the '
        'contract. Preserve its complete observation window and throughout obligations; event-only '
        'reading never establishes continuous coverage. Do not expand or enumerate long arrays in '
        'the response. Cite the actual original indices and observations used.'}}
    return candidate if len(serialized(candidate)) < len(serialized(material)) else material


def compact_judgment_material(material, *, drop_history=False):
    """Choose a smaller reversible transport; original request/runtime are never mutated."""
    if drop_history:
        material = drop_judgment_history(material)
    material = compact_request_material(material)
    material = compact_source_inventory(material)
    if not material.get('runtime.json') or any(
            key in material for key in ('runtime_value_pool', 'runtime_sample_tables', 'runtime_row_tables', 'runtime_observation_blocks')):
        return material

    def serialized(value):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'))

    if (material.get('judgment_atomic_scope') or material.get('judgment_check_scope')
            or material.get('evidence_projection', {}).get('schema') in (
                'single-native-evidence-source-transport/v1',
                'batch-native-evidence-source-transport/v1')):
        return _compact_readable_runtime(material)

    best = _compact_runtime_subtrees(material)
    row_candidate = _compact_runtime_rows(material)
    if len(serialized(row_candidate)) < len(serialized(best)):
        best = row_candidate
    keys = set()

    def collect_keys(value):
        if isinstance(value, dict):
            keys.update(value)
            for child in value.values():
                collect_keys(child)
        elif isinstance(value, list):
            for child in value:
                collect_keys(child)

    collect_keys(material['runtime.json'])
    reference_key = '$arena_sample_table'
    while reference_key in keys:
        reference_key += '_'
    tables, runtime = [], []
    for row in material['runtime.json']:
        samples = row.get('samples')
        if not samples or not isinstance(samples, list) or not all(isinstance(s, dict) for s in samples):
            runtime.append(row)
            continue
        schemas, schema_ids, values, value_ids, records = [], {}, [], {}, []
        for sample in samples:
            schema = tuple(sample)
            if schema not in schema_ids:
                schema_ids[schema] = len(schemas)
                schemas.append(list(schema))
            indices = []
            for value in sample.values():
                text = serialized(value)
                if text not in value_ids:
                    value_ids[text] = len(values)
                    values.append(value)
                indices.append(value_ids[text])
            records.append([schema_ids[schema], indices])
        table = {'schemas': schemas, 'records': records, 'values': values}
        # Small/unique samples need not pay the table overhead.
        if len(serialized(table)) >= len(serialized(samples)):
            runtime.append(row)
            continue
        runtime.append({**row, 'samples': {reference_key: len(tables)}})
        tables.append(table)
    if not tables:
        return best
    candidate = {**material, 'runtime.json': runtime, 'runtime_sample_tables': {
        'encoding': 'lossless_sample_rows_v1', 'reference_key': reference_key, 'tables': tables,
        'instructions': 'First expand runtime_value_pool references within runtime.json and its pool '
            'values only, if present. Then replace each scenario samples object containing only '
            'reference_key and a table index with that table decoded as follows: records[i] is '
            '[schema_index, value_indices]; zip schemas[schema_index] with literal '
            'values[value_indices[j]] to reconstruct sample i. Table values are literal JSON, '
            'never reference objects. Missing keys remain missing; null is an explicit value. '
            'Every original sample and its zero-based sample_index, order, exact times, capture '
            'bounds, read_errors and empty states are preserved. Empty states/read errors do not '
            'prove successful observation. Events and image references are unchanged. '
            'The original runtime.json on disk is unchanged.'}}
    candidate = _compact_runtime_subtrees(candidate)
    return candidate if len(serialized(candidate)) < len(serialized(best)) else best


def accepts_sparse_samples(atom, check_dict) -> bool:
    """Whether this frozen atom and its bound plan check permit omitted sample rows."""
    if (not isinstance(atom, dict) or not isinstance(check_dict, dict)
            or any(not isinstance(check_dict.get(k), str) or not check_dict[k] for k in ("atom_id", "case_id"))
            or atom.get("id") != check_dict["atom_id"]
            or any(check_dict.get(k) is not None for k in (
                "action_response", "input_duration", "navigation_deadline_ms", "observe_before_action"))):
        return False
    template = atom.get("template")
    if (not isinstance(template, dict) or template.get("throughout") is not False
            or "temporal_mode" not in template or template["temporal_mode"] is not None):
        return False
    contract = atom.get("contract", {})
    if not isinstance(contract, dict) or not isinstance(routes := contract.get("evidence_any_of", []), list):
        return False
    return all(isinstance(group, list) and all(isinstance(entry, dict) and entry.get("kind") != "video"
                                                for entry in group)
               for group in [contract.get("evidence", []), *routes])


def _point_sample_scene(material, scene_id):
    """Resolve every selected plan check to exactly one eligible frozen atom."""
    scenes = [s for s in material.get("plan.json", {}).get("scenarios", []) if s.get("id") == scene_id]
    if not scene_id or len(scenes) != 1 or not scenes[0].get("atomic_checks"):
        return None
    spec = material.get("request.json", {}).get("rubric_specification", {})
    atoms = [a for r in spec.get("detailed_rubrics", {}).get("rubrics", []) for a in r.get("atoms", [])]
    for check in scenes[0]["atomic_checks"]:
        if not isinstance(check, dict):
            return None
        matched = [a for a in atoms if a.get("id") == check.get("atom_id")]
        if len(matched) != 1 or not accepts_sparse_samples(matched[0], check):
            return None
    return scenes[0]


def _max_sample_gap(samples, kept):
    def clock_value(v):
        return type(v) in (int, float) and 0 <= v and isfinite(v)

    largest = None
    for i, j in zip(kept, kept[1:]):
        a, b = samples[i], samples[j]
        if a["action_index"] != b["action_index"]:
            continue
        if a.get("source") == FRAME_SAMPLE_SOURCE or b.get("source") == FRAME_SAMPLE_SOURCE:
            ca, cb = a.get("page_clock"), b.get("page_clock")
            if (a.get("source") != b.get("source") or not isinstance(ca, dict) or not isinstance(cb, dict)
                    or not all(clock_value(c.get("time_origin_ms")) for c in (ca, cb))
                    or ca["time_origin_ms"] != cb["time_origin_ms"]):
                return None
            start, end = ca.get("now_ms"), cb.get("now_ms")
        else:
            start, end = a.get("t_ms"), b.get("t_ms")
        if not clock_value(start) or not clock_value(end) or end < start:
            return None
        gap = end - start
        largest = gap if largest is None else max(largest, gap)
    return largest


THINNING_NOTICE = ("For this scenario's samples only, this disclosure overrides any default "
    "scope or transport notice claiming complete sample coverage. Only listed row_index "
    "values were supplied; original indices in omitted_sample_ranges (inclusive) "
    "were NOT supplied. Never cite or interpolate them; use each supplied "
    "original row_index. Events, images, actions, polls, action boundaries and read "
    "errors remain intact. The maximum gap uses same-action host t_ms or same-document "
    "frame page_clock.now_ms; null means unknown. Missing proof remains UNKNOWN.")


def _sample_plan(material, row):
    """Anchors and optional samples of one judged scene's readable samples table, or None."""
    scene = _point_sample_scene(material, row.get("id"))
    samples = row.get("samples")
    if scene is None or not isinstance(samples, list) or not samples:
        return None
    if any(type(s.get("action_index")) is not int or s["action_index"] < 0 for s in samples):
        return None
    anchors = {0, len(samples) - 1}
    for i, sample in enumerate(samples):
        if sample.get("read_errors") or sample.get("error"):
            anchors.add(i)
        if i and samples[i - 1]["action_index"] != sample["action_index"]:
            anchors.update((i - 1, i))
    return {"scene": scene, "samples": samples, "anchors": anchors,
            "optional": [i for i in range(len(samples)) if i not in anchors]}


def fit_judgment_samples(material, budget, finish=lambda value: value):
    """Fit one judged scene or a batch of scenes; thin only readable samples tables.

    Every selected check of every scene must resolve to exactly one eligible frozen atom, and each
    scene needs its own samples table. Each scene keeps every anchor and a proportional, evenly
    spaced share of its optional samples, and declares exactly what was omitted. Nothing else in
    the material changes.
    """
    runtime = material.get("runtime.json") or []
    if not runtime or "judgment_sample_thinning" in material:
        return None
    plans = []
    for row in runtime:
        plan = _sample_plan(material, row)
        if plan is None:
            return None
        plans.append(plan)

    def fits(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"))) <= budget

    compact = compact_source_inventory(compact_request_material(deepcopy(material)))
    compact = finish(_compact_readable_runtime(compact))
    if fits(compact):
        return compact
    blocks = compact.get("runtime_observation_blocks")
    rows = {row.get("id"): row for row in compact.get("runtime.json") or []}
    if not blocks or not isinstance(blocks.get("tables"), list):
        return None
    tables_seen = set()
    for plan in plans:
        ref = (rows.get(plan["scene"]["id"]) or {}).get("samples")
        if not isinstance(ref, dict) or set(ref) != {blocks.get("reference_key")}:
            return None
        table_id = ref[blocks["reference_key"]]
        if (type(table_id) is not int or not 0 <= table_id < len(blocks["tables"])
                or table_id in tables_seen):
            return None      # A shared table cannot declare one scene's omissions.
        tables_seen.add(table_id)
        plan["table_id"] = table_id

    def declaration(plan, kept, ordered):
        return {"schema": "deterministic-sample-thinning/v1", "scenario_id": plan["scene"]["id"],
                "original_sample_count": len(plan["samples"]), "supplied_sample_count": len(kept),
                "omitted_sample_ranges": [[a + 1, b - 1] for a, b in zip(ordered, ordered[1:]) if b > a + 1],
                "nominal_sample_interval_ms": plan["scene"].get("sample_interval_ms"),
                "max_supplied_gap_ms_within_action": _max_sample_gap(plan["samples"], ordered),
                "notice": THINNING_NOTICE}

    def candidate(permille):
        tables = list(blocks["tables"])
        declarations = []
        for plan in plans:
            optional = plan["optional"]
            if optional:
                count = len(optional) * permille // 1000
                kept = plan["anchors"] | {i for n, i in enumerate(optional)
                                          if (n + 1) * count // len(optional) != n * count // len(optional)}
            else:
                kept = set(plan["anchors"])
            ordered = sorted(kept)
            table = tables[plan["table_id"]]
            tables[plan["table_id"]] = {**table, "blocks": [
                {**block, "rows": retained} for block in table["blocks"]
                if (retained := [r for r in block["rows"] if r["row_index"] in kept])]}
            declarations.append(declaration(plan, kept, ordered))
        return {**compact, "runtime_observation_blocks": {**blocks, "tables": tables},
                # One scene keeps the single declaration; a batch declares each scene.
                "judgment_sample_thinning": declarations[0] if len(declarations) == 1 else declarations}

    best = candidate(0)
    if not fits(best):
        return None
    low, high = 0, 1000
    while low <= high:
        middle = (low + high) // 2
        trial = candidate(middle)
        if fits(trial):
            best, low = trial, middle + 1
        else:
            high = middle - 1
    return best
