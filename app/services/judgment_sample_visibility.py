"""Verify original sample indices against the rows in one judge request."""
import json


def _declarations(material):
    """The thinning declarations of a request, and whether the request is a batch."""
    meta = material.get("judgment_sample_thinning")
    if meta is None:
        return [], False
    if isinstance(meta, list):
        return meta, True
    return [meta], False


def _table_rows(blocks, row):
    """(count, supplied indices) of the samples table one runtime row references, or None."""
    ref = row.get("samples")
    if not isinstance(ref, dict) or not blocks or set(ref) != {blocks.get("reference_key")}:
        return None
    try:
        index = ref[blocks["reference_key"]]
        if type(index) is not int or not 0 <= index < len(blocks["tables"]):
            raise ValueError("invalid judgment samples table reference")
        table = blocks["tables"][index]
        count = table["row_count"]
        ids = [entry["row_index"] for block in table["blocks"] for entry in block["rows"]]
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError("malformed judgment samples table") from error
    if (type(count) is not int or count < 0 or any(type(i) is not int or not 0 <= i < count for i in ids)
            or any(a >= b for a, b in zip(ids, ids[1:]))):
        raise ValueError("invalid original indices in judgment samples table")
    return count, ids


def sample_visibility(material):
    if not isinstance(material, dict):
        raise ValueError("invalid judge request data object")
    declarations, batched = _declarations(material)
    blocks = material.get("runtime_observation_blocks")
    runtime = material.get("runtime.json", [])
    if not declarations:
        if not blocks:
            return None
        if not isinstance(runtime, list) or not isinstance(blocks, dict):
            raise ValueError("invalid judgment sample transport")
        for row in runtime:
            if not isinstance(row, dict):
                raise ValueError("invalid judgment runtime scenario")
            found = _table_rows(blocks, row)
            if found is not None and len(found[1]) != found[0]:
                raise ValueError("undeclared omissions in judgment samples table")
        return None
    if not isinstance(runtime, list) or not isinstance(blocks, dict):
        raise ValueError("invalid judgment sample transport")
    ids = [d.get("scenario_id") if isinstance(d, dict) else None for d in declarations]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid judgment sample thinning scope")
    results = [_visible_rows(runtime, blocks, declaration) for declaration in declarations]
    # A scene the batch did not declare must have been supplied whole.
    declared = set(ids)
    for row in runtime:
        if not isinstance(row, dict) or row.get("id") in declared:
            continue
        found = _table_rows(blocks, row)
        if found is not None and len(found[1]) != found[0]:
            raise ValueError("undeclared omissions in judgment samples table")
    return results if batched else results[0]


def _visible_rows(runtime, blocks, meta):
    """The declaration of one scene, checked against the rows actually supplied for it."""
    if meta.get("schema") != "deterministic-sample-thinning/v1":
        raise ValueError("invalid judgment sample thinning scope")
    row = next((row for row in runtime if isinstance(row, dict) and row.get("id") == meta.get("scenario_id")), None)
    if not isinstance(row, dict):
        raise ValueError("invalid judgment runtime scenario")
    found = _table_rows(blocks, row)
    if found is None:
        raise ValueError("sample thinning without a readable samples table")
    count, ids = found
    omitted = [[a + 1, b - 1] for a, b in zip([-1, *ids], [*ids, count]) if b > a + 1]
    ranges = meta.get("omitted_sample_ranges")
    if (not ids or not omitted or not isinstance(row.get("id"), str) or not row["id"]
            or meta.get("scenario_id") != row["id"]
            or type(meta.get("original_sample_count")) is not int or meta["original_sample_count"] != count
            or type(meta.get("supplied_sample_count")) is not int or meta["supplied_sample_count"] != len(ids)
            or ranges != omitted or any(type(i) is not int for pair in ranges for i in pair)):
        raise ValueError("sample thinning declaration differs from supplied rows")
    return {"scenario_id": row["id"], "original_sample_count": count, "visible_indices": frozenset(ids)}


def visibility_from_prompt(prompt):
    from app.services.scene_harness import MODEL_DATA_NOTE
    # Newlines in JSON strings are escaped. The last literal host separator
    # precedes the real payload even when repair feedback quotes an old prompt.
    _, marker, suffix = prompt.rpartition(MODEL_DATA_NOTE)
    if not marker:
        return None  # Older unprojected requests used plain text.
    start = suffix.find("{")
    if start < 0:
        raise ValueError("judge request has no material after its data separator")
    return sample_visibility(json.loads(suffix[start:]))


def for_scene(visibility, scenario_id):
    """The declaration that applies to one scene, or None when the scene was not thinned."""
    if isinstance(visibility, list):
        return next((item for item in visibility if item["scenario_id"] == scenario_id), None)
    return visibility


def validate_check_visibility(visibility, scenario_id, check, *, original_count=None):
    if visibility is None:
        return
    if isinstance(visibility, list):
        # A batch declares only the scenes it thinned; the other scenes were supplied whole.
        visibility = for_scene(visibility, scenario_id)
        if visibility is None:
            return
    if (scenario_id != visibility["scenario_id"]
            or original_count is not None and original_count != visibility["original_sample_count"]):
        raise ValueError("sample visibility does not match this runtime scenario")
    refs = check.get("evidence_refs", [])
    if not isinstance(refs, list):
        raise ValueError("evidence_refs must be an array")
    for ref in refs:
        if isinstance(ref, dict) and "sample_index" in ref:
            i = ref["sample_index"]
            if type(i) is not int or i not in visibility["visible_indices"]:
                raise ValueError(f"sample_index {i!r} was not supplied to this judge invocation")
