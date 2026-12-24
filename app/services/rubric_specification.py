"""Validate and fingerprint frozen rubric specifications without changing their meaning."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re


def specification_hash(spec: dict) -> str:
    encoded = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def effective_weight(value) -> float:
    if isinstance(value, bool):
        raise ValueError("Scored rubric weights cannot be boolean")
    weight = 1.0 if value is None else float(value)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("Scored rubric weights must be finite and positive")
    return weight


CANDIDATE_SCHEMA = "hardbench-v5-rubric-candidate/v1"
FROZEN_PACK = "frozen_pack"


def uses_advisory_scene_audit(specification: dict) -> bool:
    """Run the scene adapter audit independently of prior rubric review history."""
    return specification.get("assurance_mode") in ("advisory_audit", FROZEN_PACK)


def bind_frozen_pack(candidate: dict, request: dict, criteria: list[dict]) -> dict:
    """Bind the supplied rows, prompt and tracks without claiming a semantic review."""
    from app.services.frozen_rubric import VERSION

    if (not isinstance(candidate, dict) or candidate.get("schema") != CANDIDATE_SCHEMA
            or set(candidate) != {"schema", "source", "input_sha256", "detailed_rubrics"}):
        raise ValueError("Expected a frozen HardBench v5 candidate")
    try:
        tracks = {row["id"]: row["rubric_track"] for row in criteria}
    except (TypeError, KeyError) as exc:
        raise ValueError("Each imported criterion needs an ID and an explicit track") from exc
    spec = {
        "module": FROZEN_PACK, "version": VERSION, "status": "SPECIFICATION_ONLY",
        "assurance_mode": FROZEN_PACK, "input": request, "parent_tracks": tracks,
        "source": candidate["source"], "input_sha256": candidate["input_sha256"],
        "detailed_rubrics": candidate["detailed_rubrics"],
        "candidate_sha256": specification_hash(candidate),
    }
    return validate_rubric_specification(spec, criteria)


def _pack_candidate_hash(spec: dict) -> str:
    return specification_hash({
        "schema": CANDIDATE_SCHEMA, "source": spec["source"],
        "input_sha256": spec["input_sha256"], "detailed_rubrics": spec["detailed_rubrics"],
    })


def _validate_pack_binding(spec: dict, published: dict, request) -> None:
    required = {"module", "version", "status", "assurance_mode", "input", "parent_tracks",
                "source", "input_sha256", "candidate_sha256", "detailed_rubrics"}
    partial = "source_specification_sha256" in spec
    if partial:
        required.add("source_specification_sha256")
        original_hash = spec["source_specification_sha256"]
        if not isinstance(original_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", original_hash):
            raise ValueError("Missing original specification fingerprint for parent selection")
    if set(spec) != required or spec["assurance_mode"] != FROZEN_PACK:
        raise ValueError("Unexpected frozen pack metadata")
    source = spec["source"]
    if (not isinstance(source, dict) or set(source) != {"schema", "task", "sha256"}
            or source["schema"] != "rubric-decomposition/v1"
            or not isinstance(source["task"], str) or not source["task"].strip()
            or not isinstance(source["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"])):
        raise ValueError("Invalid frozen pack source reference")
    if not isinstance(spec["parent_tracks"], dict):
        raise ValueError("Missing frozen parent tracks")
    if not partial and len(published) != len(request.rubrics):
        raise ValueError("A frozen pack must contain all declared parent rubrics")
    if spec["input_sha256"] != specification_hash({"request": spec["input"], "parent_tracks": spec["parent_tracks"]}):
        raise ValueError("Frozen pack differs from its bound prompt, history or criteria")
    if spec["candidate_sha256"] != _pack_candidate_hash(spec):
        raise ValueError("Frozen pack candidate fingerprint mismatch")


def validate_rubric_specification(spec: dict, criteria=None, *, prompt: str | None = None) -> dict:
    from app.services.frozen_rubric import (
        VERSION, FrozenRubricInput, DetailedRubrics,
    )
    from app.services.score_statistics import criterion_tracks

    if not isinstance(spec, dict) or spec.get("module") not in ("rubric_decomposition", FROZEN_PACK):
        raise ValueError("Expected a frozen scoring specification")
    if spec.get("version") != VERSION or spec.get("status") != "SPECIFICATION_ONLY":
        raise ValueError("Unsupported rubric specification version or status")
    pack = spec["module"] == FROZEN_PACK
    if not pack:
        if not isinstance(spec.get("harness"), str) or not spec["harness"]:
            raise ValueError("Legacy specification must identify its original harness")
        for key in ("prompt_sha256", "review_prompt_sha256"):
            if not isinstance(spec.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", spec[key]):
                raise ValueError(f"Specification must record {key}")
    try:
        request = FrozenRubricInput.model_validate(spec["input"])
        detailed = DetailedRubrics.model_validate(spec["detailed_rubrics"])
        # Pydantic accepts booleans as floats; check the original scored rows.
        for section in (spec["input"], spec["detailed_rubrics"]):
            for row in section["rubrics"]:
                if isinstance(row.get("weight"), bool):
                    effective_weight(row["weight"])
        if detailed.checkpoint != request.checkpoint:
            raise ValueError("checkpoint changed")
        published = {row.criterion_id: row for row in detailed.rubrics}
        if len(published) != len(detailed.rubrics):
            raise ValueError("published parent rubric IDs must be unique")
        if len(published) == len(request.rubrics):
            detailed.validate_against(request, allow_prompt_unresolved=spec.get('assurance_mode') == 'advisory_audit')
        else:
            # Partially published spec: validate only the frozen
            # rows against the full request context (history quotes stay checkable).
            expected = {r.id: r for r in request.rubrics}
            contexts = {h.checkpoint: h for h in [*request.history, request]}
            atom_ids = set()
            for row in detailed.rubrics:
                if row.criterion_id not in expected:
                    raise ValueError(f"{row.criterion_id}: breakdown for an unsupplied rubric")
                row.validate_against_parent(expected[row.criterion_id], contexts,
                                            request.checkpoint, atom_ids,
                                            allow_prompt_unresolved=spec.get('assurance_mode') == 'advisory_audit')
        assurance = spec.get("assurance_mode", "independent_review")
        if pack:
            _validate_pack_binding(spec, published, request)
        else:
            _validate_review_record(spec, assurance, request, detailed, published)
    except KeyError as error:
        raise ValueError(f"Specification missing {error.args[0]}") from error
    if 'evaluation_scope' in spec:
        from app.services.rubric_scope import (
            EvaluationScope, validate_scope, validate_scored_scope, validate_legacy_public_scope_certificates,
        )
        scope = EvaluationScope.model_validate(spec['evaluation_scope'])
        if spec.get('rubric_track', 'public') == 'hidden':
            from app.services.frozen_provenance import HiddenRubric, Round, validate_refs
            source = spec.get('hidden_scope_source')
            if (not isinstance(source, dict)
                    or set(source) not in ({'rounds', 'parents', 'evaluation_scope'},
                                          {'rounds', 'parents', 'evaluation_scope', 'legacy_public_scope_certificates'})
                    or source.get('evaluation_scope') != spec['evaluation_scope']):
                raise ValueError('Scoped hidden requires its frozen source and matching evaluation scope')
            if source.get('legacy_public_scope_certificates') != spec.get('legacy_public_scope_certificates'):
                raise ValueError('Hidden legacy scope certificates differ from the frozen source')
            validate_legacy_public_scope_certificates(spec.get('legacy_public_scope_certificates', []),
                                                      scope, spec.get('public_specification_hashes', {}))
            rounds = [Round.model_validate(r) for r in source['rounds']]
            validate_scope(scope, {r.checkpoint: r for r in rounds})
            if {r.checkpoint: r.task_prompt for r in rounds} != {
                    r.checkpoint: r.task_prompt for r in [*request.history, request]}:
                raise ValueError('Hidden scope source prompts differ from the specification input')
            parents = [HiddenRubric.model_validate(p) for p in source['parents']]
            for parent in parents:
                if parent.checkpoint != request.checkpoint or parent.origin_checkpoint > parent.checkpoint:
                    raise ValueError('Hidden scope source must retain final-checkpoint applicability')
                validate_refs(parent.prompt_refs, {r.checkpoint: r for r in rounds}, request.checkpoint)
                if not any(r.checkpoint == parent.origin_checkpoint for r in parent.prompt_refs):
                    raise ValueError('Hidden scope source must retain its introducing prompt reference')
            if [{'id': p.id, 'text': p.text, 'weight': 1.0} for p in parents] != [
                    p.model_dump(mode='json') for p in request.rubrics]:
                raise ValueError('Hidden scope source differs from the scored parent table')
            validate_scored_scope(scope, parents, detailed)
        elif 'authoring_source' not in spec:
            raise ValueError('Scoped public requires a frozen authoring source')
    elif 'hidden_scope_source' in spec:
        raise ValueError('Cannot remove the frozen hidden evaluation scope')
    if 'legacy_public_scope_certificates' in spec and (spec.get('rubric_track') != 'hidden' or 'evaluation_scope' not in spec):
        raise ValueError('Legacy public scope certificates require a scoped hidden specification')
    if spec.get('authoring_protocol') == 'hidden_parent_atoms_legacy_empty_audio_scope_v1' and not spec.get('legacy_public_scope_certificates'):
        raise ValueError('Legacy-compatible hidden protocol requires its frozen public scope certificates')
    if prompt is not None and request.task_prompt != prompt:
        raise ValueError("Task prompt differs from the frozen specification input")
    criterion_tracks([row.model_dump(mode="json") for row in request.rubrics], spec)
    if criteria is not None:
        ids = [row["id"] for row in criteria]
        if len(ids) != len(set(ids)):
            raise ValueError("Criteria IDs must be unique")
        expected = {row.id: row for row in request.rubrics}
        missing = set(expected) - set(ids)
        extra = set(ids) - set(expected)
        if missing or extra:
            raise ValueError(f"Criteria must cover exactly the original parent rubrics: missing={sorted(missing)}, extra={sorted(extra)}")
        for row in criteria:
            parent = expected[row["id"]]
            # The existing import API trims descriptions; preserve the original
            # text inside the artifact while tolerating only that outer whitespace.
            if row.get("description", "").strip() != parent.text.strip():
                raise ValueError(f"{parent.id}: criterion text differs from frozen specification")
            if effective_weight(row.get("weight")) != effective_weight(parent.weight):
                raise ValueError(f"{parent.id}: criterion weight differs from frozen specification")
        criterion_tracks(criteria, spec)
    specification_hash(spec)  # Reject non-JSON/non-finite artifact metadata as well.
    return copy.deepcopy(spec)


def _validate_review_record(spec, assurance, request, detailed, published):
    """Check any existing review carried by an older specification."""
    from app.services.frozen_rubric import SemanticReview

    if assurance not in {"independent_review", "advisory_audit"}:
        raise ValueError("Unsupported rubric assurance mode")
    if spec.get('authoring_protocol') == 'direct_prompt_parent_atoms_v2' and 'authoring_source' not in spec:
        raise ValueError('Direct authoring v2 requires its original authoring source')
    if 'authoring_source' in spec and assurance != 'advisory_audit':
        raise ValueError('Direct authoring source requires advisory audit mode')
    if assurance == "advisory_audit":
        # An advisory audit preserves real open findings; it is never a forged
        # clean legacy approval. Structural scope/provenance checks still apply.
        from app.services.frozen_provenance import DirectAudit
        if "semantic_review" in spec:
            raise ValueError("Advisory specifications must not claim legacy semantic review approval")
        audit = DirectAudit.model_validate(spec["joint_audit"])
        if (audit.semantic_audit.model_dump(mode="json") != spec["semantic_audit"]
                or len(audit.checked_parent_ids) != len(set(audit.checked_parent_ids))
                or set(audit.checked_parent_ids) != set(published)):
            raise ValueError("Advisory audit scope differs from the published specification")
        if 'authoring_source' in spec:
            from app.services.frozen_provenance import validate_direct_source
            source = validate_direct_source(spec['authoring_source'], request, detailed, audit)
            if spec.get('evaluation_scope') != (source.evaluation_scope.model_dump(mode='json')
                                               if source.evaluation_scope is not None else None):
                raise ValueError('Specification evaluation scope differs from its frozen authoring source')
        review = audit.semantic_audit
    else:
        review = SemanticReview.model_validate(spec["semantic_review"])
    if len({row.criterion_id for row in review.rubrics}) != len(review.rubrics):
        raise ValueError("semantic review parent rubric IDs must be unique")
    if len(published) == len(request.rubrics):
        review.validate_against(request, detailed)
    else:
        parents = {r.id: r for r in request.rubrics}
        atoms = {row.criterion_id: {a.id for a in row.atoms} for row in detailed.rubrics}
        for row in review.rubrics:
            if row.criterion_id not in published:
                raise ValueError(f"{row.criterion_id}: review row for an unpublished rubric")
            for issue in row.issues:
                if issue.source_quote not in parents[row.criterion_id].text:
                    raise ValueError("review quote not in original parent rubric")
                if not set(issue.atom_ids) <= atoms.get(row.criterion_id, set()):
                    raise ValueError("review refers to unknown atom IDs")
        if {row.criterion_id for row in review.rubrics} != set(published):
            raise ValueError("partial review must cover exactly the published rubrics")
    if (assurance != "advisory_audit" and spec.get("review_mode", "strict") != "advisory"
            and any(row.issues for row in review.rubrics)):
        raise ValueError("Specification has unresolved semantic review rejections")


def select_parents(specification, parent_ids):
    """Restrict a frozen specification to the parents evaluated by one worker."""
    original = validate_rubric_specification(specification)
    if not uses_advisory_scene_audit(original):
        raise ValueError('parent selection requires an imported or advisory specification')
    rows = original['detailed_rubrics']['rubrics']
    selected = list(parent_ids)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= {r['criterion_id'] for r in rows}:
        raise ValueError(f'parent not authored or selection not unique: {selected}')
    subset = copy.deepcopy(original)
    subset['detailed_rubrics']['rubrics'] = [r for r in rows if r['criterion_id'] in selected]
    if original.get("module") == FROZEN_PACK:
        subset["source_specification_sha256"] = specification_hash(original)
        subset["candidate_sha256"] = _pack_candidate_hash(subset)
        return validate_rubric_specification(subset)
    subset['semantic_audit']['rubrics'] = [r for r in subset['semantic_audit']['rubrics'] if r['criterion_id'] in selected]
    subset['joint_audit']['semantic_audit'] = copy.deepcopy(subset['semantic_audit'])
    subset['joint_audit']['checked_parent_ids'] = selected
    subset['publication'] = 'full' if len(original['input']['rubrics']) == len(selected) else 'partial'
    subset['parent_status'] = [r for r in subset.get('parent_status', []) if r['criterion_id'] in selected]
    subset['calibration_selection'] = {
        'source_specification_sha256': specification_hash(original),
        'selected_parent_ids': selected,
        'excluded_parent_ids': [r['id'] for r in original['input']['rubrics'] if r['id'] not in selected],
        'full_input_preserved': True,
        'joint_audit_issues_scope': 'Original full audit retained; findings are not erased by selection.',
    }
    return validate_rubric_specification(subset)
