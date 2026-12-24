"""Read-only integrity checks for references, scope and audit metadata of frozen rubrics."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_serializer

from app.services.frozen_rubric import FrozenRubricInput, HumanRubric, SemanticReview, Strict, Text
from app.services.rubric_scope import (
    EvaluationScope, validate_scope, validate_scope_audits, validate_scope_coverage, validate_scored_scope,
)


class Round(Strict):
    checkpoint: int = Field(ge=1)
    task_prompt: Text
    original_rubrics: list[HumanRubric] = Field(default_factory=list)


class Capabilities(Strict):
    channels: list[Literal["state", "event", "geometry", "image", "source", "audio"]] = Field(
        default_factory=lambda: ["state", "event", "geometry", "image"])
    continuous_state: bool = False
    continuous_visual: bool = False


class PromptRef(Strict):
    checkpoint: int = Field(ge=1)
    quote: Text


class AuditFinding(Strict):
    kind: Literal["PROMPT_CONFLICT", "AMBIGUOUS_THRESHOLD", "UNSUPPORTED_EVIDENCE",
                  "CONFLATED_PROPERTIES", "MISSING_TRIGGER", "ADDED_CONSTRAINT",
                  "DUPLICATE", "SUBJECTIVE_CRITERION", "OMITTED_REQUIREMENT", "SCOPE_EXCLUSION"]
    rubric_quote: Text
    prompt_refs: list[PromptRef]
    explanation: Text
    suggested_action: Text


class OriginalAudit(Strict):
    checkpoint: int = Field(ge=1)
    criterion_id: Text
    disposition: Literal["keep", "revise", "block", "out_of_scope"]
    findings: list[AuditFinding]


class Testability(Strict):
    trigger: Text
    expected: Text
    channels: list[Literal["state", "event", "geometry", "image", "source", "audio"]] = Field(min_length=1)
    coverage: Literal["endpoint", "event", "sampled", "continuous_state", "continuous_visual"]
    status: Literal["testable", "capability_gap"]
    reason: Text
    tolerance: str | None


class CoverageRow(Strict):
    checkpoint: int = Field(ge=1)
    source_quote: Text
    property: Text
    rubric_ids: list[Text] = Field(description="Related public IDs; for unresolved rows these are trace links, not proof of coverage")
    disposition: Literal["covered", "unresolved", "out_of_scope"]
    reason: Text


class HiddenRubric(Strict):
    id: Text
    checkpoint: int = Field(ge=1)
    origin_checkpoint: int = Field(ge=1)
    text: Text
    observable: Text
    basis: Literal["commonsense", "implicit_task_requirement"]
    normative_reason: Text
    prompt_refs: list[PromptRef] = Field(min_length=1)
    evidence_ids: list[Text]
    valid_alternative: Text
    distinction_from_public: Text
    final_applicability: Text
    testability: Testability


def validate_refs(refs, rounds, checkpoint, *, context=""):
    if checkpoint not in rounds:
        raise ValueError("rubric checkpoint is not in this trajectory")
    for ref in refs:
        if (ref.checkpoint not in rounds or ref.checkpoint > checkpoint or
                ref.quote not in rounds[ref.checkpoint].task_prompt):
            raise ValueError(f"source quote missing or leaks a future round: {context}, CP{ref.checkpoint}: {ref.quote!r}")


def validate_testability(test, capabilities):
    supported = set(test.channels) <= set(capabilities.channels)
    if test.coverage in {"continuous_state", "continuous_visual"}:
        supported = supported and getattr(capabilities, test.coverage)
    if not supported and test.status != "capability_gap":
        raise ValueError("unsupported evidence must be marked capability_gap, not testable")


class SourceParent(Strict):
    id: Text
    text: Text
    prompt_refs: list[PromptRef] = Field(min_length=1)
    original_parent_ids: list[Text]
    change_reason: Text
    testability: Testability


class SourceMetadata(Strict):
    checkpoint: int = Field(ge=1)
    parents: list[SourceParent] = Field(min_length=1)
    original_audit: list[OriginalAudit]
    coverage: list[CoverageRow] = Field(min_length=1)


class FrozenSource(SourceMetadata):
    version: Literal['1.0.0']
    original_request: FrozenRubricInput
    capabilities: Capabilities
    evaluation_scope: EvaluationScope | None = None

    @model_serializer(mode='wrap')
    def omit_legacy_scope(self, handler):
        result = handler(self)
        if self.evaluation_scope is None:
            result.pop('evaluation_scope', None)
        return result


class DirectAudit(Strict):
    checked_original_ids: list[Text]
    checked_parent_ids: list[Text]
    issues: list[Text]
    semantic_audit: SemanticReview


def _validate_source_metadata(source, request, capabilities, evaluation_scope=None):
    if source.checkpoint != request.checkpoint:
        raise ValueError("authoring checkpoint changed")
    contexts = {r.checkpoint: r for r in [*request.history, request]}
    originals = {r.id: r for r in request.rubrics}
    validate_scope(evaluation_scope, contexts)
    audits = [(a.checkpoint, a.criterion_id) for a in source.original_audit]
    if len(audits) != len(set(audits)) or set(audits) != {(request.checkpoint, cid) for cid in originals}:
        raise ValueError("original audit must cover every current old parent exactly once")
    validate_scope_audits(evaluation_scope, source.original_audit,
                          {(request.checkpoint, k): v for k, v in originals.items()})
    for audit in source.original_audit:
        if audit.disposition != "keep" and not audit.findings:
            raise ValueError("revised/blocked old parents require explicit findings")
        for finding in audit.findings:
            if finding.rubric_quote not in originals[audit.criterion_id].text:
                raise ValueError("old audit quote absent from original parent")
            if finding.kind == "PROMPT_CONFLICT" and (audit.disposition != "block" or not finding.prompt_refs):
                raise ValueError("prompt conflict must block old wording and cite actual task")
            validate_refs(finding.prompt_refs, contexts, request.checkpoint, context=audit.criterion_id)
    ids = [p.id for p in source.parents]
    if len(ids) != len(set(ids)) or set(ids) & set(originals):
        raise ValueError("new parent IDs must be unique and distinct from old score IDs")
    for parent in source.parents:
        if len(parent.original_parent_ids) != len(set(parent.original_parent_ids)) or not set(parent.original_parent_ids) <= set(originals):
            raise ValueError("new parent maps to duplicate or unknown original IDs")
        validate_refs(parent.prompt_refs, contexts, request.checkpoint, context=parent.id)
        validate_testability(parent.testability, capabilities)
        if "audio" in parent.testability.channels and parent.testability.status != "capability_gap":
            raise ValueError("current atomic scorer has no audio evidence channel")
        if set(parent.original_parent_ids) & {a.criterion_id for a in source.original_audit
                                             if a.disposition == 'out_of_scope'}:
            raise ValueError('out_of_scope old parent cannot map to a scored parent')
    validate_scored_scope(evaluation_scope, source.parents)
    validate_scope_coverage(evaluation_scope, source.coverage, request.checkpoint)
    invalid_coverage = [(row.checkpoint, row.source_quote) for row in source.coverage
                        if row.checkpoint != request.checkpoint or row.source_quote not in request.task_prompt]
    if invalid_coverage:
        raise ValueError(f'Coverage references outside the current prompt: {invalid_coverage!r}')
    seen, used = set(), set()
    for row in source.coverage:
        key = (row.source_quote, row.property)
        if key in seen or len(row.rubric_ids) != len(set(row.rubric_ids)):
            raise ValueError("duplicate coverage property or rubric bindings")
        seen.add(key)
        if not set(row.rubric_ids) <= set(ids) or (row.disposition == "covered" and not row.rubric_ids):
            raise ValueError("coverage must bind existing new parents")
        used.update(row.rubric_ids)
    if used != set(ids):
        raise ValueError("every new parent needs a current-prompt coverage entry")


def validate_atomic_testability(parents, detailed, capabilities):
    """Check actual mandatory evidence, including OR routes, against available channels."""
    expected = {parent.id: parent for parent in parents}
    supported = set(capabilities.channels)

    def channels(evidence):
        # Archived video is judged through its rendered image sequence.
        return {'image' if item.kind == 'video' else item.kind for item in evidence}

    for row in detailed.rubrics:
        for atom in row.atoms:
            contract = atom.contract
            if atom.dimension == 'VISUAL' and not any(item.kind == 'image' for item in contract.evidence):
                raise ValueError('judge cannot view video-only visual evidence; image is required')
            available = channels(contract.evidence) <= supported
            if contract.evidence_any_of:
                available = available and any(channels(route) <= supported for route in contract.evidence_any_of)
            if not available and expected[row.criterion_id].testability.status != 'capability_gap':
                raise ValueError(f'{atom.id}: required atomic evidence is outside capabilities; '
                                 'preserve the atom and mark parent testability capability_gap')


def validate_direct_source(source, request, detailed, audit):
    """Validate new exports without inventing provenance for legacy specifications."""
    source = FrozenSource.model_validate(source)
    _validate_source_metadata(source, source.original_request, source.capabilities, source.evaluation_scope)
    if (source.original_request.model_dump(mode='json', exclude={'rubrics'})
            != request.model_dump(mode='json', exclude={'rubrics'})
            or [(p.id, p.text, 1.0) for p in source.parents]
            != [(r.id, r.text, r.weight) for r in request.rubrics]):
        raise ValueError('authoring source differs from the frozen specification input')
    old_ids = [row.id for row in source.original_request.rubrics]
    if len(audit.checked_original_ids) != len(set(audit.checked_original_ids)) or set(audit.checked_original_ids) != set(old_ids):
        raise ValueError('joint audit must check every source old parent exactly once')
    validate_atomic_testability(source.parents, detailed, source.capabilities)
    validate_scored_scope(source.evaluation_scope, source.parents, detailed)
    return source
