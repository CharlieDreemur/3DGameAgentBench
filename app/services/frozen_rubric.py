"""Data contracts and integrity checks; no semantic splitting or classification."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from app.services.rubric_semantics import ClaimType

VERSION = "2.0.0"
Text = Annotated[str, Field(min_length=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class HumanRubric(Strict):
    id: Text
    text: Text
    weight: float | None = Field(default=None, ge=0)

    @field_validator("weight", mode="before")
    @classmethod
    def _reject_bool_weight(cls, value):
        if isinstance(value, bool):
            raise ValueError("weight must be numeric, not boolean")
        return value


class CheckpointContext(Strict):
    checkpoint: int = Field(ge=1)
    task_prompt: str = ""
    rubrics: list[HumanRubric] = Field(default_factory=list)
    reference_rubrics: list[HumanRubric] = Field(
        default_factory=list,
        description="Original non-scoring sources for definition or role context only; weights are retained as source metadata.")

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [r.id for r in [*self.rubrics, *self.reference_rubrics]]
        if len(set(ids)) != len(ids):
            raise ValueError("rubric IDs must be unique within a checkpoint")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if not self.reference_rubrics:
            data.pop("reference_rubrics", None)
        return data


class FrozenRubricInput(CheckpointContext):
    rubrics: list[HumanRubric] = Field(min_length=1)
    history: list[CheckpointContext] = Field(default_factory=list)

    @model_validator(mode="after")
    def prior_checkpoints(self):
        cps = [h.checkpoint for h in self.history]
        if len(set(cps)) != len(cps) or any(cp >= self.checkpoint for cp in cps):
            raise ValueError("history must contain distinct earlier checkpoints")
        return self


class SourceRef(Strict):
    kind: Literal["rubric", "task_prompt"]
    checkpoint: int = Field(ge=1)
    criterion_id: str | None
    quote: Text
    purpose: Literal["requirement", "definition", "role_context"]
    supports: Text = Field(description="The specific property, definition or role this quote supports")


class Template(Strict):
    property: Text = Field(description="Concrete property, e.g. 生成数量/外观/伤害规则; never just 机制正确")
    observable: Text = Field(description="Exactly one observed attribute, not a composite feature name")
    numeric_mode: Literal["absolute", "delta", "ratio"] | None
    temporal_mode: Literal["duration", "response_delay", "interval", "sequence"] | None
    throughout: bool = Field(description="The property must hold throughout the observation interval")


class Target(Strict):
    description: Text
    identity_rule: Text = Field(description="How to identify and track the exact target, in plain language")


class Evidence(Strict):
    kind: Literal["state", "event", "geometry", "image", "video", "audio", "source"]
    requirement: Text
    temporal_role: Literal["proof", "context"] | None = Field(
        default=None,
        description="Image only. A reviewed frozen context role keeps the image mandatory but does not "
                    "make it prove the temporal relation. Omitted/proof retains the existing rendered-proof "
                    "requirement. Never infer context from VISUAL/LOGIC or assign it in a judge response.")

    @model_validator(mode="after")
    def image_temporal_role(self):
        if self.temporal_role is not None and self.kind != "image":
            raise ValueError("temporal_role is supported only for image evidence")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if self.temporal_role is None:
            data.pop("temporal_role", None)
        return data


class Observation(Strict):
    start: Text
    end: Text
    clock: str | None
    sampling: str | None


class Tolerance(Strict):
    value: str | None
    basis: Text = Field(description="Source of the tolerance, or why it is unspecified/not applicable")


class Contract(Strict):
    target: Target
    conditions: list[Text]
    input_or_trigger: Text
    expected: Text
    evidence: list[Evidence] = Field(default_factory=list)
    evidence_any_of: list[Annotated[list[Evidence], Field(min_length=1)]] = Field(
        default_factory=list,
        description="Optional alternative sufficient routes. Common evidence is always required; "
                    "PASS additionally requires every item in one explicitly selected route.")
    observation: Observation
    tolerance: Tolerance
    cases: list[Text] = Field(description="Required behavioral branches authorized by the original rubric; each becomes a scored case.")
    suggested_cases: list[Text] = Field(
        default_factory=list,
        description="Optional acquisition examples, not required scored branches or pass conditions. "
                    "Do not move an original requirement here.")

    @model_validator(mode="after")
    def nonempty_evidence(self):
        if not self.evidence and not self.evidence_any_of:
            raise ValueError("evidence or evidence_any_of must be nonempty")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        # Preserve the serialized shape and fingerprints of all old contracts.
        if not self.evidence_any_of:
            data.pop('evidence_any_of', None)
        if not self.suggested_cases:
            data.pop('suggested_cases', None)
        return data


class AtomicRubric(Strict):
    id: Text
    requirement_id: Text
    dimension: Literal["LOGIC", "VISUAL", "AUDIO"]
    claim_type: ClaimType | None = Field(
        default=None,
        description="LLM-declared semantic claim type, independently reviewed against the full contract. "
                    "New atoms must declare it; omission on a legacy atom is not approval for source-only proof.")
    category: Literal["WORLD", "ENTITY", "UI", "CAMERA", "SPATIAL_RELATION", "MECHANICS"]
    template: Template
    role: Literal["NEW", "FIX", "KEEP"] | None
    role_reason: Text
    source_refs: list[SourceRef] = Field(min_length=1)
    shared_execution_id: str | None
    contract: Contract
    open_questions: list[Text]

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        # Do not change the serialized shape or fingerprints of legacy atoms.
        if self.claim_type is None:
            data.pop("claim_type", None)
        return data

    @model_validator(mode="after")
    def required_evidence(self):
        if self.role is None and not self.open_questions:
            raise ValueError("an unknown role needs an explicit open question")
        visual_common = any(e.kind in {"image", "video"} for e in self.contract.evidence)
        visual_alternatives = bool(self.contract.evidence_any_of) and all(
            any(e.kind in {"image", "video"} for e in route)
            for route in self.contract.evidence_any_of)
        if self.dimension == "VISUAL" and not (visual_common or visual_alternatives):
            raise ValueError("VISUAL requires rendered image/video evidence")
        audio_common = any(e.kind == "audio" for e in self.contract.evidence)
        audio_alternatives = bool(self.contract.evidence_any_of) and all(
            any(e.kind == "audio" for e in route)
            for route in self.contract.evidence_any_of)
        if self.dimension == "AUDIO" and not (audio_common or audio_alternatives):
            raise ValueError("AUDIO requires actual audio evidence")
        return self


class UnresolvedRequirement(Strict):
    source_quote: Text
    reason: Text


class Requirement(Strict):
    id: Text
    source_quote: Text
    observable: Text


class RubricBreakdown(Strict):
    criterion_id: Text
    original_text: Text
    weight: float | None = Field(ge=0)
    requirements: list[Requirement]
    atoms: list[AtomicRubric]
    unresolved: list[UnresolvedRequirement]

    @field_validator("weight", mode="before")
    @classmethod
    def _reject_bool_weight(cls, value):
        if isinstance(value, bool):
            raise ValueError("weight must be numeric, not boolean")
        return value

    @model_validator(mode="after")
    def accounted_for(self):
        if not self.atoms and not self.unresolved:
            raise ValueError("a rubric must have atoms or explicit unresolved requirements")
        return self

    def validate_against_parent(self, parent, contexts, checkpoint, atom_ids, *, allow_prompt_unresolved=False):
        """Row-scoped checks shared by whole-candidate and parent-level publication.

        atom_ids is mutated across rows so duplicate atom IDs stay globally unique.
        """
        if self.original_text != parent.text or self.weight != parent.weight:
            raise ValueError("original text or weight changed")
        requirements = {r.id: r for r in self.requirements}
        if len(requirements) != len(self.requirements):
            raise ValueError("duplicate requirement ID within rubric")
        if any(r.source_quote not in parent.text for r in self.requirements):
            raise ValueError("requirement quote not in parent rubric")
        links = [a.requirement_id for a in self.atoms]
        if len(set(links)) != len(links) or set(links) != set(requirements):
            raise ValueError("requirements and atoms must have a one-to-one mapping")
        for issue in self.unresolved:
            if issue.source_quote not in parent.text and not (allow_prompt_unresolved and any(
                    cp <= checkpoint and issue.source_quote in context.task_prompt
                    for cp, context in contexts.items())):
                raise ValueError("unresolved requirement quote not in parent rubric")
        for atom in self.atoms:
            if atom.id in atom_ids:
                raise ValueError("duplicate atom ID")
            atom_ids.add(atom.id)
            if atom.template.observable != requirements[atom.requirement_id].observable:
                raise ValueError("atom observable differs from requirement ledger")
            if not any(ref.kind == "rubric" and ref.checkpoint == checkpoint
                        and ref.criterion_id == self.criterion_id and ref.purpose == "requirement"
                        for ref in atom.source_refs):
                raise ValueError("each atom must cite its current parent rubric as requirement")
            for ref in atom.source_refs:
                if ref.purpose == "requirement" and not (
                    ref.kind == "rubric" and ref.checkpoint == checkpoint
                    and ref.criterion_id == self.criterion_id
                ):
                    raise ValueError("only the current parent rubric can authorize a requirement")
                context = contexts.get(ref.checkpoint)
                if context is None:
                    raise ValueError("source refers to an unsupplied checkpoint")
                if ref.kind == "task_prompt":
                    if ref.criterion_id is not None:
                        raise ValueError("task prompt references cannot name a rubric")
                    source = context.task_prompt
                else:
                    source = next((r.text for r in [*context.rubrics, *context.reference_rubrics]
                                   if r.id == ref.criterion_id), "")
                if ref.quote not in source:
                    raise ValueError("source quote not found in the referenced input")
        return self


class DetailedRubrics(Strict):
    checkpoint: int = Field(ge=1)
    rubrics: list[RubricBreakdown] = Field(min_length=1)

    def validate_against(self, request: FrozenRubricInput, *, allow_prompt_unresolved=False):
        """Reject altered metadata or invented references; never rewrite model output."""
        if self.checkpoint != request.checkpoint:
            raise ValueError("checkpoint changed")
        expected = {r.id: r for r in request.rubrics}
        ids = [r.criterion_id for r in self.rubrics]
        if len(ids) != len(set(ids)) or set(ids) != set(expected):
            raise ValueError("every requested rubric must occur exactly once")
        contexts = {h.checkpoint: h for h in [*request.history, request]}
        atom_ids = set()
        for row in self.rubrics:
            row.validate_against_parent(expected[row.criterion_id], contexts,
                                        request.checkpoint, atom_ids,
                                        allow_prompt_unresolved=allow_prompt_unresolved)
        return self


class SemanticIssue(Strict):
    kind: Literal["MERGED_PROPERTIES", "ADDED_REQUIREMENT", "OMITTED_REQUIREMENT",
                  "WEAKENED_REQUIREMENT", "STRENGTHENED_REQUIREMENT"]
    atom_ids: list[Text] = Field(description="Empty for omitted requirements with no corresponding atom")
    source_quote: Text
    explanation: Text
    counterexample: Text = Field(description="Concrete mismatch between the original and the candidate")


class RubricReview(Strict):
    criterion_id: Text
    issues: list[SemanticIssue]


class SemanticReview(Strict):
    rubrics: list[RubricReview]

    def validate_against(self, request: FrozenRubricInput, candidate: DetailedRubrics):
        parents = {r.id: r for r in request.rubrics}
        ids = [r.criterion_id for r in self.rubrics]
        if len(ids) != len(set(ids)) or set(ids) != set(parents):
            raise ValueError("semantic review must cover every requested rubric exactly once")
        atoms = {r.criterion_id: {a.id for a in r.atoms} for r in candidate.rubrics}
        for row in self.rubrics:
            for issue in row.issues:
                if issue.source_quote not in parents[row.criterion_id].text:
                    raise ValueError("review quote not in original parent rubric")
                if not set(issue.atom_ids) <= atoms[row.criterion_id]:
                    raise ValueError("review refers to unknown atom IDs")
        return self
