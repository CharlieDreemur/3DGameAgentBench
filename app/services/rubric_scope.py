"""Explicit, caller-frozen exclusions; never infer scope by deleting prompt text."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from app.services.frozen_rubric import Strict, Text


class AudioExclusion(Strict):
    checkpoint: int = Field(ge=1)
    source_quote: Text
    reason: Text
    retained_quotes: list[Text] = Field(default_factory=list)


class EvaluationScope(Strict):
    exclude_audio: Literal[True]
    exclusions: list[AudioExclusion]


class LegacyPublicScopeReview(Strict):
    audio_obligations_present: Literal[False]
    checked_sources: list[Text] = Field(min_length=1)
    reason: Text

    @model_validator(mode='after')
    def substantive_review(self):
        if not self.reason.strip() or any(not source.strip() for source in self.checked_sources):
            raise ValueError('legacy scope certificate requires a substantive caller review')
        if not {'original_prompt', 'history', 'parents', 'atoms', 'unresolved', 'testability'} <= set(self.checked_sources):
            raise ValueError('legacy scope caller review must cover prompt, history, parents, atoms, unresolved and testability')
        return self


class LegacyPublicScopeCertificate(Strict):
    protocol: Literal['legacy_public_empty_audio_scope_v1']
    checkpoint: int = Field(ge=1)
    specification_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    input_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    specification_file_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    authoring_file_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    scope_exclusions_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    evaluation_scope: EvaluationScope
    review: LegacyPublicScopeReview
    metadata: dict | None = None


def validate_legacy_public_scope_certificates(certificates, scope, public_hashes):
    """Check caller attestations, without inferring semantic absence from keywords/channels."""
    if not isinstance(certificates, list):
        raise ValueError('legacy public scope certificates must be a JSON list')
    parsed = [LegacyPublicScopeCertificate.model_validate(c) for c in certificates]
    if not isinstance(public_hashes, dict):
        raise ValueError('legacy public scope certificates require public specification hashes')
    if len({c.checkpoint for c in parsed}) != len(parsed):
        raise ValueError('legacy public scope certificates must have unique checkpoints')
    empty_scope = {'exclude_audio': True, 'exclusions': []}
    for certificate in parsed:
        if (certificate.evaluation_scope.model_dump(mode='json') != empty_scope
                or scope_at_checkpoint(scope, certificate.checkpoint) != empty_scope):
            raise ValueError('legacy public scope certificate requires an empty complete historical scope prefix')
        if public_hashes.get(str(certificate.checkpoint)) != certificate.specification_sha256:
            raise ValueError('legacy public scope certificate differs from its public specification hash/checkpoint')
    return [c.model_dump(mode='json', exclude_none=True) for c in parsed]


def scope_at_checkpoint(scope, checkpoint):
    if scope is None:
        return None
    return {**scope.model_dump(mode='json'), 'exclusions': [e.model_dump(mode='json')
            for e in scope.exclusions if e.checkpoint <= checkpoint]}


def validate_scope(scope, contexts):
    if scope is None:
        return
    seen = set()
    for row in scope.exclusions:
        key = row.checkpoint, row.source_quote
        if key in seen or row.checkpoint not in contexts:
            raise ValueError('scope exclusions must be unique and refer to supplied checkpoints')
        seen.add(key)
        prompt = contexts[row.checkpoint].task_prompt
        if not row.source_quote.strip() or row.source_quote not in prompt or not row.reason.strip():
            raise ValueError('scope exclusion must quote the actual prompt and give a reason')
        if len(row.retained_quotes) != len(set(row.retained_quotes)):
            raise ValueError('duplicate retained scope quote')
        for quote in row.retained_quotes:
            if not quote.strip() or quote not in prompt or quote in row.source_quote or row.source_quote in quote:
                raise ValueError('retained scope quotes must be actual, separate non-audio prompt fragments')


def validate_scope_coverage(scope, coverage, checkpoint):
    excluded = {e.source_quote: e for e in scope.exclusions if e.checkpoint == checkpoint} if scope else {}
    expected = {(checkpoint, quote) for quote in excluded}
    actual = [(row.checkpoint, row.source_quote) for row in coverage if row.disposition == 'out_of_scope']
    duplicates = sorted({key for key in actual if actual.count(key) > 1})
    if duplicates or set(actual) != expected:
        raise ValueError('out_of_scope coverage must match the frozen audio exclusions exactly; '
            f'current checkpoint={checkpoint}; missing={sorted(expected - set(actual))!r}; '
            f'unexpected={sorted(set(actual) - expected)!r}; duplicates={duplicates!r}. ')
    for row in coverage:
        if row.disposition == 'out_of_scope':
            if row.rubric_ids or row.reason != excluded[row.source_quote].reason:
                raise ValueError('out_of_scope coverage has no scored bindings and must retain its frozen reason; '
                    f'entry={(row.checkpoint, row.source_quote)!r}; expected rubric_ids=[]; '
                    f'expected reason={excluded[row.source_quote].reason!r}')
        elif any(quote in row.source_quote or row.source_quote in quote for quote in excluded):
            raise ValueError('audio exclusion cannot remain covered or unresolved')
    for exclusion in excluded.values():
        for quote in exclusion.retained_quotes:
            if not any(row.source_quote == quote and row.disposition == 'covered' and row.rubric_ids
                       for row in coverage):
                raise ValueError('mixed requirement must preserve every retained non-audio scope quote as covered; '
                    f'missing covered entry={(checkpoint, quote)!r}. Bind the exact current quote to '
                    'existing non-audio parent IDs; do not remove the retained requirement.')


def validate_scope_audits(scope, audits, originals):
    exclusions = {(e.checkpoint, e.source_quote): e for e in scope.exclusions} if scope else {}
    for audit in audits:
        findings = [f for f in audit.findings if f.kind == 'SCOPE_EXCLUSION']
        if audit.disposition == 'out_of_scope':
            original = originals[audit.checkpoint, audit.criterion_id]
            if not findings or not any(f.rubric_quote == original.text for f in findings):
                raise ValueError('out_of_scope old parent needs its complete original text and scope finding')
            if any(q in original.text for e in exclusions.values() if e.checkpoint <= audit.checkpoint
                   for q in e.retained_quotes):
                raise ValueError('mixed old parent must retain its non-audio requirements, not become out_of_scope')
        for finding in findings:
            illegal = [(r.checkpoint, r.quote) for r in finding.prompt_refs
                       if (r.checkpoint, r.quote) not in exclusions]
            if not finding.prompt_refs or illegal:
                raise ValueError('scope audit finding must cite only caller-frozen audio exclusions; '
                    f'old parent={(audit.checkpoint, audit.criterion_id)!r}; illegal={illegal!r}; '
                    f'allowed={sorted(exclusions)!r}; refs_empty={not finding.prompt_refs}. '
                    'Use exact allowed exclusions for SCOPE_EXCLUSION.prompt_refs. Preserve retained '
                    'non-audio refs separately in parent prompt_refs / atom source_refs or ordinary '
                    'non-scope audit findings; do not expand the frozen exclusions.')


def validate_scored_scope(scope, parents, detailed=None):
    if scope is None:
        return
    quotes = [e.source_quote for e in scope.exclusions]

    def in_scope(text):
        if any(quote in text for quote in quotes):
            raise ValueError('excluded audio fragment leaked into a scored or unresolved requirement')

    for parent in parents:
        if 'audio' in parent.testability.channels:
            raise ValueError('exclude_audio forbids scored audio parents, including capability gaps')
        in_scope(parent.text)
        in_scope(parent.testability.expected)
        for ref in parent.prompt_refs:
            in_scope(ref.quote)
    if detailed is not None:
        for row in detailed.rubrics:
            for requirement in [*row.requirements, *row.unresolved]:
                in_scope(requirement.source_quote)
            for atom in row.atoms:
                in_scope(atom.contract.expected)
                for ref in atom.source_refs:
                    if ref.purpose == 'requirement':
                        in_scope(ref.quote)
