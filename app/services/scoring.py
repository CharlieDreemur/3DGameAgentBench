"""Single source of truth for turning judge output into a run score.

Every writer of `ModelRun.score` MUST go through `score_run()`. Before this module
existed there were two scoring paths (the orchestrator and an ad-hoc reconciliation
script) with different formulas, which is how runs ended up with 2x duplicate
judge rows yet a score of 1.0.

Two rules this module enforces:

1. A criterion is scored at most once (dedupe on criterion_id) and only if it was
   actually declared in the suite's criteria list. A judge that emits duplicate or
   invented criterion_ids can no longer move the score.
2. Harness failure is not model failure. When the judge could not produce a real
   judgment (not logged in, CLI crashed, page never loaded, verdict unparseable),
   `JudgeUnmeasurable` is raised instead of returning an all-FAIL result. The run
   is then recorded as `unmeasurable` with score = NULL and excluded from the
   leaderboard, rather than being recorded as a 0.0 the model earned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.services.score_statistics import criterion_tracks, score_tracks
from app.services.rubric_specification import effective_weight

# Terminal ModelRun.status values.
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"          # generation failed (model's problem)
STATUS_UNMEASURABLE = "unmeasurable"  # judging failed (our problem)

# evidence_type marking a criterion the judge never actually returned a verdict for.
# These rows are kept for traceability but excluded from the score denominator.
EVIDENCE_NOT_EVALUATED = "not_evaluated"

# A verdict covering less than this fraction of criteria means the judge died
# part-way through; the whole run is unmeasurable rather than partially scored.
MIN_COVERAGE = 0.5


class JudgeUnmeasurable(Exception):
    """The judge could not measure this run. Never becomes a 0.0 score.

    kind: short machine-readable cause.
    retryable: False for causes where an immediate retry cannot help
               (auth, quota, missing binary) — retrying those just burns
               another judge invocation and produces the same failure.
    """

    NON_RETRYABLE = {"auth", "quota", "access_denied", "binary_missing", "cancelled", "model_mismatch",
                     "request_rejected"}

    def __init__(self, kind: str, detail: str = ""):
        self.kind = kind
        self.detail = (detail or "")[:2000]
        super().__init__(f"{kind}: {self.detail[:300]}" if self.detail else kind)

    @property
    def retryable(self) -> bool:
        # A usage limit is waited out only by callers that do so explicitly (model_call_retry);
        # everywhere else it stops exactly like exhausted quota.
        return self.kind not in self.NON_RETRYABLE and self.kind != "usage_limit"


# Judge-CLI output patterns that mean "the judge harness itself is broken".
# Matched case-insensitively against the CLI's stdout/stderr when no verdict was
# produced. Ordered: first match wins.
#
# Bare HTTP status codes are deliberately NOT matched on their own: judge reasoning is full
# of "line 401" and "y=429", and an earlier version of this list mislabelled four perfectly
# good runs as infrastructure failures. Every pattern needs a word neighbour.
_INFRA_PATTERNS: list[tuple[str, str]] = [
    # An inference gateway's HTML 403 does not establish exhausted quota or a
    # bad key. Keep the denial separate, and require an HTTP error context.
    ("access_denied", r"(?:unexpected status|http(?:/\d(?:\.\d)?)?|status code)\s*[:=]?\s*403\b"
                      r"|(?:error|request failed)[^\n]{0,100}\b403 forbidden\b"),
    ("auth", r"not logged in|please run\s*/login|unauthorized|invalid api ?key|authentication failed"
             r"|api key (not found|missing|invalid)|please (log ?in|login)|401 (unauthorized|error)"
             r"|http 401|未登录|请先登录"),
    # A ChatGPT/Codex subscription window ("You've hit your usage limit ... try again at 5:14 PM").
    # It resets on its own, unlike exhausted API credit; model_call_retry decides how long to wait.
    ("usage_limit", r"hit your usage limit"),
    ("quota", r"quota exceeded|insufficient balance|out of credits|insufficient[_ ]quota"
              r"|exceeded your (?:current )?quota|额度(不足|用尽)|配额(不足|超限)"
              r"|已达到\s*Token\s+Plan\s*用量上限"),
    ("rate_limit", r"rate[ _-]?limit(ed|ing|s)?(?:\b|_)|too many requests|429 (too many|error)|http 429"),
    ("quota", r"credit usage limit|upgrade your subscription|reached your .{0,20}limit"),
    ("stream_idle", r"model stream idle timeout|ModelStreamIdleTimeoutError|ETIMEDOUT"
                    r"|first payload timeout|idle timeout waiting for SSE"),
    ("service", r"custom model service error|service error|internal server error|500 internal"
                r"|selected model is at capacity|model is at capacity|experiencing high load|server_overloaded"
                r"|upstream (error|timeout)|model service unavailable|service unavailable"
                r"|bad gateway|http 50[023]\b|50[023] (internal|bad gateway|service unavailable)"),
]


def detect_infra_failure(text: str | None) -> tuple[str, str] | None:
    """Scan judge CLI output for evidence that the harness (not the model) failed.

    Returns (kind, matched_line) or None.
    """
    if not text:
        return None
    # A plugin catalogue warning can be independent of model authentication.
    haystack = "\n".join(
        line for line in text[-20000:].splitlines()
        if not ("WARN" in line and "codex_core_plugins::manager" in line
                and "failed to warm featured plugin ids cache" in line)
    )
    for kind, pattern in _INFRA_PATTERNS:
        m = re.search(pattern, haystack, re.IGNORECASE)
        if m:
            line_start = haystack.rfind("\n", 0, m.start()) + 1
            line_end = haystack.find("\n", m.end())
            line = haystack[line_start: line_end if line_end != -1 else None].strip()
            return kind, line[:300]
    return None


@dataclass
class ScoreOutcome:
    score: float | None
    passed: int
    judged: int                 # criteria with a decisive verdict, separate from completion
    declared: int               # criteria the suite asked about
    duplicates_dropped: int = 0
    unknown_ids_dropped: int = 0
    not_evaluated: list[str] = field(default_factory=list)
    measured_score: float | None = None
    score_lower: float | None = None
    score_upper: float | None = None
    score_exact: bool | None = None
    score_available: bool | None = None
    evaluation_completed: bool | None = None
    missing_case_ids: list[str] = field(default_factory=list)
    required_cases: int | None = None
    completed_cases: int | None = None
    score_tracks: dict | None = None
    grading_policy: str | None = None
    judged_only_tracks: dict | None = None   # parallel reading: undecided parents excluded

    @property
    def coverage(self) -> float:
        return self.judged / self.declared if self.declared else 0.0

    def as_metrics(self) -> dict:
        """Compact record of how the score was derived, stored on the run."""
        metrics = {
            "score": self.score,
            "passed": self.passed,
            "judged": self.judged,
            "declared": self.declared,
            "coverage": round(self.coverage, 3),
            "duplicates_dropped": self.duplicates_dropped,
            "unknown_ids_dropped": self.unknown_ids_dropped,
            "not_evaluated": self.not_evaluated,
        }
        if self.evaluation_completed is not None:
            metrics.update(
                score_scope="original_parent_rubrics", measured_score=self.measured_score,
                score_lower=self.score_lower, score_upper=self.score_upper,
                score_exact=self.score_exact, score_available=self.score_available,
                evaluation_completed=self.evaluation_completed,
                missing_case_ids=self.missing_case_ids,
                coverage_basis="decisive_original_parents",
                required_cases=self.required_cases, completed_cases=self.completed_cases,
                judgment_coverage=(self.completed_cases / self.required_cases if self.required_cases else None),
            )
        if self.score_tracks is not None:
            metrics["score_tracks"] = self.score_tracks
        if self.judged_only_tracks is not None:
            metrics["judged_only_tracks"] = self.judged_only_tracks
        if self.grading_policy is not None:
            metrics["grading_policy"] = self.grading_policy
        return metrics


def dedupe_results(criteria: list[dict], results: list[dict]) -> tuple[list[dict], int, int]:
    """One row per declared criterion, first judgment wins.

    Returns (rows, duplicates_dropped, unknown_ids_dropped).
    """
    declared_ids = [c["id"] for c in (criteria or []) if c.get("id")]
    declared = set(declared_ids)
    seen: dict[str, dict] = {}
    duplicates = 0
    unknown = 0
    for r in results or []:
        cid = r.get("criterion_id")
        if not cid:
            unknown += 1
            continue
        if declared and cid not in declared:
            unknown += 1
            continue
        if cid in seen:
            duplicates += 1
            continue
        seen[cid] = r
    # Preserve suite order so stored rows read in the same order as criteria.json
    ordered = [seen[cid] for cid in declared_ids if cid in seen]
    ordered += [r for cid, r in seen.items() if cid not in declared]
    return ordered, duplicates, unknown


def score_run(criteria: list[dict], results: list[dict], *,
              rubric_specification=None) -> tuple[ScoreOutcome, list[dict]]:
    """Compute the score for one run. Raises JudgeUnmeasurable if it cannot be scored.

    Returns (outcome, rows_to_store) where rows_to_store is deduped.
    """
    declared = len([c for c in (criteria or []) if c.get("id")])
    if not declared:
        raise JudgeUnmeasurable("no_criteria", "run has no declared criteria")
    originals = ((rubric_specification or {}).get("input") or {}).get("rubrics")
    if originals is not None:
        try:
            expected = {row["id"]: effective_weight(row.get("weight")) for row in originals}
            supplied = {row["id"]: effective_weight(row.get("weight")) for row in criteria}
            if (len(expected) != len(originals) or len(supplied) != len(criteria)
                    or supplied != expected):
                raise ValueError("criteria must preserve every frozen original parent and weight")
        except (ValueError, TypeError, KeyError) as error:
            raise JudgeUnmeasurable("invalid_scoring_scope", str(error)) from error

    rows, duplicates, unknown = dedupe_results(criteria, results)

    evidence_types = {r.get("evidence_type") for r in results or []}
    # Checkpoint rows are accepted only for archived-result compatibility. The active
    # creation/rejudge entry points reject that evaluator before reaching this function.
    checkpoint_mode = "checkpoint_judge" in evidence_types
    if checkpoint_mode and not evidence_types <= {"checkpoint_judge", "undiscover"}:
        raise JudgeUnmeasurable("mixed_evaluators", "Checkpoint evaluation cannot mix evaluator evidence types")
    scene_evidence_kinds = {"scene_harness", "undiscover", "spec_unavailable", "adapter_withheld"}
    if not checkpoint_mode and (evidence_types & scene_evidence_kinds) and not (evidence_types <= scene_evidence_kinds):
        raise JudgeUnmeasurable(
            "mixed_evaluators",
            "Scene evaluation cannot mix scene/withheld evidence types with non-scene evaluator evidence types",
        )
    scene_mode = bool(results) and evidence_types <= scene_evidence_kinds
    if scene_mode and not checkpoint_mode:
        from app.services.evidence_contract import enforce_score_admission
        try:
            enforce_score_admission(rows)
        except ValueError as error:
            raise JudgeUnmeasurable("evidence_contract", str(error)) from error
    if checkpoint_mode or scene_mode:
        if duplicates or unknown or len(rows) != declared:
            raise JudgeUnmeasurable("partial_verdict", "Scene evaluation must cover every original rubric exactly once")
        evaluator = "checkpoint_judge" if checkpoint_mode else "scene_harness"
        measured = [r for r in rows if r["evidence_type"] == evaluator]
        try:
            weights = {c["id"]: effective_weight(c.get("weight")) for c in criteria}
        except (TypeError, ValueError) as error:
            raise JudgeUnmeasurable("invalid_weights", str(error)) from error
        if scene_mode and not checkpoint_mode:
            # A settled parent FAIL does not prove that every sibling was judged.
            # Valid UNKNOWN judgments earn no credit, while their raw verdict and
            # original denominator remain distinct from confirmed model failures.
            missing_cases = list(dict.fromkeys(
                cid for row in rows for cid in (
                    list(row.get("missing_case_ids", [])) +
                    [part.get("id") or f"{part.get('atom_id')}/{part.get('case_id', 'default')}"
                     for part in row.get("diagnostics", [])
                     if part.get("atom_id") and part.get("judgment_completed") is False])))
            def row_completed(row):
                if row.get("evidence_type") in {"spec_unavailable", "adapter_withheld"}:
                    return False
                # A clause already lost to a failed required condition is settled: missing
                # siblings can only have earned credit, they cannot restore the clause.
                if (row.get("decided_by_required_failure")
                        and row.get("evidence_type") == evaluator
                        and row.get("passed") is False
                        and not row.get("unresolved_requirement_count")
                        and not any(
                            part.get("unknown_reason") == "unresolved_specification"
                            or part.get("score_status", part.get("status")) == "BLOCKED_ADAPTER"
                            for part in row.get("diagnostics", [])
                        )):
                    return True
                if "required_case_count" in row or "completed_case_count" in row:
                    required, completed = row.get("required_case_count"), row.get("completed_case_count")
                    if not (type(required) is int and type(completed) is int and required > 0
                            and completed == required):
                        return False
                return (not row.get("unresolved_requirement_count")
                        and not any(part.get("unknown_reason") == "unresolved_specification"
                                    for part in row.get("diagnostics", []))
                        and row.get("judgments_completed") is not False
                        and not row.get("missing_case_ids")
                        and not any(part.get("atom_id") and part.get("judgment_completed") is False
                                    for part in row.get("diagnostics", []))
                        and (row.get("evidence_type") == evaluator or row.get("judgments_completed") is True))

            case_counts = all("required_case_count" in row and "completed_case_count" in row for row in rows)
            judged_only = None
            try:
                from app.services.score_statistics import judged_only_track
                _tracks_for_judged = criterion_tracks(criteria, rubric_specification)
                judged_only = judged_only_track([{
                    "criterion_id": row["criterion_id"], "weight": weights[row["criterion_id"]],
                    "rubric_track": _tracks_for_judged[row["criterion_id"]],
                    "judged_only_status": row.get("judged_only_status"),
                    "judged_atom_cases": row.get("judged_atom_cases", 0),
                    "undecided_atom_cases": row.get("undecided_atom_cases", 0),
                } for row in rows])
            except ValueError:
                judged_only = None
            try:
                tracks = criterion_tracks(criteria, rubric_specification)
                statistics = score_tracks([{
                    "criterion_id": row["criterion_id"], "weight": weights[row["criterion_id"]],
                    "rubric_track": tracks[row["criterion_id"]],
                    "verdict": ("PASS" if row["passed"] else "FAIL") if row["evidence_type"] == evaluator else "UNKNOWN",
                    "processing_completed": row_completed(row),
                    "judgments_completed": row_completed(row),
                    "score_eligible": row.get("score_eligible", True),
                } for row in rows])
            except ValueError as error:
                raise JudgeUnmeasurable("invalid_scoring_scope", str(error)) from error
            combined = statistics["combined"]
            return ScoreOutcome(
                score=combined["score"], passed=sum(r["passed"] for r in measured),
                judged=len(measured), declared=declared,
                not_evaluated=[r["criterion_id"] for r in rows if r["evidence_type"] != evaluator],
                measured_score=combined["measured_score"],
                score_lower=combined["score_lower"], score_upper=combined["score_upper"],
                score_exact=combined["score_exact"],
                score_available=combined["score_available"],
                judged_only_tracks=judged_only,
                evaluation_completed=combined["processing_completed"], missing_case_ids=missing_cases,
                required_cases=sum(row["required_case_count"] for row in rows) if case_counts else None,
                completed_cases=sum(row["completed_case_count"] for row in rows) if case_counts else None,
                score_tracks=statistics, grading_policy=combined["grading_policy"],
            ), rows
        # Historical checkpoint archives keep their documented measured-only
        # score. New frozen evaluations cannot select that legacy evaluator.
        total = sum(weights[r["criterion_id"]] for r in measured)
        earned = sum(weights[r["criterion_id"]] for r in measured if r["passed"])
        return ScoreOutcome(score=earned / total if total else None,
                            passed=sum(r["passed"] for r in measured), judged=len(measured), declared=declared,
                            not_evaluated=[r["criterion_id"] for r in rows if r["evidence_type"] != evaluator]), rows

    judged_rows = [r for r in rows if r.get("evidence_type") != EVIDENCE_NOT_EVALUATED]
    not_evaluated = [r["criterion_id"] for r in rows if r.get("evidence_type") == EVIDENCE_NOT_EVALUATED]

    if not judged_rows:
        raise JudgeUnmeasurable("no_verdict", "judge returned no usable per-criterion verdict")
    if len(judged_rows) / declared < MIN_COVERAGE:
        raise JudgeUnmeasurable(
            "partial_verdict",
            f"judge only returned {len(judged_rows)}/{declared} criteria (< {int(MIN_COVERAGE*100)}% coverage)",
        )

    passed = sum(1 for r in judged_rows if r.get("passed"))
    outcome = ScoreOutcome(
        score=passed / len(judged_rows),
        passed=passed,
        judged=len(judged_rows),
        declared=declared,
        duplicates_dropped=duplicates,
        unknown_ids_dropped=unknown,
        not_evaluated=not_evaluated,
    )
    return outcome, rows
