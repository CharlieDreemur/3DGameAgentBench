"""Machine-checkable evidence identity and admission for atomic evaluations."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from app.services.evidence_routing import CODE_KINDS, selected_obligations

CONTRACT_VERSION = "evidence-contract/1"
PROTOCOL_VERSION = "rubric_cp_v1"
FUNCTIONAL_PROTOCOL_VERSION = "functional-judge/v1"
REPOSITORY = Path(__file__).resolve().parents[2]
def _lean_assertion_files() -> tuple[str, ...]:
    lean_dir = REPOSITORY / "app/services/lean_assertion"
    if not lean_dir.is_dir():
        return ()
    return tuple(sorted(
        path.relative_to(REPOSITORY).as_posix()
        for pattern in ("*.py", "*.js")
        for path in lean_dir.glob(pattern)
    ))


EVALUATOR_FILES = (
    "app/services/evidence_contract.py",
    "app/services/deepseek_judge.py",
    "app/services/model_json_envelope.py",
    "app/services/judge_provenance.py",
    "app/services/diagnostic_coverage.py",
    "app/services/failure_evidence.py",
    "app/services/judge_repeat_metrics.py",
    "app/services/evaluation_identity.py",
    "app/services/evaluation_copy.py",
    "app/services/evaluation_record.py",
    "app/services/local_judge_record.py",
    "app/services/judge_request_parameters.py",
    "app/services/atomic_plugin.py",
    "app/services/atomic_plugin_runtime.py",
    "app/services/atomic_plugin_capture.py",
    "app/services/progress_plugin.py",
    "app/services/progress_contract.py",
    "app/services/progress_validation.py",
    "app/services/scene_start.py",
    "app/services/start_mapping.py",
    "app/services/requirement_context.py",
    "app/services/atomic_scene.py",
    "app/services/scene_harness.py",
    "app/services/scene_checkpoint.py",
    "app/services/scene_adaptive.py",
    "app/services/scene_evidence.py",
    "app/services/input_timing.py",
    "app/services/action_timing.py",
    "app/services/browser_keys.py",
    "app/services/scene_payload.py",
    "app/services/judgment_sample_visibility.py",
    "app/services/scene_source.py",
    "app/services/scene_source_acquisition.py",
    "app/services/scene_vendor_manifest.json",
    "app/services/scene_advisory.py",
    "app/services/scene_targeted_repair.py",
    "app/services/model_call_retry.py",
    "app/services/frame_state_observer.py",
    "app/services/scene_repeat.py",
    "app/services/scene_recovery.py",
    "app/services/scene_model_process.py",
    "app/services/scene_syntax.py",
    "authoring_module/arena_authoring/vendor/three/build/three.core.min.js",
    "authoring_module/arena_authoring/vendor/three/build/three.module.min.js",
    "app/services/scene_evaluation.py",
    "app/services/rubric_specification.py",
    "app/services/rubric_semantics.py",
    "app/services/frozen_rubric.py",
    "app/services/frozen_provenance.py",
    "app/services/change_scoring.py",
    "app/services/scoring.py",
    "app/services/score_statistics.py",
    "app/services/folder_eval.py",
    "app/services/evidence_groups.py",
    "app/config.py",
    "app/schemas.py",
    # P1 fix: modules imported at runtime by fingerprinted files but were missing from the list
    "app/services/rubric_scope.py",
    "app/services/terra_judge.py",
    # The evaluation-method policy and its task-number rules decide what a run does.
    "app/services/evaluation_policy.py",
    "app/services/evaluation_policies.json",
    # The host page-clock control changes what a captured scene's page time means.
    "app/services/scene_clock.py",
    # Per-parent evidence: scheduling, the worker process and the merged evidence record.
    "app/services/scene_by_parent.py",
    "app/services/scene_parent_worker.py",
    "app/services/scene_parent_merge.py",
    # Core evidence routing and evaluation planning libraries decoupled from scripts/.
    "app/services/evidence_routing.py",
    "app/services/plan_evaluation.py",
    "app/services/plan_visual_actions.py",
    # Lean assertion channels directly decide verdicts and must bind to evidence_contract fingerprint.
    *_lean_assertion_files(),
)
EXTERNAL_JUDGE_MODELS = {"zcode-agent-glm-5.3": "glm-5.3"}
METHOD_MODES = {
    "static_source": "code",
    "offline_codejudge": "code",
    "component_test": "code",
    "manual_source_review": "code",
    "native_scene": "scene",
    # A lean channel drives the artifact directly (stepped clock, exported state, screenshots)
    # and writes its own trace instead of a scene plan + runtime pair. Same evidence class as a
    # scene capture -- a real browser observation -- so it is reported under the scene mode.
    "lean_channel": "scene",
    "source_runtime": "source_runtime",
    "human_review": "human",
}
VERDICTS = {"PASS", "FAIL", "UNKNOWN", "BLOCKED_ADAPTER", "SPEC_UNAVAILABLE"}
EXECUTION_STATUSES = {"completed", "blocked_adapter", "unmeasurable", "not_executed", "partial"}
ADMISSION_STATUSES = {"accepted", "diagnostic", "rejected"}
# A diagnostic from one of these routes was not produced by the scene plan, so it cannot be
# described by the scene contract (plan_sha256/runtime_sha256, native event/sample indices).
# Keyed on both the route label and the scenario id: only state_pass sets evaluator_route, the
# other channels identify themselves by scenario id alone.
LEAN_ROUTES = frozenset({"lean_state_assertion", "lean_combined", "lean_visual", "lean_repeated",
                         "lean_determinism", "lean_geometry"})
LEAN_SCENARIOS = frozenset({"lean_state_assertion", "combined_state_screenshot", "geometry_probe",
                            "geometry_proxy", "mechanical", "repeated_run"})
# The trace each lean channel writes. A lean diagnostic cites one of these by name instead of an
# event/sample index, because the trace file -- not a scene runtime record -- is its evidence.
LEAN_TRACE_RECORDS = frozenset({"lean-assertion-trace", "lean-arrival-trace", "combined-log",
                                "proxy-log", "mechanical-log", "repeated-run-log"})
REQUIRED_FIELDS = (
    "contract_version", "protocol_version", "evaluation_mode", "evidence_method",
    "evidence_protocol", "judge_model", "judge_harness", "reasoning_effort",
    "spec_sha256", "source_sha256", "plan_sha256", "runtime_sha256",
    "evidence_refs", "observed_verdict", "execution_status", "coverage",
    "admission_status", "unknown_reason", "evaluator_code_sha256", "reviewed_at",
)


def canonical_hash(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluator_fingerprint() -> tuple[dict[str, str], str]:
    rows = {name: file_sha256(REPOSITORY / name) for name in EVALUATOR_FILES}
    return rows, canonical_hash(rows)


def judge_identity(work: Path, harness_id: str, *, accepted_processes: set[Path] | None = None) -> dict:
    # The scene runner calls this directly inside a validated attempt.
    paths = Path(work).glob("judgment*-process.json") if accepted_processes is None else accepted_processes
    efforts, transports, identity_models = set(), set(), set()
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status", "completed") != "completed":
            continue
        if record.get("reasoning_effort"):
            efforts.add(record["reasoning_effort"])
        if record.get("transport"):
            transports.add(record["transport"])
        if record.get("schema") == "local-judge-invocation/v1":
            # Local identity follows dispatched configuration. Optional agent
            # self-reports stay in the resource record, not in scoring identity.
            identity_model = record.get("model")
        else:
            identity_model = record.get("actual_model") or EXTERNAL_JUDGE_MODELS.get(record.get("transport"))
        if identity_model:
            identity_models.add(identity_model)
    return {"judge_model": "|".join(sorted(identity_models)) or "unspecified", "judge_harness": harness_id,
            "judge_transport": "|".join(sorted(transports)) or None,
            "reasoning_effort": efforts.pop() if len(efforts) == 1 else "unspecified"}


def _accepted_judge_processes(work: Path, results: list[dict]) -> set[Path]:
    scene_slots = work / "repeat-slots.json"
    if scene_slots.is_file():
        # Ordinary scene repeats archive each attempt separately; root aliases
        # only represent the last accepted attempt.
        slots = json.loads(scene_slots.read_text(encoding="utf-8"))["slots"]
        return {path for slot in slots if slot.get("accepted_attempt") is not None
                for path in (work / slot["archive"]).glob("judgment*-process.json")}
    # Full-task slots reference the exact accepted process. A batch process can
    # supply accepted votes for several cases, so read each alias only once.
    return {work / slot["process"] for row in results for part in row.get("diagnostics", [])
            for slot in part.get("repeat_judgments", [])
            if slot.get("judgment_completed") is True and slot.get("process")}


def _valid_hash(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_evidence_contract(contract: dict, *, expected_protocol: str | None = None) -> None:
    if not isinstance(contract, dict):
        raise ValueError("evidence contract must be an object")
    missing = [name for name in REQUIRED_FIELDS if name not in contract]
    if missing:
        raise ValueError(f"evidence contract missing fields: {missing}")
    if contract["contract_version"] != CONTRACT_VERSION:
        raise ValueError("unsupported evidence contract version")
    if expected_protocol is not None and contract["protocol_version"] != expected_protocol:
        raise ValueError("evidence protocol differs from the required scoring protocol")
    method = contract["evidence_method"]
    if method not in METHOD_MODES or contract["evaluation_mode"] != METHOD_MODES[method]:
        raise ValueError("evaluation_mode and evidence_method are inconsistent")
    for name in ("evidence_protocol", "judge_model", "judge_harness", "reasoning_effort"):
        if not isinstance(contract[name], str) or not contract[name].strip():
            raise ValueError(f"evidence contract requires {name}")
    for name in ("spec_sha256", "source_sha256", "evaluator_code_sha256"):
        if not _valid_hash(contract[name]):
            raise ValueError(f"invalid {name}")
    for name in ("plan_sha256", "runtime_sha256"):
        if contract[name] is not None and not _valid_hash(contract[name]):
            raise ValueError(f"invalid {name}")
    if not isinstance(contract["evidence_refs"], list) or any(not isinstance(ref, dict) for ref in contract["evidence_refs"]):
        raise ValueError("evidence_refs must be a list of objects")
    for ref in contract["evidence_refs"]:
        if "scenario_id" in ref and (not isinstance(ref["scenario_id"], str) or not ref["scenario_id"].strip()):
            raise ValueError("evidence scenario_id must be nonempty")
        if "path" in ref or "sha256" in ref:
            allowed = {"kind", "path", "sha256", "quote", "scenario_id"}
            if ref.get("kind") == "source":
                allowed |= {"line_start", "line_end"}
            if set(ref) - allowed or not isinstance(ref.get("path"), str) or not ref["path"]:
                raise ValueError("invalid evidence file reference")
            if not _valid_hash(ref.get("sha256")):
                raise ValueError("evidence file reference requires SHA256")
            if ref.get("kind") == "source":
                fields = set(ref) - {"scenario_id"}
                quoted = (fields == {"kind", "path", "sha256", "quote"}
                          and isinstance(ref.get("quote"), str) and bool(ref["quote"]))
                lined = (fields == {"kind", "path", "sha256", "line_start", "line_end"}
                         and type(ref.get("line_start")) is int and type(ref.get("line_end")) is int
                         and 1 <= ref["line_start"] <= ref["line_end"])
                if not quoted and not lined:
                    raise ValueError("source evidence requires an exact quote or a valid inclusive line range")
            if not ref["path"].strip() or Path(ref["path"]).name in {"", ".", ".."}:
                raise ValueError("evidence file path is invalid")
            continue
        if ref.get("kind") not in {"state", "event", "geometry", "image"}:
            raise ValueError("unsupported evidence reference kind")
        if "record" in ref:
            # A scene judgment may only cite a named HOST record of kind event (navigation, the
            # two error collectors). A lean channel writes its own trace, so the method decides
            # which record names are legal -- never the judgment, which cannot choose its own
            # method. Keeping it method-keyed is what stops a scene reply from borrowing a lean
            # record name to skip the event/sample index requirement.
            lean_records = LEAN_TRACE_RECORDS if contract["evidence_method"] == "lean_channel" else frozenset()
            host_event_records = frozenset({"navigation", "pageerror_collection", "console_error_collection"})
            record_name = ref["record"]
            valid_record = (
                isinstance(record_name, str) and bool(record_name)
                and (
                    (ref["kind"] == "event" and record_name in host_event_records)
                    or (record_name in lean_records)
                )
            )
            if (not {"kind", "record"} <= set(ref) or set(ref) - {"kind", "record", "scenario_id"}
                    or not valid_record):
                raise ValueError("invalid host evidence record")
            continue
        indices = [key for key in ("event_index", "sample_index") if key in ref]
        if (len(indices) != 1 or set(ref) - {"kind", indices[0], "scenario_id"}
                or type(ref[indices[0]]) is not int or ref[indices[0]] < 0):
            raise ValueError("runtime evidence reference needs one nonnegative event/sample index")
    verdict = contract["observed_verdict"]
    if verdict not in VERDICTS:
        raise ValueError("invalid observed_verdict")
    if verdict == "UNKNOWN" and (not isinstance(contract["unknown_reason"], str) or not contract["unknown_reason"].strip()):
        raise ValueError("UNKNOWN requires unknown_reason")
    if contract["execution_status"] not in EXECUTION_STATUSES:
        raise ValueError("invalid execution_status")
    admission = contract["admission_status"]
    if admission not in ADMISSION_STATUSES:
        raise ValueError("invalid admission_status")
    coverage = contract["coverage"]
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or not math.isfinite(coverage) or not 0 <= coverage <= 1:
        raise ValueError("coverage must be a finite number in [0, 1]")
    try:
        datetime.fromisoformat(contract["reviewed_at"].replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError("reviewed_at must be an ISO timestamp") from error
    if admission == "accepted":
        if contract.get("injected"):
            raise ValueError("injected/hooked evidence is diagnostic and cannot be accepted")
        if contract["execution_status"] != "completed":
            raise ValueError("only completed evidence can be accepted")
        if verdict in {"PASS", "FAIL"} and not contract["evidence_refs"]:
            raise ValueError("accepted PASS/FAIL requires evidence references")
        if method == "offline_codejudge":
            raise ValueError("offline codejudge evidence is diagnostic and cannot be accepted")
        if method in {"manual_source_review", "human_review"} and not contract.get("reviewed_by"):
            raise ValueError("accepted human/manual review requires reviewed_by")
    if verdict == "PASS" and contract["evaluation_mode"] == "code":
        required = set(contract.get("required_evidence") or [])
        if required - CODE_KINDS:
            raise ValueError("runtime/visual/audio evidence cannot be replaced by code-only PASS")


def attach_evidence_contracts(results: list[dict], *, work: Path, harness_id: str,
                              spec_sha256: str, source_hashes: dict,
                              plan_path: Path, runtime_path: Path) -> dict:
    """Attach per-case contracts after atomic host validation and before publication."""
    code_hashes, code_sha256 = evaluator_fingerprint()
    source_sha256 = canonical_hash(source_hashes)
    plan_sha256 = file_sha256(plan_path)
    runtime_sha256 = file_sha256(runtime_path)
    identity = judge_identity(work, harness_id, accepted_processes=_accepted_judge_processes(work, results))
    reviewed_at = datetime.now(timezone.utc).isoformat()
    mode_counts = {}
    for row in results:
        for diagnostic in row.get("diagnostics", []):
            refs = diagnostic.get("evidence_refs") or []
            has_source = any(ref.get("kind") == "source" for ref in refs)
            has_runtime = any(ref.get("kind") != "source" for ref in refs)
            temporal = diagnostic.get("temporal_evidence") or {}
            # Keyed on the host-written evaluator_route ONLY. A builder chooses scenario ids and
            # may legitimately name a native scenario "mechanical" or "geometry_probe"; letting
            # that decide the method would let a native scene reply borrow a lean trace name and
            # drop its own plan/runtime binding (measured: accepted with plan_sha256=None).
            if diagnostic.get("evaluator_route") in LEAN_ROUTES:
                # A lean channel's pass/fail is a real browser observation, but it has no scene
                # plan or runtime record to describe, and its refs name a channel trace rather
                # than an event/sample index. Validating them as scene refs would reject every
                # lean verdict; describing them as such would be false.
                method = "lean_channel"
            elif diagnostic.get("failure_basis") == "source_proven_missing":
                method = "static_source"
            elif temporal.get("basis") == "source_runtime" or (has_source and has_runtime):
                method = "source_runtime"
            elif has_source:
                method = "static_source"
            else:
                method = "native_scene"
            status = diagnostic["status"]
            partial_repeat = (diagnostic.get("judgment_completed") is False
                              and (diagnostic.get("repeat_summary") or {}).get("completed_repeats", 0) > 0)
            execution_status = ("blocked_adapter" if status == "BLOCKED_ADAPTER" else
                                "partial" if partial_repeat else
                                "not_executed" if diagnostic.get("judgment_completed") is False else "completed")
            is_injected = bool(diagnostic.get("injected"))
            admission = ("rejected" if execution_status == "blocked_adapter" else
                         "diagnostic" if is_injected else
                         "accepted" if execution_status == "completed" else "diagnostic")
            mode = METHOD_MODES[method]
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            contract = diagnostic.get("contract") or {}
            branch = diagnostic.get("evidence_route")
            alternatives = contract.get("evidence_any_of") or []
            if (alternatives and branch is None and
                    (status not in {"PASS", "FAIL"} or diagnostic.get("failure_basis") == "source_proven_missing")):
                required = {entry["kind"] for entry in contract.get("evidence", [])}
            else:
                required = selected_obligations({"contract": contract}, branch)
            diagnostic["evidence_contract"] = {
                "contract_version": CONTRACT_VERSION,
                "protocol_version": PROTOCOL_VERSION,
                "evaluation_mode": mode,
                "evidence_method": method,
                "evidence_protocol": f"scene_harness/{method}-v1",
                **identity,
                "spec_sha256": spec_sha256,
                "source_sha256": source_sha256,
                # A lean channel is not described by the scene plan/runtime pair it never used.
                "plan_sha256": None if method == "lean_channel" else plan_sha256,
                "runtime_sha256": None if method == "lean_channel" else runtime_sha256,
                "evidence_refs": refs,
                "observed_verdict": status,
                "execution_status": execution_status,
                "coverage": 1.0 if status in {"PASS", "FAIL"} else 0.0,
                "admission_status": admission,
                "unknown_reason": diagnostic.get("unknown_reason"),
                "evaluator_code_sha256": code_sha256,
                "reviewed_at": reviewed_at,
                "dimension": diagnostic.get("dimension"),
                "required_evidence": sorted(required),
                "common_evidence": sorted(entry["kind"] for entry in contract.get("evidence", [])),
                "alternative_evidence": [[entry["kind"] for entry in route] for route in alternatives],
                "selected_evidence_route": branch,
                **({"injected": True} if is_injected else {}),
            }
            validate_evidence_contract(diagnostic["evidence_contract"], expected_protocol=PROTOCOL_VERSION)
    return {
        "evidence_contract_version": CONTRACT_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        **identity,
        "spec_sha256": spec_sha256,
        "source_fingerprint_sha256": source_sha256,
        "runtime_sha256": runtime_sha256,
        "evaluator_code_sha256": code_sha256,
        "evaluator_code_hashes": code_hashes,
        "reviewed_at": reviewed_at,
        "execution_status": "partial" if any(
            part["evidence_contract"]["execution_status"] != "completed"
            for row in results for part in row.get("diagnostics", [])) else "completed",
        "admission_status": "diagnostic" if any(
            part["evidence_contract"]["admission_status"] != "accepted"
            for row in results for part in row.get("diagnostics", [])) else "accepted",
        "evaluation_mode_counts": mode_counts,
    }


def enforce_score_admission(results: list[dict]) -> None:
    """Reject diagnostic/rejected measured verdicts; allow historical rows without contracts."""
    for row in results:
        diagnostics = row.get("diagnostics", [])
        contracts = [part.get("evidence_contract") for part in diagnostics
                     if part.get("evidence_contract") is not None]
        for contract in contracts:
            validate_evidence_contract(contract, expected_protocol=PROTOCOL_VERSION)
        if row.get("evidence_type") != "scene_harness":
            continue
        passed = row.get("passed")
        if passed is not None and type(passed) is not bool:
            raise ValueError(
                f"{row.get('criterion_id')}: scene_harness passed must be a boolean, got {type(passed).__name__}"
            )
        for contract in contracts:
            if (contract["observed_verdict"] in {"PASS", "FAIL"}
                    and contract["admission_status"] != "accepted"):
                raise ValueError(
                    f"{row.get('criterion_id')}: non-accepted {contract['observed_verdict']} cannot enter the measured denominator"
                )
        if contracts:
            uncontracted = [
                part for part in diagnostics
                if part.get("evidence_contract") is None
                and (part.get("atom_id") is not None or part.get("status") in {"PASS", "FAIL", "UNKNOWN", "BLOCKED_ADAPTER"})
            ]
            if uncontracted:
                raise ValueError(
                    f"{row.get('criterion_id')}: partial evidence_contract coverage in diagnostics is not allowed"
                )
            if passed is True:
                if not all(c["observed_verdict"] == "PASS" and c["admission_status"] == "accepted" for c in contracts):
                    raise ValueError(
                        f"{row.get('criterion_id')}: scene_harness PASS requires all child contracts to be accepted PASS"
                    )
            elif passed is False:
                if not any(c["observed_verdict"] == "FAIL" and c["admission_status"] == "accepted" for c in contracts):
                    raise ValueError(
                        f"{row.get('criterion_id')}: scene_harness FAIL requires at least one accepted FAIL child contract"
                    )
