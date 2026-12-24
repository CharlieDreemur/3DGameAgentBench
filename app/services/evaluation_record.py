"""Small resource/evidence index; advisory, never a scoring or release gate."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import time
from uuid import uuid4
import warnings

from app.services.judge_provenance import atomic_write_json, verify_invocation
from app.services.judge_request_parameters import generation_parameters
from app.services.local_judge_record import SCHEMA as LOCAL_SCHEMA, verify_local_record


def _number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= 0)


def _timestamp(process, iso_key, unix_key):
    value = process.get(unix_key)
    if _number(value):
        return float(value)
    try:
        value = datetime.fromisoformat(process[iso_key])
        return value.timestamp() if value.tzinfo is not None else None
    except (KeyError, TypeError, ValueError):
        return None


def _tokens(process):
    usage = process.get("usage")
    usage = usage if isinstance(usage, dict) else {}

    def count(key):
        value = usage.get(key)
        return value if type(value) is int and value >= 0 else None

    prompt, completion, total = (count(key) for key in
                                 ("prompt_tokens", "completion_tokens", "total_tokens"))
    breakdown = None
    if process.get("api_protocol") == "anthropic":
        # Anthropic input_tokens excludes cache reads/creation. Keep missing
        # counters unknown instead of understating total input after a cache hit.
        breakdown = {key: count(key) for key in
                     ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        prompt = sum(breakdown.values()) if all(v is not None for v in breakdown.values()) else None
        completion = count("output_tokens")
    # OpenAI cached/reasoning detail counters are subsets; never add them again.
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    source = {"codex_turn_completed": "cli_input_plus_output",
              "external_agent_reported": "external_agent_reported"}.get(
                  process.get("usage_source"), "provider" if process.get("schema") == "judge-invocation/v1"
                  else "legacy_reported")
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total,
            "total_source": (source if count("total_tokens") is not None
                             else "prompt_plus_completion" if total is not None else "unavailable"),
            **({"anthropic_input_breakdown": breakdown} if breakdown is not None else {})}


def _process_paths(root):
    # Canonical receipts first. Compatibility aliases and copied receipts are
    # not additional calls; never sum globbed *-process.json blindly.
    return (sorted(root.glob("**/invocations/*/process.json"))
            + sorted(root.rglob("*-process.json")))


def _read_calls(root, verify):
    calls, seen, issues = [], {}, []
    for path in _process_paths(root):
        relative = path.relative_to(root).as_posix()
        try:
            raw = path.read_bytes()
            process = json.loads(raw)
            if not isinstance(process, dict):
                raise ValueError("process record must be an object")
        except (OSError, ValueError) as error:
            issues.append({"path": relative, "error": str(error)})
            continue
        canonical = path.name == "process.json" and path.parent.parent.name == "invocations"
        if not canonical and not (process.get("invocation_id") or process.get("model")
                                  or str(process.get("transport") or "").startswith("zcode-agent")):
            # Browser capture and other subprocesses are not judge invocations.
            continue
        identity = process.get("invocation_id")
        # Old CLI receipts have no UUID. Exact file copies can be deduplicated,
        # but without that identity their provider provenance remains unverified.
        local = process.get("schema") == LOCAL_SCHEMA
        key = (("local:" if local else "api:") + identity if isinstance(identity, str) and identity
               else "legacy:" + hashlib.sha256(raw).hexdigest())
        if key in seen:
            if seen[key] != process:
                issues.append({"path": relative, "error": "conflicting copies of one invocation"})
            continue
        seen[key] = process
        start = _timestamp(process, "started_at", "started_unix")
        finish = _timestamp(process, "finished_at", "finished_unix")
        duration = process.get("duration_seconds")
        timing_source = "monotonic"
        if not _number(duration):
            duration = finish - start if start is not None and finish is not None and finish >= start else None
            timing_source = "legacy_wall_clock" if duration is not None else "unavailable"
        evidence = {"process": relative}
        if canonical:
            for name in ("request.json", "prompt.txt", "response-wire.bin", "raw-response.txt",
                         "parsed.json", "host-validation.json", "accepted.json",
                         "events.jsonl", "stderr.txt", "external-receipt.json"):
                if (path.parent / name).is_file():
                    evidence[name] = (path.parent / name).relative_to(root).as_posix()
            for image in sorted((path.parent / "images").glob("*")):
                if image.is_file():
                    evidence["image:" + image.name] = image.relative_to(root).as_posix()
            # Ordinary scenes validate the whole batch in the outer archive.
            for name in ("host-validation.json", "validation-error.json", "input-bindings.json",
                         "host-request.json"):
                outer = path.parent.parent.parent / name
                if outer.is_file():
                    evidence["scene_" + name] = outer.relative_to(root).as_posix()
        else:
            prefix = path.name.removesuffix("-process.json")
            for suffix in ("request.json", "raw-response.txt", "api-response.json"):
                artifact = path.with_name(prefix + "-" + suffix)
                if artifact.is_file():
                    evidence[suffix] = artifact.relative_to(root).as_posix()
            for suffix in (".json", ".log"):
                artifact = path.with_name(prefix + suffix)
                if artifact.is_file():
                    evidence[suffix] = artifact.relative_to(root).as_posix()
        integrity = "not_checked" if canonical else "legacy_unverified"
        parameters = process.get("request_parameters")
        if not isinstance(parameters, dict):
            parameters = generation_parameters(None, source="legacy_unrecorded")
        if canonical and verify:
            try:
                if local:
                    verify_local_record(path.parent)
                else:
                    verify_invocation(path.parent, require_completed=False)
                    payload = json.loads((path.parent / "request.json").read_bytes())
                    parameters = generation_parameters(payload, source="api_request")
                # Failed/truncated calls can still have billed usage. Verify it
                # against the provider envelope even when no verdict was parsed.
                if not local and process.get("usage") is not None:
                    envelope = json.loads((path.parent / "response-wire.bin").read_bytes())
                    if envelope.get("usage") != process["usage"]:
                        raise ValueError("provider usage differs from process record")
                integrity = "record_verified" if local else "verified"
            except (OSError, ValueError, KeyError, TypeError) as error:
                integrity = "failed"
                issues.append({"path": relative, "error": str(error)})
        host_decision = None
        for label in ("host-validation.json", "scene_host-validation.json"):
            if label in evidence:
                try:
                    decision = json.loads((root / evidence[label]).read_bytes()).get("valid")
                    if type(decision) is bool:
                        host_decision = decision
                except (OSError, ValueError, AttributeError):
                    pass
        if "scene_validation-error.json" in evidence:
            host_decision = False
        name = process.get("name") or path.name.removesuffix("-process.json")
        role = ("judgment" if name.startswith("judgment") else
                "acquisition" if name.startswith("acquire") else
                "build" if name.startswith("build") else
                "review" if name.startswith("review") else "other")
        calls.append({
            "call_key": key, "invocation_id": identity, "name": name, "role": role,
            "requested_model": process.get("model"), "actual_model": process.get("actual_model"),
            "transport": process.get("transport"), "status": process.get("status", "unknown"),
            "generation": {k: process.get(k) for k in
                           ("temperature", "top_p", "top_k", "max_output_tokens", "reasoning_effort", "endpoint_sha256")},
            "request_parameters": parameters,
            "actual_model_source": process.get("actual_model_source") or (
                "provider_response" if canonical and not local and process.get("actual_model") else "unavailable"),
            "usage_source": process.get("usage_source") or (
                "provider_response" if canonical and not local and process.get("usage") is not None
                else "legacy_reported" if process.get("usage") is not None else "unavailable"),
            "usage_issues": process.get("usage_issues", []) + (
                [process["external_receipt_read_error"]] if process.get("external_receipt_read_error") else []),
            "duration_scope": process.get("duration_scope") or (
                "provider_request" if process.get("schema") == "judge-invocation/v1" else "legacy_unspecified"),
            "usage": _tokens(process if integrity != "failed" else {}),
            "started_unix": start, "finished_unix": finish,
            "duration_seconds": duration, "timing_source": timing_source,
            "evidence": evidence, "integrity": integrity, "host_valid": host_decision,
        })
    return calls, issues


def _totals(calls):
    tokens = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        known = [call["usage"][name] for call in calls if call["usage"][name] is not None]
        tokens[name] = {"known": sum(known) if known or not calls else None,
                        "reported_calls": len(known), "unavailable_calls": len(calls) - len(known)}
    timed = [call["duration_seconds"] for call in calls if call["duration_seconds"] is not None]
    spans = [call for call in calls if call["started_unix"] is not None
             and call["finished_unix"] is not None and call["finished_unix"] >= call["started_unix"]]
    return {
        "calls": len(calls), "statuses": dict(Counter(call["status"] for call in calls)),
        "requested_models": sorted({call["requested_model"] for call in calls if call["requested_model"]}),
        "actual_models": sorted({call["actual_model"] for call in calls if call["actual_model"]}),
        "actual_model_unavailable_calls": sum(not call["actual_model"] for call in calls),
        "model_mismatch_calls": sum(bool(call["actual_model"])
                                   and call["actual_model"] != call["requested_model"] for call in calls),
        "tokens": tokens,
        "tokens_complete": bool(calls) and all(call["usage"]["total_tokens"] is not None for call in calls),
        "timing": {
            "call_seconds_sum": sum(timed) if timed or not calls else None,
            "duration_unavailable_calls": len(calls) - len(timed),
            "recorded_call_span_seconds": (max(c["finished_unix"] for c in spans)
                                           - min(c["started_unix"] for c in spans)) if spans else None,
            "span_unavailable_calls": len(calls) - len(spans),
        },
    }


def summarize_evaluation(root, *, verify=False):
    """Index one output tree. Does not alter receipts, recover usage or judge truth."""
    root = Path(root).resolve()
    calls, issues = _read_calls(root, verify)
    grouped = []
    for model in sorted({(c["requested_model"] or "", c["actual_model"] or "") for c in calls}):
        grouped.append({"requested_model": model[0] or None, "actual_model": model[1] or None,
                        **_totals([c for c in calls
                                   if (c["requested_model"] or "", c["actual_model"] or "") == model])})
    return {
        "schema": "evaluation-record/v1", "advisory_only": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "unique retained calls in the selected directory, including failures and repairs",
        "all_recorded": _totals(calls), "by_model": grouped, "calls": calls,
        "by_role": {role: _totals([c for c in calls if c["role"] == role])
                    for role in sorted({c["role"] for c in calls})},
        "record_issues": issues, "record_integrity_checked": verify,
        "accuracy_certified": False,
        "notes": [
            "Unavailable usage is unknown, not zero; known totals may understate actual usage.",
            "Cache-hit and reasoning tokens are subsets, never added to total_tokens.",
            "Call-seconds sum includes parallel work; call span is not full evaluation wall time.",
            "Receipt integrity proves which inputs/outputs were retained, not that a verdict is correct.",
            "status is the transport/process outcome; host_valid records structural acceptance, not semantic accuracy.",
            "Only retained calls can be counted; zero receipts is not proof of zero historical usage.",
            "Local record_verified checks retained bytes; external-agent usage/model remain self-reported.",
            "CLI invocation duration includes tools; external duration includes waiting, not model-only latency.",
            "not_sent parameters leave provider defaults unknown; requested settings do not prove effective server settings.",
        ],
    }


@contextmanager
def record_evaluation(root, *, reused_roots=()):
    """Record incremental resources on success/failure without changing scoring."""
    root = Path(root).resolve()
    state = {"status": "failed"}
    try:
        before, _ = _read_calls(root, False)
        before_keys = {call["call_key"] for call in before}
        for reused in reused_roots:
            calls, _ = _read_calls(Path(reused).resolve(), False)
            before_keys.update(call["call_key"] for call in calls)
    except Exception as error:
        warnings.warn(f"evaluation resource baseline unavailable: {error}", RuntimeWarning)
        # Do not pretend an unreadable baseline was empty: that would bill
        # historical/recovered calls as newly issued. Evaluation can still run.
        yield state
        state["status"] = "completed"
        return
    started_at, started = datetime.now(timezone.utc).isoformat(), time.monotonic()
    try:
        yield state
        state["status"] = "completed"
    finally:
        elapsed = time.monotonic() - started
        try:
            report = summarize_evaluation(root)
            new = [call for call in report["calls"] if call["call_key"] not in before_keys]
            # A rejected preflight/identity change must not overwrite the prior
            # run's summary. A failed run that made calls still retains its cost.
            if state["status"] == "completed" or new:
                report["this_run"] = {
                    "started_at": started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
                    "wall_seconds": elapsed, "status": state["status"],
                    "new_calls": _totals(new),
                    "previously_recorded_calls": len(report["calls"]) - len(new),
                }
                history = root / "evaluation-records" / (uuid4().hex + ".json")
                atomic_write_json(history, report, exclusive=True)
                atomic_write_json(root / "evaluation-record.json", report)
                state["summary"] = {key: report[key] for key in
                                    ("schema", "advisory_only", "all_recorded", "this_run", "record_issues")}
                state["summary"]["report"] = "evaluation-record.json"
                state["summary"]["history_report"] = history.relative_to(root).as_posix()
        except Exception as error:
            # Reporting cannot discard a completed evaluation or mask its error.
            warnings.warn(f"evaluation resource report unavailable: {type(error).__name__}: {error}",
                          RuntimeWarning)


def record_scene_evaluation(function):
    @wraps(function)
    async def evaluate(*args, **kwargs):
        reused = [kwargs["recovery_from"]] if kwargs.get("recovery_from") else []
        with record_evaluation(kwargs["destination"], reused_roots=reused) as record:
            results, metadata = await function(*args, **kwargs)
        if "summary" in record:
            metadata["evaluation_record"] = record["summary"]
            # The parent output summary also covers rejected build/review attempts.
            path = Path(kwargs["destination"]) / metadata["directory"] / "result.json"
            try:
                if path.is_file():
                    document = json.loads(path.read_text())
                    document["evaluation_record"] = record["summary"]
                    atomic_write_json(path, document)
            except (OSError, ValueError) as error:
                warnings.warn(f"scene result resource index unavailable: {error}", RuntimeWarning)
        return results, metadata
    return evaluate
