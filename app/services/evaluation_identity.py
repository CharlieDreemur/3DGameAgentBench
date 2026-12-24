"""Immutable identities for diagnostic evaluation runs and their cached judgments."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
from contextlib import contextmanager
from functools import wraps
import fcntl
import threading
import warnings

from app.services.judge_provenance import atomic_write_bytes, atomic_write_json, verify_accepted
from app.services.judge_request_parameters import generation_parameters

from app.services.evidence_contract import canonical_hash, evaluator_fingerprint
from app.services.scene_harness import digest_files

_owned_outputs = threading.local()


@contextmanager
def output_lock(output):
    """One writer owns a channel; kernel locks release on crash or cancellation."""
    output = Path(output).resolve()
    held = getattr(_owned_outputs, "paths", set())
    if output in held:
        yield
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"evaluation output is already in use: {output}") from error
        _owned_outputs.paths = held | {output}
        try:
            yield
        finally:
            _owned_outputs.paths = held
            fcntl.flock(handle, fcntl.LOCK_UN)


def exclusive_output(function):
    @wraps(function)
    def evaluate(config, *args, **kwargs):
        checked_repeats(config)
        with output_lock(config["output"]):
            from app.services.evaluation_record import record_evaluation
            with record_evaluation(config["output"]) as record:
                result = function(config, *args, **kwargs)
            if "summary" in record:
                result["evaluation_record"] = record["summary"]
                try:
                    atomic_write_json(Path(config["output"]) / "result.json", result)
                except (OSError, ValueError) as error:
                    warnings.warn(f"result resource index unavailable: {error}", RuntimeWarning)
            return result
    return evaluate


def checked_repeats(config):
    workers = config.get("workers", 2)
    if type(workers) is not int or not 1 <= workers <= 2:
        raise ValueError("workers must be an integer from one to two")
    repeats = config.get("repeats", 2)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise ValueError("repeats must be an integer >= 2")
    if config.get("accepted_cache_models"):
        raise ValueError("cross-model cache import is unsupported; use a separate output directory")
    return repeats


def evidence_identity(evidence_dir, evidence):
    """Hash actual files, never trust a stored evidence digest as the cache key."""
    evidence_dir = Path(evidence_dir).resolve()
    snapshots = evidence.get("snapshots", [])
    if not isinstance(snapshots, list):
        raise ValueError("evidence snapshots must be a list")
    labels = set()
    for snapshot in snapshots:
        label = snapshot.get("label") if isinstance(snapshot, dict) else None
        if not isinstance(label, str) or not label.strip():
            raise ValueError("snapshot label must be a nonempty string")
        if label in labels:
            raise ValueError("duplicate snapshot label makes evidence references ambiguous")
        labels.add(label)
    images = {}
    for snapshot in snapshots:
        name = snapshot["path"]
        path = (evidence_dir / "screenshots" / name).resolve()
        if not path.is_relative_to(evidence_dir / "screenshots"):
            raise ValueError("screenshot path escapes evidence directory")
        images[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return canonical_hash({"document": evidence, "image_sha256": images})


def source_identity(config, evidence=None):
    if not config.get("source"):
        return (evidence or {}).get("source_file_hashes", {}), "evidence_only"
    source = Path(config["source"]).resolve()
    output = Path(config["output"]).resolve()
    if output.is_relative_to(source):
        raise ValueError("evaluation output must be outside the source directory")
    hashes = digest_files(source)
    declared = (evidence or {}).get("source_file_hashes")
    if evidence is not None and declared != hashes:
        raise ValueError("evidence is bound to different source files; capture new evidence")
    return hashes, "verified"


def build_identity(config, spec_raw, prompt, code_sha256, source_hashes, *,
                   source_verification="verified", evidence_sha256=None, plan_sha256=None):
    effective = {key: value for key, value in config.items()
                 if key not in {"output", "source", "specification", "evidence_dir", "plan",
                                "action_plan", "capture", "action_plan_metadata", "api_key", "access_token"}}
    max_attempts = config.get("max_attempts", 3)
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    effective.update(judge_model=config.get("judge_model", "deepseek-flash"),
                     repeats=checked_repeats(config), timeout=config.get("timeout", 900),
                     workers=config.get("workers", 2), max_attempts=max_attempts,
                     navigation_scheme=config.get("navigation_scheme", "http"),
                     initial_wait_ms=config.get("initial_wait_ms", 400), scope_evidence_by_atom=config.get("scope_evidence_by_atom", False))
    # Include transport semantics, not secrets. Hash the endpoint rather than publishing it.
    from app.services.deepseek_judge import (
        DEFAULT_BASE_URL,
        api_protocol,
        generation_request_parameters,
        image_transport_parameters,
    )
    endpoint = os.environ.get("JUDGE_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
    request_parameters = generation_request_parameters(effective["judge_model"])
    provider = {"endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
                "max_output_tokens": request_parameters["max_tokens"],
                "request_parameters": generation_parameters(request_parameters, source="effective_configuration"),
                "disable_thinking": os.environ.get("JUDGE_DISABLE_THINKING", ""),
                "reasoning_effort": os.environ.get("JUDGE_REASONING_EFFORT", ""),
                "transport": os.environ.get("JUDGE_TRANSPORT", ""),
                "use_curl": os.environ.get("JUDGE_USE_CURL", "")}
    if api_protocol() != "openai":
        provider["api_protocol"] = api_protocol()
    img_transport = image_transport_parameters()
    if img_transport:
        provider["image_transport"] = img_transport
    action_sha = (hashlib.sha256(Path(config["action_plan"]).read_bytes()).hexdigest()
                  if config.get("action_plan") else None)
    identity = {"schema": "evaluation-run-identity/v1", "effective_config": effective,
                "specification_sha256": hashlib.sha256(spec_raw).hexdigest(),
                "source_file_hashes": source_hashes, "source_verification": source_verification,
                "evidence_sha256": evidence_sha256, "evaluation_plan_sha256": plan_sha256,
                "action_plan_sha256": action_sha, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "evaluator_code_sha256": code_sha256, "provider": provider}
    return identity | {"identity_sha256": canonical_hash(identity)}


def bind_output(output, identity):
    """Reject changed or legacy runs before writing prompts, manifests, or results."""
    output = Path(output)
    path = output / "run-identity.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("evaluation identity changed; use a new output directory")
        return
    if (output / "manifest.json").exists() or (output / "result.json").exists() or any(output.rglob("judgment*.json")):
        raise ValueError("legacy cache has no immutable identity; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    try:
        atomic_write_json(path, identity, exclusive=True)
    except FileExistsError:
        if json.loads(path.read_text()) != identity:
            raise ValueError("evaluation identity changed; use a new output directory")


def immutable_text(path, text):
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError("cached prompt differs from its run identity; use a new output directory")
    else:
        try:
            atomic_write_bytes(path, text.encode(), exclusive=True)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError("cached prompt differs from its run identity; use a new output directory")


def cached_response(path, identity, prompt):
    if not Path(path).exists():
        return None
    path = Path(path)
    try:
        document = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Preserve an interrupted cache for diagnosis, but permit a fresh attempt.
        path.rename(path.with_name(path.name + ".invalid-" + uuid4().hex))
        return None
    if not isinstance(document, dict):
        raise ValueError("cached judgment is not an object")
    expected = {"run_identity_sha256": identity["identity_sha256"],
                "input_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    if any(document.get(key) != value for key, value in expected.items()):
        raise ValueError("cached judgment identity mismatch; use a new output directory")
    if (document.get("judge_provenance") or {}).get("status") == "verified":
        verify_accepted(path.parent, document)
    return document


def cache_metadata(identity, prompt):
    return {"run_identity_sha256": identity["identity_sha256"],
            "input_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}


def assert_inputs_unchanged(config, spec_raw, code_sha256, source_hashes, evidence_dir=None, evidence_sha256=None, *, identity=None, prompt=None):
    if Path(config["specification"]).read_bytes() != spec_raw or evaluator_fingerprint()[1] != code_sha256:
        raise ValueError("specification or evaluator changed during evaluation; results were not published")
    if config.get("source") and digest_files(Path(config["source"]).resolve()) != source_hashes:
        raise ValueError("source changed during evaluation; results were not published")
    if evidence_dir is not None:
        current = json.loads((Path(evidence_dir) / "evidence.json").read_text())
        if evidence_identity(evidence_dir, current) != evidence_sha256:
            raise ValueError("evidence changed during evaluation; results were not published")
    if identity is not None:
        plan_sha = (hashlib.sha256(Path(config["plan"]).read_bytes()).hexdigest()
                    if config.get("plan") else identity["evaluation_plan_sha256"])
        current_identity = build_identity(config, spec_raw, prompt, code_sha256, source_hashes,
                                          source_verification=identity["source_verification"],
                                          evidence_sha256=evidence_sha256, plan_sha256=plan_sha)
        if current_identity != identity:
            raise ValueError("plan, prompt or effective configuration changed during evaluation; results were not published")
