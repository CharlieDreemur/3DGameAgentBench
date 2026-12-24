"""Resource receipts for local transports; never provider certification or score gates."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4

from app.services.judge_provenance import atomic_write_bytes, atomic_write_json
from app.services.judge_request_parameters import generation_parameters

SCHEMA = "local-judge-invocation/v1"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def codex_usage(raw):
    """Read only top-level CLI events, never numbers from model/tool text."""
    counts, errors, active = [], [], False
    for index, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            errors.append(f"invalid JSON event at line {index}")
            continue
        if not isinstance(event, dict):
            errors.append(f"non-object event at line {index}")
            continue
        kind = event.get("type")
        if kind == "turn.started":
            if active:
                errors.append("a turn started before the preceding turn ended")
            active = True
        elif kind in {"turn.completed", "turn.failed"}:
            if not active:
                errors.append("terminal event has no distinct turn.started")
            active = False
            usage = event.get("usage")
            if kind == "turn.failed" or not isinstance(usage, dict):
                errors.append("terminal turn has no complete usage")
                continue
            names = ("input_tokens", "output_tokens")
            if any(type(usage.get(name)) is not int or usage[name] < 0 for name in names):
                errors.append("invalid or missing input/output token counts")
                continue
            if any(name in usage and (type(usage[name]) is not int
                                      or not 0 <= usage[name] <= usage[parent])
                   for name, parent in (("cached_input_tokens", "input_tokens"),
                                        ("reasoning_output_tokens", "output_tokens"))):
                errors.append("invalid cached/reasoning token subset")
                continue
            counts.append(usage)
    if active:
        errors.append("unfinished turn; total usage is unknown")
    if errors or not counts:
        return {"usage": None, "usage_source": "unavailable", "usage_issues": errors}
    prompt = sum(row["input_tokens"] for row in counts)
    completion = sum(row["output_tokens"] for row in counts)
    usage = {"prompt_tokens": prompt, "completion_tokens": completion,
             "total_tokens": prompt + completion}
    for name, target in (("cached_input_tokens", "cached_input_tokens"),
                         ("reasoning_output_tokens", "reasoning_tokens")):
        if all(name in row for row in counts):
            usage[target] = sum(row[name] for row in counts)
    return {"usage": usage, "usage_source": "codex_turn_completed", "usage_issues": []}


def external_metadata(raw, request, answer):
    """A bound agent report is self-reported, not an independently observed API envelope."""
    try:
        receipt = json.loads(raw)
        if not isinstance(receipt, dict) or receipt.get("schema") != "external-judge-receipt/v1":
            raise ValueError("unsupported external receipt schema")
        for key in ("invocation_id", "prompt_sha256"):
            if receipt.get(key) != request[key]:
                raise ValueError(f"external receipt {key} mismatch")
        if receipt.get("verdict_sha256") != digest(answer):
            raise ValueError("external receipt verdict hash mismatch")
        actual = receipt.get("actual_model")
        if actual is not None and (not isinstance(actual, str) or not actual.strip()):
            raise ValueError("invalid reported model")
        usage = receipt.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise ValueError("usage must be an object")
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if key in usage and (type(usage[key]) is not int or usage[key] < 0):
                    raise ValueError(f"invalid reported {key}")
            if "total_tokens" in usage and any(
                    usage["total_tokens"] < usage[key]
                    for key in ("prompt_tokens", "completion_tokens") if key in usage):
                raise ValueError("reported total is smaller than a known input/output count")
            if all(key in usage for key in ("prompt_tokens", "completion_tokens", "total_tokens")):
                if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
                    raise ValueError("reported total differs from input plus output")
        parameters = receipt.get("request_parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("reported request parameters must be an object")
        return {"actual_model": actual,
                "actual_model_source": "external_agent_reported" if actual else "unavailable",
                "usage": usage, "usage_source": "external_agent_reported" if usage is not None else "unavailable",
                "request_parameters": generation_parameters(parameters, source="external_agent_reported"),
                "usage_issues": []}
    except (ValueError, KeyError, TypeError) as error:
        return {"actual_model": None, "actual_model_source": "unavailable", "usage": None,
                "usage_source": "unavailable", "usage_issues": [str(error)],
                "request_parameters": generation_parameters(None, source="external_agent_reported")}


class LocalJudgeRecord:
    def __init__(self, work, name, model, prompt, *, transport, parameters, images=(), endpoint_sha256=None):
        self.work, self.name = Path(work), name
        self.invocation_id = uuid4().hex
        self.directory = self.work / "invocations" / self.invocation_id
        self.directory.mkdir(parents=True)
        self.started = time.monotonic()
        started_unix = time.time()
        self.request = {"schema": "local-judge-request/v1", "invocation_id": self.invocation_id,
                        "model": model, "transport": transport, "parameters": deepcopy(parameters),
                        "endpoint_sha256": endpoint_sha256,
                        "prompt_sha256": digest(prompt.encode()), "images": []}
        for index, image in enumerate(images):
            image = Path(image)
            name_in_record = f"images/{index:03d}{image.suffix.lower()}"
            raw = image.read_bytes()
            atomic_write_bytes(self.directory / name_in_record, raw)
            self.request["images"].append({"path": name_in_record, "sha256": digest(raw)})
        atomic_write_bytes(self.directory / "prompt.txt", prompt.encode())
        atomic_write_json(self.directory / "request.json", self.request, exclusive=True)
        self.process = {"schema": SCHEMA, "invocation_id": self.invocation_id, "name": name,
                        "model": model, "actual_model": None, "actual_model_source": "unavailable",
                        "transport": transport, "status": "starting", "started_unix": started_unix,
                        "endpoint_sha256": endpoint_sha256,
                        "prompt_sha256": self.request["prompt_sha256"],
                        "request_sha256": digest((self.directory / "request.json").read_bytes()),
                        "configured_parameters": deepcopy(parameters),
                        "request_parameters": generation_parameters(
                            parameters, source="cli_configuration" if transport == "codex-cli" else transport,
                            complete_request=transport != "codex-cli"),
                        "usage": None, "usage_source": "unavailable", "usage_issues": [],
                        "artifacts": {}, "advisory_only": True}
        self.save()

    def save(self):
        atomic_write_json(self.directory / "process.json", self.process)
        atomic_write_json(self.work / f"{self.name}-process.json", self.process)

    def retain(self, name, raw):
        atomic_write_bytes(self.directory / name, raw)
        self.process["artifacts"][name] = digest(raw)

    def finish(self, status, *, events=None, stderr=None, answer=None, external_receipt=None, **fields):
        self.process.update(status=status, finished_unix=time.time(),
                            duration_seconds=time.monotonic() - self.started, **fields)
        if events is not None:
            self.retain("events.jsonl", events)
            self.process.update(codex_usage(events))
        if stderr is not None:
            self.retain("stderr.txt", stderr)
        if answer is not None:
            self.retain("raw-response.txt", answer)
        if external_receipt is not None:
            self.retain("external-receipt.json", external_receipt)
            self.process.update(external_metadata(external_receipt, self.request, answer or b""))
        self.save()


def verify_local_record(directory):
    """Check retained bytes and rederive usage; does not promote formal eligibility."""
    directory = Path(directory)
    process = json.loads((directory / "process.json").read_bytes())
    request_raw = (directory / "request.json").read_bytes()
    request = json.loads(request_raw)
    if (process.get("schema") != SCHEMA or process.get("invocation_id") != directory.name
            or request.get("invocation_id") != directory.name):
        raise ValueError("local invocation identity mismatch")
    if (digest(request_raw) != process.get("request_sha256")
            or digest((directory / "prompt.txt").read_bytes()) != request.get("prompt_sha256")
            or request.get("prompt_sha256") != process.get("prompt_sha256")
            or request.get("model") != process.get("model")
            or request.get("endpoint_sha256") != process.get("endpoint_sha256")
            or request.get("transport") != process.get("transport")):
        raise ValueError("local request binding mismatch")
    if ("configured_parameters" not in process
            or process["configured_parameters"] != request.get("parameters")):
        raise ValueError("local configured parameters differ from request")
    for image in request.get("images", []):
        path = (directory / image["path"]).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path.read_bytes()) != image["sha256"]:
            raise ValueError("local image binding mismatch")
    for name, expected in process.get("artifacts", {}).items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path.read_bytes()) != expected:
            raise ValueError(f"local artifact hash mismatch: {name}")
    expected = {"actual_model": None, "actual_model_source": "unavailable", "usage": None,
                "usage_source": "unavailable", "usage_issues": [],
                "request_parameters": generation_parameters(
                    request.get("parameters"),
                    source="cli_configuration" if process["transport"] == "codex-cli" else process["transport"],
                    complete_request=process["transport"] != "codex-cli")}
    if "events.jsonl" in process.get("artifacts", {}):
        expected.update(codex_usage((directory / "events.jsonl").read_bytes()))
    if "external-receipt.json" in process.get("artifacts", {}):
        answer_path = directory / "raw-response.txt"
        expected.update(external_metadata((directory / "external-receipt.json").read_bytes(), request,
                                         answer_path.read_bytes() if answer_path.is_file() else b""))
    for key, value in expected.items():
        if process.get(key) != value:
            raise ValueError(f"local derived {key} differs from retained evidence")
    return process
