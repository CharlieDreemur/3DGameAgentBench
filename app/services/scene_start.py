"""Evaluation items and integrity checks for validated progress-plugin starts."""
from __future__ import annotations

from pathlib import Path

from app.services.progress_contract import ProgressPlan
from app.services.progress_plugin import CONTROL_FORMAT, fingerprint, install_plugin
from app.services.rubric_specification import specification_hash
from app.services.scene_harness import digest_files
from app.services.start_mapping import FORMAT, StartMapping, atom_items, rubric_items

START_FIELDS = ("binding_id", "plugin_id", "plugin_job", "plugin_attempt")


def evaluation_items(criteria: list[dict], prompt: str, specification: dict | None) -> list[dict]:
    if specification is not None:
        return atom_items(specification)
    return rubric_items({"checkpoint": 1, "task_prompt": prompt, "rubrics": [
        {"id": c["id"], "text": c["description"], "weight": c.get("weight")} for c in criteria]})


def check_start_binding(start_binding: dict, items: list[dict], *, source: Path,
                        entry: str) -> dict[str, str | None]:
    if not isinstance(start_binding, dict) or set(start_binding) != {"binding", "package"}:
        raise ValueError("start_binding must be {'binding': <start binding>, 'package': <v2 package or None>}")
    binding, package = start_binding["binding"], start_binding["package"]
    if not isinstance(binding, dict) or binding.get("format") != FORMAT:
        raise ValueError("Unsupported start binding format")
    if fingerprint({k: v for k, v in binding.items() if k != "binding_id"}) != binding.get("binding_id"):
        raise ValueError("Start binding integrity check failed")
    if binding["items"] != items or specification_hash(items) != binding["items_sha256"]:
        raise ValueError("Start binding was mapped for a different item list")
    if (package or {}).get("plugin_id") != binding["plugin_id"]:
        raise ValueError("Start binding was mapped for a different plugin")
    if package is not None and package.get("format") != CONTROL_FORMAT:
        raise ValueError(f"Start binding plugin must be an {CONTROL_FORMAT} package")
    validated = set(package["validated_controls"]) if package is not None else set()
    try:
        StartMapping.model_validate({"assignments": binding["assignments"]}).check(items, validated)
    except ValueError as error:
        raise ValueError(f"Start binding assignments are incomplete or invalid: {error}") from error
    if digest_files(source) != binding["source_sha256"]:
        raise ValueError("Game source differs from the bound plugin snapshot")
    if binding["entry"] != entry:
        raise ValueError("Start binding entry differs from the evaluated entry")
    if package is not None:
        install_plugin(source, package)
    starts = {a["item_id"]: a["start"] for a in binding["assignments"]}
    return {item["id"]: starts[item["id"]] for item in items}


def progress_plan(package: dict) -> ProgressPlan:
    return ProgressPlan.model_validate(package["plan"])
