"""Verify host preparation and persistent budget receipts before judging a capture."""
from __future__ import annotations

import json
import math
from pathlib import Path


def plugin_may_have_prepared(runtime):
    """Only absent plugins or exact uninvoked fresh receipts establish no preparation."""
    if "plugin_preparation" not in runtime:
        return False
    receipt = runtime["plugin_preparation"]
    return not (isinstance(receipt, dict) and set(receipt) == {"start", "invoked"}
                and receipt["start"] is None and receipt["invoked"] is False)


def validate_atomic_plugin_capture(context, plan, runtime, work: Path) -> None:
    from app.services.scene_harness import InvalidAttempt

    def reject(detail):
        raise InvalidAttempt(f"atomic plugin capture rejected: {detail}")

    if not isinstance(runtime, list) or len(runtime) != len(plan.scenarios):
        reject("scenario records are missing")
    receipt_path = work / "atomic-plugin-capture.json"
    if not receipt_path.is_file():
        reject("host budget receipt is missing")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("binding") != context.metadata or receipt.get("format") != "arena-atomic-plugin-capture/v1":
        reject("host budget receipt binding changed")
    captured = []
    for scenario, row in zip(plan.scenarios, runtime, strict=True):
        if scenario.missing_reason and not scenario.actions and not row.get("events"):
            continue
        expected_start = context.start_for_scenario(scenario)
        prep = row.get("plugin_preparation")
        if not isinstance(prep, dict) or prep.get("start") != expected_start:
            reject(f"{scenario.id}: preparation start differs from the frozen binding")
        if expected_start is None:
            if prep.get("invoked") is not False:
                reject(f"{scenario.id}: fresh scene invoked a plugin control")
        else:
            control = next(c for c in context.package["plan"]["controls"] if c["id"] == expected_start)
            if (prep.get("binding") != context.metadata or prep.get("declared_changes") != control["changes"]
                    or prep.get("status") != "prepared" or prep.get("invoked") is not True
                    or prep.get("arrival", {}).get("ready") is not True
                    or prep.get("resume_input") != "real browser button click"
                    or prep.get("preparation_is_scoring_evidence") is not False
                    or prep.get("resume_settled") is not True
                    or prep.get("resume") != {"settled": True, "error": None}):
                reject(f"{scenario.id}: preparation or settled resume proof is incomplete")
        expected_rows = context.budget_for_scenario(scenario)
        actual_rows = row.get("plugin_epoch_allocations")
        if not isinstance(actual_rows, list) or len(actual_rows) != len(expected_rows):
            reject(f"{scenario.id}: exact case budget allocations are missing")
        for expected, actual in zip(expected_rows, actual_rows, strict=True):
            if (any(actual.get(k) != v for k, v in expected.items())
                    or actual.get("scenario_id") != scenario.id
                    or actual.get("failed_capture_refund") is not False
                    or type(actual.get("reserved_at")) not in (int, float)
                    or not math.isfinite(actual["reserved_at"])):
                reject(f"{scenario.id}: case budget allocation changed")
        captured.extend(actual_rows)
    if receipt.get("allocations") != captured:
        reject("runtime budget allocations differ from the host receipt")
    ledger_path = receipt.get("ledger_path")
    if not isinstance(ledger_path, str) or not Path(ledger_path).is_absolute():
        reject("persistent budget ledger reference is missing")
    if not captured:
        return
    ledger_file = Path(ledger_path)
    if not ledger_file.is_file() or ledger_file.is_symlink():
        reject("persistent budget ledger is missing or unsafe")
    ledger = json.loads(ledger_file.read_text())
    metadata = context.metadata
    if (ledger.get("format") != "arena-atomic-plugin-epochs/v1"
            or ledger.get("source_sha256") != metadata["source_sha256"]
            or ledger.get("entry") != metadata["entry"]):
        reject("persistent budget ledger belongs to another source")
    remaining = list(ledger.get("allocations", []))
    for allocation in captured:
        if allocation not in remaining:
            reject("host receipt is not present in the persistent budget ledger")
        remaining.remove(allocation)
