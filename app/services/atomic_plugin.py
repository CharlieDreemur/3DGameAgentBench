"""Host-owned permissions for progress-plugin starts of frozen atomic cases.

Plugin integrity is not review provenance. The host selects a reviewed package and
declares the changes it permits; model mappings cannot grant those permissions.
Declared paths do not prove that arbitrary JavaScript makes no other writes.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.rubric_specification import specification_hash


class AtomicCaseStartPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    atom_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    allowed_controls: list[str] = Field(default_factory=list)
    protected_changes: list[str] = Field(default_factory=list)
    requires_native_transition: bool = False
    prior_epoch_upper: int | None = Field(default=None, ge=0)
    native_epoch_upper: int | None = Field(default=None, ge=0)
    history_refs: list[dict] = Field(default_factory=list)

    @field_validator("atom_id", "case_id")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("case identity must not be blank")
        return value

    @field_validator("allowed_controls", "protected_changes")
    @classmethod
    def unique_nonblank(cls, values):
        if any(not value.strip() for value in values) or len(set(values)) != len(values):
            raise ValueError("policy lists require unique nonblank entries")
        return values


def validate_case_policies(specification: dict, policies) -> list[AtomicCaseStartPolicy]:
    """Require an operator policy for every exact frozen case, including fresh starts."""
    from app.services.start_mapping import case_items

    expected = {(row["atom_id"], row["case_id"]) for row in case_items(specification)}
    if not isinstance(policies, (list, tuple)):
        raise ValueError("case policies must be a list")
    parsed = [AtomicCaseStartPolicy.model_validate(
        policy.model_dump(mode="json") if isinstance(policy, AtomicCaseStartPolicy) else policy)
        for policy in policies]
    keys = [(policy.atom_id, policy.case_id) for policy in parsed]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate atomic case policy")
    if set(keys) != expected:
        raise ValueError(f"case policies must cover exactly the frozen cases: "
                         f"missing={sorted(expected - set(keys))}, unknown={sorted(set(keys) - expected)}")
    return parsed


def _state_path(path: str) -> tuple[str, ...]:
    """Compare explicit structural state paths, never infer a path from prose."""
    if not re.fullmatch(r"[A-Za-z_$][\w$]*(?:(?:\.[A-Za-z_$][\w$]*)|(?:\[(?:\d+|'[^'\\]+'|\"[^\"\\]+\")\]))*", path):
        raise ValueError(f"state changes must use explicit state paths, got {path!r}")
    # finditer retains plain identifiers as well as bracket keys.
    parts = tuple(match.group(1).strip("'\"") if match.group(1) is not None else match.group(0)
                  for match in re.finditer(r"[A-Za-z_$][\w$]*|\[(\d+|'[^'\\]+'|\"[^\"\\]+\")\]", path))
    # Browser global-object spelling must not evade a protected bare global path.
    return parts[1:] if parts[0] in {"window", "globalThis", "self"} else parts


def _overlap(first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    size = min(len(first), len(second))
    return first[:size] == second[:size]


def _check_history(refs: list[dict]) -> None:
    for ref in refs:
        if (not isinstance(ref.get("path"), str) or not ref["path"].strip()
                or not isinstance(ref.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])):
            raise ValueError("history refs require original path and sha256")
        path = Path(ref["path"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
            raise ValueError(f"original history hash mismatch: {ref['path']}")


@dataclass(frozen=True)
class AtomicPluginContext:
    """Immutable snapshots; returned package, policies and metadata are disposable copies."""
    case_starts: Mapping[tuple[str, str], str | None]
    _package_json: str
    _policies_json: str
    _metadata_json: str

    @property
    def package(self) -> dict | None:
        return json.loads(self._package_json)

    @property
    def policies(self):
        return MappingProxyType({(row["atom_id"], row["case_id"]):
                                 AtomicCaseStartPolicy.model_validate(row)
                                 for row in json.loads(self._policies_json)})

    @property
    def metadata(self) -> dict:
        return json.loads(self._metadata_json)

    def _keys(self, scenario) -> list[tuple[str, str]]:
        checks = scenario.get("atomic_checks", []) if isinstance(scenario, dict) else scenario.atomic_checks
        keys = [(check["atom_id"], check["case_id"]) if isinstance(check, dict)
                else (check.atom_id, check.case_id) for check in checks]
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("plugin scenario requires unique atomic checks")
        if any(key not in self.case_starts for key in keys):
            raise ValueError("plugin scenario names a case outside its frozen binding")
        return keys

    def start_for_scenario(self, scenario) -> str | None:
        starts = {self.case_starts[key] for key in self._keys(scenario)}
        if len(starts) != 1:
            raise ValueError("shared atomic scenario has incompatible case starts")
        return next(iter(starts))

    def budget_for_scenario(self, scenario) -> list[dict]:
        self.start_for_scenario(scenario)
        policies, metadata = self.policies, self.metadata
        scope = {(row["atom_id"], row["case_id"]): row for row in metadata["budget_scope"]}
        actions = scenario.get("actions", []) if isinstance(scenario, dict) else scenario.actions
        navigation_lower = 1 + sum(
            (action.get("kind") if isinstance(action, dict) else action.kind) == "reload"
            for action in actions)
        rows = []
        for key in self._keys(scenario):
            policy = policies[key]
            known = policy.prior_epoch_upper is not None and policy.native_epoch_upper is not None
            if known and not policy.history_refs:
                raise ValueError(f"atomic case {key}: known budget requires original history hash refs")
            if policy.history_refs:
                _check_history(policy.history_refs)
            if policy.native_epoch_upper is not None and policy.native_epoch_upper < navigation_lower:
                raise ValueError(f"atomic case {key}: native epoch upper must cover initial navigation "
                                 f"and every explicit reload (at least {navigation_lower})")
            if policy.prior_epoch_upper is not None and policy.prior_epoch_upper + navigation_lower > 5:
                raise ValueError(f"atomic case {key} exceeds five native epochs even at the navigation lower bound")
            rows.append({**scope[key], **{name: metadata[name] for name in (
                    "binding_id", "plugin_id", "policies_sha256", "specification_sha256")},
                 "start": self.case_starts[key],
                 "prior_epoch_upper": policy.prior_epoch_upper,
                 "native_epoch_upper": policy.native_epoch_upper,
                 "native_navigation_lower": navigation_lower,
                 "budget_status": "known" if known else "unknown",
                 "budget_within_limit": (
                     None if not known
                     else policy.prior_epoch_upper + policy.native_epoch_upper <= 5),
                 "history_refs": policy.history_refs})
        return rows

    def validate_scenarios(self, scenarios) -> None:
        """Admission before any scene executes; count every assignment to the same case."""
        assigned = {}
        for scenario in scenarios:
            for row in self.budget_for_scenario(scenario):
                if row["prior_epoch_upper"] is not None:
                    key = (row["atom_id"], row["case_id"])
                    upper_or_lower = (row["native_epoch_upper"] if row["native_epoch_upper"] is not None
                                      else row["native_navigation_lower"])
                    assigned[key] = assigned.get(key, 0) + upper_or_lower
                    if row["prior_epoch_upper"] + assigned[key] > 5:
                        raise ValueError(f"atomic case {key} exceeds five native epochs across assigned scenes")


def validate_atomic_binding(start_binding: dict, spec: dict, source: Path, entry: str,
                            policies) -> AtomicPluginContext:
    """Check exact identity and freeze host permissions before installing any jump."""
    from app.services.scene_start import check_start_binding
    from app.services.start_mapping import case_items

    items = case_items(spec)
    parsed = validate_case_policies(spec, policies)
    item_starts = check_start_binding(start_binding, items, source=Path(source), entry=entry)
    binding, package = start_binding["binding"], start_binding["package"]
    if package is not None and package["entry"] != entry:
        raise ValueError("Plugin entry differs from the evaluated entry")
    valid = set(package["validated_controls"]) if package else set()
    controls = {row["id"]: row for row in package["plan"]["controls"]} if package else {}
    by_key = {(p.atom_id, p.case_id): p for p in parsed}
    starts = {}
    for item in items:
        key = (item["atom_id"], item["case_id"])
        policy = by_key[key]
        start = item_starts[item["id"]]
        starts[key] = start
        if not set(policy.allowed_controls) <= valid:
            raise ValueError(f"{key}: policy permits an unvalidated control")
        protected = [_state_path(path) for path in policy.protected_changes]
        if policy.history_refs:
            _check_history(policy.history_refs)
        if start is None:
            if (policy.prior_epoch_upper is not None and policy.native_epoch_upper is not None
                    and not policy.history_refs):
                raise ValueError(f"{key}: known epoch budget requires original history hash refs")
            continue
        if start not in policy.allowed_controls:
            raise ValueError(f"{key}: mapped control is not allowed by the host policy")
        if policy.requires_native_transition:
            raise ValueError(f"{key}: a native transition cannot use a plugin jump")
        changes = [_state_path(path) for path in controls[start]["changes"]]
        if any(_overlap(change, protect) for change in changes for protect in protected):
            raise ValueError(f"{key}: plugin changes protected state")
        if policy.prior_epoch_upper is None or policy.native_epoch_upper is None:
            raise ValueError(f"{key}: plugin jump requires explicit prior and native epoch uppers")
        if policy.native_epoch_upper < 1:
            raise ValueError(f"{key}: plugin jump needs an upper covering navigation, preparation and handoff")
        if policy.prior_epoch_upper + policy.native_epoch_upper > 5:
            raise ValueError(f"{key}: plugin jump exceeds five native epochs")
        if not policy.history_refs:
            raise ValueError(f"{key}: plugin jump requires original history hash refs")
    metadata = {"format": "arena-atomic-plugin-policy/v1", "binding_id": binding["binding_id"],
                "plugin_id": binding["plugin_id"], "plugin_job": binding["plugin_job"],
                "plugin_attempt": binding["plugin_attempt"], "source_sha256": binding["source_sha256"],
                "entry": entry, "specification_sha256": specification_hash(spec),
                "policies_sha256": specification_hash([by_key[(i["atom_id"], i["case_id"])].model_dump(mode="json")
                                                       for i in items]),
                "budget_scope": [{"atom_id": i["atom_id"], "case_id": i["case_id"],
                                  "criterion_id": i["criterion_id"], "source_sha256": binding["source_sha256"],
                                  "contract_sha256": i["contract_sha256"]} for i in items],
                "limitations": ["Reviewed plugin provenance must be checked by the host; hashes prove integrity only.",
                                "Declared state paths do not prove all JavaScript writes.",
                                "Epoch uppers include all navigation, preparation, resume and native generations; admission does not refund history."]}
    return AtomicPluginContext(MappingProxyType(starts), json.dumps(package),
                               json.dumps([p.model_dump(mode="json") for p in parsed]), json.dumps(metadata))


def project_atomic_start(saved: dict, original: dict, selected: dict, source: Path, entry: str) -> dict:
    """Reuse a complete frozen mapping for an unchanged subset of original cases."""
    from app.services.progress_plugin import fingerprint
    from app.services.start_mapping import case_items

    if not isinstance(saved, dict) or set(saved) != {"atomic_start_binding", "atomic_start_policies"}:
        raise ValueError("atomic start file requires the saved binding and exact case policies")
    context = validate_atomic_binding(saved["atomic_start_binding"], original, source, entry,
                                      saved["atomic_start_policies"])
    original_items = {item["id"]: item for item in case_items(original)}
    items = case_items(selected)
    if any(original_items.get(item["id"]) != item for item in items):
        raise ValueError("atomic start projection changed an original case contract")
    keys = {(item["atom_id"], item["case_id"]) for item in items}
    item_ids = {item["id"] for item in items}
    binding = json.loads(json.dumps(saved["atomic_start_binding"]["binding"]))
    parent_id = binding.pop("binding_id")
    binding.update(
        items=items, items_sha256=specification_hash(items),
        assignments=[row for row in binding["assignments"] if row["item_id"] in item_ids],
        projection={"original_binding_id": parent_id,
                    "original_specification_sha256": specification_hash(original),
                    "selected_specification_sha256": specification_hash(selected)},
    )
    binding["binding_id"] = fingerprint(binding)
    policies = [policy.model_dump(mode="json") for key, policy in context.policies.items() if key in keys]
    result = {"atomic_start_binding": {"binding": binding, "package": context.package},
              "atomic_start_policies": policies}
    validate_atomic_binding(result["atomic_start_binding"], selected, source, entry, policies)
    return result
