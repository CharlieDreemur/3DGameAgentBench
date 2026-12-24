"""Evaluation-method policy: which optional evaluator behaviours a task runs with.

A policy is part of a run's identity. scripts/launch_eval_from_pack.py resolves one per task, binds it
into the run ID and sends it with every Arena task; the Arena applies exactly the settings it
received and republishes them with the result. A run without a policy keeps the behaviour that
preceded policies, so no caller changes until it names one.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

SCHEMA = "hardbench-evaluation-policy/v1"
TABLE_SCHEMA = "hardbench-evaluation-policies/v1"
TABLE = Path(__file__).with_name("evaluation_policies.json")
DEFAULT = "default"
SOURCES = ("command_line", "package", "task_rule", "default")
# The behaviour of a run that carries no policy.
LEGACY = {"advisory_model_rounds": 2, "withhold_scope": "scenario", "freeze_clock": "never",
          "shared_trigger_scope": False, "evidence_unit": "round", "reacquisition": "never",
          "source_review_view": "serialized", "judging_clauses": "frozen",
          "clock_during_decisions": "runs",
          # --- from #168; the clock switch it also carried already exists above as
          # clock_during_decisions, so it is not duplicated here ---
          "native_prefix": False, "adaptive_long_wait": False,
          "segmented_cases": False, "adaptive_held_keys": False,
          # from #169: refuse a key the scene's own game_keys does not list, before dispatch.
          "actor_key_guard": False}
RANGES = {"advisory_model_rounds": range(1, 6)}
CHOICES = {"withhold_scope": ("scenario", "atom"), "freeze_clock": ("never", "preparation"),
           # "round": one plan, adapter and judgment for every parent of the round.
           # "parent": each parent is planned, captured and judged on its own (scene_by_parent).
           "evidence_unit": ("round", "parent"),
           # "undecided": a parent that was judged but not decided is evaluated once more, told which
           # evidence was missing. Only with per-parent evidence; a decided parent is never repeated.
           "reacquisition": ("never", "undecided"),
           # "unset_omitted": the audit reads source-acquisition scenes without the fields the host
           # has already verified unset, so a serialised default is never mistaken for a binding.
           "source_review_view": ("serialized", "unset_omitted"),
           # "parent_anchored": the judge additionally reads the fixed clauses of
           # atomic_scene.PARENT_ANCHORED_JUDGING_RULES (parent text decides which conditions count;
           # default numeric reading; sampled and causal evidence). Same text for every task.
           "judging_clauses": ("frozen", "parent_anchored"),
           # "stopped": while an adaptive acquisition actor decides what to press next, page time
           # is stopped, so decision latency is host time rather than game time. A game that ends
           # on its own clock would otherwise be graded on how fast the actor thinks.
           "clock_during_decisions": ("runs", "stopped")}
FLAGS = ("shared_trigger_scope", "native_prefix", "adaptive_long_wait",
         "segmented_cases", "adaptive_held_keys", "actor_key_guard")
# Settings added after policies were first bound, with the behaviour that preceded each. A bound
# policy names such a setting only when it departs from that behaviour, so every policy that
# does not use it keeps the identity (and run IDs) it had before the setting existed.
ADDED = {"evidence_unit": "round", "reacquisition": "never",
         "source_review_view": "serialized", "judging_clauses": "frozen",
         "clock_during_decisions": "runs",
          # --- from #168; the clock switch it also carried already exists above as
          # clock_during_decisions, so it is not duplicated here ---
          "native_prefix": False, "adaptive_long_wait": False,
          "segmented_cases": False, "adaptive_held_keys": False, "actor_key_guard": False}
_ABSENT = object()


def _bound(settings):
    return {name: value for name, value in settings.items() if ADDED.get(name, _ABSENT) != value}


def _check_settings(settings):
    if isinstance(settings, dict):
        settings = {**{name: value for name, value in ADDED.items() if name not in settings}, **settings}
    if not isinstance(settings, dict) or set(settings) != set(LEGACY):
        raise ValueError(f"Evaluation policy settings must be exactly {sorted(LEGACY)}")
    for name, allowed in RANGES.items():
        if type(settings[name]) is not int or settings[name] not in allowed:
            raise ValueError(f"Evaluation policy {name} must be an integer from {allowed.start} to {allowed.stop - 1}")
    for name, allowed in CHOICES.items():
        if settings[name] not in allowed:
            raise ValueError(f"Evaluation policy {name} must be one of {list(allowed)}")
    for name in FLAGS:
        if type(settings[name]) is not bool:
            raise ValueError(f"Evaluation policy {name} must be a boolean")
    if settings["reacquisition"] != "never" and settings["evidence_unit"] != "parent":
        raise ValueError("Evaluation policy reacquisition requires evidence_unit parent")
    # A long actor wait is only safe when page time is stopped while the actor decides; otherwise
    # the wait is charged to the game. #168 spelled this as freeze_clock=decisions, which main
    # already provides as clock_during_decisions=stopped.
    if settings["adaptive_long_wait"] and settings["clock_during_decisions"] != "stopped":
        raise ValueError("Evaluation policy adaptive_long_wait requires clock_during_decisions stopped")
    return {name: copy.deepcopy(settings[name]) for name in LEGACY}


def validate_policy(policy):
    """Return a checked copy; only a complete policy can be bound to a run or sent to the Arena."""
    if not isinstance(policy, dict) or set(policy) != {"schema", "name", "settings"}:
        raise ValueError("An evaluation policy has exactly schema, name and settings")
    if policy["schema"] != SCHEMA:
        raise ValueError(f"Unsupported evaluation policy schema: {policy['schema']}")
    if not isinstance(policy["name"], str) or not policy["name"].strip():
        raise ValueError("An evaluation policy needs a name")
    return {**policy, "settings": _bound(_check_settings(policy["settings"]))}


def bindable(policy):
    """The policy as it is bound and sent: where it came from is provenance, not identity.

    Naming the default on the command line is therefore the same run as not naming any policy.
    """
    if not isinstance(policy, dict) or policy.get("source") not in SOURCES:
        raise ValueError(f"Unknown evaluation policy source: {policy if not isinstance(policy, dict) else policy.get('source')}")
    return validate_policy({key: policy[key] for key in ("schema", "name", "settings")})


def _merge(name, policies, seen=()):
    """Resolve one policy's `extends` chain. The table is small, so it is read on every use."""
    if name in seen:
        raise ValueError(f"{TABLE.name}: circular extends at {name}")
    entry = policies.get(name)
    if (not isinstance(entry, dict) or not {"description", "settings"} <= set(entry)
            or set(entry) - {"description", "extends", "settings"}):
        raise ValueError(f"{TABLE.name}: invalid policy {name}")
    settings = entry["settings"]
    if not isinstance(settings, dict) or set(settings) - set(LEGACY):
        raise ValueError(f"{TABLE.name}: policy {name} has unknown settings")
    base = {} if "extends" not in entry else _merge(entry["extends"], policies, (*seen, name))
    try:
        return _check_settings({**base, **settings})
    except ValueError as error:
        raise ValueError(f"{TABLE.name}: policy {name}: {error}") from error


def _table():
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    try:
        if table["schema"] != TABLE_SCHEMA:
            raise ValueError(f"{TABLE.name}: unsupported schema")
        policies, rules = table["policies"], table["task_rules"]
        if not isinstance(policies, dict) or DEFAULT not in policies or not isinstance(rules, list):
            raise ValueError(f"{TABLE.name}: needs policies.{DEFAULT} and a task_rules list")
        resolved = {name: _merge(name, policies) for name in policies}
        owners = set()
        for rule in rules:
            if (not isinstance(rule, dict) or not {"policy", "tasks"} <= set(rule)
                    or set(rule) - {"policy", "reason", "tasks", "settings"}):
                raise ValueError(f"{TABLE.name}: invalid task rule")
            if rule["policy"] not in resolved:
                raise ValueError(f"{TABLE.name}: task rule names unknown policy {rule['policy']!r}")
            overrides = rule.get("settings", {})
            if not isinstance(overrides, dict) or set(overrides) - set(LEGACY):
                raise ValueError(f"{TABLE.name}: task rule settings must only override known settings")
            try:
                _check_settings({**resolved[rule["policy"]], **overrides})
            except ValueError as error:
                raise ValueError(f"{TABLE.name}: task rule for {rule['tasks'][:1]}: {error}") from error
            tasks = rule["tasks"]
            if (not isinstance(tasks, list) or not tasks
                    or any(not isinstance(task, str) or not task.strip() for task in tasks)):
                raise ValueError(f"{TABLE.name}: a task rule needs a nonempty list of task numbers")
            if len(set(tasks)) != len(tasks) or owners & set(tasks):
                raise ValueError(f"{TABLE.name}: each task number belongs to at most one rule")
            owners.update(tasks)
        return resolved, rules
    except (KeyError, TypeError) as error:
        raise ValueError(f"{TABLE.name}: invalid table ({error})") from error


def _marker(value, resolved):
    """(policy name, setting overrides) of one marker: a name or {name, settings}."""
    if isinstance(value, str):
        return value, {}
    if isinstance(value, dict) and set(value) <= {"name", "settings"} and isinstance(value.get("name"), str):
        settings = value.get("settings", {})
        if not isinstance(settings, dict) or set(settings) - set(LEGACY):
            raise ValueError("A policy marker's settings must only override known settings")
        return value["name"], settings
    raise ValueError("An evaluation policy marker is a policy name or {name, settings}")


def resolve(task=None, *, package=None, requested=None, rounds=None):
    """The effective policy of one task and where it came from.

    The base name comes from the first source that names one: the command line, the task's own
    package marker, the package marker, the task-number rules, then the default. Setting overrides
    are applied on top of that base: the marker's or rule's own `settings`, then a per-run
    `rounds` argument, which is therefore the only override that wins over everything.
    """
    resolved, rules = _table()
    tasks = (package or {}).get("tasks") or {}
    candidates = [
        ("command_line", requested),
        ("package", (tasks[task] or {}).get("evaluation_policy") if task in tasks else None),
        ("package", (package or {}).get("evaluation_policy")),
        *(("task_rule", rule) for rule in rules if task in rule["tasks"]),
    ]
    base, overrides, source = DEFAULT, {}, DEFAULT
    for candidate_source, value in candidates:
        if value is None:
            continue
        if candidate_source == "task_rule":
            name, extra = value["policy"], value.get("settings", {})
        else:
            name, extra = _marker(value, resolved)
        if name not in resolved:
            raise ValueError(f"Unknown evaluation policy {name!r}; known: {sorted(resolved)}")
        base, overrides, source = name, extra, candidate_source
        break
    settings = dict(resolved[base])
    settings.update(overrides)
    if rounds is not None:
        settings["advisory_model_rounds"] = rounds
    return {"schema": SCHEMA, "name": base, "source": source,
            "settings": _bound(_check_settings(settings))}


def policy_settings(policy):
    """Every setting's effective value, or the pre-policy behaviour when a run carries no policy."""
    return _check_settings(LEGACY if policy is None else validate_policy(policy)["settings"])