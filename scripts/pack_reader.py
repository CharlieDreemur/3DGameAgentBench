"""Decode an existing HardBench v5 pack and bind its supplied checks to game entries.

The v5 file is a flat export. The evaluator expects nested evidence contracts.
Every scored item keeps its supplied ID, requirement, trigger and expected result.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from app.services.folder_eval import folder_root, scan_folder
from app.services.judge_provenance import atomic_write_json
from app.services.frozen_rubric import FrozenRubricInput, DetailedRubrics
from app.services.rubric_specification import effective_weight, specification_hash
from app.services.trajectory_eval import RUBRIC_CP_PROTOCOL, compile_rounds
from scripts.evidence_routing import NATIVE_EVENT_LOG_REQUIREMENT, STATE_TRANSITION_EVENT_REQUIREMENT


SOURCE_SCHEMA = "rubric-decomposition/v1"
CANDIDATE_SCHEMA = "hardbench-v5-rubric-candidate/v1"
PROJECTION_SCHEMA = "hardbench-v5-blind-projection/v1"
EVIDENCE = {"state": "state", "event": "event", "geometry": "geometry", "image": "image",
            "video": "video", "audio": "audio", "code": "source", "hud": "image", "console": "event"}
EVIDENCE_REQUIREMENTS = {
    "hud": "Actual rendered HUD, not a source string or internal state value.",
    "console": "The host console_error_collection covering the actual tested actions.",
}
HISTORICAL_MODEL = re.compile(r"opus\s*\d|kimi\s*k?\d|本批\s*kimi|gpt[\s-]*\d(?:\.\d)?|would_fail|五模型", re.I)


def read_object(raw):
    value = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value


def blind(value, field):
    value = text(value, field)
    if HISTORICAL_MODEL.search(value):
        raise ValueError(f"{field}: model-specific history needs an explicit blind projection")
    return value


def candidate_input_hash(request, tracks):
    return specification_hash({"request": request, "parent_tracks": tracks})


def load_projections(path, source_ref):
    raw = path.read_bytes()
    document = read_object(raw)
    if (set(document) != {"schema", "tasks"} or document["schema"] != PROJECTION_SCHEMA
            or not isinstance(document["tasks"], dict)):
        raise ValueError(f"Expected a {PROJECTION_SCHEMA} sidecar")
    if source_ref["task"] not in document["tasks"]:
        return {}, None
    entry = document["tasks"][source_ref["task"]]
    if (not isinstance(entry, dict) or set(entry) != {"source_sha256", "replacements"}
            or entry["source_sha256"] != source_ref["sha256"]):
        raise ValueError("Projection sidecar does not match the source JSON SHA-256")
    replacements = entry["replacements"]
    if not isinstance(replacements, dict) or not replacements:
        raise ValueError("Projection sidecar requires atom field replacements")
    projections = {}
    for aid, fields in replacements.items():
        if not isinstance(fields, dict) or not fields or set(fields) - {"do", "tolerance"}:
            raise ValueError("Projection sidecar may only replace do or tolerance")
        for key, replacement in fields.items():
            projections[aid, key] = blind(replacement, f"{aid}.{key} projection")
    return projections, hashlib.sha256(raw).hexdigest()


# Some packs declare alternative channels in plain text.
ALTERNATIVE_EVIDENCE_MARKER = re.compile(r"either\s+(?:one|channel|source)\s+is\s+enough|"
                                         r"任一(?:通道|证据)即可",
                                         re.IGNORECASE)


def _evidence_requirement(kind):
    return EVIDENCE_REQUIREMENTS.get(kind) or f"Collect the declared {kind} evidence for this check."


def _with_event_proof(proof, branch):
    """A timed state or native log proof also covers the generic request for its channel."""
    generic = {"kind": proof["kind"], "requirement": _evidence_requirement(proof["kind"])}
    return [proof] + [entry for entry in branch if entry not in (proof, generic)]


def _declared_alternative_routes(source):
    """Validate the supplied alternative routes without splitting compound conditions."""
    declared = source.get("evidence_any_of")
    if declared is None:
        return []
    if not isinstance(declared, list) or not declared:
        raise ValueError(f"{source.get('atom_id')}: evidence_any_of must be a non-empty list of routes")
    routes = []
    for route in declared:
        if not isinstance(route, list) or not route:
            raise ValueError(f"{source.get('atom_id')}: each evidence_any_of route must be a non-empty list")
        entries = []
        for entry in route:
            kind = entry.get("kind") if isinstance(entry, dict) else entry
            if not isinstance(kind, str) or kind not in EVIDENCE:
                raise ValueError(f"{source.get('atom_id')}: unsupported evidence kind in "
                                 f"evidence_any_of: {kind!r}")
            entries.append({"kind": EVIDENCE[kind],
                            "requirement": (entry.get("requirement") if isinstance(entry, dict) else None)
                            or _evidence_requirement(kind)})
        routes.append(entries)
    return routes


def decode_round(row, request, projections):
    checkpoint = request["checkpoint"]
    audit, rubrics = [], []
    contexts = [*request["history"], request]
    for parent in [*row["parents"], *row["hidden_parents"]]:
        pid, original = parent["parent_id"], parent["parent_text"]
        rubric = {"criterion_id": pid, "original_text": original, "weight": parent["weight"],
                  "requirements": [], "atoms": [], "unresolved": []}
        for source in parent["atoms"]:
            aid = source["atom_id"]
            rewritten, fields = [], {}
            for key in ("text", "check", "when", "do", "expect", "tolerance"):
                value = source.get(key)
                if (aid, key) in projections:
                    if not isinstance(value, str) or not HISTORICAL_MODEL.search(value):
                        raise ValueError(f"{aid}.{key}: projection must target known model history")
                    value = projections.pop((aid, key))
                    rewritten.append(key)
                fields[key] = None if key == "tolerance" and value is None else blind(value, f"{aid}.{key}")
            kinds = source["evidence"]
            if not isinstance(kinds, list) or not kinds or any(k not in EVIDENCE for k in kinds):
                raise ValueError(f"{aid}: missing or unsupported v5 evidence kind")
            raw_quote = source.get("source_quote")
            quote = raw_quote if raw_quote and raw_quote in original else original
            record = {
                "atom_id": aid, "parent_id": pid, "declared_evidence": kinds,
                "rewritten_fields": rewritten,
                "quote_binding": "exact_parent" if quote == raw_quote else "declared_parent",
            }
            audit.append(record)
            notes = source.get("notes", "")
            limitation = None
            if "判负须附" in notes or notes.startswith("[code-method-parent-projection/"):
                limitation = "Conditional source proof for FAIL is not representable as a common evidence list."
            elif "proposed method:" in notes or "拟HOW修订" in notes:
                limitation = "Source-only method is explicitly proposed, not authorized."
            if limitation:
                record["status"] = "UNRESOLVED_EVIDENCE_POLICY"
                rubric["unresolved"].append({"source_quote": quote, "reason": f"{aid}: {limitation}"})
                continue
            if source["parent_id"] != pid:
                raise ValueError(f"{aid}: atom's parent link differs from its enclosing parent")
            evidence = {}
            has_hud = "hud" in kinds
            obs_channels = [k for k in ("state", "image", "geometry", "video")
                            if k in kinds and not (has_hud and k in {"image", "video"})]
            declared_routes = _declared_alternative_routes(source)
            prose_marker = bool(
                ALTERNATIVE_EVIDENCE_MARKER.search(str(source.get("notes") or ""))
                or ALTERNATIVE_EVIDENCE_MARKER.search(str(source.get("tolerance") or "")))
            # Structured routes replace only the observation channels they name.
            # Source, HUD, console and audio obligations stay mandatory.
            channel_routes = declared_routes
            if not declared_routes and prose_marker and len(obs_channels) >= 2:
                channel_routes = [[{"kind": k, "requirement": _evidence_requirement(k)}]
                                  for k in obs_channels]
            alternatives = {entry["kind"] for route in channel_routes for entry in route}
            for kind in kinds:
                if kind == "event":
                    continue  # Encoded as explicit alternative proofs below.
                if has_hud and kind == "image":
                    continue  # HUD already requires a rendered image.
                if len(obs_channels) >= 2 and kind in obs_channels and kind in alternatives:
                    continue
                evidence[EVIDENCE[kind]] = _evidence_requirement(kind)
            routes = channel_routes
            if "event" in kinds:
                proofs = [{"kind": "event", "requirement": NATIVE_EVENT_LOG_REQUIREMENT},
                          {"kind": "state", "requirement": STATE_TRANSITION_EVENT_REQUIREMENT}]
                routes = [_with_event_proof(proof, branch)
                          for proof in proofs for branch in (channel_routes or [[]])]
                if not channel_routes and not evidence:
                    evidence["state"] = "Actual runtime observations carrying the selected route's event evidence."
                record["event_evidence"] = "evidence_any_of: native_event_log | state_transition"
            if channel_routes:
                declared = [[e["kind"] for e in branch] for branch in channel_routes]
                emitted = [[e["kind"] for e in branch] for branch in routes]
                record["channel_alternatives"] = {
                    "declared": [branch[0] if len(branch) == 1 else branch for branch in declared],
                    "source": "author_routes" if declared_routes else "prose_marker",
                    "routes": [branch[0] if len(branch) == 1 else branch for branch in emitted],
                }
            modalities = {EVIDENCE[kind] for kind in kinds}
            dimension = ("AUDIO" if modalities == {"audio"} else
                         "VISUAL" if modalities <= {"image", "video"} else "LOGIC")
            refs = [{"kind": "rubric", "checkpoint": checkpoint, "criterion_id": pid,
                     "quote": quote, "purpose": "requirement", "supports": fields["check"]}]
            if raw_quote and raw_quote != quote and not HISTORICAL_MODEL.search(raw_quote):
                for excerpt in raw_quote.split("\n[…]\n"):
                    match = next((c for c in reversed(contexts)
                                  if excerpt.strip() and excerpt in c["task_prompt"]), None)
                    if match is not None:
                        refs.append({"kind": "task_prompt", "checkpoint": match["checkpoint"],
                                     "criterion_id": None, "quote": excerpt, "purpose": "definition",
                                     "supports": fields["check"]})
                if len(refs) > 1:
                    record["quote_binding"] = "declared_parent_and_verified_prompt"
            # Preserve source wording, including check/expect distinctions and matching windows.
            # Flat v5 has no structured role, timing classification, or separately scored cases.
            rubric["requirements"].append({"id": aid, "source_quote": quote, "observable": fields["check"]})
            rubric["atoms"].append({
                "id": aid, "requirement_id": aid, "dimension": dimension, "category": "MECHANICS",
                "template": {"property": fields["text"], "observable": fields["check"], "numeric_mode": None,
                             "temporal_mode": None, "throughout": False},
                "role": None, "role_reason": "No authored role in the v5 export.",
                "open_questions": ["Role not declared in the source export."],
                "source_refs": refs, "shared_execution_id": None,
                "contract": {"target": {"description": fields["text"], "identity_rule": fields["check"]},
                             "conditions": [fields["when"]], "input_or_trigger": fields["do"],
                             "expected": fields["expect"],
                             "evidence": [{"kind": k, "requirement": v} for k, v in evidence.items()],
                             **({"evidence_any_of": routes} if routes else {}),
                             "observation": {"start": fields["when"], "end": "After the declared check window.",
                                             "clock": None, "sampling": None},
                             "tolerance": {"value": None, "basis": fields["tolerance"] or "Not declared in the export."},
                             "cases": []},
            })
            record["status"] = "CANDIDATE"
        rubrics.append(rubric)
    return {"checkpoint": checkpoint, "rubrics": rubrics}, audit


def validate_candidate(document, request, criteria):
    tracks = {row["id"]: row["rubric_track"] for row in criteria}
    if (document.get("schema") != CANDIDATE_SCHEMA
            or document.get("input_sha256") != candidate_input_hash(request, tracks)):
        raise ValueError("HardBench v5 candidate differs from its bound prompt, history, or criteria")
    detailed = DetailedRubrics.model_validate(document["detailed_rubrics"])
    detailed.validate_against(FrozenRubricInput.model_validate(request))
    return detailed


def prepare_trajectory(pack_path, bindings_path, output_dir) -> Path:
    """Bind each checkpoint to the matching pack data and record its file hashes."""
    pack_path, bindings_path, output_dir = map(lambda p: Path(p).resolve(),
                                                        (pack_path, bindings_path, output_dir))
    raw = pack_path.read_bytes()
    bindings_raw = bindings_path.read_bytes()
    source, binding = read_object(raw), read_object(bindings_raw)
    if source.get("schema_version") != SOURCE_SCHEMA:
        raise ValueError(f"Expected {SOURCE_SCHEMA}")
    source_rounds, bound = source["rounds"], binding["rounds"]
    cps = list(range(1, len(source_rounds) + 1))
    if (not cps or [r["round"] for r in source_rounds] != cps
            or any(type(r["round"]) is not int for r in source_rounds)
            or any(type(r["checkpoint"]) is not int for r in bound)
            or sorted(r["checkpoint"] for r in bound) != cps):
        raise ValueError("Bind every source checkpoint exactly once; source rounds must be consecutive")
    bound = {r["checkpoint"]: r for r in bound}
    root = (bindings_path.parent / text(binding.get("root"), "root")).resolve()
    if output_dir.is_relative_to(root):
        raise ValueError("Write evaluation inputs outside the game root")
    isolated = binding.get("isolated_checkpoints", False)
    if type(isolated) is not bool:
        raise ValueError("isolated_checkpoints must be a JSON boolean")
    if isolated:
        root = folder_root(str(root))
    else:
        entries = set(scan_folder(str(root))["entries"])
    manifest = {"scoring_protocol": RUBRIC_CP_PROTOCOL, "scoring_mode": "scene_harness",
                "root": str(root), "title": text(source["title"], "title"), "final_checkpoint": len(cps),
                "rounds": []}
    if isolated:
        manifest["isolated_checkpoints"] = True
    for key in ("judge_harness", "progress_harness", "judge_timeout",
                "task_timeout", "record_video", "checkpoint_concurrency", "evaluation_scope",
                "final_checkpoint_only_submission", "evaluator_sha256",
                "evaluation_policy", "evaluation_policy_source"):
        if key in binding:
            manifest[key] = binding[key]
    if "judge_api" in binding:
        from app.services import terra_judge

        selected_harness = terra_judge.select(
            binding.get("judge_harness"),
            binding.get("progress_harness"),
        )
        identity = terra_judge.DirectJudge.configured(selected_harness).identity
        if binding["judge_api"] != identity:
            raise ValueError("Unexpected judge API binding")
        manifest["judge_api"] = identity
    source_ref = {"schema": SOURCE_SCHEMA, "task": text(source["task_key"], "task_key"),
                  "sha256": hashlib.sha256(raw).hexdigest()}
    projections, projection_sha256 = {}, None
    if "projection_file" in binding:
        projection_path = bindings_path.parent / text(binding["projection_file"], "projection_file")
        projections, projection_sha256 = load_projections(projection_path, source_ref)
    reports = []
    atom_ids = set()
    final_only_scope = binding.get("evaluation_scope") == "final_checkpoint"
    final_cp = len(cps)
    for cp, row in zip(cps, source_rounds):
        item = bound[cp]
        raw_entry = item.get("entry")
        if final_only_scope and cp < final_cp and raw_entry is None:
            # Trimmed final-round-only submission: prior checkpoints omit game files while
            # keeping full 1..N prompts/rubrics for final-round history compilation.
            entry = None
        else:
            entry = text(raw_entry, f"cp{cp} entry")
            scan_entry = entry
            if isolated:
                directory = f"cp{cp:02d}"
                prefix, _, scan_entry = entry.partition("/")
                cp_root = root / directory
                if prefix != directory or not scan_entry or cp_root.resolve() != cp_root:
                    raise ValueError(f"cp{cp}: entry must be inside its own {directory}/ directory")
                entries = set(scan_folder(str(cp_root))["entries"])
            if scan_entry not in entries:
                raise ValueError(f"cp{cp}: missing actual game entry: {entry}")
        prompt_file = (bindings_path.parent / text(item["prompt_file"], f"cp{cp} prompt_file")).resolve()
        prompt_raw = prompt_file.read_bytes()
        prompt = blind(prompt_raw.decode("utf-8-sig"), f"cp{cp} original prompt")
        criteria = []
        for key, track in (("parents", "public"), ("hidden_parents", "hidden")):
            for parent in row[key]:
                pid = blind(parent["parent_id"], "parent_id")
                original = blind(parent["parent_text"], f"{pid}.parent_text")
                weight = parent["weight"]
                if type(weight) not in {int, float}:
                    raise ValueError(f"{pid}: weight must be a JSON number")
                effective_weight(weight)
                criteria.append({"id": pid, "description": original, "weight": weight, "rubric_track": track})
                if not parent["atoms"] or parent.get("unresolved"):
                    raise ValueError(f"{pid}: empty atoms or source unresolved fields need explicit handling")
                for atom in parent["atoms"]:
                    aid = blind(atom["atom_id"], "atom_id")
                    if aid in atom_ids or atom["parent_id"] != pid:
                        raise ValueError(f"{aid}: duplicate atom or mismatched parent link")
                    atom_ids.add(aid)
        manifest["rounds"].append({"checkpoint": cp, "entry": entry, "prompt": prompt, "criteria": criteria})
        report = {"checkpoint": cp, "prompt": {"path": str(prompt_file),
                                                "sha256": hashlib.sha256(prompt_raw).hexdigest()}}
        if "rubric_file" in item:
            path = (bindings_path.parent / text(item["rubric_file"], "rubric_file")).resolve()
            report["rubric"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        reports.append(report)
    candidates = {}
    for item, compiled, row, report in zip(manifest["rounds"], compile_rounds(manifest), source_rounds, reports):
        request = FrozenRubricInput.model_validate(compiled["frozen_rubric_input"]).model_dump(mode="json")
        detailed, audit = decode_round(row, request, projections)
        tracks = {c["id"]: c["rubric_track"] for c in compiled["criteria"]}
        candidate = {"schema": CANDIDATE_SCHEMA, "source": source_ref,
                     "input_sha256": candidate_input_hash(request, tracks), "detailed_rubrics": detailed}
        validate_candidate(candidate, request, compiled["criteria"])
        name = f"cp{item['checkpoint']:02d}.candidate.json"
        candidates[name] = candidate
        item["rubric_candidate_file"] = name
        report.update(candidate=name, counts=dict(Counter(r["status"] for r in audit)), atoms=audit)
    if projections:
        raise ValueError("Projection sidecar targets unknown or inactive atoms")
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, candidate in candidates.items():
        atomic_write_json(output_dir / name, candidate, exclusive=True)
    audit_document = {
        "source": {**source_ref, "path": str(pack_path)},
        "bindings_sha256": hashlib.sha256(bindings_raw).hexdigest(), "rounds": reports,
        "semantic_review": "NOT_RUN", "evidence_capture": "NOT_RUN", "formal_ranking": False,
    }
    if projection_sha256 is not None:
        audit_document["projection_sha256"] = projection_sha256
    atomic_write_json(output_dir / "import-audit.json", audit_document, exclusive=True)
    path = output_dir / "trajectory.json"
    atomic_write_json(path, manifest, exclusive=True)
    return path
