"""Split a supplied final checkpoint into one evaluation shard per parent criterion.

Each shard binds its selected criterion and evidence requirements to the game
entry and prompt, using a local checkpoint number of one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.frozen_rubric import FrozenRubricInput  # noqa: E402
from app.services.scene_harness import HARDBENCH_V5_XHIGH_JUDGE_HARNESS  # noqa: E402
from app.services.trajectory_eval import compile_rounds  # noqa: E402
from scripts.pack_reader import candidate_input_hash  # noqa: E402


def slug(criterion_id: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in criterion_id).strip("_")


def single_checkpoint(trajectory: dict, round_row: dict) -> tuple[dict, dict]:
    """Point the shard at the final checkpoint directory as one ordinary source root."""
    if not trajectory.get("isolated_checkpoints"):
        return trajectory, {**round_row, "checkpoint": 1}
    prefix, _, rest = round_row["entry"].partition("/")
    root = Path(trajectory["root"]) / prefix
    if not root.is_dir():
        raise SystemExit(f"missing final checkpoint directory: {root}")
    return ({**trajectory, "root": str(root), "isolated_checkpoints": False},
            {**round_row, "checkpoint": 1, "entry": rest})


def _resolvable_source(ref: dict, contexts: dict) -> str:
    context = contexts.get(ref["checkpoint"])
    if context is None:
        return ""
    if ref["kind"] == "task_prompt":
        return context.task_prompt
    return next((r.text for r in [*context.rubrics, *context.reference_rubrics]
                 if r.id == ref["criterion_id"]), "")


def prune_unresolvable_refs(atom: dict, contexts: dict) -> tuple[list[dict], list[dict]]:
    """Drop only definitions whose quote the projection can no longer locate.

    A final-only shard supplies one checkpoint, so a definition quoted from an earlier prompt has
    no input left to point at. A missing *requirement* quote means the projection is wrong, so that
    still raises instead of being silently pruned. Returns the kept refs and the dropped ones.
    """
    kept, dropped = [], []
    for ref in atom.get("source_refs", []):
        if ref["quote"] in _resolvable_source(ref, contexts):
            kept.append(ref)
        elif ref["purpose"] == "requirement":
            raise ValueError(f"{atom.get('id')}: requirement quote missing from the referenced input")
        else:
            dropped.append(ref)
    return kept, dropped


def narrow_candidate(candidate: dict, criterion_id: str, trajectory: dict) -> tuple[dict, list[dict]]:
    detailed = candidate["detailed_rubrics"]
    rubrics = [row for row in detailed["rubrics"] if row.get("criterion_id") == criterion_id]
    if len(rubrics) != 1:
        raise ValueError(f"{criterion_id}: expected one rubric row, found {len(rubrics)}")
    compiled = compile_rounds({**trajectory, "rounds": trajectory["rounds"]})[0]
    request_model = FrozenRubricInput.model_validate(compiled["frozen_rubric_input"])
    contexts = {h.checkpoint: h for h in [*request_model.history, request_model]}
    dropped: list[dict] = []
    rows = []
    for row in rubrics:
        atoms = []
        for atom in row.get("atoms", []):
            kept, lost = prune_unresolvable_refs(
                {**atom, "source_refs": [{**ref, "checkpoint": 1} for ref in atom.get("source_refs", [])]},
                contexts)
            dropped += [{**ref, "atom_id": atom.get("id")} for ref in lost]
            atoms.append({**atom, "source_refs": kept})
        rows.append({**row, "atoms": atoms})
    narrowed = {**candidate, "detailed_rubrics": {**detailed, "checkpoint": 1, "rubrics": rows}}
    request = request_model.model_dump(mode="json")
    tracks = {row["id"]: row.get("rubric_track") for row in compiled["criteria"]}
    return {**narrowed, "input_sha256": candidate_input_hash(request, tracks)}, dropped


def prepare(prepared: Path, output: Path, only: list[str] | None = None, round_index: int = -1,
            harness: str = HARDBENCH_V5_XHIGH_JUDGE_HARNESS) -> list[str]:
    trajectory = json.loads((prepared / "trajectory.json").read_text())
    if trajectory.get("evaluation_scope") not in (None, "final_checkpoint"):
        raise SystemExit("only final-checkpoint trajectories can be sharded")
    round_row = trajectory["rounds"][round_index]
    candidate_name = round_row.get("rubric_candidate_file")
    if (not isinstance(candidate_name, str) or not candidate_name
            or Path(candidate_name).name != candidate_name or candidate_name == "trajectory.json"):
        raise ValueError("Expected a local rubric_candidate_file in the prepared directory")
    candidate_path = prepared / candidate_name
    if not candidate_path.is_file() or candidate_path.is_symlink():
        raise ValueError("Missing or invalid frozen pack file")
    candidate = json.loads(candidate_path.read_text())

    ids = [row["id"] for row in round_row["criteria"]]
    if len({slug(value) for value in ids}) != len(ids):
        raise ValueError("Criterion IDs must produce distinct shard names")
    wanted = set(only or ids)
    if unknown := wanted - set(ids):
        raise ValueError(f"unknown criterion ids: {sorted(unknown)}")

    shard_trajectory, shard_round = single_checkpoint(trajectory, round_row)
    for role in ("judge_harness", "progress_harness"):
        shard_trajectory[role] = harness
    for stale in ("evaluator_sha256", "evaluation_code_hashes", "runner_sha256"):
        shard_trajectory.pop(stale, None)
    written = []
    for criterion in [row for row in round_row["criteria"] if row["id"] in wanted]:
        target = output / f"parent_shard_{slug(criterion['id'])}" / "prepared"
        target.mkdir(parents=True, exist_ok=True)
        (target / "trajectory.json").write_text(json.dumps(
            {**shard_trajectory, "evaluation_scope": "final_checkpoint", "final_checkpoint": 1,
             "record_video": False, "checkpoint_concurrency": 1,
             "rounds": [{**shard_round, "criteria": [criterion]}]},
            ensure_ascii=False, indent=2))
        shard_candidate, dropped = narrow_candidate(candidate, criterion["id"], json.loads(
            (target / "trajectory.json").read_text()))
        (target / candidate_name).write_text(json.dumps(shard_candidate, ensure_ascii=False, indent=2))
        if dropped:
            (target / "projection.json").write_text(json.dumps(
                {"schema": "hardbench-final-only-projection/v1",
                 "dropped_definition_refs": len(dropped), "dropped": dropped},
                ensure_ascii=False, indent=2))
        written.append(str(target.parent))
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path, help="prepared/ directory holding trajectory.json")
    parser.add_argument("--output", type=Path, required=True, help="shard root directory")
    parser.add_argument("--only", nargs="*", help="criterion ids to emit (default: every criterion)")
    parser.add_argument("--harness", default=HARDBENCH_V5_XHIGH_JUDGE_HARNESS,
                        help="judge and progress harness for every shard "
                             f"(default: {HARDBENCH_V5_XHIGH_JUDGE_HARNESS})")
    parser.add_argument("--round-index", type=int, default=-1,
                        help="position of the round to shard (default: the final round)")
    args = parser.parse_args()
    print(json.dumps({"shards": prepare(args.prepared, args.output, args.only, args.round_index,
                                        args.harness)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
