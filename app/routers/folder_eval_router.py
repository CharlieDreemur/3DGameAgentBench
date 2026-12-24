import asyncio
import hashlib
import json
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import HARNESS_PRESETS, settings
from app.database import get_db
from app.models import EvalTask, ModelRun
from app.routers.eval_router import _rejudge_in_background, _task_to_response
from app.schemas import CriterionSchema, EvalTaskResponse
from app.services.folder_eval import MAX_BYTES, folder_root, scan_folder, snapshot, web_files
from app.services.orchestrator import LEGACY_OPT_IN
from app.services.atomic_plugin import AtomicCaseStartPolicy, validate_case_policies
from app.services import terra_judge
from app.services.deepseek_judge import external_api_harness
from app.services.judge_provenance import object_sha256
from app.services.rubric_specification import validate_rubric_specification
from app.services.scene_harness import CODEX_XHIGH_SUFFIX, HARDBENCH_V5_XHIGH_JUDGE_HARNESS, scene_codex_model
from app.services.trajectory_evaluator import (
    EVALUATOR_MISMATCH, EvaluatorMismatch, LOADED_EVALUATOR_SHA256, require_loaded_evaluator, require_pinned_judge,
)
from app.services import evaluation_policy

router = APIRouter(prefix="/api/folder-eval", tags=["folder-eval"])


class ScanRequest(BaseModel):
    root: str


class ImportedCriterion(CriterionSchema):
    model_config = ConfigDict(extra="allow")
    weight: float = Field(default=1, gt=0, allow_inf_nan=False)

    @field_validator("id", "description")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Criterion ID and description must not be empty")
        return value.strip()


class CheckpointBinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    attempt_id: str
    case_policies: list[AtomicCaseStartPolicy] | None = None

    @field_validator("job_id", "attempt_id")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Checkpoint binding job and attempt IDs must not be empty")
        return value.strip()


class ReadonlyBaseline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: str
    entry: str = "index.html"

    @field_validator("root", "entry")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Readonly baseline root and entry must not be empty")
        return value.strip()


class FolderEvalRequest(ScanRequest):
    model_config = ConfigDict(extra="forbid")

    entries: list[str] = Field(min_length=1, max_length=32)
    criteria: list[ImportedCriterion] = Field(min_length=1, max_length=200)
    prompt: str = "Evaluate the selected existing game artifacts against the supplied criteria."
    judge_model: str = "qwen3.7-plus"
    judge_harness: str = "qwencli+qwen3.7-plus"
    judge_api_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    evaluator_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    progress_harness: str | None = None
    judge_timeout: int = Field(default=3600, ge=60, le=7200)
    record_video: bool = True
    scene_harness: bool = False
    scoring_mode: str | None = None
    checkpoint_bindings: dict[str, CheckpointBinding] = Field(default_factory=dict)
    readonly_baselines: dict[str, ReadonlyBaseline] = Field(default_factory=dict)
    checkpoint: int = Field(default=1, ge=1)
    rubric_specification: dict | None = None
    display_title: str | None = Field(default=None, max_length=300)
    # Complete evaluation-method policy bound by the runner into its run ID.
    evaluation_policy: dict | None = None


@router.post("/scan")
async def scan(req: ScanRequest):
    try:
        return await asyncio.to_thread(scan_folder, req.root)
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error


@router.get("/judge-api")
async def judge_api(harness: str = terra_judge.HARNESS):
    try:
        return terra_judge.DirectJudge.configured(harness).identity
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@router.get("/evaluator")
async def evaluator_identity():
    return {"evaluator_sha256": await _require_evaluator(LOADED_EVALUATOR_SHA256)}


async def _require_evaluator(expected):
    try:
        require_pinned_judge()
        return await asyncio.to_thread(require_loaded_evaluator, expected)
    except EvaluatorMismatch as error:
        raise HTTPException(409, {"code": EVALUATOR_MISMATCH, "message": str(error)}) from error


@router.post("/bound", response_model=EvalTaskResponse)
async def create_bound(req: FolderEvalRequest, bg: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    if req.evaluator_sha256 is None:
        raise HTTPException(400, "A frozen evaluator fingerprint is required")
    return await create(req, bg, db)


@router.post("", response_model=EvalTaskResponse)
async def create(req: FolderEvalRequest, bg: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    bound = req.evaluator_sha256 is not None
    if bound:
        if req.rubric_specification is None or req.scoring_mode != "scene_harness":
            raise HTTPException(400, "An evaluator fingerprint requires a frozen scene specification")
        await _require_evaluator(req.evaluator_sha256)
    if req.scoring_mode is not None:
        if req.scoring_mode in {"checkpoint_judge", "legacy"}:
            raise HTTPException(
                410,
                f"{req.scoring_mode} 已移除；"
                "所有新评测请使用 scoring_mode=scene_harness。",
            )
        if req.scoring_mode != "scene_harness":
            raise HTTPException(400, "Unknown scoring mode")
        if "scene_harness" in req.model_fields_set and not req.scene_harness:
            raise HTTPException(400, "scoring_mode conflicts with scene_harness")
        req.scene_harness = True
    if req.scoring_mode is None and not req.scene_harness:
        raise HTTPException(400, LEGACY_OPT_IN)
    scoring_mode = req.scoring_mode or "scene_harness"
    if req.checkpoint_bindings and scoring_mode != "scene_harness":
        raise HTTPException(400, "checkpoint_bindings 仅用于带冻结原子规格的 scene_harness")
    if req.readonly_baselines and scoring_mode != "scene_harness":
        raise HTTPException(400, "readonly_baselines 仅用于 scene_harness")
    if unknown := set(req.checkpoint_bindings) - set(req.entries):
        raise HTTPException(400, f"Checkpoint bindings contain unselected entries: {sorted(unknown)}")
    specification = None
    if req.scene_harness:
        if "judge_harness" not in req.model_fields_set:
            req.judge_harness = HARDBENCH_V5_XHIGH_JUDGE_HARNESS if bound else "codex+gpt-6-astra"
        if "progress_harness" not in req.model_fields_set:
            req.progress_harness = (req.judge_harness if bound or req.judge_harness in terra_judge.HARNESSES
                                    else req.judge_harness.removesuffix(CODEX_XHIGH_SUFFIX))
        if "judge_model" not in req.model_fields_set:
            req.judge_model = req.judge_harness
    if req.rubric_specification is not None:
        if not req.scene_harness:
            raise HTTPException(400, "Frozen rubric specifications require scene_harness=true")
        try:
            specification = validate_rubric_specification(
                req.rubric_specification, [c.model_dump() for c in req.criteria], prompt=req.prompt)
        except (ValueError, TypeError) as error:
            raise HTTPException(400, str(error)) from error
    if req.checkpoint_bindings:
        if specification is None:
            raise HTTPException(400, "Atomic plugin bindings require a frozen rubric specification")
        for binding in req.checkpoint_bindings.values():
            if binding.case_policies is None:
                raise HTTPException(400, "Atomic plugin bindings require explicit policies for every case")
            try:
                validate_case_policies(specification, binding.case_policies)
            except (ValueError, TypeError) as error:
                raise HTTPException(400, str(error)) from error
    try:
        direct = terra_judge.select(req.judge_harness, req.progress_harness)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    if direct:
        if not req.scene_harness or specification is None:
            raise HTTPException(400, "Direct judge API requires a frozen scene specification")
        if req.judge_api_sha256 != object_sha256(await judge_api(direct)):
            raise HTTPException(400, "Direct judge API settings do not match the submitted fingerprint")
    elif req.judge_api_sha256 is not None:
        raise HTTPException(400, "Unexpected judge API fingerprint")
    # The scene path accepts the same vetted direct-API judges the runner's own preflight does.
    # Without this, a MiniMax/GLM/Kimi lane passed the runner and then answered
    # 400 "Unknown judge harness" at submission -- the fourth separate allow-list in the chain.
    # HARNESSES (not == HARNESS) so every pinned direct profile is accepted, not only Terra.
    scene_judge = (req.judge_harness in terra_judge.HARNESSES
                   or external_api_harness(req.judge_harness)
                   or scene_codex_model(req.judge_harness, allow_xhigh=True))
    if req.judge_harness not in HARNESS_PRESETS and not (req.scene_harness and scene_judge):
        raise HTTPException(400, "Unknown judge harness")
    if req.scene_harness and not scene_judge:
        raise HTTPException(400, "自动场景准备需要选择 Codex judge、直连 Terra/Kimi @xhigh 或已校验的外部 API judge。")
    if req.progress_harness is not None:
        if scoring_mode != "scene_harness":
            raise HTTPException(400, "进度控制模型仅用于 scene_harness 自动场景准备。")
        progress_model = (req.progress_harness in terra_judge.HARNESSES
                          or external_api_harness(req.progress_harness)
                          or scene_codex_model(req.progress_harness, allow_xhigh=True))
        if not progress_model and req.progress_harness not in HARNESS_PRESETS:
            raise HTTPException(400, "Unknown progress harness")
        if not progress_model:
            raise HTTPException(400, "进度控制需要选择 Codex harness、直连 Terra/Kimi @xhigh 或已校验的外部 API judge。")
    if len({c.id for c in req.criteria}) != len(req.criteria):
        raise HTTPException(400, "评分标准 ID 不能重复。")
    policy = None
    if req.evaluation_policy is not None:
        if specification is None:
            raise HTTPException(400, "An evaluation policy requires a frozen scene specification")
        try:
            policy = evaluation_policy.validate_policy(req.evaluation_policy)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    baseline_snapshots = []
    try:
        root = folder_root(req.root)
        sandbox = settings.sandbox_dir.resolve()
        if sandbox.is_relative_to(root) or root.is_relative_to(sandbox):
            raise ValueError("请选择 sandbox 之外的原始游戏目录。")
        scan_result = await asyncio.to_thread(scan_folder, str(root))
        entries = list(dict.fromkeys(req.entries))
        if not set(entries).issubset(scan_result["entries"]):
            raise ValueError("所选入口无效或已变更，请重新扫描。")
        files = await asyncio.to_thread(web_files, root)
        baseline_bytes = 0
        for label, base in sorted(req.readonly_baselines.items()):
            if not re.fullmatch(r"cp\d{2,3}", label):
                raise ValueError(f"无效前轮基线标签：{label}")
            b_root = folder_root(base.root)
            if sandbox.is_relative_to(b_root) or b_root.is_relative_to(sandbox) or b_root == root:
                raise ValueError("请选择当前产物与 sandbox 之外的前轮基线目录。")
            b_scan = await asyncio.to_thread(scan_folder, str(b_root))
            if base.entry not in b_scan["entries"]:
                raise ValueError(f"前轮基线入口无效：{label}/{base.entry}")
            b_files = await asyncio.to_thread(web_files, b_root)
            baseline_bytes += sum(p.stat().st_size for p in b_files)
            baseline_snapshots.append((label, b_root, base.entry, b_files))
        if (sum(p.stat().st_size for p in files) + baseline_bytes) * len(entries) > MAX_BYTES:
            raise ValueError("本次快照总量超过 2 GiB，请缩小目录或减少所选产物。")
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error

    import uuid as _uuid

    task_id = str(_uuid.uuid4())
    task_dir = sandbox / task_id
    baseline_meta = ({
        label: {
            "entry": b_entry,
            "sha256": object_sha256({
                p.relative_to(b_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in b_files
            }),
        }
        for label, b_root, b_entry, b_files in baseline_snapshots
    } if baseline_snapshots else None)
    # Perform all disk snapshotting BEFORE opening the SQLite write transaction so
    # concurrent shard submissions never contend on the single SQLite writer lock during I/O.
    staged_runs: list[tuple[str, str, Path]] = []
    rel_files = [p.relative_to(root).as_posix() for p in files]
    try:
        for entry in entries:
            run_id = str(_uuid.uuid4())
            destination = task_dir / run_id
            await asyncio.to_thread(snapshot, root, files, destination)
            if baseline_snapshots:
                baseline_dir = destination / ".readonly_baseline"
                for label, b_root, _, b_files in baseline_snapshots:
                    await asyncio.to_thread(snapshot, b_root, b_files, baseline_dir / label)
                manifest = {"schema": "arena-readonly-baseline/v1",
                            "baselines": {label: {"entry": b_entry}
                                          for label, _, b_entry, _ in baseline_snapshots}}
                (baseline_dir / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            staged_runs.append((entry, run_id, destination))

        task = EvalTask(id=task_id, prompt=req.prompt, display_title=req.display_title or f"Folder Eval: {root.name}",
                        judge_model=req.judge_model, judge_harness=req.judge_harness,
                        progress_harness=req.progress_harness,
                        judge_timeout=req.judge_timeout,
                        record_video=req.record_video,
                        rubric_specification_json=specification,
                        criteria_json=[c.model_dump() for c in req.criteria])
        db.add(task)
        for entry, run_id, destination in staged_runs:
            binding = req.checkpoint_bindings.get(entry)
            run = ModelRun(id=run_id, task_id=task.id, model=f"imported:{entry}", display_name=entry,
                           status="completed", metrics_json={
                               "imported": True, "source_root": str(root), "scene_harness": req.scene_harness,
                               "scoring_mode": scoring_mode,
                               **({"judge_api_sha256": req.judge_api_sha256} if direct else {}),
                               **({"evaluator_sha256": req.evaluator_sha256} if bound else {}),
                               **({"evaluation_policy": policy} if policy is not None else {}),
                               **({"readonly_baselines": baseline_meta} if baseline_meta is not None else {}),
                               "checkpoint_binding": (binding.model_dump(
                                   exclude={"case_policies"} if binding.case_policies is None else set())
                                   if binding else None),
                           },
                           generated_html_path=str(destination / entry),
                           files_created=rel_files)
            db.add(run)
        await db.commit()
    except Exception:
        await db.rollback()
        # Only our newly allocated UUID directory; the source is never touched.
        if task_dir.is_relative_to(sandbox) and task_dir.exists():
            await asyncio.to_thread(shutil.rmtree, task_dir)
        raise
    await db.refresh(task)
    bg.add_task(_rejudge_in_background, task.id)
    return await _task_to_response(task, db)
