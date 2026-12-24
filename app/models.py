import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class EvalTask(Base):
    __tablename__ = "eval_tasks"
    __table_args__ = (
        Index("ix_eval_tasks_suite_status_created", "suite_id", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    judge_model: Mapped[str] = mapped_column(String(100), nullable=False)
    judge_harness: Mapped[str] = mapped_column(String(100), default="qwencli+qwen3.7-plus")
    progress_harness: Mapped[str | None] = mapped_column(String(100), nullable=True)
    cli_timeout: Mapped[int | None] = mapped_column(Integer, nullable=True)
    judge_timeout: Mapped[int | None] = mapped_column(Integer, nullable=True)
    record_video: Mapped[bool] = mapped_column(Boolean, default=True, server_default="1", nullable=False)
    suite_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    prompt_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    display_title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="pending")
    criteria_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    rubric_specification_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)

    runs: Mapped[list["ModelRun"]] = relationship(back_populates="task", cascade="all, delete-orphan")


class ModelRun(Base):
    __tablename__ = "model_runs"
    __table_args__ = (
        Index("ix_model_runs_task_status", "task_id", "status"),
        Index("ix_model_runs_model_status", "model", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    task_id: Mapped[str] = mapped_column(String(36), ForeignKey("eval_tasks.id"), nullable=False)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    # pending | running | completed | failed | cancelled | unmeasurable
    # `unmeasurable` = the judge could not measure this run (auth, timeout, service error,
    # page never loaded). score stays NULL and the run is excluded from the leaderboard;
    # it is NOT a 0.0 the model earned. See app/services/scoring.py.
    status: Mapped[str] = mapped_column(String(30), default="pending")
    generated_html_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    generation_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Machine-readable cause when status == "unmeasurable" (auth / quota / timeout /
    # service / page_load / no_verdict / partial_verdict / binary_missing / cancelled).
    unmeasurable_reason: Mapped[str | None] = mapped_column(String(40), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    files_created: Mapped[list | None] = mapped_column(JSON, nullable=True)
    metrics_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    task: Mapped["EvalTask"] = relationship(back_populates="runs")
    judge_results: Mapped[list["JudgeResult"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class JudgeResult(Base):
    __tablename__ = "judge_results"
    # One row per criterion per run. Duplicate rows previously let a second scoring path
    # inflate denominators (pyramids_giza had 16 rows for 8 criteria).
    __table_args__ = (
        UniqueConstraint("run_id", "criterion_id", name="uq_judge_run_criterion"),
        Index("ix_judge_results_run_evidence", "run_id", "evidence_type"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(String(36), ForeignKey("model_runs.id"), nullable=False)
    criterion_id: Mapped[str] = mapped_column(String(50), nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    failure_category: Mapped[str | None] = mapped_column(String(30), nullable=True)
    # "agent_judgment" = a real verdict. "not_evaluated" = the judge never returned this
    # criterion; kept for traceability but excluded from the score denominator.
    evidence_type: Mapped[str] = mapped_column(String(30), default="log")
    evidence_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    evidence_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    judge_reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Provenance: which judge produced this verdict. NULL for rows written before the
    # judgever migration. judge_model is the model identifier the judge CLI ran with
    # (the harness preset's -m value, else the harness id); judge_prompt_hash is
    # sha1[:12] of the exact prompt text sent, so verdicts can be grouped by prompt version.
    judge_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    judge_prompt_hash: Mapped[str | None] = mapped_column(String(40), nullable=True)
    # Structured fusion evidence: deterministic_verdict, disputed, the LLM's original
    # opinion, telemetry mismatches, trimmed assertion results. NULL for rows written
    # before the fusion-persistence migration and for rows with no fusion data.
    # Audit/display only — never re-enters scoring.
    fusion_metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    run: Mapped["ModelRun"] = relationship(back_populates="judge_results")
