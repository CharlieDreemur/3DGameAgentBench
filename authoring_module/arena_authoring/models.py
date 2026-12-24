import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from arena_authoring.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class DraftTask(Base):
    __tablename__ = "draft_tasks"
    __table_args__ = (Index("ix_draft_tasks_status_updated", "validation_status", "updated_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    validation_status: Mapped[str] = mapped_column(String(30), nullable=False, default="incomplete")
    created_at: Mapped[datetime] = mapped_column(default=_now)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)

    rounds: Mapped[list["DraftRound"]] = relationship(
        back_populates="draft",
        cascade="all, delete-orphan",
        order_by="DraftRound.position",
    )
    edit_events: Mapped[list["DraftEditEvent"]] = relationship(
        back_populates="draft",
        cascade="all, delete-orphan",
        order_by="DraftEditEvent.created_at",
    )
    lane_sets: Mapped[list["AuthoringLaneSet"]] = relationship(
        back_populates="draft",
        cascade="all, delete-orphan",
        order_by="AuthoringLaneSet.created_at",
    )


class DraftRound(Base):
    __tablename__ = "draft_rounds"
    __table_args__ = (Index("ix_draft_rounds_draft_position", "draft_id", "position"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    draft_id: Mapped[str] = mapped_column(String(36), ForeignKey("draft_tasks.id"), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    turn_type: Mapped[str] = mapped_column(String(20), nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")

    draft: Mapped["DraftTask"] = relationship(back_populates="rounds")


class DraftEditEvent(Base):
    __tablename__ = "draft_edit_events"
    __table_args__ = (Index("ix_draft_events_draft_revision", "draft_id", "revision"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    draft_id: Mapped[str] = mapped_column(String(36), ForeignKey("draft_tasks.id"), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    detail_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(default=_now)

    draft: Mapped["DraftTask"] = relationship(back_populates="edit_events")


class AuthoringLaneSet(Base):
    __tablename__ = "authoring_lane_sets"
    __table_args__ = (UniqueConstraint("draft_id", "draft_revision", name="uq_lane_set_draft_revision"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    draft_id: Mapped[str] = mapped_column(String(36), ForeignKey("draft_tasks.id"), nullable=False)
    draft_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    frozen_snapshot_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    initialization_state: Mapped[str] = mapped_column(String(30), nullable=False, default="ready")
    created_at: Mapped[datetime] = mapped_column(default=_now)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)

    draft: Mapped["DraftTask"] = relationship(back_populates="lane_sets")
    lanes: Mapped[list["AuthoringLane"]] = relationship(
        back_populates="lane_set",
        cascade="all, delete-orphan",
        order_by="AuthoringLane.ordinal",
    )


class AuthoringLane(Base):
    __tablename__ = "authoring_lanes"
    __table_args__ = (
        UniqueConstraint("lane_set_id", "ordinal", name="uq_authoring_lane_ordinal"),
        UniqueConstraint("lane_set_id", "adapter_id", name="uq_authoring_lane_adapter"),
        UniqueConstraint("workspace_namespace", name="uq_authoring_lane_workspace_namespace"),
        UniqueConstraint("state_namespace", name="uq_authoring_lane_state_namespace"),
        UniqueConstraint("log_namespace", name="uq_authoring_lane_log_namespace"),
        UniqueConstraint("checkpoint_namespace", name="uq_authoring_lane_checkpoint_namespace"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    lane_set_id: Mapped[str] = mapped_column(String(36), ForeignKey("authoring_lane_sets.id"), nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(40), nullable=False)
    adapter_id: Mapped[str] = mapped_column(String(120), nullable=False)
    adapter_version: Mapped[str] = mapped_column(String(300), nullable=False)
    adapter_snapshot_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    generation_parameters_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    environment_policy_id: Mapped[str] = mapped_column(String(120), nullable=False)
    workspace_namespace: Mapped[str] = mapped_column(String(36), nullable=False)
    state_namespace: Mapped[str] = mapped_column(String(36), nullable=False)
    log_namespace: Mapped[str] = mapped_column(String(36), nullable=False)
    checkpoint_namespace: Mapped[str] = mapped_column(String(36), nullable=False)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)

    lane_set: Mapped["AuthoringLaneSet"] = relationship(back_populates="lanes")
    execution: Mapped["AuthoringLaneExecution | None"] = relationship(
        back_populates="lane", cascade="all, delete-orphan", uselist=False,
    )
    attempts: Mapped[list["AuthoringRoundAttempt"]] = relationship(
        back_populates="lane", cascade="all, delete-orphan", order_by="AuthoringRoundAttempt.created_at",
    )
    checkpoints: Mapped[list["AuthoringCheckpoint"]] = relationship(
        back_populates="lane", cascade="all, delete-orphan", order_by="AuthoringCheckpoint.round_position",
    )


class AuthoringLaneExecution(Base):
    __tablename__ = "authoring_lane_executions"
    __table_args__ = (UniqueConstraint("lane_id", name="uq_authoring_lane_execution_lane"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    lane_id: Mapped[str] = mapped_column(String(36), ForeignKey("authoring_lanes.id"), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="ready")
    next_round_position: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    active_attempt_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    blocking_reason_code: Mapped[str | None] = mapped_column(String(40), nullable=True)
    state_generation: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)

    lane: Mapped["AuthoringLane"] = relationship(back_populates="execution")


class AuthoringRoundAttempt(Base):
    __tablename__ = "authoring_round_attempts"
    __table_args__ = (
        UniqueConstraint("lane_id", "round_position", "attempt_ordinal", name="uq_authoring_attempt_ordinal"),
        Index("ix_authoring_attempt_lane_status", "lane_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    lane_id: Mapped[str] = mapped_column(String(36), ForeignKey("authoring_lanes.id"), nullable=False)
    round_position: Mapped[int] = mapped_column(Integer, nullable=False)
    attempt_ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="queued")
    predecessor_checkpoint_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    prompt_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    adapter_id: Mapped[str] = mapped_column(String(120), nullable=False)
    adapter_version: Mapped[str] = mapped_column(String(300), nullable=False)
    generation_parameters_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    environment_policy_id: Mapped[str] = mapped_column(String(120), nullable=False)
    owner_token: Mapped[str] = mapped_column(String(64), nullable=False)
    log_tail_json: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    log_line_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    log_byte_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    log_truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    terminal_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)

    lane: Mapped["AuthoringLane"] = relationship(back_populates="attempts")
    checkpoint: Mapped["AuthoringCheckpoint | None"] = relationship(back_populates="attempt", uselist=False)
    events: Mapped[list["AuthoringAttemptEvent"]] = relationship(
        back_populates="attempt", cascade="all, delete-orphan", order_by="AuthoringAttemptEvent.sequence",
    )


class AuthoringAttemptEvent(Base):
    __tablename__ = "authoring_attempt_events"
    __table_args__ = (
        UniqueConstraint("attempt_id", "sequence", name="uq_authoring_attempt_event_sequence"),
        Index("ix_authoring_attempt_events_attempt_sequence", "attempt_id", "sequence"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    attempt_id: Mapped[str] = mapped_column(String(36), ForeignKey("authoring_round_attempts.id"), nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False)
    from_status: Mapped[str | None] = mapped_column(String(30), nullable=True)
    to_status: Mapped[str | None] = mapped_column(String(30), nullable=True)
    reason_code: Mapped[str | None] = mapped_column(String(40), nullable=True)
    message: Mapped[str | None] = mapped_column(String(300), nullable=True)
    state_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    occurred_at: Mapped[datetime] = mapped_column(default=_now)

    attempt: Mapped["AuthoringRoundAttempt"] = relationship(back_populates="events")


class AuthoringCheckpoint(Base):
    __tablename__ = "authoring_checkpoints"
    __table_args__ = (
        UniqueConstraint("lane_id", "round_position", name="uq_authoring_checkpoint_round"),
        UniqueConstraint("attempt_id", name="uq_authoring_checkpoint_attempt"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    lane_id: Mapped[str] = mapped_column(String(36), ForeignKey("authoring_lanes.id"), nullable=False)
    round_position: Mapped[int] = mapped_column(Integer, nullable=False)
    attempt_id: Mapped[str] = mapped_column(String(36), ForeignKey("authoring_round_attempts.id"), nullable=False)
    predecessor_checkpoint_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    prompt_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    entry_path: Mapped[str] = mapped_column(String(300), nullable=False)
    file_count: Mapped[int] = mapped_column(Integer, nullable=False)
    publish_state: Mapped[str] = mapped_column(String(30), nullable=False, default="published")
    published_at: Mapped[datetime] = mapped_column(default=_now)

    lane: Mapped["AuthoringLane"] = relationship(back_populates="checkpoints")
    attempt: Mapped["AuthoringRoundAttempt"] = relationship(back_populates="checkpoint")


class AuthoringBatchSource(Base):
    """One immutable snapshot of a game folder admitted by the batch scanner."""

    __tablename__ = "authoring_batch_sources"
    __table_args__ = (
        UniqueConstraint(
            "collection_key", "game_key", "source_fingerprint",
            name="uq_authoring_batch_source_version",
        ),
        Index("ix_authoring_batch_sources_game", "collection_key", "game_key", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    collection_key: Mapped[str] = mapped_column(String(64), nullable=False)
    source_root: Mapped[str] = mapped_column(Text, nullable=False)
    game_key: Mapped[str] = mapped_column(String(300), nullable=False)
    source_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    bundle_path: Mapped[str] = mapped_column(Text, nullable=False)
    draft_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    draft_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)


class AuthoringBatch(Base):
    """Durable user intent for importing games and running selected Harnesses."""

    __tablename__ = "authoring_batches"
    __table_args__ = (Index("ix_authoring_batches_status_updated", "status", "updated_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    source_root: Mapped[str] = mapped_column(Text, nullable=False)
    collection_key: Mapped[str] = mapped_column(String(64), nullable=False)
    parser_adapter_id: Mapped[str] = mapped_column(String(200), nullable=False)
    target_adapter_ids_json: Mapped[list] = mapped_column(JSON, nullable=False)
    concurrency: Mapped[int] = mapped_column(Integer, nullable=False, default=8)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="queued")
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)


class AuthoringBatchTarget(Base):
    """One independently resumable game x Harness cell in a batch matrix."""

    __tablename__ = "authoring_batch_targets"
    __table_args__ = (
        UniqueConstraint("batch_id", "game_key", "adapter_id", name="uq_authoring_batch_target"),
        Index("ix_authoring_batch_targets_batch_status", "batch_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    batch_id: Mapped[str] = mapped_column(String(36), nullable=False)
    source_id: Mapped[str] = mapped_column(String(36), nullable=False)
    game_key: Mapped[str] = mapped_column(String(300), nullable=False)
    source_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    adapter_id: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="queued")
    draft_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    lane_set_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    lane_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    current_round: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_rounds: Mapped[int] = mapped_column(Integer, nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)
