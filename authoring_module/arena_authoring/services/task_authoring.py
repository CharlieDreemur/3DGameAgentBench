import logging
from datetime import datetime, timezone

from sqlalchemy import select, update
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from arena_authoring.models import (
    AuthoringLane,
    AuthoringLaneSet,
    AuthoringRoundAttempt,
    DraftEditEvent,
    DraftRound,
    DraftTask,
)
from arena_authoring.schemas import DraftDocumentPayload, DraftSnapshotPayload


log = logging.getLogger(__name__)

DEFAULT_DRAFT_TITLE = "未命名任务"
VALID_TURN_TYPES = {"build", "add", "modify", "remove"}


class DraftConflict(Exception):
    def __init__(self, submitted_revision: int, current_revision: int):
        self.submitted_revision = submitted_revision
        self.current_revision = current_revision
        super().__init__("stale draft revision")


class DraftDeletionBlocked(Exception):
    """A draft deletion would remove active authoring provenance."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


async def _load_draft(db: AsyncSession, draft_id: str) -> DraftTask | None:
    result = await db.execute(
        select(DraftTask)
        .where(DraftTask.id == draft_id)
        .options(selectinload(DraftTask.rounds))
    )
    return result.unique().scalar_one_or_none()


def _issue_location(round_item, round_position: int, field: str = "") -> dict:
    location = f"第 {round_position} 轮"
    return {
        "round_id": round_item.id,
        "round_position": round_position,
        "field": field,
        "location": location,
    }


def validate_draft_snapshot(payload: DraftDocumentPayload) -> list[dict]:
    """Return stable advisory issues without mutating the submitted document."""
    issues: list[dict] = []
    if not 1 <= len(payload.rounds) <= 12:
        issues.append({
            "code": "round_count", "message": "轮次数量需在 1 至 12 之间", "location": "草稿",
            "field": "rounds", "locations": [],
        })

    for round_position, round_item in enumerate(payload.rounds, start=1):
        round_location = _issue_location(round_item, round_position, field="turn_type")
        if round_item.turn_type not in VALID_TURN_TYPES:
            issues.append({**round_location, "code": "turn_type", "message": "轮次类型无效", "locations": [round_location]})
        if not round_item.prompt.strip():
            prompt_location = _issue_location(round_item, round_position, field="prompt")
            issues.append({**prompt_location, "code": "missing_prompt", "message": "本轮用户需求为空", "locations": [prompt_location]})
    field_order = {"rounds": 0, "turn_type": 1, "prompt": 2}
    ordered = sorted(
        issues,
        key=lambda issue: (
            issue.get("round_position") or 0,
            field_order.get(issue["field"], 99),
            issue["code"],
        ),
    )
    for issue in ordered:
        issue["severity"] = "error"
    return ordered


def blocking_issues(issues: list[dict]) -> list[dict]:
    """Warnings are advisory; anything without an explicit warning severity blocks."""
    return [issue for issue in issues if issue.get("severity") != "warning"]


def _issues_from_draft(draft: DraftTask) -> list[dict]:
    return validate_draft_snapshot(
        DraftDocumentPayload.model_validate({
            "title": draft.title,
            "rounds": [
                {
                    "id": round_item.id,
                    "turn_type": round_item.turn_type,
                    "prompt": round_item.prompt,
                }
                for round_item in sorted(draft.rounds, key=lambda item: (item.position, item.id))
            ],
        })
    )


def _snapshot(draft: DraftTask) -> dict:
    ordered_rounds = sorted(draft.rounds, key=lambda item: (item.position, item.id))
    issues = _issues_from_draft(draft)
    return {
        "id": draft.id,
        "title": draft.title,
        "revision": draft.revision,
        "validation_status": draft.validation_status,
        "round_count": len(ordered_rounds),
        "created_at": draft.created_at,
        "updated_at": draft.updated_at,
        "rounds": [
            {
                "id": round_item.id,
                "turn_type": round_item.turn_type,
                "prompt": round_item.prompt,
            }
            for round_item in ordered_rounds
        ],
        "issues": issues,
    }


def _history_snapshot(draft: DraftTask) -> dict:
    """Capture only the aggregate values needed to classify a save factually."""
    rounds = []
    for round_position, round_item in enumerate(
        sorted(draft.rounds, key=lambda item: (item.position, item.id)),
        start=1,
    ):
        rounds.append({
            "id": round_item.id,
            "position": round_position,
            "turn_type": round_item.turn_type,
            "prompt": round_item.prompt,
        })
    return {"title": draft.title, "rounds": rounds}


def _classify_snapshot_edit(before: dict, after: dict) -> tuple[str, dict]:
    """Return fixed, durable history facts without retaining authored text."""
    facts: list[dict] = []
    labels: list[str] = []

    def add(fact: dict, label: str) -> None:
        facts.append(fact)
        labels.append(label)

    if before["title"] != after["title"]:
        add({"entity": "task", "changed_fields": ["title"]}, "重命名任务")

    before_rounds = {round_item["id"]: round_item for round_item in before["rounds"]}
    after_rounds = {round_item["id"]: round_item for round_item in after["rounds"]}
    for round_item in before["rounds"]:
        if round_item["id"] not in after_rounds:
            add(
                {"entity": "round", "id": round_item["id"], "before_position": round_item["position"]},
                f"删除第 {round_item['position']} 轮",
            )
    for round_item in after["rounds"]:
        previous = before_rounds.get(round_item["id"])
        if previous is None:
            add(
                {"entity": "round", "id": round_item["id"], "after_position": round_item["position"]},
                f"新增第 {round_item['position']} 轮",
            )
            continue
        if previous["position"] != round_item["position"]:
            add(
                {
                    "entity": "round", "id": round_item["id"],
                    "before_position": previous["position"], "after_position": round_item["position"],
                },
                f"移动第 {previous['position']} 轮至第 {round_item['position']} 轮",
            )
        changed_fields = sorted(
            field for field in ("turn_type", "prompt") if previous[field] != round_item[field]
        )
        if changed_fields:
            add(
                {
                    "entity": "round", "id": round_item["id"],
                    "before_position": previous["position"], "after_position": round_item["position"],
                    "changed_fields": changed_fields,
                },
                f"修改第 {round_item['position']} 轮",
            )

    if not facts:
        return "保存草稿", {"changes": []}
    action = labels[0] if len(labels) == 1 else f"{labels[0]}等 {len(labels)} 项更改"
    return action, {"changes": facts}


async def create_draft(db: AsyncSession) -> dict:
    async with db.begin():
        draft = DraftTask(title=DEFAULT_DRAFT_TITLE, revision=1, validation_status="incomplete")
        db.add(draft)
        await db.flush()
        db.add(DraftRound(draft=draft, position=0, turn_type="build", prompt=""))
        db.add(DraftEditEvent(draft_id=draft.id, revision=1, action="创建草稿", detail_json={}))
        await db.flush()
    created = await _load_draft(db, draft.id)
    return _snapshot(created)


async def list_drafts(db: AsyncSession) -> list[dict]:
    result = await db.execute(
        select(DraftTask)
        .options(selectinload(DraftTask.rounds))
        .order_by(DraftTask.updated_at.desc(), DraftTask.id)
    )
    return [
        {
            "id": draft.id,
            "title": draft.title,
            "revision": draft.revision,
            "validation_status": draft.validation_status,
            "round_count": len(draft.rounds),
            "created_at": draft.created_at,
            "updated_at": draft.updated_at,
        }
        for draft in result.scalars()
    ]


async def get_draft_snapshot(db: AsyncSession, draft_id: str) -> dict | None:
    draft = await _load_draft(db, draft_id)
    return _snapshot(draft) if draft else None


async def save_draft_snapshot(
    db: AsyncSession,
    draft_id: str,
    payload: DraftSnapshotPayload,
) -> dict | None:
    async with db.begin():
        claim = await db.execute(
            update(DraftTask)
            .where(DraftTask.id == draft_id, DraftTask.revision == payload.base_revision)
            .values(
                revision=DraftTask.revision + 1,
                updated_at=datetime.now(timezone.utc),
            )
        )
        if claim.rowcount == 0:
            current_revision = await db.scalar(
                select(DraftTask.revision).where(DraftTask.id == draft_id)
            )
            if current_revision is None:
                return None
            raise DraftConflict(payload.base_revision, current_revision)
        draft = await _load_draft(db, draft_id)
        if draft is None:  # The conditional claim guards this, but keeps the type boundary explicit.
            return None
        before_snapshot = _history_snapshot(draft)
        existing_rounds = {round_item.id: round_item for round_item in draft.rounds}
        draft.title = payload.title
        next_rounds: list[DraftRound] = []
        for position, round_payload in enumerate(payload.rounds):
            round_item = existing_rounds.pop(round_payload.id, None) if round_payload.id else None
            if round_payload.id and round_item is None:
                raise ValueError("round does not belong to this draft")
            if round_item is None:
                round_item = DraftRound(draft_id=draft.id, position=position, turn_type=round_payload.turn_type, prompt=round_payload.prompt)
            else:
                round_item.position = position
                round_item.turn_type = round_payload.turn_type
                round_item.prompt = round_payload.prompt
            next_rounds.append(round_item)
        for round_item in existing_rounds.values():
            await db.delete(round_item)
        draft.rounds = next_rounds
        await db.flush()
        after_snapshot = _history_snapshot(draft)
        issues = _issues_from_draft(draft)
        draft.validation_status = "ready" if not blocking_issues(issues) else "incomplete"
        action, detail_json = _classify_snapshot_edit(before_snapshot, after_snapshot)
        db.add(DraftEditEvent(draft_id=draft.id, revision=draft.revision, action=action, detail_json=detail_json))
        await db.flush()
    saved = await _load_draft(db, draft_id)
    return _snapshot(saved)


async def duplicate_draft(
    db: AsyncSession,
    draft_id: str,
    base_revision: int,
) -> dict | None:
    async with db.begin():
        claim = await db.execute(
            update(DraftTask)
            .where(DraftTask.id == draft_id, DraftTask.revision == base_revision)
            .values(updated_at=DraftTask.updated_at)
        )
        if claim.rowcount == 0:
            current_revision = await db.scalar(
                select(DraftTask.revision).where(DraftTask.id == draft_id)
            )
            if current_revision is None:
                return None
            raise DraftConflict(base_revision, current_revision)
        source = await _load_draft(db, draft_id)
        if source is None:
            return None
        duplicate = DraftTask(
            title=f"{source.title} \u526f\u672c",
            revision=1,
            validation_status=source.validation_status,
        )
        db.add(duplicate)
        await db.flush()
        for position, source_round in enumerate(sorted(source.rounds, key=lambda item: (item.position, item.id))):
            copied_round = DraftRound(
                draft_id=duplicate.id,
                position=position,
                turn_type=source_round.turn_type,
                prompt=source_round.prompt,
            )
            db.add(copied_round)
            await db.flush()
        db.add(
            DraftEditEvent(
                draft_id=duplicate.id,
                revision=1,
                action="\u521b\u5efa\u8349\u7a3f\u526f\u672c",
                detail_json={"source_draft_id": source.id},
            )
        )
        await db.flush()
    copied = await _load_draft(db, duplicate.id)
    return _snapshot(copied)


async def delete_draft(
    db: AsyncSession,
    draft_id: str,
    base_revision: int,
) -> bool | None:
    lane_sets: list[AuthoringLaneSet] = []
    async with db.begin():
        claim = await db.execute(
            update(DraftTask)
            .where(DraftTask.id == draft_id, DraftTask.revision == base_revision)
            .values(revision=DraftTask.revision + 1, updated_at=datetime.now(timezone.utc))
        )
        if claim.rowcount == 0:
            current_revision = await db.scalar(
                select(DraftTask.revision).where(DraftTask.id == draft_id)
            )
            if current_revision is None:
                return None
            raise DraftConflict(base_revision, current_revision)
        draft = await _load_draft(db, draft_id)
        if draft is None:
            return None
        active_attempt = await db.scalar(
            select(AuthoringRoundAttempt.id)
            .join(AuthoringLane, AuthoringLane.id == AuthoringRoundAttempt.lane_id)
            .join(AuthoringLaneSet, AuthoringLaneSet.id == AuthoringLane.lane_set_id)
            .where(
                AuthoringLaneSet.draft_id == draft_id,
                AuthoringRoundAttempt.status.in_(("starting", "running", "publishing", "cancelling")),
            )
        )
        if active_attempt is not None:
            raise DraftDeletionBlocked("draft_execution_active")
        result = await db.execute(
            select(AuthoringLaneSet)
            .where(AuthoringLaneSet.draft_id == draft_id)
            .options(selectinload(AuthoringLaneSet.lanes))
        )
        lane_sets = list(result.unique().scalars())
        db.add(
            DraftEditEvent(
                draft_id=draft.id,
                revision=draft.revision,
                action="\u5220\u9664\u8349\u7a3f",
                detail_json={},
            )
        )
        for lane_set in lane_sets:
            await db.delete(lane_set)
        await db.delete(draft)
        await db.flush()
    if lane_sets:
        from arena_authoring.services import authoring_lanes

        for lane_set in lane_sets:
            if not authoring_lanes.delete_owned_lane_root(lane_set):
                log.warning("preserved unverified authoring lane root for deleted draft %s", draft_id)
    return True


async def get_draft_history(db: AsyncSession, draft_id: str, limit: int = 50, offset: int = 0) -> dict | None:
    draft = await _load_draft(db, draft_id)
    if draft is None:
        return None
    result = await db.execute(
        select(DraftEditEvent)
        .where(DraftEditEvent.draft_id == draft_id)
        .order_by(DraftEditEvent.created_at, DraftEditEvent.id)
        .offset(offset)
        .limit(limit + 1)
    )
    events = list(result.scalars())
    return {
        "items": [
        {
            "id": event.id,
            "revision": event.revision,
            "action": event.action,
            "detail_json": event.detail_json,
            "created_at": event.created_at,
        }
        for event in events[:limit]
        ],
        "has_more": len(events) > limit,
    }
