"""Acquire a start binding from a caller-selected, integrity-checked plugin attempt."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from app.services import start_mapping
from app.services.progress_plugin import fingerprint
from app.services.scoring import JudgeUnmeasurable
from app.services.scene_harness import digest_files

log = logging.getLogger(__name__)

_locks: dict[str, asyncio.Lock] = {}


async def acquire_plugin_starts(*, source: Path, entry: str, items: list[dict], harness: str,
                                job_id: str, attempt_id: str | None, emit=None) -> tuple[dict | None, dict]:
    record = {"status": None, "error": None, "harness": harness, "job": job_id, "built": False,
              "target_mode": None, "job_harness": None, "attempt": attempt_id, "plugin_id": None,
              "binding_id": None, "binding_file": None, "reused_binding": None}

    async def step(detail):
        if emit is not None:
            await emit({"action": "scene_plugin", "detail": detail})

    if not items:
        return None, {**record, "status": "mapping_failed", "error": "No evaluation items to map"}
    source = Path(source).resolve()
    digest = await asyncio.to_thread(digest_files, source)
    key = fingerprint({"job": job_id, "attempt": attempt_id, "items": items})
    lock = _locks.setdefault(key, asyncio.Lock())
    async with lock:
        try:
            _, status, selected_attempt, package = start_mapping.select_plugin(job_id, attempt_id)
            selected = package or status["request"]
            if selected["source_sha256"] != digest or selected["entry"] != entry:
                raise ValueError("Selected plugin attempt belongs to a different game source or entry")
            record.update(target_mode=status.get("target_mode"),
                          job_harness=status["request"].get("progress_harness"), attempt=selected_attempt,
                          plugin_id=package["plugin_id"] if package else None)
            await step("正在把评分项映射到已验证的跳转点或从头加载")
            path, _, reused = await start_mapping.map_starts(
                job_id, items, attempt_id=attempt_id, harness_id=harness)
            binding = start_mapping.load_start_binding(path, source_dir=source, package=package, items=items)
        except Exception as error:
            log.warning("Start mapping failed for %s: %s", entry, error)
            await step(f"评分项起点映射失败：{error}")
            return None, {**record, "status": "mapping_failed", "error": f"{type(error).__name__}: {error}",
                          "error_kind": error.kind if isinstance(error, JudgeUnmeasurable) else None}
    record.update(status="applied" if package is not None else "no_checkpoints",
                  binding_id=binding["binding_id"], binding_file=str(path), reused_binding=reused)
    await step(f"进度插件 {record['status']}：{job_id}")
    return {"binding": binding, "package": package}, record
