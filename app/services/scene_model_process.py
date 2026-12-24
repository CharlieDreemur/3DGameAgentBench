"""Own only one model call's process group/Windows Job, including CLI wrappers."""
from __future__ import annotations

import asyncio
import os

from arena_runtime.owned_process import OwnedProcessTree


async def finish_cleanup(awaitable):
    """A second cancellation must not abandon an already bounded tree cleanup."""
    task = asyncio.ensure_future(awaitable)
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


async def start_model_process(*args, **kwargs):
    """Isolate before the wrapper can spawn its native model binary."""
    async def launch():
        if os.name != "nt":
            process = await asyncio.create_subprocess_exec(*args, start_new_session=True, **kwargs)
            return OwnedProcessTree(process)
        # Use the runtime's existing kill-on-close Job implementation. Starting
        # suspended closes the race between wrapper launch and Job assignment.
        from arena_runtime.owned_process import (
            CREATE_SUSPENDED, _assign_and_resume_windows_process,
            _close_handle, _new_kill_on_close_job,
        )
        job, process = _new_kill_on_close_job(), None
        try:
            process = await asyncio.create_subprocess_exec(*args, creationflags=CREATE_SUSPENDED, **kwargs)
            _assign_and_resume_windows_process(job, process)
            return OwnedProcessTree(process, job)
        except BaseException:
            _close_handle(job)
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await asyncio.wait_for(process.wait(), 1)
            raise

    launch_task = asyncio.create_task(launch())
    try:
        return await asyncio.shield(launch_task)
    except asyncio.CancelledError as error:
        # asyncio can be cancelled after the OS created a child but before its
        # Process object was delivered. Obtain ownership, then reap that child.
        try:
            tree = await finish_cleanup(launch_task)
            await finish_cleanup(tree.terminate_tree())
        except Exception as cleanup_error:
            error.add_note(f"model process launch cleanup failed: {cleanup_error}")
        raise


async def reap_model_process(tree):
    """TERM/KILL the isolated POSIX group, or close its Windows Job; reap leader."""
    record = {"scope": "windows_job" if os.name == "nt" else "posix_process_group",
              "owner_pid": tree.pid}
    try:
        await finish_cleanup(tree.terminate_tree())
        record["status"] = "termination_sent_and_leader_reaped"
    except Exception as error:
        record.update(status="cleanup_failed", error=f"{type(error).__name__}: {error}")
    return record
