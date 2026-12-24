"""Fail-closed ownership for authoring subprocess trees on every platform."""

import asyncio
import ctypes
import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path


TREE_REAP_SECONDS = 1
CREATE_SUSPENDED = getattr(subprocess, "CREATE_SUSPENDED", 0x00000004)


@dataclass(frozen=True, slots=True)
class OwnedProcessSpec:
    binary: str
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    stdin: bytes | None = None
    wall_timeout_seconds: int = 3600
    log_max_bytes: int = 24576
    log_max_lines: int = 200


@dataclass(frozen=True, slots=True)
class OwnedProcessResult:
    exit_code: int | None
    lines: list[str]
    line_count: int
    byte_count: int
    log_truncated: bool
    timed_out: bool = False


class OwnedProcessTree:
    def __init__(self, process, job=None):
        self.process = process
        self._job = job
        self._closed = False

    @property
    def pid(self) -> int:
        return self.process.pid

    async def wait(self) -> int:
        return await self.process.wait()

    async def terminate_tree(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._job is not None:
            job, self._job = self._job, None
            await asyncio.to_thread(_close_handle, job)
        elif os.name != "nt":
            # The direct CLI can exit after launching a browser or helper in
            # its process group. Reap the group even when the parent already
            # has a return code so descendants cannot outlive the round.
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.process.pid, sig)
                except ProcessLookupError:
                    pass
                await asyncio.sleep(0.1)
        else:
            raise RuntimeError("unowned Windows process tree")
        try:
            await asyncio.wait_for(self.process.wait(), timeout=TREE_REAP_SECONDS)
        except asyncio.TimeoutError:
            raise RuntimeError("process_tree_reap_failed")

    async def close(self) -> None:
        await self.terminate_tree()

    async def reap(self) -> None:
        await self.terminate_tree()

    async def terminate_and_reap(self) -> None:
        await self.terminate_tree()


if os.name == "nt":
    from ctypes import wintypes

    class _IoCounters(ctypes.Structure):
        _fields_ = [(field, ctypes.c_ulonglong) for field in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class _JobObjectBasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JobObjectExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobObjectBasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    def _close_handle(handle) -> None:
        ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(wintypes.HANDLE(handle))

    def _new_kill_on_close_job():
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        information = _JobObjectExtendedLimitInformation()
        information.BasicLimitInformation.LimitFlags = 0x00002000
        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(information), ctypes.sizeof(information)):
            error = ctypes.get_last_error()
            _close_handle(job)
            raise OSError(error, "SetInformationJobObject failed")
        return job

    def _assign_and_resume_windows_process(job, process) -> None:
        process_handle = getattr(process._transport.get_extra_info("subprocess"), "_handle", None)
        if not process_handle:
            raise OSError("subprocess handle unavailable")
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel32.AssignProcessToJobObject(job, process_handle):
            raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
        ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
        if ntdll.NtResumeProcess(process_handle) != 0:
            raise OSError("NtResumeProcess failed")
else:
    def _close_handle(handle) -> None:
        return None

    def _new_kill_on_close_job():
        raise OSError("Windows Job Objects are unavailable")

    def _assign_and_resume_windows_process(job, process) -> None:
        raise OSError("Windows Job Objects are unavailable")


async def start_owned_process(spec: OwnedProcessSpec) -> OwnedProcessTree:
    """Start only after ownership is established, never via a shell."""
    kwargs = {
        "cwd": str(spec.cwd), "env": spec.env, "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE,
    }
    if os.name != "nt":
        process = await asyncio.create_subprocess_exec(
            spec.binary, *spec.argv, start_new_session=True, **kwargs,
        )
        return OwnedProcessTree(process)
    job = _new_kill_on_close_job()
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            spec.binary, *spec.argv, creationflags=CREATE_SUSPENDED, **kwargs,
        )
        _assign_and_resume_windows_process(job, process)
        return OwnedProcessTree(process, job)
    except Exception:
        if process is not None and process.returncode is None:
            process.terminate()
            await process.wait()
        _close_handle(job)
        raise


async def run_owned_process(spec: OwnedProcessSpec) -> OwnedProcessResult:
    tree = await start_owned_process(spec)
    process = tree.process
    assert process.stdout is not None and process.stderr is not None
    if spec.stdin is not None:
        assert process.stdin is not None
        process.stdin.write(spec.stdin)
        await process.stdin.drain()
        process.stdin.close()
    chunks: list[bytes] = []

    async def drain(stream) -> None:
        while chunk := await stream.read(4096):
            chunks.append(chunk)

    readers = [asyncio.create_task(drain(process.stdout)), asyncio.create_task(drain(process.stderr))]
    timed_out = False
    try:
        await asyncio.wait_for(asyncio.gather(process.wait(), *readers), timeout=spec.wall_timeout_seconds)
    except asyncio.TimeoutError:
        timed_out = True
        await asyncio.shield(tree.terminate_tree())
        await asyncio.gather(*readers, return_exceptions=True)
    except asyncio.CancelledError:
        await asyncio.shield(tree.terminate_tree())
        await asyncio.gather(*readers, return_exceptions=True)
        raise
    finally:
        for reader in readers:
            if not reader.done():
                reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
        if not tree._closed:
            await tree.close()
    payload = b"".join(chunks)
    lines = payload.decode("utf-8", errors="replace").splitlines()
    retained: list[str] = []
    retained_bytes = 0
    for line in reversed(lines):
        encoded = (line + "\n").encode("utf-8")
        if len(retained) >= spec.log_max_lines or retained_bytes + len(encoded) > spec.log_max_bytes:
            continue
        retained.append(line)
        retained_bytes += len(encoded)
    retained.reverse()
    return OwnedProcessResult(
        None if timed_out else process.returncode,
        retained,
        len(lines),
        len(payload),
        len(retained) != len(lines),
        timed_out,
    )
