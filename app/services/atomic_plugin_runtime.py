"""Apply reviewed atomic starts in disposable realms, retaining preparation evidence.

Case permissions and conservative epoch uppers are host inputs, not model choices.
This ledger retains allocations across failed captures; it is not a refund ledger
or a substitute for reviewing the caller's original cross-run history.
"""
from __future__ import annotations

from contextlib import contextmanager
import asyncio
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        temporary = Path(stream.name)
    os.replace(temporary, path)


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("plugin epoch lock cannot be a symlink")
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


class PluginEpochLedger:
    def __init__(self, destination: Path, context):
        self.path = Path(destination) / "atomic-plugin-epoch-ledger.json"
        self.context = context

    def reserve(self, scenario) -> list[dict]:
        """Persist conservative whole-scene allocations BEFORE browser navigation."""
        rows = self.context.budget_for_scenario(scenario)
        metadata = self.context.metadata
        with _locked(self.path.with_suffix(".lock")):
            if self.path.is_symlink():
                raise ValueError("plugin epoch ledger cannot be a symlink")
            ledger = (json.loads(self.path.read_text()) if self.path.exists() else
                      {"format": "arena-atomic-plugin-epochs/v1",
                       "source_sha256": metadata["source_sha256"], "entry": metadata["entry"],
                       "allocations": []})
            if (ledger.get("format") != "arena-atomic-plugin-epochs/v1"
                    or ledger.get("source_sha256") != metadata["source_sha256"]
                    or ledger.get("entry") != metadata["entry"]):
                raise ValueError("plugin epoch ledger belongs to a different original source")
            allocations = ledger["allocations"]
            for row in rows:
                prior = row["prior_epoch_upper"]
                previous = [old for old in allocations
                            if (old["atom_id"], old["case_id"]) == (row["atom_id"], row["case_id"])]
                if row["budget_status"] == "known" and any(
                        old.get("native_epoch_upper") is None for old in previous):
                    raise ValueError(f"plugin capture has unresolved earlier epoch uppers for "
                                     f"{row['atom_id']}/{row['case_id']}")
                used = sum(old["native_epoch_upper"] for old in previous
                           if old.get("native_epoch_upper") is not None)
                unknown_lower = sum(old.get("native_navigation_lower", 1) for old in previous
                                    if old.get("native_epoch_upper") is None)
                lower = row["native_navigation_lower"]
                if prior is not None and prior + used + unknown_lower + lower > 5:
                    raise ValueError(f"plugin capture exceeds five epochs for {row['atom_id']}/{row['case_id']}")
                if row["budget_status"] == "known" and prior + used + row["native_epoch_upper"] > 5:
                    raise ValueError(f"plugin capture exceeds five epochs for {row['atom_id']}/{row['case_id']}")
            captured = [{**row, "scenario_id": scenario.id, "reserved_at": time.time(),
                         "allocation_basis": ("host-reviewed upper for the ENTIRE scene, including navigation, "
                                              "plugin prepare, resume and any native restarts"
                                              if row["budget_status"] == "known" else
                                              "unknown whole-scene upper retained; navigation lower is not an upper "
                                              "and this record does not establish budget closure"),
                         "failed_capture_refund": False} for row in rows]
            allocations.extend(captured)
            _write(self.path, ledger)
        return captured


def install_atomic_overlay(source: Path, game: Path, context) -> dict:
    from app.services.progress_plugin import install_plugin

    package = context.package
    files = install_plugin(source, package) if package is not None else {}
    result = []
    for name, body in files.items():
        original, target = source / name, game / name
        if target.resolve() != target or not target.is_relative_to(game):
            raise ValueError("plugin overlay path is not inside the disposable game")
        before = original.read_bytes()
        target.write_bytes(body)
        result.append({"path": name, "original_sha256": hashlib.sha256(before).hexdigest(),
                       "installed_sha256": hashlib.sha256(body).hexdigest()})
    return {"binding": context.metadata, "files": result,
            "scope": "inert overlay only; no prepare control has run"}


async def prepare_atomic_start(page, context, scenario, record: dict, *, timeout_ms=8000) -> None:
    """Reach the bound control and resume by a real click; never score preparation."""
    from app.services.progress_validation import BOOT, EVAL

    if type(timeout_ms) is not int or timeout_ms <= 0:
        raise ValueError("plugin preparation timeout must be a positive integer")
    start = context.start_for_scenario(scenario)
    if start is None:
        record.update(start=None, invoked=False)
        return
    control = next(row for row in context.package["plan"]["controls"] if row["id"] == start)
    record.update(start=start, invoked=False, declared_changes=control["changes"],
                  binding=context.metadata, status="preparing")

    async def bounded(stage, operation):
        record["active_step"] = stage
        try:
            return await asyncio.wait_for(operation, timeout_ms / 1000)
        except asyncio.TimeoutError as error:
            raise TimeoutError(f"plugin {stage} exceeded {timeout_ms} ms") from error

    try:
        await bounded("boot", page.wait_for_function(BOOT, arg=control["boot_js"], timeout=timeout_ms))
        record["before"] = await bounded("before observation", page.evaluate(EVAL, control["observe_js"]))
        # Immediate arrival/readiness: do not hide a not-yet-reached checkpoint behind waits.
        record["invocation_attempted"] = True
        arrival = await bounded("prepare and arrival", page.evaluate("""async c => {
            const run=async code=>{const v=(0,eval)(code);return await(typeof v==='function'?v():v)};
            await run(c.prepare_js);
            return {ready:await run(c.ready_js),state:await run(c.observe_js)};
        }""", control))
        record.update(invoked=True, arrival=arrival)
        if arrival.get("ready") is not True:
            raise ValueError("plugin control did not reach its declared state")
        await bounded("resume button installation", page.evaluate("""code => {
            const b=document.createElement('button');b.id='arena-atomic-plugin-resume';
            b.textContent='Resume prepared game';
            b.style='position:fixed;top:12px;left:12px;z-index:2147483647';
            window.__atomicPluginResumeResult={settled:false,error:null};
            b.onclick=e=>{e.stopPropagation();
                const result=window.__atomicPluginResumeResult;
                try {const v=(0,eval)(code);const r=typeof v==='function'?v():v;
                    Promise.resolve(r).then(()=>{result.settled=true},
                        x=>{result.error=String(x);result.settled=true});
                    b.remove();}catch(x){result.error=String(x);result.settled=true}};
            document.body.append(b);
        }""", control["resume_js"]))
        await bounded("resume click", page.locator("#arena-atomic-plugin-resume").click(timeout=timeout_ms))
        await bounded("resume settlement", page.wait_for_function(
            "()=>window.__atomicPluginResumeResult && window.__atomicPluginResumeResult.settled===true",
            timeout=timeout_ms))
        resume = await bounded("resume result", page.evaluate("({...window.__atomicPluginResumeResult})"))
        record.update(resume=resume, resume_settled=resume.get("settled") is True)
        if resume.get("settled") is not True:
            raise ValueError("plugin resume did not finish")
        if resume.get("error") is not None:
            raise ValueError(f"plugin resume failed: {resume['error']}")
        await bounded("running state", page.wait_for_function(BOOT, arg=control["running_js"], timeout=timeout_ms))
        if control.get("pointer_lock_selector"):
            await bounded("pointer lock", page.wait_for_function(
                "s=>!!document.pointerLockElement && document.pointerLockElement===document.querySelector(s)",
                arg=control["pointer_lock_selector"], timeout=timeout_ms))
        if await bounded("stable state", page.evaluate(EVAL, control["stable_js"])) is not True:
            raise ValueError("plugin resumed state is inconsistent")
        running = await bounded("running observation", page.evaluate(EVAL, control["observe_js"]))
        record.update(status="prepared", running=running,
                      resume_input="real browser button click", preparation_is_scoring_evidence=False)
        record.pop("active_step", None)
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}",
                      failure_origin="plugin_preparation", game_verdict=None)
        raise
