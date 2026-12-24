"""Browser checks for plugin controls only. No evaluator, DB writes or game scores."""
from pathlib import Path

from playwright.async_api import async_playwright

from app.config import browser_launch_args
from app.services.progress_plugin import install_plugin, package_controls
from app.services.scene_harness import digest_files, perform_action, write_json


EVAL = "async code => { const v=(0,eval)(code); return await (typeof v==='function'?v():v); }"
BOOT = "code => { try { const v=(0,eval)(code); return (typeof v==='function'?v():v) === true; } catch(e) {return false;} }"


async def validate_controls(work: Path, plan, entry):
    source = work / "source"
    before_hash = digest_files(source)
    # Candidate controls are allowed only inside this private validation session.
    package = package_controls(source, entry, plan, [c.id for c in plan.controls if not c.unsupported_reason])
    overlay = install_plugin(source, package)
    shots = work / "screenshots"
    shots.mkdir(exist_ok=True)
    results = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
        async def open_page(control, mode, video=False):
            context = await browser.new_context(viewport={"width": 1280, "height": 720},
                **({"record_video_dir": str(work / "videos"), "record_video_size": {"width": 1280, "height": 720}} if video else {}))
            page = await context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            async def route_handler(route):
                from urllib.parse import unquote, urlsplit
                path = (source / unquote(urlsplit(route.request.url).path).lstrip('/')).resolve()
                if not path.is_relative_to(source) or not path.is_file():
                    await route.fulfill(status=404, body="Not found")
                    return
                import mimetypes
                raw = path.read_bytes()
                name = path.relative_to(source).as_posix()
                if mode != "uninstall":
                    raw = overlay.get(name, raw)
                await route.fulfill(body=raw, content_type={".js": "text/javascript", ".mjs": "text/javascript"}.get(path.suffix) or mimetypes.guess_type(str(path))[0] or "application/octet-stream")
            await page.route("http://localhost/**", route_handler)
            try:
                await page.goto(f"http://localhost/{entry}", wait_until="load", timeout=30000)
                await page.wait_for_function(BOOT, arg=plan.native_boot_js if control is None else control.boot_js, timeout=30000)
                return context, page, errors
            except BaseException:
                await context.close()
                raise
        try:
            # Fresh original / installed / uninstall / reapply realms, identical startup projection.
            passive = []
            for mode in ("uninstall", "install", "uninstall", "install"):
                context, page, errors = await open_page(None, mode)
                try:
                    await page.wait_for_timeout(200)
                    state = await page.evaluate(EVAL, plan.passive_observe_js)
                    passive.append({"mode": mode, "state": state, "errors": list(errors)})
                finally:
                    await context.close()
            passive_ok = bool(passive[0]["state"]) and all(p["state"] == passive[0]["state"] and not p["errors"] for p in passive)
            write_json(work / "lifecycle.json", {"validated": passive_ok, "observations": passive,
                       "scope": "Fresh realms; exact source bytes restored; finite initial-state smoke comparison, not proof of semantic equivalence."})
            for control in plan.controls:
                row = {"id": control.id, "status": "unverified", "events": [], "errors": []}
                results.append(row)
                if control.unsupported_reason:
                    row.update(status="unsupported", reason=control.unsupported_reason)
                    continue
                context = page = None
                try:
                    context, page, errors = await open_page(control, "install", video=True)
                    async def capture(stage):
                        state = await page.evaluate(EVAL, control.observe_js)
                        name = f"screenshots/{control.id}-{stage}.png"
                        await page.screenshot(path=str(work / name))
                        row["events"].append({"stage": stage, "state": state, "screenshot": name})
                        return state
                    await capture("before")
                    # No screenshot/network delay between prepare and exact arrival check.
                    arrival = await page.evaluate("""async c => {
                        const run=async s=>{const v=(0,eval)(s);return await(typeof v==='function'?v():v)};
                        await run(c.prepare_js); return {ready: await run(c.ready_js), state: await run(c.observe_js)};
                    }""", control.model_dump())
                    row["arrival"] = arrival
                    await capture("arrived")
                    if arrival["ready"] is not True:
                        raise ValueError("未到达声明的目标状态")
                    # Exercise the same real-gesture handoff as the preview bridge.
                    await page.evaluate("""code => {
                        const b=document.createElement('button');b.id='arena-progress-resume';
                        b.textContent='接管游戏';b.style='position:fixed;top:12px;left:12px;z-index:2147483647';
                        b.onclick=()=>{try {const v=(0,eval)(code);const r=typeof v==='function'?v():v;
                            Promise.resolve(r).catch(e=>window.__arenaResumeError=String(e));b.remove();
                        } catch(e){window.__arenaResumeError=String(e)}}; document.body.append(b);
                    }""", control.resume_js)
                    await page.locator("#arena-progress-resume").click()
                    await page.wait_for_function(BOOT, arg=control.running_js, timeout=8000)
                    if await page.evaluate("window.__arenaResumeError || null"):
                        raise ValueError(await page.evaluate("window.__arenaResumeError"))
                    if control.pointer_lock_selector:
                        await page.wait_for_function("s=>document.pointerLockElement===document.querySelector(s) && !!document.pointerLockElement",
                                                     arg=control.pointer_lock_selector, timeout=5000)
                        row["pointer_lock_validated"] = True
                    for delay in (150, 850):
                        await page.wait_for_timeout(delay)
                        if await page.evaluate(EVAL, control.stable_js) is not True:
                            raise ValueError("恢复运行后关联状态不一致（不是重新检查瞬时到达值）")
                    start = await capture("running")
                    for action in control.smoke_actions:
                        await perform_action(page, action)
                    end = await capture("input")
                    row["input_validated"] = await page.evaluate("a => (0,eval)(a.code)(a.before,a.after)",
                          {"code": control.input_check_js, "before": start, "after": end}) is True
                    if not row["input_validated"]:
                        raise ValueError("跳转后真实输入未产生预期响应")
                    if control.pointer_lock_selector:
                        # Browser ESC in headless automation may not deliver the native unlock;
                        # exitPointerLock uses the real browser API, never internal game flags.
                        await page.keyboard.press("Escape")
                        await page.wait_for_timeout(150)
                        row["escape_unlocked"] = await page.evaluate("!document.pointerLockElement")
                        row["unlock_method"] = "Escape" if row["escape_unlocked"] else "document.exitPointerLock"
                        if not row["escape_unlocked"]:
                            await page.evaluate("document.exitPointerLock()")
                        await page.wait_for_function("!document.pointerLockElement", timeout=5000)
                        await page.wait_for_function(BOOT, arg=control.pause_check_js, timeout=5000)
                        await capture("paused")
                        row["pause_validated"] = True
                    row["errors"].extend(errors)
                    if errors or not passive_ok:
                        raise ValueError("浏览器异常或插件生命周期检查失败")
                    row["status"] = "validated"
                except Exception as error:
                    row["status"] = "failed"
                    row["errors"].append(str(error))
                finally:
                    if context:
                        await context.close()
                        if page.video:
                            row["video"] = Path(await page.video.path()).relative_to(work).as_posix()
                    write_json(work / "runtime.json", results)
        finally:
            await browser.close()
    if digest_files(source) != before_hash:
        raise ValueError("源快照被改变，全部验证作废")
    return results
