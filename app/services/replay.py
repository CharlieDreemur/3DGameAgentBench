"""Replay captured DOM inputs with Playwright; never execute recorded JS or shell text."""
import asyncio
import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from app.config import browser_launch_args


MAX_DURATION_MS = 7_200_000
INPUT_TYPES = {"keydown", "keyup", "mousedown", "mouseup", "mousemove", "wheel", "click"}
KEY = re.compile(r"^(Key[A-Z]|Digit[0-9]|Arrow(Up|Down|Left|Right)|[a-zA-Z0-9]|F([1-9]|1[0-2])|Space|Enter|Escape|Tab|Backspace|Delete|Home|End|PageUp|PageDown|Shift(Left|Right)?|Control(Left|Right)?|Alt(Left|Right)?|Numpad[0-9]|[.,/;'])$")


def load_recording(path: Path, html_path: Path):
    if not path.exists():
        return {"available": False, "reason": "旧评测未记录动作；可查看截图与评价。需要新评测才能生成回放。", "commands": []}
    try:
        if path.stat().st_size > 17 * 1024 * 1024:
            raise ValueError("动作日志过大")
        # Browser evaluations can return Infinity/NaN. Preserve these diagnostic
        # values as labels for JSON responses; input times/coordinates still fail validation.
        rows = [json.loads(line, parse_constant=str) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows or rows[0].get("kind") != "meta" or rows[0].get("version") != 1:
            raise ValueError("不支持的动作日志版本")
        incomplete = any(r.get("kind") in {"navigation", "truncated"} for r in rows)
        meta = rows[0]
        if meta.get("viewport") != {"width": 1280, "height": 720}:
            raise ValueError("不支持的原始画面尺寸")
        if not meta.get("html_sha256") or hashlib.sha256(html_path.read_bytes()).hexdigest() != meta["html_sha256"]:
            raise ValueError("游戏 HTML 与记录时不一致，已禁止回放")
        inputs = []
        commands = []
        for row in rows[1:]:
            for name in ("t_ms", "end_ms"):
                number = row.get(name, 0)
                if not isinstance(number, (int, float)) or not math.isfinite(number) or not 0 <= number <= MAX_DURATION_MS:
                    raise ValueError("动作时间无效")
            if row.get("kind") == "input":
                event = row["event"]
                if event.get("type") not in INPUT_TYPES:
                    raise ValueError("不支持的输入事件")
                if event["type"].startswith("key") and not KEY.fullmatch(event.get("code") or event.get("key", "")):
                    raise ValueError("不支持的按键")
                for name in ("x", "y", "dx", "dy"):
                    value = event.get(name, 0)
                    if not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 100000:
                        raise ValueError("鼠标坐标无效")
                if event.get("button", 0) not in (0, 1, 2):
                    raise ValueError("鼠标按键无效")
                inputs.append(row)
            elif row.get("kind") == "command":
                commands.append(row)
        inputs.sort(key=lambda r: r["t_ms"])
        commands.sort(key=lambda r: r["t_ms"])
        duration = max([r["t_ms"] for r in inputs] + [r.get("end_ms", r["t_ms"]) for r in commands] + [0])
        warnings = ["按原始时间间隔重放键鼠事件；帧率、网络和随机性可能造成偏差。回放不修改原判分。"]
        # An eval may include arbitrary state edits. Captured input events are safe to replay;
        # the arbitrary code is retained solely for inspection and is never executed again.
        if any(c.get("cmd") in {"eval", "wait_until", "play_sequence"} for c in commands):
            warnings.append("记录含 JavaScript/组合命令：只回放捕获的键鼠输入，代码仅供查看，内部状态修改无法复现。")
        if any(not r["event"].get("trusted", True) for r in inputs):
            warnings.append("部分输入由脚本派发；回放使用 Playwright 输入，事件目标或信任标志可能不同。")
        reason = ("日志包含页面跳转或记录截断，无法完整实时回放；仍可查看原始动作、截图与录像。"
                  if incomplete else "" if inputs else "日志没有可回放的键鼠输入。")
        return {"available": bool(inputs) and not incomplete, "reason": reason,
                "commands": commands, "inputs": inputs, "duration_ms": duration,
                "warnings": warnings, "meta": meta}
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as error:
        return {"available": False, "reason": f"无法回放：{error}", "commands": []}


async def apply_input(page, event, held):
    kind = event["type"]
    key = event.get("code") or event.get("key")
    if kind == "keydown":
        await page.keyboard.down(key)
        held.add(key)
    elif kind == "keyup":
        await page.keyboard.up(key)
        held.discard(key)
    elif kind == "mousemove":
        await page.mouse.move(event["x"], event["y"])
    elif kind in {"mousedown", "mouseup", "click"}:
        await page.mouse.move(event["x"], event["y"])
        button = ("left", "middle", "right")[event.get("button", 0)]
        await {"mousedown": page.mouse.down, "mouseup": page.mouse.up, "click": page.mouse.click}[kind](
            *([event["x"], event["y"]] if kind == "click" else []), button=button)
    elif kind == "wheel":
        await page.mouse.move(event["x"], event["y"])
        await page.mouse.wheel(event["dx"], event["dy"])


@dataclass
class ReplaySession:
    url: str
    recording: dict
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "starting"
    position_ms: int = 0
    frame: bytes | None = None
    error: str | None = None
    last_seen: float = field(default_factory=time.monotonic)
    task: asyncio.Task | None = None
    final_state: dict | None = None
    stop_requested: bool = False

    def response(self):
        return {"id": self.id, "status": self.status, "position_ms": self.position_ms,
                "duration_ms": self.recording["duration_ms"], "error": self.error}

    async def run(self):
        # Do not cancel Playwright halfway through launching its driver/browser.
        # Let startup settle and close the owned browser through its finally block.
        worker = asyncio.create_task(self._run_browser())
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            self.stop_requested = True
            await worker
            self.status = "stopped"
            raise

    async def _run_browser(self):
        from playwright.async_api import async_playwright
        held = set()
        try:
            async with async_playwright() as pw:
                browser = await pw.chromium.launch(headless=True, args=browser_launch_args())
                try:
                    context = await browser.new_context(viewport=self.recording["meta"]["viewport"])
                    page = await context.new_page()
                    await page.goto(self.url, wait_until="networkidle", timeout=30000)
                    await page.wait_for_timeout(3000)  # same boot window as the recording
                    start = time.monotonic()
                    index = 0
                    next_frame = 0
                    self.status = "playing"
                    inputs = self.recording["inputs"]
                    while True:
                        if self.stop_requested or time.monotonic() - self.last_seen > 90:
                            self.status = "stopped"
                            break
                        self.position_ms = round((time.monotonic() - start) * 1000)
                        while index < len(inputs) and inputs[index]["t_ms"] <= self.position_ms:
                            await apply_input(page, inputs[index]["event"], held)
                            index += 1
                        if self.position_ms >= next_frame:
                            self.frame = await page.screenshot(type="jpeg", quality=65, timeout=5000)
                            next_frame = self.position_ms + 300
                        if index == len(inputs) and self.position_ms >= self.recording["duration_ms"]:
                            self.status = "completed"
                            self.final_state = await page.evaluate("() => window.__arena_state || null")
                            break
                        await asyncio.sleep(0.015)
                finally:
                    await browser.close()  # closing the isolated context releases held inputs
        except asyncio.CancelledError:
            self.status = "stopped"
            raise
        except Exception as error:
            self.status = "failed"
            self.error = str(error)[:600]


sessions: dict[str, ReplaySession] = {}


def start_replay(url, recording):
    for key, session in list(sessions.items()):
        if session.status in {"completed", "stopped", "failed"} and time.monotonic() - session.last_seen > 120:
            del sessions[key]
    if sum(s.status in {"starting", "playing"} for s in sessions.values()) >= 2:
        raise ValueError("最多同时回放两个游戏，请先停止其他回放。")
    if len(sessions) >= 20:
        raise ValueError("回放会话较多，请稍后重试。")
    session = ReplaySession(url, recording)
    sessions[session.id] = session
    session.task = asyncio.create_task(session.run())
    return session


async def stop_all():
    tasks = [s.task for s in sessions.values() if s.task and not s.task.done()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    sessions.clear()
