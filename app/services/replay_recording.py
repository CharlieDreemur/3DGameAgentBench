"""Standalone browser input recorder, copied beside browser_tool.py for judges."""
import json
import time
from pathlib import Path


INPUT_RECORDER_JS = r"""(() => {
  for (const type of ['keydown','keyup','mousedown','mouseup','mousemove','wheel','click']) {
    window.addEventListener(type, e => {
      if (type === 'click' && e.isTrusted) return; // mouseup already reproduces trusted clicks
      const event = {type, epoch_ms: performance.timeOrigin + performance.now(),
        code: e.code || '', key: e.key || '', repeat: !!e.repeat,
        x: e.clientX || 0, y: e.clientY || 0, button: e.button || 0,
        dx: e.deltaX || 0, dy: e.deltaY || 0, trusted: e.isTrusted};
      window.__arenaRecordInput(event).catch(() => {});
    }, true);
  }
})();"""


class InputRecorder:
    def __init__(self, path):
        self.path = Path(path)
        self.started_ms = None
        self.command_id = 0
        self.criteria = []
        self.bytes_written = 0
        self.truncated = False

    def start(self, url, html_sha256=""):
        self.started_ms = time.time() * 1000
        # Each judge attempt gets a fresh recording, never append to a previous run.
        self.path.write_text("", encoding="utf-8")
        self.write({"kind": "meta", "version": 1, "url": url, "html_sha256": html_sha256,
                    "viewport": {"width": 1280, "height": 720}, "boot_wait_ms": 3000})

    def now(self):
        return max(0, round(time.time() * 1000 - self.started_ms))

    def write(self, row):
        if self.truncated:
            return
        line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
        self.bytes_written += len(line.encode("utf-8"))
        if self.bytes_written > 16 * 1024 * 1024:
            line = json.dumps({"kind": "truncated"}) + "\n"
            self.truncated = True
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)

    def input(self, source, event):
        if self.started_ms is None or source["frame"] != source["page"].main_frame:
            return
        self.write({"kind": "input", "t_ms": max(0, round(event.pop("epoch_ms") - self.started_ms)),
                    "event": event, "command_id": self.command_id, "criteria": list(self.criteria)})

    def navigation(self, frame):
        if self.started_ms is not None and frame.parent_frame is None:
            self.write({"kind": "navigation", "t_ms": self.now()})

    def begin(self, cmd, args):
        self.command_id += 1
        return {"kind": "command", "id": self.command_id, "t_ms": self.now(),
                "cmd": cmd, "args": args, "criteria": list(self.criteria)}

    def end(self, row, result):
        row["end_ms"] = self.now()
        # Output is audit data, never executable replay input.
        encoded = json.dumps(result, ensure_ascii=False, default=str)
        row["result"] = result if len(encoded) < 12000 else {"summary": encoded[:12000], "truncated": True}
        self.write(row)
