#!/usr/bin/env python3
"""
browser_tool.py — Browser control tool for judge agents.

Two modes:
  1. Server mode (started by judge_run):  python3 browser_tool.py --server <url> [--port PORT]
     Starts headless browser + HTTP API server. Blocks until killed.

  2. Client mode (called by judge agent):  python3 browser_tool.py <command> [args...]
     Sends command to running server via HTTP.

Client commands:
  screenshot [filename]              Take screenshot, return path
  press <key>                        Press key (KeyW, Space, Enter, ArrowUp, etc.)
  hold <key> <seconds>               Hold key down for N seconds then release
  click [x] [y] [left|right]         Click (no coords → centre of the largest canvas)
  move [x] [y] [steps]               Move/hover the mouse (no coords → canvas centre)
  drag [x1 y1 x2 y2]                 Press, move, release (no coords → across canvas centre)
  wheel [dx] [dy]                    Scroll wheel (default dy=-300)
  state                              Get window.__arena_state as JSON
  eval "<js>"                        Evaluate JavaScript in page
  wait <seconds>                     Wait N seconds
  keys <key1> <key2> ...             Press multiple keys in sequence (200ms gap)
  type "<text>"                      Type text string
  info                               Get page info (title, canvas, errors, pointer lock)
  play_sequence '<json>'             Execute action sequence (see below)
  close                              Close browser and stop server

play_sequence JSON format:
  [{"action":"hold","key":"KeyW","duration":2},
   {"action":"screenshot","filename":"after_walk.png"},
   {"action":"state"},
   {"action":"click","x":640,"y":360},
   {"action":"drag","x1":500,"y1":300,"x2":800,"y2":400},
   {"action":"move","x":700,"y":300},
   {"action":"wheel","dy":-300},
   {"action":"press","key":"Space"},
   {"action":"wait","duration":1},
   {"action":"screenshot","filename":"after_jump.png"}]
"""

import sys
import os
import json
import time
import signal
try:
    from replay_recording import InputRecorder, INPUT_RECORDER_JS
except ImportError:
    from app.services.replay_recording import InputRecorder, INPUT_RECORDER_JS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PORT_FILE = os.path.join(SCRIPT_DIR, ".browser_port")
SCREENSHOT_DIR = os.path.join(SCRIPT_DIR, "screenshots")

# JS that returns the centre of the largest canvas, falling back to the viewport centre.
CANVAS_CENTRE_JS = """() => {
  let best = null, area = -1;
  for (const c of document.querySelectorAll('canvas')) {
    const r = c.getBoundingClientRect();
    if (r.width * r.height > area) { area = r.width * r.height; best = r; }
  }
  if (!best || area <= 0) return {x: Math.floor(innerWidth/2), y: Math.floor(innerHeight/2), canvas: false};
  return {x: Math.floor(best.left + best.width/2), y: Math.floor(best.top + best.height/2), canvas: true};
}"""


def _point(page, args, idx):
    """Resolve (x, y) from args[idx:idx+2], defaulting to the largest canvas centre."""
    if len(args) >= idx + 2:
        try:
            return int(float(args[idx])), int(float(args[idx + 1]))
        except (TypeError, ValueError):
            pass
    c = page.evaluate(CANVAS_CENTRE_JS)
    return int(c["x"]), int(c["y"])


def _pointer_lock(page):
    try:
        return bool(page.evaluate("() => !!document.pointerLockElement"))
    except Exception:
        return None


# ═══════════════════════════════════════════════════
# SERVER MODE
# ═══════════════════════════════════════════════════

def _gpu_args():
    """Chromium flags for hardware WebGL.

    Mirror of app.config.browser_launch_args() — this file is copied into the sandbox and run
    standalone, so it cannot import from the app. Without these, headless Chromium renders WebGL
    through SwiftShader: a scene with one Draco GLB drops to ~0.5 FPS, and a working game looks
    frozen to whoever is driving this tool.
    """
    if os.environ.get("ARENA_PLAYWRIGHT_GPU", "1").lower() in ("0", "false", "no"):
        return []
    common = ["--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu"]
    if sys.platform == "darwin":
        return ["--use-gl=angle", "--use-angle=metal", *common]
    if sys.platform.startswith("linux"):
        return ["--use-gl=angle", "--use-angle=gl", "--enable-features=Vulkan", *common]
    return common


def _video_status(**data):
    """Publish only complete metadata, including failures that must not affect scoring."""
    path = os.path.join(SCRIPT_DIR, "video.json")
    with open(path + ".tmp", "w", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def run_server(url, port=0):
    """Record the Judge's actual browser session, flushing video before exiting."""
    from playwright.sync_api import sync_playwright

    enabled = os.environ.get("ARENA_RECORD_VIDEO", "1").lower() not in ("0", "false", "no")
    _video_status(status="recording" if enabled else "disabled")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=_gpu_args())
        context = None
        video = None
        try:
            options = {"viewport": {"width": 1280, "height": 720}}
            if enabled:
                options.update(record_video_dir=os.path.join(SCRIPT_DIR, "videos"),
                               record_video_size={"width": 1280, "height": 720})
            try:
                context = browser.new_context(**options)
                page = context.new_page()
                video = page.video
            except Exception as error:
                if not enabled:
                    raise
                # E.g. missing Playwright ffmpeg: keep the judge usable without video.
                _video_status(status="failed", error=str(error)[:500])
                if context:
                    context.close()
                context = browser.new_context(viewport={"width": 1280, "height": 720})
                page = context.new_page()
            _serve_commands(url, port, page)
        finally:
            try:
                if context:
                    context.close()  # Required: Playwright finalizes the WebM on context close.
                if video:
                    path = video.path()
                    if not os.path.isfile(path) or not os.path.getsize(path):
                        raise RuntimeError("Video recording is empty")
                    _video_status(status="available", path="videos/" + os.path.basename(path),
                                  width=1280, height=720, audio=False)
            except Exception as error:
                if enabled:
                    _video_status(status="failed", error=str(error)[:500])
            finally:
                browser.close()


def _serve_commands(url, port, page):
    from http.server import HTTPServer, BaseHTTPRequestHandler
    import threading

    os.makedirs(SCREENSHOT_DIR, exist_ok=True)
    recorder = InputRecorder(os.path.join(SCRIPT_DIR, "replay.jsonl"))
    page.expose_binding("__arenaRecordInput", recorder.input)
    page.add_init_script(INPUT_RECORDER_JS)
    page.on("framenavigated", recorder.navigation)

    console_errors = []
    page.on("console", lambda msg: console_errors.append(f"[{msg.type}] {msg.text}") if msg.type in ("error", "warning") else None)
    page.on("pageerror", lambda err: console_errors.append(f"[pageerror] {str(err)[:300]}"))

    page.goto(url, wait_until="networkidle", timeout=30000)
    page.wait_for_timeout(3000)
    recorder.start(url, os.environ.get("ARENA_REPLAY_HTML_SHA256", ""))

    # Take initial screenshot
    page.screenshot(path=os.path.join(SCREENSHOT_DIR, "initial.png"))

    server_state = {"page": page, "errors": console_errors}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}
            result = self._dispatch(body.get("cmd", ""), body.get("args", []))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(result, default=str).encode())

        def do_GET(self):
            """Health check"""
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"alive"}')

        def _dispatch(self, cmd, args):
            if cmd == "mark":
                recorder.criteria = [str(value) for value in args]
            row = recorder.begin(cmd, args)
            result = self._execute(cmd, args)
            recorder.end(row, result)
            return result

        def _execute(self, cmd, args):
            p = server_state["page"]
            try:
                if cmd == "mark":
                    return {"ok": True, "criteria": list(recorder.criteria)}
                elif cmd == "screenshot":
                    fn = args[0] if args else f"ss_{int(time.time()*1000)}.png"
                    if not fn.endswith(".png"): fn += ".png"
                    path = os.path.join(SCREENSHOT_DIR, os.path.basename(fn))
                    p.screenshot(path=path)
                    return {"ok": True, "path": path}

                elif cmd == "press":
                    p.keyboard.press(args[0])
                    p.wait_for_timeout(300)
                    return {"ok": True}

                elif cmd == "hold":
                    key, dur = args[0], float(args[1]) if len(args) > 1 else 1.0
                    p.keyboard.down(key)
                    p.wait_for_timeout(int(dur * 1000))
                    p.keyboard.up(key)
                    return {"ok": True, "key": key, "seconds": dur}

                elif cmd == "click":
                    x, y = _point(p, args, 0)
                    button = args[2] if len(args) > 2 else "left"
                    p.mouse.click(x, y, button=button)
                    p.wait_for_timeout(300)
                    return {"ok": True, "x": x, "y": y, "button": button,
                            "pointer_lock": _pointer_lock(p)}

                elif cmd == "move":
                    x, y = _point(p, args, 0)
                    p.mouse.move(x, y, steps=int(args[2]) if len(args) > 2 else 10)
                    p.wait_for_timeout(200)
                    return {"ok": True, "x": x, "y": y}

                elif cmd == "drag":
                    # drag x1 y1 x2 y2  (no args → drag across the canvas centre)
                    if len(args) >= 4:
                        x1, y1, x2, y2 = (int(float(a)) for a in args[:4])
                    else:
                        cx, cy = _point(p, [], 0)
                        x1, y1, x2, y2 = cx - 100, cy - 60, cx + 100, cy + 60
                    p.mouse.move(x1, y1)
                    p.mouse.down()
                    p.mouse.move(x2, y2, steps=12)
                    p.mouse.up()
                    p.wait_for_timeout(300)
                    return {"ok": True, "from": [x1, y1], "to": [x2, y2]}

                elif cmd == "wheel":
                    dx = float(args[0]) if args else 0
                    dy = float(args[1]) if len(args) > 1 else -300
                    p.mouse.wheel(dx, dy)
                    p.wait_for_timeout(300)
                    return {"ok": True, "dx": dx, "dy": dy}

                elif cmd == "state":
                    s = p.evaluate("() => { try { return JSON.parse(JSON.stringify(window.__arena_state || {})); } catch(e) { return {error: String(e)}; } }")
                    return {"ok": True, "state": s}

                elif cmd == "eval":
                    r = p.evaluate(args[0])
                    return {"ok": True, "result": r}

                elif cmd == "wait_until":
                    expr = args[0]
                    timeout_ms = int(float(args[1]) * 1000) if len(args) > 1 else 10000
                    try:
                        p.wait_for_function(expr, timeout=timeout_ms)
                        val = p.evaluate(expr)
                        return {"ok": True, "satisfied": True, "value": val}
                    except Exception as e:
                        try:
                            val = p.evaluate(expr)
                        except Exception:
                            val = None
                        return {"ok": True, "satisfied": False, "value": val, "err": str(e)[:200]}

                elif cmd == "wait":
                    p.wait_for_timeout(int(float(args[0]) * 1000))
                    return {"ok": True}

                elif cmd == "keys":
                    for k in args:
                        p.keyboard.press(k)
                        p.wait_for_timeout(200)
                    return {"ok": True, "pressed": args}

                elif cmd == "type":
                    p.keyboard.type(args[0])
                    return {"ok": True}

                elif cmd == "info":
                    info = p.evaluate("""() => ({
                        title: document.title,
                        url: location.href,
                        canvas_count: document.querySelectorAll('canvas').length,
                        has_state: !!window.__arena_state,
                        has_arena3d: !!window.Arena,
                        has_arena2d: !!window.Arena2D,
                        body_children: document.body.children.length,
                        pointer_lock: !!document.pointerLockElement,
                        three_version: (window.THREE && window.THREE.REVISION) || null,
                    })""")
                    info["console_errors"] = server_state["errors"][-20:]
                    return {"ok": True, "info": info}

                elif cmd == "play_sequence":
                    actions = args[0] if args else []
                    if isinstance(actions, str): actions = json.loads(actions)
                    results = []
                    for a in actions:
                        act = a.get("action", "")
                        try:
                            if act == "hold":
                                p.keyboard.down(a["key"])
                                p.wait_for_timeout(int(a.get("duration", 1) * 1000))
                                p.keyboard.up(a["key"])
                            elif act == "press":
                                p.keyboard.press(a["key"])
                                p.wait_for_timeout(200)
                            elif act == "click":
                                p.mouse.click(a.get("x") or _point(p, [], 0)[0], a.get("y") or _point(p, [], 0)[1],
                                              button=a.get("button", "left"))
                                p.wait_for_timeout(200)
                            elif act == "move":
                                p.mouse.move(a["x"], a["y"], steps=a.get("steps", 10))
                                p.wait_for_timeout(150)
                            elif act == "drag":
                                p.mouse.move(a["x1"], a["y1"])
                                p.mouse.down()
                                p.mouse.move(a["x2"], a["y2"], steps=a.get("steps", 12))
                                p.mouse.up()
                                p.wait_for_timeout(200)
                            elif act == "wheel":
                                p.mouse.wheel(a.get("dx", 0), a.get("dy", -300))
                                p.wait_for_timeout(200)
                            elif act == "wait":
                                p.wait_for_timeout(int(a.get("duration", 1) * 1000))
                            elif act == "screenshot":
                                fn = a.get("filename", f"seq_{int(time.time()*1000)}.png")
                                path = os.path.join(SCREENSHOT_DIR, os.path.basename(fn))
                                p.screenshot(path=path)
                                results.append({"action": act, "path": path})
                                continue
                            elif act == "state":
                                s = p.evaluate("() => { try { return JSON.parse(JSON.stringify(window.__arena_state || {})); } catch(e) { return {}; } }")
                                results.append({"action": act, "state": s})
                                continue
                            elif act == "eval":
                                r = p.evaluate(a["code"])
                                results.append({"action": act, "result": r})
                                continue
                            elif act == "wait_until":
                                try:
                                    p.wait_for_function(a["expr"], timeout=int(a.get("timeout", 10)) * 1000)
                                    results.append({"action": act, "satisfied": True})
                                except Exception as we:
                                    results.append({"action": act, "satisfied": False, "err": str(we)[:120]})
                                continue
                            else:
                                results.append({"action": act, "error": "unknown action"})
                                continue
                            results.append({"action": act, "ok": True})
                        except Exception as e:
                            results.append({"action": act, "error": str(e)})
                    return {"ok": True, "results": results}

                elif cmd == "close":
                    # shutdown must run off the HTTP loop; Playwright cleanup must NOT.
                    threading.Thread(target=server.shutdown, daemon=True).start()
                    return {"ok": True, "status": "closing"}

                else:
                    return {"error": f"Unknown command: {cmd}"}
            except Exception as e:
                return {"error": str(e)}

    server = HTTPServer(("127.0.0.1", port), Handler)
    actual_port = server.server_address[1]

    with open(PORT_FILE, "w") as f:
        f.write(str(actual_port))

    # Cleanup on signal
    def cleanup(sig, frame):
        # Unwind on the Playwright thread, including context.close() / video finalization.
        sys.exit(0)
    signal.signal(signal.SIGTERM, cleanup)
    signal.signal(signal.SIGINT, cleanup)

    print(json.dumps({"status": "server_started", "port": actual_port, "url": url}))
    sys.stdout.flush()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if os.path.exists(PORT_FILE):
            os.remove(PORT_FILE)


# ═══════════════════════════════════════════════════
# CLIENT MODE
# ═══════════════════════════════════════════════════

def send_command(cmd, args):
    import urllib.request
    if not os.path.exists(PORT_FILE):
        return {"error": "Browser server not running. No .browser_port file found."}
    with open(PORT_FILE) as f:
        port = f.read().strip()
    url = f"http://127.0.0.1:{port}"
    data = json.dumps({"cmd": cmd, "args": args}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())
    except Exception as e:
        return {"error": f"Connection failed: {e}"}


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: browser_tool.py --server <url> | browser_tool.py <command> [args]"}))
        sys.exit(1)

    if sys.argv[1] == "--server":
        url = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8400/"
        port = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[3] == "--port" else 0
        run_server(url, port)
        return

    cmd = sys.argv[1]
    args = sys.argv[2:]
    result = send_command(cmd, args)
    print(json.dumps(result, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
