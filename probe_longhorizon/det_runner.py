"""Serve an archived game over loopback for Playwright checks."""
from __future__ import annotations

import functools
import http.server
import mimetypes
import threading
from pathlib import Path

# .glb/.hdr/.mjs 不在 stdlib MIME 表里，类型错了会破坏 module/loader。
for _ext, _mime in {
    ".glb": "model/gltf-binary", ".gltf": "model/gltf+json", ".hdr": "image/vnd.radiance",
    ".exr": "image/x-exr", ".js": "text/javascript", ".mjs": "text/javascript",
    ".wasm": "application/wasm", ".ktx2": "image/ktx2",
}.items():
    mimetypes.add_type(_mime, _ext)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    """静默版静态文件 handler：访问日志不刷 stderr，保持报告输出干净。"""

    def log_message(self, *args):  # noqa: D102
        pass


def _safe_no_symlink(root: Path, rel: str) -> Path | None:
    """Resolve `rel` under `root` while rejecting `..` traversal and any symlink hop."""
    root_resolved = root.resolve()
    raw = root_resolved
    for seg in Path(rel.lstrip("/")).parts:
        if seg in {"", "."}:
            continue
        if seg == "..":
            return None
        raw = raw / seg
        if raw.is_symlink():
            return None
    target = raw.resolve()
    if not target.is_relative_to(root_resolved):
        return None
    return target


def _make_handler(directory: Path, mounts: dict[str, Path]):
    """构造绑定 directory 的 handler；mounts 里的 URL 前缀（如 /assets/）路由到别的根。

    游戏页面用绝对路径引用 /assets/_shared/three 等 vendored 资源
    ，单根目录服务会让它们 404。
    """
    base_dir = directory.resolve()
    resolved_mounts = [(prefix, root.resolve()) for prefix, root in mounts.items()]

    class Handler(_QuietHandler):
        def translate_path(self, path: str) -> str:
            from urllib.parse import unquote
            clean = unquote(path.split("?", 1)[0].split("#", 1)[0])
            if "\x00" in clean:
                return str(base_dir / "__forbidden_symlink__")
            for prefix, root in resolved_mounts:
                if clean.startswith(prefix):
                    rel = clean[len(prefix):]
                    target = _safe_no_symlink(root, rel)
                    if target is None:
                        return str(root / "__forbidden_symlink__")
                    return str(target)
            target = _safe_no_symlink(base_dir, clean)
            if target is None:
                return str(base_dir / "__forbidden_symlink__")
            return str(target)

    return functools.partial(Handler, directory=str(directory))


def serve_dir(directory: Path, mounts: dict[str, Path] | None = None) -> tuple[http.server.ThreadingHTTPServer, int]:
    """在临时端口静态服务 directory，返回 (server, port)。

    目录绑定走 handler 的 directory 参数（而不是 os.chdir），多服务并存互不影响；
    serve_forever 跑在 daemon 线程里，主流程结束时用 stop() 收尾。
    mounts 可挂额外 URL 前缀 → 目录的映射（如 {"/assets/": benchmarks 目录}）。
    """
    handler = _make_handler(directory, mounts or {})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def stop(server: http.server.ThreadingHTTPServer) -> None:
    """停掉 serve_dir 起的服务并释放端口。"""
    server.shutdown()
    server.server_close()
