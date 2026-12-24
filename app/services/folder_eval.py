"""Read-only discovery and isolated snapshots of already-built browser games."""
import os
from pathlib import Path

from app.services.evaluation_copy import copy_evaluation_file


SKIP_DIRS = {"node_modules", "__pycache__", "venv"}
WEB_EXTENSIONS = set(".html .htm .js .mjs .cjs .css .json .wasm .glsl .vert .frag .wgsl .png .jpg .jpeg .webp .gif .svg .ico .avif .ktx .ktx2 .dds .hdr .exr .gltf .glb .bin .obj .mtl .fbx .mp3 .wav .ogg .m4a .mp4 .webm .woff .woff2 .ttf .otf .txt".split())
MAX_BYTES = 2 * 1024 ** 3


def folder_root(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute() or not path.is_dir():
        raise ValueError("请输入存在的绝对文件夹路径（路径位于 Arena 服务所在电脑）。")
    root = path.resolve()
    if root == Path(root.anchor):
        raise ValueError("请选择游戏文件夹，不能扫描整个磁盘。")
    return root


def web_files(root: Path) -> list[Path]:
    resolved_root = root.resolve()
    files = []
    total = 0
    visited = 0
    def onerror(error):
        raise ValueError(f"无法读取目录：{error.filename}") from error
    for directory, dirs, names in os.walk(root, followlinks=False, onerror=onerror):
        parent = Path(directory)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS
                         and not (parent / d).is_symlink()
                         and not getattr(parent / d, "is_junction", lambda: False)())
        visited += len(names) + 1
        if visited > 100_000:
            raise ValueError("目录太大，请选择更具体的游戏文件夹。")
        for name in sorted(names):
            path = parent / name
            if name.startswith(".") or path.suffix.lower() not in WEB_EXTENSIONS:
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(resolved_root):
                continue
            total += path.stat().st_size
            if total > MAX_BYTES:
                raise ValueError("网页资源超过 2 GiB，请选择更具体的游戏文件夹。")
            files.append(path)
    return files


def scan_folder(value: str) -> dict:
    root = folder_root(value)
    files = web_files(root)
    html = [p for p in files if p.suffix.lower() in {".html", ".htm"}]
    # Prefer index.html to alternate/standalone versions in the same directory.
    index_dirs = {p.parent for p in html if p.name.lower() == "index.html"}
    entries = [p.relative_to(root).as_posix() for p in html
               if p.name.lower() == "index.html" or p.parent not in index_dirs]
    return {"root": str(root), "entries": entries,
            "resource_bytes": sum(p.stat().st_size for p in files)}


def snapshot(root: Path, files: list[Path], destination: Path):
    """Keep root-relative URLs intact; never hardlink or modify the source."""
    destination.mkdir(parents=True, exist_ok=False)
    for source in files:
        if source.is_symlink() or not source.resolve().is_relative_to(root):
            raise ValueError("资源路径已变更，请重新扫描目录。")
        target = destination / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_evaluation_file(source, target)


def entry_path(html_path: str | None, run_dir: Path) -> str:
    if not html_path:
        return "index.html"
    path = Path(html_path).resolve()
    # Legacy runs may retain an absolute path from a different machine.
    if not path.is_relative_to(run_dir.resolve()):
        return "index.html"
    return path.relative_to(run_dir.resolve()).as_posix()
