import asyncio
import hmac
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from app.config import settings
from app.database import async_session, init_db
from app.models import EvalTask, ModelRun
from sqlalchemy import select
from app.routers import eval_router
from app.routers import folder_eval_router
from app.routers import replay_router
from app.routers import scene_progress_router
from app.routers import progress_plugin_router
from app.routers import trajectory_router
from app.services.replay import stop_all as stop_replays

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

def _is_loopback_host(host: str | None) -> bool:
    return (host or "").strip().lower() in {"127.0.0.1", "localhost", "::1", "testclient"}


def _preview_cors_origins_for_host(host: str | None) -> list[str]:
    # Sandboxed iframes (without allow-same-origin) send Origin: null and require '*' on loopback;
    # non-loopback binds never allow wildcard CORS.
    if _is_loopback_host(host):
        return ["*"]
    return [
        f"http://127.0.0.1:{settings.server_port}",
        f"http://localhost:{settings.server_port}",
        f"http://127.0.0.1:{settings.preview_port}",
        f"http://localhost:{settings.preview_port}",
    ]


preview_app = FastAPI(
    title="Three.js Arena Preview",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
preview_app.add_middleware(
    CORSMiddleware,
    allow_origins=_preview_cors_origins_for_host(settings.preview_host),
    allow_credentials=False,
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["*"],
)


@preview_app.middleware("http")
async def _preview_auth_middleware(request: Request, call_next):
    client_host = request.client.host if request.client else None
    token = (settings.api_token or "").strip()
    if request.url.path != "/health" and not _is_loopback_host(client_host):
        if not token:
            return JSONResponse({"detail": "Forbidden: non-loopback preview access requires ARENA_API_TOKEN"}, status_code=403)
        auth = request.headers.get("authorization") or ""
        presented = (
            auth[7:].strip()
            if auth.lower().startswith("bearer ")
            else (request.headers.get("x-arena-token") or request.query_params.get("token") or "").strip()
        )
        if not presented or not hmac.compare_digest(presented, token):
            return JSONResponse({"detail": "Unauthorized: missing or invalid API token"}, status_code=401)
    return await call_next(request)


def _safe_segment(value: str | None) -> bool:
    """Validate a single URL path parameter before combining it under a base directory."""
    if not isinstance(value, str) or not value or value in {".", ".."}:
        return False
    return "/" not in value and "\\" not in value and "\x00" not in value


def _enforce_bind_security() -> None:
    """Refuse non-loopback control or preview binds unless ARENA_API_TOKEN is configured."""
    token = (settings.api_token or "").strip()
    server_host = (settings.server_host or "127.0.0.1").strip()
    if not _is_loopback_host(server_host) and not token:
        raise RuntimeError(
            f"Refusing to bind Arena control API to non-loopback host {server_host!r} without ARENA_API_TOKEN. "
            "Use 127.0.0.1 (default) or set ARENA_API_TOKEN."
        )
    if settings.preview_server_enabled:
        preview_host = (settings.preview_host or "127.0.0.1").strip()
        if not _is_loopback_host(preview_host) and not token:
            raise RuntimeError(
                f"Refusing to bind Arena preview server to non-loopback host {preview_host!r} without ARENA_API_TOKEN. "
                "Use 127.0.0.1 (default) or set ARENA_API_TOKEN."
            )


def _safe_path(base: Path, *parts: str, forbid_symlinks: bool = False) -> Path | None:
    """Resolve a path and verify it's within base. Returns None if traversal detected."""
    base_resolved = base.resolve()
    raw = base_resolved
    for part in parts:
        rel = Path(part)
        if rel.is_absolute():
            return None
        for seg in rel.parts:
            if seg in {"", "."}:
                continue
            if seg == "..":
                return None
            raw = raw / seg
            if forbid_symlinks and raw.is_symlink():
                return None
    target = raw.resolve()
    if not target.is_relative_to(base_resolved):
        return None
    return target


async def recover_orphaned_judging_tasks() -> int:
    """Reconcile EvalTasks left in `judging` after a server crash or restart.

    Active judging tasks live in-process in `scene_evaluation._active` and hold
    an OS file lock that is released on exit. At server startup no task can
    genuinely still be judging, so any `judging` row is an orphan that would
    otherwise make `--resume` pollers hang until `task_timeout` (default 6h).
    """
    recovered = 0
    async with async_session() as db:
        tasks = (await db.execute(select(EvalTask).where(EvalTask.status == "judging"))).scalars().all()
        for task in tasks:
            runs = (await db.execute(select(ModelRun).where(ModelRun.task_id == task.id))).scalars().all()
            all_have_evidence = bool(runs) and all(
                bool((run.metrics_json or {}).get("scene_evidence")) for run in runs
            )
            for run in runs:
                metrics = dict(run.metrics_json or {})
                if not metrics.get("scene_evidence"):
                    run.status = "unmeasurable"
                    run.unmeasurable_reason = "interrupted"
                    run.error = "server restarted during judging"
                    attempt = metrics.get("evaluation_attempt")
                    if isinstance(attempt, dict) and attempt.get("status") == "running":
                        metrics["evaluation_attempt"] = {
                            **attempt,
                            "status": "interrupted",
                            "error": "server restarted during judging",
                        }
                        run.metrics_json = metrics
            task.status = "completed" if all_have_evidence else "unmeasurable"
            recovered += 1
        if recovered:
            await db.commit()
            logging.getLogger(__name__).warning(
                "Recovered %d orphaned judging task(s) from previous server session", recovered
            )
    return recovered


@asynccontextmanager
async def lifespan(app: FastAPI):
    _enforce_bind_security()
    settings.sandbox_dir.mkdir(parents=True, exist_ok=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    await init_db()
    await recover_orphaned_judging_tasks()
    preview_server = None
    preview_thread = None
    if settings.preview_server_enabled:
        if settings.preview_port == settings.server_port:
            raise RuntimeError("ARENA_PREVIEW_PORT must differ from ARENA_SERVER_PORT")
        import uvicorn

        preview_server = uvicorn.Server(uvicorn.Config(
            preview_app,
            host=settings.preview_host,
            port=settings.preview_port,
            log_level="warning",
            lifespan="off",
        ))
        preview_thread = threading.Thread(
            target=preview_server.run,
            name="arena-preview-server",
            daemon=True,
        )
        preview_thread.start()
        for _ in range(50):
            if preview_server.started or not preview_thread.is_alive():
                break
            await asyncio.sleep(0.1)
        if not preview_server.started:
            raise RuntimeError(
                f"Preview server failed to start on {settings.preview_host}:{settings.preview_port}"
            )
    try:
        yield
    finally:
        await stop_replays()
        await progress_plugin_router.stop_all()
        if preview_server and preview_thread:
            preview_server.should_exit = True
            await asyncio.to_thread(preview_thread.join, 5)


app = FastAPI(title="3DGameAgentBench Evaluator", version="0.3.0", lifespan=lifespan)

_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


@app.middleware("http")
async def _api_token_auth_middleware(request: Request, call_next):
    token = (settings.api_token or "").strip()
    client_host = request.client.host if request.client else None
    is_mutating_api = request.url.path.startswith("/api/") and request.method in _MUTATING_METHODS
    if is_mutating_api:
        if not token and not _is_loopback_host(client_host):
            return JSONResponse(
                {"detail": "Forbidden: non-loopback mutating API access requires ARENA_API_TOKEN"},
                status_code=403,
            )
        if token:
            auth = request.headers.get("authorization") or ""
            presented = auth[7:].strip() if auth.lower().startswith("bearer ") else (request.headers.get("x-arena-token") or "").strip()
            if not presented or not hmac.compare_digest(presented, token):
                return JSONResponse({"detail": "Unauthorized: missing or invalid API token"}, status_code=401)
    return await call_next(request)

app.include_router(eval_router.router)
app.include_router(folder_eval_router.router)
app.include_router(replay_router.router)
app.include_router(scene_progress_router.router)
app.include_router(progress_plugin_router.router)
app.include_router(trajectory_router.router)


@app.get("/api/runtime-config")
async def runtime_config():
    return {
        "preview_origin": settings.preview_origin,
        "preview_port": settings.preview_port,
    }


async def serve_sandbox(task_id: str, run_id: str, file_path: str):
    if not _safe_segment(task_id) or not _safe_segment(run_id):
        return HTMLResponse("Forbidden", status_code=403)
    target = _safe_path(settings.sandbox_dir, task_id, run_id, file_path, forbid_symlinks=True)
    if target is None:
        return HTMLResponse("Forbidden", status_code=403)
    if not target.exists() or not target.is_file():
        return HTMLResponse("Not found", status_code=404)

    suffix = target.suffix.lower()
    media_types = {
        ".html": "text/html", ".js": "application/javascript", ".css": "text/css",
        ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg",
        ".svg": "image/svg+xml", ".glb": "model/gltf-binary", ".gltf": "model/gltf+json",
    }
    return FileResponse(str(target), media_type=media_types.get(suffix, "application/octet-stream"))


@app.get("/screenshots/{task_id}/{filename}")
async def serve_screenshot(task_id: str, filename: str):
    if not _safe_segment(task_id) or not _safe_segment(filename):
        return HTMLResponse("Forbidden", status_code=403)
    target = _safe_path(settings.sandbox_dir, task_id, "screenshots", filename, forbid_symlinks=True)
    if target is None:
        return HTMLResponse("Forbidden", status_code=403)
    if not target.exists() or not target.is_file():
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(str(target), media_type="image/png")


@app.get("/judge-evidence/{task_id}/{run_id}/{file_path:path}")
async def serve_judge_evidence(task_id: str, run_id: str, file_path: str):
    if not _safe_segment(task_id) or not _safe_segment(run_id):
        return HTMLResponse("Forbidden", status_code=403)
    target = _safe_path(settings.sandbox_dir, task_id, f"judge_{run_id}", file_path, forbid_symlinks=True)
    if target is None:
        return HTMLResponse("Forbidden", status_code=403)
    if not target.exists() or not target.is_file():
        return HTMLResponse("Not found", status_code=404)
    suffix = target.suffix.lower()
    if suffix in {".html", ".htm", ".js", ".mjs"}:
        return HTMLResponse("Executable evidence is available only through the preview origin", status_code=403)
    media_types = {".json": "application/json", ".png": "image/png", ".webm": "video/webm"}
    return FileResponse(str(target), media_type=media_types.get(suffix, "application/octet-stream"))


# Generated and playable content is reachable only on the preview origin. The
# control/API app deliberately does not register these routes.
preview_app.add_api_route(
    "/sandbox/{task_id}/{run_id}/{file_path:path}", serve_sandbox, methods=["GET", "HEAD"],
)


preview_app.include_router(scene_progress_router.preview_router)


@preview_app.get("/health")
async def preview_health():
    return {"status": "ok"}


def cli():
    import uvicorn
    host = (settings.server_host or "127.0.0.1").strip()
    try:
        _enforce_bind_security()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    uvicorn.run("app.main:app", host=host, port=settings.server_port, reload=False)


if __name__ == "__main__":
    cli()
