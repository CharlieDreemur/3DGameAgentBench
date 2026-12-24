import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from arena_authoring import __version__
from arena_authoring.config import resolve_control_origin, settings
from arena_authoring.database import async_session, get_db, init_db
from arena_authoring.routers import authoring_router, plugin_router
from arena_authoring.services import authoring_batch, authoring_checkpoints, authoring_execution
from arena_authoring.services.authoring_execution import recover_authoring_execution
from arena_authoring.services.authoring_lanes import recover_authoring_lane_provisioning

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def create_preview_app() -> FastAPI:
    preview = FastAPI(
        title="Arena Authoring Preview",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    preview.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "HEAD", "OPTIONS"],
        allow_headers=["*"],
    )

    async def serve_authoring_checkpoint(
        lane_set_id: str,
        lane_id: str,
        checkpoint_id: str,
        file_path: str,
        db=Depends(get_db),
    ):
        target = await authoring_checkpoints.resolve_checkpoint_file(
            db,
            lane_set_id,
            lane_id,
            checkpoint_id,
            file_path,
            lambda set_id, ordinal: authoring_execution._lane_paths(set_id, ordinal)[1],
        )
        if target is None:
            return HTMLResponse("Not found", status_code=404)
        media_types = {
            ".html": "text/html",
            ".js": "application/javascript",
            ".mjs": "application/javascript",
            ".css": "text/css",
            ".json": "application/json",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".svg": "image/svg+xml",
            ".glb": "model/gltf-binary",
            ".gltf": "model/gltf+json",
            ".mp3": "audio/mpeg",
            ".ogg": "audio/ogg",
            ".wav": "audio/wav",
        }
        policy = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "base-uri 'none'; object-src 'none'; "
            f"frame-ancestors {resolve_control_origin()}"
        )
        return FileResponse(
            str(target),
            media_type=media_types.get(target.suffix.lower(), "application/octet-stream"),
            headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": policy},
        )

    preview.add_api_route(
        "/authoring-checkpoints/{lane_set_id}/{lane_id}/{checkpoint_id}/{file_path:path}",
        serve_authoring_checkpoint,
        methods=["GET", "HEAD"],
    )

    @preview.get("/health")
    async def preview_health():
        return {"status": "ok"}

    return preview


preview_app = create_preview_app()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.sandbox_dir.mkdir(parents=True, exist_ok=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    await init_db()
    async with async_session() as db:
        await recover_authoring_lane_provisioning(db, startup=True)
        await recover_authoring_execution(db)
    await authoring_batch.recover_batches()

    preview_server = None
    preview_thread = None
    if settings.preview_server_enabled:
        if settings.preview_port == settings.server_port:
            raise RuntimeError("ARENA_PREVIEW_PORT must differ from ARENA_SERVER_PORT")
        import uvicorn

        preview_server = uvicorn.Server(
            uvicorn.Config(
                preview_app,
                host=settings.preview_host,
                port=settings.preview_port,
                log_level="warning",
                lifespan="off",
            )
        )
        preview_thread = threading.Thread(
            target=preview_server.run,
            name="arena-authoring-preview-server",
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
        await authoring_batch.shutdown_batches()
        await authoring_execution.shutdown_authoring_execution()
        if preview_server and preview_thread:
            preview_server.should_exit = True
            await asyncio.to_thread(preview_thread.join, 5)


def create_app() -> FastAPI:
    control = FastAPI(title="3DGameAgentBench Runner", version=__version__, lifespan=lifespan)
    control.include_router(plugin_router.router)
    control.include_router(authoring_router.router)

    @control.get("/api/runtime-config")
    async def runtime_config():
        return {
            "preview_origin": settings.preview_origin,
            "preview_port": settings.preview_port,
        }

    @control.get("/api/health")
    async def health():
        return {"status": "ok", "module": "arena-authoring"}

    static_dir = Path(__file__).parent / "static"
    control.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
    return control


app = create_app()


def cli():
    import uvicorn

    uvicorn.run("arena_authoring.main:app", host="127.0.0.1", port=settings.server_port, reload=False)


if __name__ == "__main__":
    cli()
