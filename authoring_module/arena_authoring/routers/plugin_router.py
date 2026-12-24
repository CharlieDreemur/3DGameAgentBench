from fastapi import APIRouter

from arena_authoring.plugin import descriptor
from arena_authoring.schemas import PluginManifestResponse


router = APIRouter(prefix="/api/plugin/v1", tags=["plugin"])


@router.get("/manifest", response_model=PluginManifestResponse)
async def plugin_manifest():
    return descriptor()


@router.get("/health")
async def plugin_health():
    return {"status": "ok"}
