"""Lightweight plugin metadata for hosts and package entry-point discovery."""

from arena_authoring import __version__


PLUGIN_ID = "arena-authoring"
PROTOCOL_VERSION = 1


def descriptor() -> dict:
    return {
        "id": PLUGIN_ID,
        "version": __version__,
        "kind": "sidecar-webapp",
        "protocol_version": PROTOCOL_VERSION,
        "capabilities": ["web-ui", "cli"],
        "serve_module": "arena_authoring.main",
        "data_dir_name": "authoring",
        "sandbox_dir_name": "authoring",
        "manifest_path": "/api/plugin/v1/manifest",
        "health_path": "/api/plugin/v1/health",
    }
