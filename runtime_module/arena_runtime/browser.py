"""Shared browser launch policy for Arena hosts, plugins, and copied tools."""

import os
import sys


def browser_launch_args(enabled: bool | None = None) -> list[str]:
    if enabled is None:
        enabled = os.environ.get("ARENA_PLAYWRIGHT_GPU", "1").lower() not in {"0", "false", "no"}
    if not enabled:
        return []
    common = ["--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu"]
    if sys.platform == "darwin":
        return ["--use-gl=angle", "--use-angle=metal", *common]
    if sys.platform.startswith("linux"):
        return ["--use-gl=angle", "--use-angle=gl", "--enable-features=Vulkan", *common]
    return common
