"""Shared browser launch policy for Arena hosts, plugins, and copied tools."""

import os
import sys


def browser_launch_args(enabled: bool | None = None) -> list[str]:
    if enabled is None:
        enabled = os.environ.get("ARENA_PLAYWRIGHT_GPU", "1").lower() not in {"0", "false", "no"}
    platform_args = (
        ["--password-store=basic", "--use-mock-keychain"]
        if sys.platform == "darwin"
        else []
    )
    if not enabled:
        return platform_args
    common = ["--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu"]
    if sys.platform == "darwin":
        return [*platform_args, "--use-gl=angle", "--use-angle=metal", *common]
    if sys.platform.startswith("linux"):
        return ["--use-gl=angle", "--use-angle=gl", "--enable-features=Vulkan", *common]
    return common
