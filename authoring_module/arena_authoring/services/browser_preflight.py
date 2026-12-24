"""Real-browser admission check for a generated standalone game workspace."""

import asyncio
import contextlib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading


class BrowserPreflightError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class _QuietWorkspaceHandler(SimpleHTTPRequestHandler):
    def log_message(self, _format: str, *args) -> None:
        return


@contextlib.contextmanager
def _serve_workspace(workspace: Path):
    handler = partial(_QuietWorkspaceHandler, directory=str(workspace))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


async def validate_workspace(
    workspace: Path,
    *,
    # A published 130-370 KB single-file 3D game builds its whole scene on the
    # main thread before ``load`` fires.  Measured on a loaded host (7 lanes at
    # once) the same artefact ranged from 0.2s to 18s, and the biggest games need
    # more still: a 10s budget rejected finished, working games as
    # ``browser_startup_failed``, and 30s still failed one 7k-line round.  Keep a
    # generous multiple of the worst observed build so machine load decides
    # nothing about publication.
    timeout_ms: int = 60_000,
    settle_ms: int = 750,
) -> None:
    """Load index.html in Chromium and reject startup, local-load, or external-network errors."""
    try:
        if workspace.is_symlink() or not workspace.is_dir() or any(
            path.is_symlink() for path in workspace.rglob("*")
        ):
            raise BrowserPreflightError("local_dependency_missing")
    except OSError as error:
        raise BrowserPreflightError("local_dependency_missing") from error
    try:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import async_playwright
    except ImportError as error:
        raise BrowserPreflightError("browser_unavailable") from error

    page_errors: list[str] = []
    local_failures: list[str] = []
    external_requests: list[str] = []
    try:
        with _serve_workspace(workspace) as origin:
            async with async_playwright() as playwright:
                try:
                    browser = await playwright.chromium.launch(headless=True)
                except PlaywrightError as error:
                    raise BrowserPreflightError("browser_unavailable") from error
                try:
                    context = await browser.new_context(service_workers="block")
                    page = await context.new_page()
                    page.on("pageerror", lambda error: page_errors.append(str(error)))
                    page.on(
                        "requestfailed",
                        lambda request: local_failures.append(request.url)
                        if request.url.startswith(origin + "/")
                        else None,
                    )
                    page.on(
                        "response",
                        lambda response: local_failures.append(response.url)
                        if response.url.startswith(origin + "/") and response.status >= 400
                        else None,
                    )

                    async def keep_same_origin(route) -> None:
                        url = route.request.url
                        if url.startswith(origin + "/") or url.startswith(("data:", "blob:", "about:")):
                            await route.continue_()
                        else:
                            external_requests.append(url)
                            await route.abort("blockedbyclient")

                    await context.route("**/*", keep_same_origin)
                    response = await page.goto(
                        origin + "/index.html",
                        wait_until="load",
                        timeout=timeout_ms,
                    )
                    if response is None or response.status >= 400:
                        local_failures.append(origin + "/index.html")
                    await page.wait_for_timeout(settle_ms)
                    await context.close()
                finally:
                    await browser.close()
    except BrowserPreflightError:
        raise
    except (PlaywrightError, asyncio.TimeoutError, OSError) as error:
        raise BrowserPreflightError("browser_startup_failed") from error

    if external_requests:
        raise BrowserPreflightError("external_url_forbidden")
    if local_failures:
        raise BrowserPreflightError("local_dependency_missing")
    if page_errors:
        raise BrowserPreflightError("browser_startup_failed")
