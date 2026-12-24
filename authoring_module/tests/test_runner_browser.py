"""Exercise the local UI, CLI state and checkpoint origin with an offline adapter."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import pytest
from playwright.sync_api import expect, sync_playwright


def _ports():
    with socket.socket() as control, socket.socket() as preview:
        for sock in (control, preview):
            sock.bind(("127.0.0.1", 0))
        return control.getsockname()[1], preview.getsockname()[1]


@pytest.fixture
def local_runner(tmp_path):
    control, preview = _ports()
    origin = f"http://127.0.0.1:{control}"
    env = {key: value for key, value in os.environ.items() if not key.startswith("ARENA_")}
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        ARENA_SERVER_PORT=str(control),
        ARENA_PREVIEW_PORT=str(preview),
        ARENA_AUTHORING_ATTEMPT_RETRY_COUNT="0",
    )
    # Restrict discovery as well as execution to the offline probe.
    server = """
from unittest.mock import AsyncMock
from arena_authoring.main import cli
from arena_authoring.services import authoring_adapters as adapters
spec = adapters.get_authoring_adapter_spec("builtin-python")
adapters.registered_authoring_adapters = lambda: (spec,)
adapters.refresh_authoring_model_specs = AsyncMock(return_value={})
cli()
"""
    process = subprocess.Popen([sys.executable, "-c", server], cwd=tmp_path, env=env)
    try:
        for _ in range(150):
            assert process.poll() is None, "Runner exited during startup"
            try:
                with urlopen(origin + "/api/health", timeout=1) as response:
                    assert json.load(response)["status"] == "ok"
                break
            except URLError:
                time.sleep(0.1)
        else:
            pytest.fail("Runner did not start")
        yield origin, preview, env
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.mark.browser
def test_batch_preview_and_download(tmp_path, local_runner):
    origin, preview, env = local_runner
    game = tmp_path / "tasks" / "demo"
    game.mkdir(parents=True)
    (game / "round1_prompt.md").write_text("Build a simple arena", encoding="utf-8")
    (game / "round2_prompt.md").write_text("Add a timer", encoding="utf-8")
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(origin)
        page.locator(".authoring-batch-toggle").click()
        expect(page.locator(".authoring-batch-harness-grid input")).to_be_checked()
        page.locator('.authoring-batch-source-row input').fill(str(game.parent))
        page.get_by_role("button", name="扫描目录").click()
        with page.expect_response(lambda r: r.url.endswith("/api/drafts/batches")) as started:
            page.locator(".authoring-batch-launch-row button").click()
        assert started.value.status == 201
        batch_id = started.value.json()["id"]
        expect(page.locator(".authoring-batch-status.is-completed")).to_be_visible(timeout=60000)
        status = subprocess.check_output(
            [sys.executable, "-m", "arena_authoring.cli", "status", batch_id, "--json"],
            cwd=tmp_path,
            env=env,
        )
        assert json.loads(status)["targets"][0]["current_round"] == 2
        page.locator(".draft-card-open").click()
        page.locator("#draft-workspace textarea").first.wait_for()
        page.locator("#authoring-build-tab").click()
        build = page.locator(".harness-build-item")
        build.wait_for()
        if not build.evaluate("(node) => node.open"):
            build.locator("summary").first.click()
        links = build.locator(".preview-open")
        expect(links).to_have_count(2)
        assert links.last.get_attribute("href").startswith(f"http://127.0.0.1:{preview}/")
        build.locator('[data-ui="load-preview"]').last.click()
        expect(page.frame_locator(".checkpoint-preview iframe").locator("h1")).to_have_text(
            "Offline runner probe"
        )
        page.locator('[data-ui="task-package-export"]').click()
        with page.expect_download() as download:
            page.locator('[data-ui="task-package-download"]').click()
        assert download.value.path().stat().st_size > 0
        browser.close()
    assert not errors
