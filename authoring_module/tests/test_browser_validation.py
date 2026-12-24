import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from arena_authoring.services import browser_validation


class LaunchBrowserRetryTests(unittest.IsolatedAsyncioTestCase):
    """Only launch-time infrastructure failures may be retried."""

    def _playwright(self, side_effects):
        launch = AsyncMock(side_effect=list(side_effects))
        playwright = SimpleNamespace(chromium=SimpleNamespace(launch=launch))
        return playwright, launch

    def _patch_sleep(self, sleeps: list[float]):
        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        # Patch the module's asyncio binding, never the global asyncio module.
        return patch.object(
            browser_validation, "asyncio", SimpleNamespace(sleep=fake_sleep),
        )

    async def test_launch_timeouts_are_retried_until_one_succeeds(self):
        browser = object()
        playwright, launch = self._playwright([
            RuntimeError("BrowserType.launch: Timeout 60000ms exceeded."),
            RuntimeError("BrowserType.launch: Timeout 60000ms exceeded."),
            browser,
        ])
        sleeps: list[float] = []
        with self._patch_sleep(sleeps):
            launched = await browser_validation._launch_browser_with_retry(
                playwright, "/fixtures/chrome",
            )
        self.assertIs(launched, browser)
        self.assertEqual(launch.await_count, 3)
        self.assertEqual(sleeps, [10.0, 20.0])

    async def test_launch_timeout_exhausts_retries_and_raises(self):
        playwright, launch = self._playwright([
            RuntimeError("BrowserType.launch: Timeout 60000ms exceeded."),
        ] * browser_validation.LAUNCH_RETRY_ATTEMPTS)
        sleeps: list[float] = []
        with self._patch_sleep(sleeps):
            with self.assertRaises(RuntimeError):
                await browser_validation._launch_browser_with_retry(
                    playwright, "/fixtures/chrome",
                )
        self.assertEqual(launch.await_count, browser_validation.LAUNCH_RETRY_ATTEMPTS)

    async def test_non_launch_failures_are_not_retried(self):
        playwright, launch = self._playwright([FileNotFoundError("no such chrome")])
        with self.assertRaises(FileNotFoundError):
            await browser_validation._launch_browser_with_retry(playwright, "/gone")
        self.assertEqual(launch.await_count, 1)

    async def test_deterministic_launch_failures_fail_fast(self):
        # "Executable doesn't exist" also starts with BrowserType.launch, but
        # it is deterministic: retrying it only burns the backoff budget.
        playwright, launch = self._playwright([
            RuntimeError(
                "BrowserType.launch: Executable doesn't exist at "
                "'/fixtures/chrome'; run `playwright install` to install it",
            ),
        ] * browser_validation.LAUNCH_RETRY_ATTEMPTS)
        sleeps: list[float] = []
        with self._patch_sleep(sleeps):
            with self.assertRaises(RuntimeError):
                await browser_validation._launch_browser_with_retry(
                    playwright, "/fixtures/chrome",
                )
        self.assertEqual(launch.await_count, 1)
        self.assertEqual(sleeps, [])

    async def test_launch_is_headless_with_the_bounded_timeout(self):
        browser = object()
        playwright, launch = self._playwright([browser])
        launched = await browser_validation._launch_browser_with_retry(
            playwright, "/fixtures/chrome",
        )
        self.assertIs(launched, browser)
        self.assertTrue(launch.await_args.kwargs["headless"])
        self.assertEqual(
            launch.await_args.kwargs["timeout"],
            browser_validation.LAUNCH_TIMEOUT_SECONDS * 1000,
        )


class BrowserClosedRetryTests(unittest.IsolatedAsyncioTestCase):
    class _Slot:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *_args):
            return None

    async def test_browser_close_is_retried_inside_validation(self):
        closed = browser_validation.CheckpointValidationError(
            "browser_validation_failed",
            "Page.screenshot: Target page, context or browser has been closed",
        )
        render = AsyncMock(side_effect=[closed, {"ok": True}])
        sleep = AsyncMock()
        with (
            patch.object(browser_validation, "_browser_validation_slot", return_value=self._Slot()),
            patch.object(browser_validation, "_validate_rendered_checkpoint_once", render),
            patch.object(browser_validation.asyncio, "sleep", sleep),
        ):
            result = await browser_validation.validate_rendered_checkpoint(
                Path("checkpoint"),
                "index.html",
                Path("evidence"),
                "attempt",
                enabled=True,
            )
        self.assertEqual(result, {"ok": True})
        self.assertEqual(render.await_count, 2)
        sleep.assert_awaited_once_with(2)

    async def test_product_failure_is_not_retried(self):
        failure = browser_validation.CheckpointValidationError(
            "browser_validation_failed",
            "console_errors=['Uncaught ReferenceError']",
        )
        render = AsyncMock(side_effect=failure)
        with (
            patch.object(browser_validation, "_browser_validation_slot", return_value=self._Slot()),
            patch.object(browser_validation, "_validate_rendered_checkpoint_once", render),
        ):
            with self.assertRaises(browser_validation.CheckpointValidationError):
                await browser_validation.validate_rendered_checkpoint(
                    Path("checkpoint"),
                    "index.html",
                    Path("evidence"),
                    "attempt",
                    enabled=True,
                )
        self.assertEqual(render.await_count, 1)


if __name__ == "__main__":
    unittest.main()
