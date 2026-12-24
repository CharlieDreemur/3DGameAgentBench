import unittest
from unittest.mock import patch

from arena_authoring import config
from arena_authoring.services import browser


class BrowserPolicyTests(unittest.TestCase):
    def test_macos_always_uses_unattended_keychain_flags(self):
        expected = {"--password-store=basic", "--use-mock-keychain"}
        with patch.object(browser.sys, "platform", "darwin"):
            self.assertTrue(expected.issubset(browser.browser_launch_args(enabled=True)))
            self.assertEqual(set(browser.browser_launch_args(enabled=False)), expected)

        with (
            patch.object(config.sys, "platform", "darwin"),
            patch.object(config.settings, "playwright_gpu", False),
        ):
            self.assertEqual(set(config.browser_launch_args()), expected)

    def test_linux_does_not_receive_macos_keychain_flags(self):
        with patch.object(browser.sys, "platform", "linux"):
            args = browser.browser_launch_args(enabled=True)
        self.assertNotIn("--use-mock-keychain", args)
        self.assertNotIn("--password-store=basic", args)
