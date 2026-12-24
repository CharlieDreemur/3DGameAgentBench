import unittest

from arena_authoring.services.acp_provider import _quota_detection_enabled
from arena_authoring.services.kimi_failover import quota_signal


class KimiQuotaSignalTests(unittest.TestCase):
    def test_matches_upstream_quota_payload(self):
        self.assertTrue(quota_signal('{"error":{"code":"insufficient_quota"}}'))
        self.assertTrue(quota_signal("You've reached your 5-hour usage limit."))
        self.assertTrue(quota_signal("余额不足，请充值后重试"))

    def test_ignores_transient_and_unrelated_text(self):
        # Generic 429 rate limiting must not rotate keys or stall a lane.
        self.assertFalse(quota_signal("We are receiving too many requests at the moment."))
        self.assertFalse(quota_signal("connect ECONNREFUSED 127.0.0.1:17837"))
        # Ordinary generated content mentioning the word quota stays inert.
        self.assertFalse(quota_signal("add a score quota display to the game HUD"))
        self.assertFalse(quota_signal("游戏内显示弹药配额"))
        self.assertFalse(quota_signal(""))


class QuotaDetectionGateTests(unittest.TestCase):
    def test_only_kimi_family_enables_quota_classification(self):
        self.assertTrue(_quota_detection_enabled("kimi+model-fc2db241a854afb7@0.42.0"))
        self.assertTrue(_quota_detection_enabled("kimi+kimi-k3@0.42.0"))

    def test_other_adapters_keep_existing_semantics(self):
        self.assertFalse(_quota_detection_enabled("geminicli+default@1.0.0"))
        self.assertFalse(_quota_detection_enabled("codex+gpt-5.5@1.0.0"))
        self.assertFalse(_quota_detection_enabled("qwencli+qwen3-max@1.0.0"))


if __name__ == "__main__":
    unittest.main()
