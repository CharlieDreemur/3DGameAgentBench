import unittest
from unittest.mock import patch

from arena_authoring.services import capacity_backoff


class CapacityBackoffTests(unittest.TestCase):
    def test_schedule_ramps_smoothly_then_loops_steady_forever(self):
        self.assertEqual(capacity_backoff.CAPACITY_RETRY_RAMP, (20, 60, 100, 140, 180))
        self.assertEqual(capacity_backoff.CAPACITY_RETRY_STEADY_DELAY, 300)
        self.assertEqual(
            [capacity_backoff.capacity_retry_delay(n) for n in range(1, 8)],
            [20, 60, 100, 140, 180, 300, 300],
        )
        self.assertEqual(capacity_backoff.capacity_retry_delay(500), 300)

    def test_matches_capacity_message(self):
        self.assertTrue(capacity_backoff.matches_capacity_message(
            "Selected model is at capacity. Please try a different model.\n\n"
        ))
        self.assertTrue(capacity_backoff.matches_capacity_message(
            "selected MODEL IS AT CAPACITY"
        ))
        self.assertFalse(capacity_backoff.matches_capacity_message(
            "The arena is at capacity today"
        ))
        self.assertFalse(capacity_backoff.matches_capacity_message(None))
        self.assertFalse(capacity_backoff.matches_capacity_message(""))

    def test_announcement_names_scope_adapter_and_delay(self):
        with patch("builtins.print") as printed:
            capacity_backoff.announce_capacity_retry(
                scope="parser", adapter_id="codex+gpt-6-astra", retry=4, delay_seconds=140
            )
        printed.assert_called_once_with(
            "[capacity-retry] parser / codex+gpt-6-astra: model at capacity; "
            "retry 4 in 140s",
            file=capacity_backoff.sys.stdout,
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
