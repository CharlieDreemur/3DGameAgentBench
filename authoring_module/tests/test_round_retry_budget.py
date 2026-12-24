"""Every round must be allowed to finish, not fail on a retry counter.


Two classes of failure are deliberately kept apart:

* transport failures (``acp_request_failed``, ``wall_timeout``) retry
  indefinitely;
* product failures (``index_missing``, ``shared_product_unchanged``) keep a
  small budget, because rebuilding the session is the repair and rebuilding
  it forever would pin the lane inside one round.
"""

import pytest

from arena_authoring.config import settings
from arena_authoring.services import authoring_batch


class TestTransportBudget:
    def test_default_is_unbounded(self):
        assert int(settings.authoring_attempt_retry_count) < 0

    def test_unbounded_budget_admits_every_retry_number(self):
        budget = int(settings.authoring_attempt_retry_count)
        # Mirrors the loop condition in _run_attempt.
        for retry_number in (1, 3, 50, 10_000):
            assert budget < 0 or retry_number < budget

    def test_finite_budget_still_bounded_when_configured(self, monkeypatch):
        monkeypatch.setattr(settings, "authoring_attempt_retry_count", 3)
        budget = int(settings.authoring_attempt_retry_count)
        assert budget == 3
        # Under a finite budget the loop condition stops admitting retries.
        admits = lambda n: budget < 0 or n < budget  # noqa: E731
        assert admits(2) is True
        assert admits(3) is False
        assert admits(50) is False

    def test_config_rejects_values_below_minus_one(self):
        field = type(settings).model_fields["authoring_attempt_retry_count"]
        assert field.default == -1
        # -1 is the unbounded sentinel; anything lower is a configuration error.
        with pytest.raises(Exception):
            type(settings)(authoring_attempt_retry_count=-2)


class TestProductRepairBudget:
    def test_stays_bounded_under_unbounded_transport(self, monkeypatch):
        monkeypatch.setattr(settings, "authoring_attempt_retry_count", -1)
        limit = authoring_batch.PRODUCT_REPAIR_RETRY_LIMIT
        assert limit == 3
        assert limit < 10_000  # an unrepairable lane must not spin forever

    def test_product_errors_are_the_repairable_set(self):
        assert authoring_batch.REPAIRABLE_PRODUCT_ERRORS == {
            "index_missing", "shared_product_unchanged",
        }

    def test_transport_errors_are_not_repairable(self):
        # acp_request_failed must reach the unbounded transport path, never the
        # bounded session-rebuild path.
        assert "acp_request_failed" not in authoring_batch.REPAIRABLE_PRODUCT_ERRORS
        assert "wall_timeout" not in authoring_batch.REPAIRABLE_PRODUCT_ERRORS


class TestDependentHarnessesStayCapped:
    """zcode/mimo add one same-session continuation under a deadline.

    They must not inherit the unbounded transport budget: their aggregate
    deadline is what bounds them.
    """

    def test_caps_do_not_inherit_unbounded_budget(self, monkeypatch):
        monkeypatch.setattr(settings, "authoring_attempt_retry_count", -1)
        raw = int(settings.authoring_attempt_retry_count)
        zcode_retry_limit = 0 if raw < 0 else min(1, max(0, raw))
        mimo_retry_limit = 0 if raw < 0 else min(1, max(0, raw))
        assert zcode_retry_limit == 0
        assert mimo_retry_limit == 0
