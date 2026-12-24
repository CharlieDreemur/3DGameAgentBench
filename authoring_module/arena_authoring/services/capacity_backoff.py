"""Shared backoff policy for upstream "model at capacity" failures.

Codex surfaces provider capacity exhaustion as a plain agent message
("Selected model is at capacity. Please try a different model.") followed by a
normal end_turn, so both the parser import and round execution paths need the
same detection, wait schedule, and retry announcements.
"""

from __future__ import annotations

import sys

# A smooth linear ramp (each step +40s) followed by an unlimited steady loop:
# capacity outages retry forever at 300s until the run is cancelled manually.
# The counter restarts whenever an attempt reaches the model without a
# capacity error, so each new outage walks the ramp again.
CAPACITY_RETRY_RAMP: tuple[int, ...] = (20, 60, 100, 140, 180)
CAPACITY_RETRY_STEADY_DELAY = 300
CAPACITY_ERROR_CODE = "model_at_capacity"
_CAPACITY_MARKERS = ("model is at capacity",)


def capacity_retry_delay(retry_number: int) -> int:
    """Wait before the nth consecutive capacity retry (1-based)."""
    if retry_number <= len(CAPACITY_RETRY_RAMP):
        return CAPACITY_RETRY_RAMP[retry_number - 1]
    return CAPACITY_RETRY_STEADY_DELAY


def matches_capacity_message(text: object) -> bool:
    """Match the provider's capacity notice inside an ACP text chunk."""
    if not isinstance(text, str) or not text:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in _CAPACITY_MARKERS)


def announce_capacity_retry(*, scope: str, adapter_id: str, retry: int, delay_seconds: int) -> None:
    """Print one visible line per capacity retry for CLI batch operators."""
    print(
        f"[capacity-retry] {scope} / {adapter_id}: model at capacity; "
        f"retry {retry} in {delay_seconds}s",
        file=sys.stdout,
        flush=True,
    )
