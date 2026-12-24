"""Wait out transient model-call failures instead of spending a plan or judgment attempt.

A plan attempt is an expensive, bounded resource: losing one to a 429, a dropped stream or a
crashed CLI process used to cost a whole build/review cycle, and on the last attempt the whole
evaluation. These helpers decide whether a failed call is worth waiting for and for how long.
A Codex subscription usage limit is waited out only when it resets soon; a long (weekly) limit
becomes a non-retryable quota failure so the run stops instead of burning attempts.
"""
from __future__ import annotations

import asyncio
import math
import re
from datetime import datetime, timedelta

from app.services.scoring import JudgeUnmeasurable

TRANSIENT_KINDS = {"rate_limit", "service", "stream_idle"}
BACKOFF_SECONDS = (60, 180, 600, 1200)
TIMEOUT_RETRIES = 1
PROCESS_EXIT_RETRIES = 2
PROCESS_EXIT_WAIT_SECONDS = 30
# In-evaluation waits stay well inside run_folder_trajectory's task polling window (6 h by
# default); a longer limit stops the evaluation as quota and the launcher waits instead.
USAGE_LIMIT_MAX_WAIT_SECONDS = 2 * 3600
USAGE_LIMIT_DEFAULT_WAIT_SECONDS = 1800
USAGE_LIMIT_MAX_WAITS = 4
USAGE_LIMIT_MARGIN_SECONDS = 120
USAGE_LIMIT_JUST_PASSED_SECONDS = 1800  # a stated clock time this recent means "now", not tomorrow

_UNITS = {"day": 86400, "hour": 3600, "hr": 3600, "minute": 60, "min": 60, "second": 1, "sec": 1}


async def _sleep(seconds):  # Indirection so tests can patch time away.
    await asyncio.sleep(seconds)


_DEFAULT_SLEEP = _sleep


_MONTHS = {name: index for index, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}


def usage_limit_reset_seconds(detail, now=None):
    """Seconds until a usage limit resets as the message states it.

    Returns None when the message states no reset at all, and math.inf when it says "try again"
    in a form this parser does not understand (treated as a long limit, never as a short one).
    """
    text = str(detail or "")
    relative = re.search(r"try again in\s+((?:\d+\s*(?:days?|hours?|hrs?|minutes?|mins?|seconds?|secs?)"
                         r"[\s,]*(?:and\s+)?)+)", text, re.IGNORECASE)
    if relative:
        total = 0
        for amount, unit in re.findall(r"(\d+)\s*(day|hour|hr|minute|min|second|sec)", relative.group(1),
                                       re.IGNORECASE):
            total += int(amount) * _UNITS[unit.lower()]
        return float(total)
    clock = re.search(r"try again (?:at|on)\s+(?:(?P<month>[A-Za-z]{3,9})\.?\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?"
                      r"\s+(?:(?P<year>\d{4}),?\s+)?(?:at\s+)?)?(?P<hour>\d{1,2}):(?P<minute>\d{2})"
                      r"\s*(?P<meridiem>[ap]\.?m\.?)?", text, re.IGNORECASE)
    if clock:
        now = now or datetime.now()
        hour, minute = int(clock.group("hour")), int(clock.group("minute"))
        meridiem = (clock.group("meridiem") or "").replace(".", "").lower()
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        if not (0 <= hour < 24 and 0 <= minute < 60):
            return math.inf
        if clock.group("month"):
            month = _MONTHS.get(clock.group("month")[:3].lower())
            if month is None:
                return math.inf
            year = int(clock.group("year") or now.year)
            try:
                target = datetime(year, month, int(clock.group("day")), hour, minute)
            except ValueError:
                return math.inf
            if target <= now and not clock.group("year"):
                target = target.replace(year=year + 1)
            return max(0.0, (target - now).total_seconds())
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now:
            if (now - target).total_seconds() <= USAGE_LIMIT_JUST_PASSED_SECONDS:
                return 0.0
            target += timedelta(days=1)
        return (target - now).total_seconds()
    if re.search(r"try again", text, re.IGNORECASE):
        return math.inf
    return None


def retry_delay(error, retry_index, *, call_name=None, now=None):
    """Seconds to wait before retry number `retry_index` (0-based), or None to stop retrying.

    Raises JudgeUnmeasurable("quota") for a usage limit that will not reset soon, so callers
    stop instead of spending attempts against an exhausted subscription.
    """
    error = _coerce_transport_error(error)
    if isinstance(error, TimeoutError):
        return float(BACKOFF_SECONDS[0]) if retry_index < TIMEOUT_RETRIES else None
    if not isinstance(error, JudgeUnmeasurable):
        return None
    if error.kind == "usage_limit":
        if retry_index >= USAGE_LIMIT_MAX_WAITS:
            raise JudgeUnmeasurable("quota", f"usage limit persisted after {retry_index} waits: {error.detail}")
        reset = usage_limit_reset_seconds(error.detail, now=now)
        if reset is None:
            return float(USAGE_LIMIT_DEFAULT_WAIT_SECONDS)
        if reset > USAGE_LIMIT_MAX_WAIT_SECONDS:
            raise JudgeUnmeasurable("quota", f"usage limit resets in {reset / 3600:.1f} h: {error.detail}")
        return reset + USAGE_LIMIT_MARGIN_SECONDS
    if error.kind in TRANSIENT_KINDS:
        return float(BACKOFF_SECONDS[retry_index]) if retry_index < len(BACKOFF_SECONDS) else None
    # A CLI that exited without a recognisable cause or any answer (crash, dropped connection).
    if error.kind == "invalid_scene_attempt" and _process_exit(error, call_name):
        return float(PROCESS_EXIT_WAIT_SECONDS) if retry_index < PROCESS_EXIT_RETRIES else None
    return None


def _process_exit(error, call_name=None):
    """'<call>[-NNN] exited <code>: ...' from invoke_json (batched judgments add -NNN)."""
    name = re.escape(call_name) if call_name else r"[A-Za-z_]+"
    return re.match(name + r"(?:-\d+)? exited ", str(getattr(error, "detail", ""))) is not None


def _coerce_transport_error(error):
    """Map raw transport errors to the categories used by the retry policy."""
    import urllib.error

    if isinstance(error, urllib.error.HTTPError):
        if error.code == 429:
            return JudgeUnmeasurable("rate_limit", f"HTTP 429: {error}")
        if 500 <= int(error.code or 0) < 600:
            return JudgeUnmeasurable("service", f"HTTP {error.code}: {error}")
    return error


def transient_kind(error):
    """The wait budget a failed call belongs to, or None when waiting cannot help."""
    error = _coerce_transport_error(error)
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, JudgeUnmeasurable):
        if error.kind in TRANSIENT_KINDS or error.kind == "usage_limit":
            return error.kind
        if error.kind == "invalid_scene_attempt" and _process_exit(error):
            return "process_exit"
    return None


async def call_with_retry(model_call, work, prompt, name, harness, timeout, *, on_wait=None, ledger=None,
                          retries=None, retry_timeouts=True, **call_kwargs):
    """Run one model call, waiting out transient failures. Every wait is appended to `ledger`.

    Each failure kind has its own retry count (pass `retries` to share the budget across several
    calls), so a rate limit does not use up the timeout retry. With retry_timeouts=False a timeout
    is raised at once, for callers that already count timeouts as attempts.
    """
    if retries is not None and not isinstance(retries, dict):
        raise TypeError(f"retries must be a dict or None, got {type(retries).__name__}")
    retries = {} if retries is None else retries
    while True:
        try:
            return await model_call(work, prompt, name, harness, timeout, **call_kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if isinstance(error, TimeoutError) and not retry_timeouts:
                raise
            error = _coerce_transport_error(error)
            kind = "timeout" if isinstance(error, TimeoutError) else getattr(error, "kind", type(error).__name__)
            delay = retry_delay(error, retries.get(kind, 0), call_name=name)
            if delay is None:
                raise
            retries[kind] = retries.get(kind, 0) + 1
            actual_delay = delay
            if _sleep is _DEFAULT_SLEEP and delay > 0:
                import random as _random
                actual_delay = round(delay * _random.uniform(0.85, 1.15), 2)
            entry = {"call": name, "kind": kind, "retry": retries[kind], "wait_seconds": actual_delay,
                     "error_type": type(error).__name__, "error": str(error)[:1000]}
            if ledger is not None:
                ledger.append(entry)
            if on_wait is not None:
                await on_wait(entry)
            await _sleep(actual_delay)
