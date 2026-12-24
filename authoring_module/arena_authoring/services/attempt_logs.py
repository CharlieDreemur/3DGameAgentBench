"""Lossless storage for consecutive ACP tool progress snapshots."""

from collections.abc import Iterable, Iterator
import json


HEADER = '{"type":"arena_attempt_log_format","encoding":"tool_progress_delta_v1"}'
_DELTA_PREFIX = '{"type":"arena_tool_progress_delta",'
_MAX_DELTA_CHAIN = 256


def _progress(line: str) -> dict | None:
    if '"tool_call_update"' not in line:
        return None
    try:
        event = json.loads(line)
    except ValueError:
        return None
    if not isinstance(event, dict) or event.get("type") not in {
        "acp_session_update", "[redacted]_session_update",
    }:
        return None
    update = event.get("update")
    if (
        isinstance(update, dict)
        and update.get("sessionUpdate") == "tool_call_update"
        and update.get("status") == "in_progress"
        and isinstance(update.get("toolCallId"), str)
        and update["toolCallId"]
    ):
        return update
    return None


def _shared_edges(previous: str, line: str) -> tuple[int, int]:
    # Compare slices in native code rather than iterating over cumulative text.
    limit = min(len(previous), len(line))
    lo, hi = 0, limit + 1
    while lo + 1 < hi:
        middle = (lo + hi) // 2
        if line.startswith(previous[:middle]):
            lo = middle
        else:
            hi = middle
    prefix = lo
    lo, hi = 0, limit - prefix + 1
    while lo + 1 < hi:
        middle = (lo + hi) // 2
        if line.endswith(previous[-middle:]):
            lo = middle
        else:
            hi = middle
    return prefix, lo


class ToolProgressEncoder:
    """Write raw records or deltas against the immediately preceding record."""

    def __init__(self) -> None:
        self._tool_call_id = None
        self._previous = ""
        self._chain = 0

    def encode(self, line: str) -> str:
        update = _progress(line)
        tool_call_id = update["toolCallId"] if update is not None else None
        encoded = line
        if (
            update is not None and tool_call_id == self._tool_call_id
            and self._chain < _MAX_DELTA_CHAIN
        ):
            prefix, suffix = _shared_edges(self._previous, line)
            if prefix + suffix >= 128:
                candidate = json.dumps({
                    "type": "arena_tool_progress_delta",
                    "prefix": prefix,
                    "suffix": suffix,
                    "middle": line[prefix:len(line) - suffix],
                    # Tail readers can report the current tool without replaying its text.
                    "update": {
                        key: update[key] for key in ("sessionUpdate", "toolCallId", "status", "kind", "title")
                        if key in update
                    },
                }, ensure_ascii=False, separators=(",", ":"))
                if len(candidate) < len(line):
                    encoded = candidate
        self._previous = line if tool_call_id is not None else ""
        self._tool_call_id = tool_call_id
        self._chain = 0 if encoded is line else self._chain + 1
        return encoded


def iter_log_lines(lines: Iterable[str], *, strict: bool = True) -> Iterator[str]:
    """Restore the original lines from a compact log, or read legacy JSONL."""
    source = iter(lines)
    first = next(source, None)
    if first is None:
        return
    if first.removesuffix("\n") != HEADER:
        yield first.removesuffix("\n")
        yield from (line.removesuffix("\n") for line in source)
        return

    previous = ""
    chain = 0
    for raw in source:
        line = raw.removesuffix("\n")
        if line.startswith(_DELTA_PREFIX):
            try:
                record = json.loads(line)
            except ValueError:
                if strict:
                    raise
                previous = ""
                chain = 0
                continue
            prefix, suffix, middle = record.get("prefix"), record.get("suffix"), record.get("middle")
            if (
                not previous or chain >= _MAX_DELTA_CHAIN
                or type(prefix) is not int or type(suffix) is not int
                or prefix < 0 or suffix < 0 or prefix + suffix > len(previous)
                or not isinstance(middle, str)
            ):
                if strict:
                    raise ValueError("invalid tool progress delta")
                previous = ""
                chain = 0
                continue
            line = previous[:prefix] + middle + (previous[-suffix:] if suffix else "")
            chain += 1
        else:
            chain = 0
        yield line
        previous = line
