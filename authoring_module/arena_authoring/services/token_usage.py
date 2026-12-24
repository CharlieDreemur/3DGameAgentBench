"""Export provider token counts and label local fallback estimates."""

import json
import math
from pathlib import Path

from arena_authoring.services.attempt_logs import iter_log_lines


# ZCode and DSH name their terminal trace frames after the turn; MiMo's SSE
# stream names them after the session state instead, so a MiMo row carrying
# usage never says "turn.completed".  Mirrored from ``mimo.TERMINAL_EVENTS``
# rather than imported so this exporter stays a leaf module with no adapter
# (or httpx) dependency; a test asserts the two sets stay equal.
MIMO_TERMINAL_EVENTS = frozenset({"idle", "error", "closed"})
TERMINAL_TRACE_EVENTS = {
    "arena_zcode_trace": frozenset({"turn.completed", "turn.failed"}),
    "arena_dsh_trace": frozenset({"turn.completed", "turn.failed"}),
    "arena_mimo_trace": frozenset({"turn.completed", "turn.failed"}) | MIMO_TERMINAL_EVENTS,
}

# The row name dsh_web labels each step's real usage with.  Mirrored rather than
# imported for the same reason as the set above; a test asserts they stay equal.
DSH_USAGE_EVENT = "usage"

# Consecutive agent deltas during streaming arrive well under a second apart.
# Anything longer is a tool call, a tool result, or retry backoff, so it is not
# generation time. Measured on a finished log, 1.5% of gaps exceed 5 s and they
# account for roughly half of the turn window.
_STREAMING_GAP_MS = 5000

ALIASES = {
    "input_tokens": ("input_tokens", "inputTokens", "prompt_tokens", "promptTokenCount"),
    "output_tokens": ("output_tokens", "outputTokens", "completion_tokens", "candidatesTokenCount"),
    "total_tokens": ("total_tokens", "totalTokens", "totalTokenCount"),
    # Anthropic reports "cached*"; DeepSeek (and the gateway in front of it)
    # reports "cache*"; the ACP prompt response spells it "cached_read_tokens".
    # Every spelling has to be listed or a round silently reports
    # cached_input_tokens/cache_write_tokens as null.
    "cached_input_tokens": (
        "cached_input_tokens", "cachedReadTokens", "cacheReadTokens",
        "cache_read_input_tokens", "cached_read_tokens",
    ),
    "cache_write_tokens": (
        "cachedWriteTokens", "cacheWriteTokens", "cache_creation_input_tokens",
        "cached_write_tokens",
    ),
    "reasoning_tokens": (
        "reasoning_tokens", "reasoningTokens", "thoughtTokens", "thoughtsTokenCount",
        "thought_tokens", "thinking_tokens",
    ),
}


def _merged_span_ms(intervals: list[tuple[int, int]]) -> int:
    valid = sorted((start, end) for start, end in intervals if end > start)
    if not valid:
        return 0
    total = 0
    cur_start, cur_end = valid[0]
    for start, end in valid[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    return total + (cur_end - cur_start)


def _estimate_text_tokens(text: str) -> int:
    cjk = sum(
        "\u3400" <= character <= "\u9fff"
        or "\u3040" <= character <= "\u30ff"
        or "\uac00" <= character <= "\ud7af"
        for character in text
    )
    non_cjk = sum(not character.isspace() for character in text) - cjk
    return math.ceil(cjk + max(0, non_cjk) / 4)


def estimate_usage(events: list[dict]) -> dict[str, int | None] | None:
    input_text = []
    output_text = []
    reasoning_text = []
    for event in events:
        if event.get("type") == "arena_user_message" and isinstance(event.get("content"), str):
            input_text.append(event["content"])
            continue
        if event.get("type") != "acp_session_update":
            continue
        update = event.get("update")
        content = update.get("content") if isinstance(update, dict) else None
        text = content.get("text") if isinstance(content, dict) else None
        if not isinstance(text, str):
            continue
        update_type = update.get("sessionUpdate")
        if update_type == "user_message_chunk":
            input_text.append(text)
        elif update_type == "agent_thought_chunk":
            reasoning_text.append(text)
        elif update_type == "agent_message_chunk":
            output_text.append(text)
    input_tokens = _estimate_text_tokens("".join(input_text))
    output_tokens = _estimate_text_tokens("".join(output_text))
    reasoning_tokens = _estimate_text_tokens("".join(reasoning_text))
    if input_tokens + output_tokens + reasoning_tokens == 0:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens + reasoning_tokens,
        "cached_input_tokens": None,
        "cache_write_tokens": None,
        "reasoning_tokens": reasoning_tokens,
    }


def normalize_usage(raw: dict) -> dict:
    counts = {}
    for field, aliases in ALIASES.items():
        counts[field] = next((raw[key] for key in aliases
                              if type(raw.get(key)) is int and raw[key] >= 0), None)
    for parent, field, key in (
        ("prompt_tokens_details", "cached_input_tokens", "cached_tokens"),
        ("input_tokens_details", "cached_input_tokens", "cached_tokens"),
        ("completion_tokens_details", "reasoning_tokens", "reasoning_tokens"),
    ):
        details = raw.get(parent)
        if isinstance(details, dict) and type(details.get(key)) is int and details[key] >= 0:
            counts[field] = details[key]
    if counts["total_tokens"] is None and all(counts[key] is not None for key in ("input_tokens", "output_tokens")):
        counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
    return counts


_DELTA_RATE_DEFINITION = (
    "Provider output tokens divided by the sum of inter-delta gaps "
    f"shorter than {_STREAMING_GAP_MS} ms; longer gaps are tool "
    "execution and backoff. blended_output_tokens_per_second spreads "
    "the same tokens over the whole turn instead."
)
_TURN_MINUS_TOOLS_RATE_DEFINITION = (
    "Provider output tokens divided by the turn wall-clock window minus "
    "ACP tool_call execution spans (used when the provider generates "
    "reasoning or tool-call tokens without streaming deltas). "
    "blended_output_tokens_per_second spreads the same tokens over the "
    "full turn wall-clock window instead."
)
_MIXED_RATE_DEFINITION = (
    "Provider output tokens divided by the sum of per-turn active generation "
    f"windows (inter-delta gaps shorter than {_STREAMING_GAP_MS} ms on "
    "streaming turns, and turn wall-clock windows minus ACP tool_call "
    "execution spans on turns with unstreamed generation). "
    "blended_output_tokens_per_second spreads the same tokens over the sum "
    "of per-turn generation windows instead."
)


def _rate_definition_for(observation: str) -> str:
    if observation == "acp_turn_minus_tool_spans":
        return _TURN_MINUS_TOOLS_RATE_DEFINITION
    if observation == "acp_session_updates":
        return _DELTA_RATE_DEFINITION
    return _MIXED_RATE_DEFINITION


def _iter_decoded_lines(log_path: Path):
    with log_path.open(encoding="utf-8", errors="replace") as raw:
        yield from iter_log_lines(raw, strict=False)


def export_token_usage(log_path: Path, **metadata) -> Path:
    """Read the full log (not its bounded tail) and write one JSON per attempt.

    A CLI result supersedes assistant message usage within that invocation.
    ACP prompt responses and Codex turn.completed events describe separate turns.
    Context-window usage updates are deliberately excluded.

    Per-turn timing comes from the ``ts_ms`` stamp the execution layer puts on
    every persisted ACP event. Streaming ACP servers use inter-delta gaps so
    tool execution and retry backoff stay out of ``output_tokens_per_second``;
    ACP servers whose reasoning or tool-call generation is unstreamed or emitted
    in coarse multi-second chunks (such as ``agy acp``, which emits thought
    summaries roughly every 4-8 s and generates ``write_file``/``edit_file``
    tool-call code without streaming chunks) use the turn wall-clock window
    minus merged ``tool_call`` execution spans instead.
    """
    records = []
    messages = []
    summary = None
    text_events = []
    turn_started_ms: int | None = None
    last_acp_ms: int | None = None
    first_delta_ms: int | None = None
    last_delta_ms: int | None = None
    step_started_ms: int | None = None
    delta_stamps: list[int] = []
    saw_acp_turn_start = False
    saw_thought_delta = False
    saw_completed_tool = False
    open_tools: dict[str, int] = {}
    tool_intervals: list[tuple[int, int]] = []

    def reset_turn_timing() -> None:
        nonlocal turn_started_ms, last_acp_ms, first_delta_ms, last_delta_ms
        nonlocal saw_acp_turn_start, saw_thought_delta, saw_completed_tool
        turn_started_ms = last_acp_ms = first_delta_ms = last_delta_ms = None
        delta_stamps.clear()
        saw_acp_turn_start = False
        saw_thought_delta = False
        saw_completed_tool = False
        open_tools.clear()
        tool_intervals.clear()

    def attach_timing(record: dict, turn_end_ms: int | None) -> None:
        if record.get("source") != "acp_turn_complete" or last_acp_ms is None:
            return
        has_deltas = first_delta_ms is not None and last_delta_ms is not None
        delta_window_ms = max(0, last_delta_ms - first_delta_ms) if has_deltas else 0
        gaps = [later - earlier for earlier, later in zip(delta_stamps, delta_stamps[1:])]
        delta_active_ms = sum(gap for gap in gaps if 0 <= gap <= _STREAMING_GAP_MS)
        has_turn_bounds = (
            turn_started_ms is not None
            and turn_end_ms is not None
            and turn_end_ms > turn_started_ms
        )
        if not has_deltas and not has_turn_bounds:
            return
        all_tool_intervals = list(tool_intervals)
        if turn_end_ms is not None:
            all_tool_intervals.extend(
                (start, turn_end_ms)
                for start in open_tools.values()
                if turn_end_ms >= start
            )
        tool_ms = _merged_span_ms(all_tool_intervals)
        reasoning_tokens = record.get("reasoning_tokens")
        unstreamed_reasoning = (
            type(reasoning_tokens) is int
            and reasoning_tokens > 0
            and not saw_thought_delta
        )
        turn_window_ms = (
            max(0, turn_end_ms - turn_started_ms)
            if has_turn_bounds and turn_started_ms is not None and turn_end_ms is not None
            else 0
        )
        non_tool_ms = max(0, turn_window_ms - tool_ms)
        streaming_baseline_ms = (
            non_tool_ms
            if saw_completed_tool
            else max(0, (turn_end_ms - first_delta_ms) - tool_ms)
            if has_turn_bounds and turn_end_ms is not None and first_delta_ms is not None
            else 0
        )
        mostly_unstreamed = (
            saw_acp_turn_start
            and not open_tools
            and streaming_baseline_ms > 0
            and delta_active_ms * 2 < streaming_baseline_ms
        )
        use_turn_minus_tools = has_turn_bounds and (
            delta_active_ms == 0 or unstreamed_reasoning or mostly_unstreamed
        )
        if use_turn_minus_tools:
            assert turn_started_ms is not None and turn_end_ms is not None
            window_ms = turn_window_ms
            active_ms = non_tool_ms
            observation = "acp_turn_minus_tool_spans"
            finish_ms = turn_end_ms
            rate_definition = _TURN_MINUS_TOOLS_RATE_DEFINITION
        else:
            if not has_deltas:
                return
            window_ms = delta_window_ms
            active_ms = delta_active_ms
            observation = "acp_session_updates"
            finish_ms = last_delta_ms
            rate_definition = _DELTA_RATE_DEFINITION
        timing = {
            "clock": "epoch_ms_on_log_write",
            "observation": observation,
            "turn_started_ms": turn_started_ms,
            "first_generated_delta_ms": first_delta_ms,
            "generation_finish_ms": finish_ms,
            "generation_ms": window_ms,
            "active_generation_ms": active_ms,
            "tool_execution_ms": tool_ms,
            "idle_ms": max(0, window_ms - active_ms),
            "streaming_gap_ms": _STREAMING_GAP_MS,
            "time_to_first_delta_ms": (
                None
                if turn_started_ms is None or first_delta_ms is None
                else first_delta_ms - turn_started_ms
            ),
        }
        output_tokens = record.get("output_tokens")
        if type(output_tokens) is int and window_ms > 0:
            timing["blended_output_tokens_per_second"] = round(output_tokens / (window_ms / 1000), 3)
            if active_ms > 0:
                timing["active_output_tokens_per_second"] = round(output_tokens / (active_ms / 1000), 3)
                timing["output_tokens_per_second"] = timing["active_output_tokens_per_second"]
                timing["rate_definition"] = rate_definition
        record["timing"] = timing

    def flush():
        nonlocal summary
        batch = [summary] if summary is not None else messages
        records.extend(batch)
        messages.clear()
        summary = None
        reset_turn_timing()

    for line in _iter_decoded_lines(log_path):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "arena_user_message":
            text_events.append(event)
        elif kind == "acp_session_update":
            update = event.get("update")
            if isinstance(update, dict) and update.get("sessionUpdate") in {
                "user_message_chunk", "agent_thought_chunk", "agent_message_chunk",
            }:
                text_events.append(event)
        stamp = event.get("ts_ms") if type(event.get("ts_ms")) is int else event.get("timestamp")
        if type(stamp) is int:
            if kind == "arena_user_message":
                if turn_started_ms is None:
                    turn_started_ms = stamp
            elif kind in {"acp_turn_start", "acp_session_update", "acp_turn_complete"}:
                if kind == "acp_turn_start":
                    # Every prompt opens a new turn. Reset first: when the
                    # previous turn's terminal record was lost (a corrupted
                    # log line), its deltas and tool spans would otherwise be
                    # counted again inside this turn's window.
                    reset_turn_timing()
                    saw_acp_turn_start = True
                    turn_started_ms = stamp
                last_acp_ms = stamp
                if turn_started_ms is None:
                    turn_started_ms = stamp
                if kind == "acp_session_update":
                    update = event.get("update")
                    session_update = update.get("sessionUpdate") if isinstance(update, dict) else None
                    if session_update in {"agent_message_chunk", "agent_thought_chunk"}:
                        if first_delta_ms is None:
                            first_delta_ms = stamp
                        last_delta_ms = stamp
                        delta_stamps.append(stamp)
                        if session_update == "agent_thought_chunk":
                            saw_thought_delta = True
                    elif session_update in {"tool_call", "tool_call_update"} and isinstance(update, dict):
                        raw_id = update.get("toolCallId")
                        call_id = raw_id if isinstance(raw_id, str) and raw_id else "__default__"
                        tool_status = update.get("status")
                        if tool_status in {"completed", "failed", "cancelled"}:
                            started = open_tools.pop(call_id, None)
                            if started is not None and stamp >= started:
                                tool_intervals.append((started, stamp))
                                saw_completed_tool = True
                        else:
                            open_tools.setdefault(call_id, stamp)
        if kind == "exec.result" and isinstance(event.get("usage"), dict):
            usage = event["usage"]
            counts = normalize_usage({
                "prompt_tokens": usage.get("inputTokens"),
                "completion_tokens": usage.get("outputTokens"),
                "total_tokens": usage.get("totalTokens"),
                "prompt_tokens_details": {"cached_tokens": usage.get("cacheReadTokens")},
            })
            if any(value is not None for value in counts.values()):
                record = {"source": "mcode_exec_result", **counts}
                duration = event.get("durationMs")
                if type(duration) is int and duration > 0:
                    record["timing"] = {
                        "clock": "mcode_result_duration_ms",
                        "observation": "mcode_exec_result",
                        "generation_ms": duration,
                        "active_generation_ms": duration,
                        "idle_ms": 0,
                    }
                    output_tokens = counts.get("output_tokens")
                    if type(output_tokens) is int:
                        record["timing"]["output_tokens_per_second"] = round(output_tokens / (duration / 1000), 3)
                        record["timing"]["blended_output_tokens_per_second"] = record["timing"]["output_tokens_per_second"]
                records.append(record)
            continue
        if kind == "step_start":
            step_started_ms = stamp if type(stamp) is int else None
            continue
        if kind == "step_finish":
            part = event.get("part") if isinstance(event.get("part"), dict) else {}
            tokens = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
            cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
            raw = {
                "prompt_tokens": tokens.get("input"),
                "completion_tokens": tokens.get("output"),
                "total_tokens": tokens.get("total"),
                "prompt_tokens_details": {"cached_tokens": cache.get("read")},
                "completion_tokens_details": {"reasoning_tokens": tokens.get("reasoning")},
            }
            counts = normalize_usage(raw)
            if any(value is not None for value in counts.values()):
                record = {"source": "opencode_step_finish", **counts}
                start = step_started_ms
                if type(start) is int and type(stamp) is int and stamp > start:
                    window = stamp - start
                    record["timing"] = {
                        "clock": "opencode_event_timestamp_ms",
                        "observation": "opencode_step_bounds",
                        "generation_ms": window,
                        "active_generation_ms": window,
                        "idle_ms": 0,
                    }
                    output_tokens = counts.get("output_tokens")
                    if type(output_tokens) is int and window > 0:
                        record["timing"]["output_tokens_per_second"] = round(output_tokens / (window / 1000), 3)
                        record["timing"]["blended_output_tokens_per_second"] = record["timing"]["output_tokens_per_second"]
                records.append(record)
            step_started_ms = None
            continue
        if kind == "arena_retry":
            flush()
            continue
        raw = event.get("usage")
        if kind in TERMINAL_TRACE_EVENTS:
            name = event.get("event")
            if name == DSH_USAGE_EVENT and kind == "arena_dsh_trace":
                # dsh_web records the real per-step usage as ``event="usage"``
                # rows (see dsh_web._extract_token_usage).  Recognising only
                # terminal events dropped every one of them and made each
                # round fall back to the text estimate.  Everything else on a
                # trace row must stay ignored, so this is name-gated rather
                # than shape-gated.
                counts = normalize_usage(raw) if isinstance(raw, dict) else {}
                if any(value is not None for value in counts.values()):
                    records.append({"source": name, **counts})
                continue
            if name not in TERMINAL_TRACE_EVENTS[kind]:
                continue
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except ValueError:
                    continue
            kind = "turn.completed"
        if kind == "assistant":
            message = event.get("message")
            raw = message.get("usage") if isinstance(message, dict) else None
        if kind not in {"assistant", "result", "turn.completed", "acp_turn_complete"} or not isinstance(raw, dict):
            continue
        counts = normalize_usage(raw)
        if not any(value is not None for value in counts.values()):
            continue
        record = {"source": kind, **counts}
        if kind == "result":
            summary = record
        elif kind == "assistant":
            messages.append(record)
        else:
            # A terminal turn record closes the turn it belongs to, so its
            # timing window is already complete here. Reset per-turn timing
            # accumulators so subsequent turns in the same attempt do not
            # double-count earlier deltas.
            attach_timing(record, stamp if type(stamp) is int else last_acp_ms)
            records.append(record)
            reset_turn_timing()
    flush()
    totals = {
        key: sum(record[key] for record in records) if records and all(record[key] is not None for record in records) else None
        for key in ALIASES
    }
    # The reference runs report cache reads as ``cache_read_tokens``; keep that
    # spelling available next to the Anthropic one so a comparison script can
    # read either without knowing which harness produced the row.
    if totals.get("cached_input_tokens") is not None:
        totals["cache_read_tokens"] = totals["cached_input_tokens"]
    timing_totals = _sum_timing(records)
    status = "reported" if records else "unavailable"
    estimation = None
    if not records:
        estimation = estimate_usage(text_events)
        if estimation is not None:
            totals = estimation
            records = [{"source": "local_estimate", **estimation}]
            status = "estimated"
    destination = log_path.with_suffix(".usage.json")
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({
        "schema_version": 1,
        **metadata,
        "status": status,
        "estimation": (
            {
                "method": "cjk_1_ascii_4_chars_v1",
                "lower_bound": True,
                "limitations": "Provider system prompts, hidden tool schemas, and cache accounting are not observable.",
            }
            if estimation is not None
            else None
        ),
        "totals": totals,
        "timing": timing_totals,
        "records": records,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def _sum_timing(records: list[dict]) -> dict | None:
    """Roll per-turn generation windows up into one attempt-level rate."""
    windows = [
        record["timing"] for record in records
        if isinstance(record.get("timing"), dict)
    ]
    if not windows:
        return None
    window_ms = sum(
        window["generation_ms"] for window in windows
        if type(window.get("generation_ms")) is int
    )
    active_ms = sum(
        window["active_generation_ms"] for window in windows
        if type(window.get("active_generation_ms")) is int
    )
    tool_ms = sum(
        window["tool_execution_ms"] for window in windows
        if type(window.get("tool_execution_ms")) is int
    )
    output_tokens = sum(
        record.get("output_tokens") or 0 for record in records
        if isinstance(record.get("timing"), dict) and type(record.get("output_tokens")) is int
    )
    observations = {
        window.get("observation")
        for window in windows
        if isinstance(window.get("observation"), str)
    }
    observation = next(iter(observations)) if len(observations) == 1 else "mixed"
    rate_definition = _rate_definition_for(observation)
    summary = {
        "observation": observation,
        "generation_ms": window_ms,
        "active_generation_ms": active_ms,
        "tool_execution_ms": tool_ms,
        "idle_ms": max(0, window_ms - active_ms),
        "rate_definition": rate_definition,
    }
    if window_ms > 0:
        summary["blended_output_tokens_per_second"] = round(output_tokens / (window_ms / 1000), 3)
    if active_ms > 0:
        summary["output_tokens_per_second"] = round(output_tokens / (active_ms / 1000), 3)
    first = next(
        (window["time_to_first_delta_ms"] for window in windows
         if type(window.get("time_to_first_delta_ms")) is int),
        None,
    )
    if first is not None:
        summary["time_to_first_delta_ms"] = first
    return summary


def log_time_span(log_path: Path) -> float | None:
    """Wall-clock span of one attempt log, from the first to the last stamp.

    DSH reports its own per-turn elapsed seconds; ACP harnesses report nothing,
    so the only evidence of round duration is the stamp on the events the lane
    already persisted.
    """
    first = None
    last = None
    try:
        for line in _iter_decoded_lines(log_path):
            if '"ts_ms"' not in line:
                continue
            try:
                stamp = json.loads(line).get("ts_ms")
            except (ValueError, AttributeError):
                continue
            if type(stamp) is not int:
                continue
            if first is None:
                first = stamp
            last = stamp
    except OSError:
        return None
    if first is None or last is None or last < first:
        return None
    return (last - first) / 1000


def aggregate_usage(paths: list[Path]) -> dict:
    attempts = []
    statuses = set()
    totals = {key: 0 for key in ALIASES}
    known = {key: False for key in ALIASES}
    generation_ms = 0
    active_ms = 0
    tool_ms = 0
    output_tokens = 0
    timing_known = False
    observations: set[str] = set()
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        status = payload.get("status", "unavailable")
        statuses.add(status)
        counts = payload.get("totals") if isinstance(payload.get("totals"), dict) else {}
        for key in totals:
            value = counts.get(key)
            if type(value) is int and value >= 0:
                totals[key] += value
                known[key] = True
        timing = payload.get("timing") if isinstance(payload.get("timing"), dict) else None
        if timing is not None:
            if isinstance(timing.get("observation"), str):
                observations.add(timing["observation"])
            attempt_generation_ms = timing.get("generation_ms")
            if type(attempt_generation_ms) is int:
                generation_ms += attempt_generation_ms
                timing_known = True
            attempt_active_ms = timing.get("active_generation_ms")
            if type(attempt_active_ms) is int:
                active_ms += attempt_active_ms
            attempt_tool_ms = timing.get("tool_execution_ms")
            if type(attempt_tool_ms) is int:
                tool_ms += attempt_tool_ms
            attempt_output = counts.get("output_tokens")
            if type(attempt_output) is int:
                output_tokens += attempt_output
        attempts.append({
            "attempt_id": payload.get("attempt_id"),
            "round_position": payload.get("round_position"),
            "status": status,
            "totals": counts,
            "timing": timing,
        })
    available = statuses - {"unavailable"}
    status = (
        "unavailable"
        if not available
        else next(iter(available))
        if len(available) == 1 and "unavailable" not in statuses
        else "mixed"
    )
    totals_out = {
        key: totals[key] if known[key] else None
        for key in totals
    }
    if totals_out.get("cached_input_tokens") is not None:
        totals_out["cache_read_tokens"] = totals_out["cached_input_tokens"]
    timing_out = None
    if timing_known:
        observation = next(iter(observations)) if len(observations) == 1 else "mixed"
        timing_out = {
            "observation": observation,
            "generation_ms": generation_ms,
            "active_generation_ms": active_ms,
            "tool_execution_ms": tool_ms,
            "idle_ms": max(0, generation_ms - active_ms),
            "rate_definition": _rate_definition_for(observation),
        }
        if generation_ms > 0:
            timing_out["blended_output_tokens_per_second"] = round(
                output_tokens / (generation_ms / 1000), 3
            )
        if active_ms > 0:
            timing_out["output_tokens_per_second"] = round(
                output_tokens / (active_ms / 1000), 3
            )
    return {
        "schema_version": 1,
        "status": status,
        "totals": totals_out,
        "timing": timing_out,
        "attempts": attempts,
    }
