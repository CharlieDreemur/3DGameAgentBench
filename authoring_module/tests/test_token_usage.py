import json
from pathlib import Path
import tempfile
import unittest

from arena_authoring.services.token_usage import aggregate_usage, export_token_usage


class TokenUsageTests(unittest.TestCase):
    def export(self, events):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "attempt-test.jsonl"
            log.write_text("plain output\n" + "\n".join(json.dumps(e) for e in events), encoding="utf-8")
            result = export_token_usage(log, attempt_id="test")
            self.assertEqual(result.name, "attempt-test.usage.json")
            return json.loads(result.read_text(encoding="utf-8"))

    def test_summary_replaces_messages_and_retries_accumulate(self):
        result = self.export([
            {"type": "assistant", "message": {"usage": {"input_tokens": 10, "output_tokens": 2}}},
            {"type": "result", "usage": {"input_tokens": 30, "output_tokens": 4}},
            {"type": "arena_retry"},
            {"type": "result", "usage": {"input_tokens": 20, "output_tokens": 3}},
        ])
        self.assertEqual(result["totals"]["total_tokens"], 57)
        self.assertEqual(len(result["records"]), 2)

    def test_acp_turns_and_cache_counts(self):
        result = self.export([
            {"type": "acp_session_update", "update": {"sessionUpdate": "usage_update", "used": 9000}},
            {"type": "acp_turn_complete", "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120, "cachedReadTokens": 80}},
            {"type": "acp_turn_complete", "usage": {"inputTokens": 200, "outputTokens": 30, "totalTokens": 230, "cachedReadTokens": 150}},
        ])
        self.assertEqual(result["totals"]["total_tokens"], 350)
        self.assertEqual(result["totals"]["cached_input_tokens"], 230)

    def test_acp_prompt_response_cache_keys_are_read(self):
        # MiniMax Code answers an ACP prompt with snake_case counts; without the
        # aliases the whole run reported cached_input_tokens as null.
        result = self.export([
            {
                "type": "acp_turn_complete",
                "usage": {
                    "input_tokens": 18196,
                    "output_tokens": 3,
                    "total_tokens": 21103,
                    "cached_read_tokens": 2904,
                    "thought_tokens": 7,
                },
            },
        ])
        self.assertEqual(result["totals"]["cached_input_tokens"], 2904)
        self.assertEqual(result["totals"]["cache_read_tokens"], 2904)
        self.assertEqual(result["totals"]["reasoning_tokens"], 7)

    def test_acp_turn_timing_separates_streaming_from_tool_time(self):
        result = self.export([
            {"type": "arena_user_message", "content": "build it", "ts_ms": 1_000},
            {"type": "acp_session_update", "ts_ms": 3_000,
             "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "think"}}},
            {"type": "acp_session_update", "ts_ms": 4_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "a"}}},
            {"type": "acp_session_update", "ts_ms": 5_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "b"}}},
            {"type": "acp_session_update", "ts_ms": 9_000,
             "update": {"sessionUpdate": "tool_call_update", "status": "in_progress", "toolCallId": "t1"}},
            {"type": "acp_session_update", "ts_ms": 13_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "done"}}},
            {"type": "acp_turn_complete", "ts_ms": 14_000,
             "usage": {"input_tokens": 100, "output_tokens": 500, "total_tokens": 600}},
        ])
        turn = result["records"][0]["timing"]
        self.assertEqual(turn["generation_ms"], 10_000)
        self.assertEqual(turn["time_to_first_delta_ms"], 2_000)
        # 3s -> 4s -> 5s streamed; the 8s gap across the tool call is idle time.
        self.assertEqual(turn["active_generation_ms"], 2_000)
        self.assertEqual(turn["idle_ms"], 8_000)
        self.assertEqual(turn["output_tokens_per_second"], 250.0)
        self.assertEqual(turn["blended_output_tokens_per_second"], 50.0)
        self.assertEqual(result["timing"]["output_tokens_per_second"], 250.0)
        self.assertEqual(result["timing"]["blended_output_tokens_per_second"], 50.0)

    def test_consecutive_acp_turns_reset_timing_window(self):
        result = self.export([
            {"type": "arena_user_message", "content": "turn 1", "ts_ms": 1_000},
            {"type": "acp_session_update", "ts_ms": 2_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "a"}}},
            {"type": "acp_session_update", "ts_ms": 4_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "b"}}},
            {"type": "acp_turn_complete", "ts_ms": 4_500,
             "usage": {"input_tokens": 50, "output_tokens": 200, "total_tokens": 250}},
            {"type": "arena_user_message", "content": "turn 2", "ts_ms": 10_000},
            {"type": "acp_session_update", "ts_ms": 11_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "c"}}},
            {"type": "acp_session_update", "ts_ms": 12_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "d"}}},
            {"type": "acp_turn_complete", "ts_ms": 12_500,
             "usage": {"input_tokens": 60, "output_tokens": 100, "total_tokens": 160}},
        ])
        self.assertEqual(len(result["records"]), 2)
        t1, t2 = result["records"][0]["timing"], result["records"][1]["timing"]
        self.assertEqual(t1["generation_ms"], 2_000)
        self.assertEqual(t1["active_generation_ms"], 2_000)
        self.assertEqual(t2["generation_ms"], 1_000)
        self.assertEqual(t2["active_generation_ms"], 1_000)
        self.assertEqual(result["timing"]["generation_ms"], 3_000)
        self.assertEqual(result["timing"]["active_generation_ms"], 3_000)
        self.assertEqual(result["timing"]["output_tokens_per_second"], 100.0)

    def test_lost_terminal_turn_does_not_leak_into_the_next_window(self):
        # A corrupted log can drop one turn's acp_turn_complete. The next
        # prompt must start a fresh window instead of re-counting the lost
        # turn's deltas and tool spans.
        result = self.export([
            {"type": "acp_turn_start", "session_id": "s1", "ts_ms": 1_000},
            {"type": "acp_session_update", "ts_ms": 3_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "a"}}},
            {"type": "acp_session_update", "ts_ms": 5_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "b"}}},
            # turn 1's acp_turn_complete is missing
            {"type": "acp_turn_start", "session_id": "s1", "ts_ms": 10_000},
            {"type": "acp_session_update", "ts_ms": 12_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "c"}}},
            {"type": "acp_session_update", "ts_ms": 14_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "d"}}},
            {"type": "acp_turn_complete", "ts_ms": 15_000,
             "usage": {"input_tokens": 60, "output_tokens": 100, "total_tokens": 160}},
        ])
        self.assertEqual(len(result["records"]), 1)
        timing = result["records"][0]["timing"]
        self.assertEqual(timing["turn_started_ms"], 10_000)
        self.assertEqual(timing["generation_ms"], 2_000)
        self.assertEqual(timing["active_generation_ms"], 2_000)
        self.assertEqual(timing["observation"], "acp_session_updates")
        self.assertEqual(result["timing"]["generation_ms"], 2_000)

    def test_mcode_exec_result_reports_tokens_and_duration(self):
        # mcode prints one exec.result line with real counts and the turn's duration; the
        # harness redaction used to rewrite its type to "[redacted].result", which dropped
        # every MiniMax round back to the labelled CJK estimate.
        result = self.export([
            {"type": "arena_user_message", "content": "build it"},
            {"type": "exec.result", "status": "succeeded", "sessionId": "mvs_1", "durationMs": 120_000,
             "usage": {"inputTokens": 18196, "outputTokens": 197627, "totalTokens": 11112014,
                       "cacheReadTokens": 2904}},
        ])
        self.assertEqual(result["status"], "reported")
        self.assertEqual(result["totals"]["output_tokens"], 197627)
        self.assertEqual(result["totals"]["total_tokens"], 11112014)
        self.assertEqual(result["totals"]["cached_input_tokens"], 2904)
        self.assertEqual(result["timing"]["generation_ms"], 120_000)
        self.assertAlmostEqual(result["timing"]["output_tokens_per_second"], round(197627 / 120, 3))

    def test_mcode_failed_result_still_reports_the_usage_it_carried(self):
        result = self.export([
            {"type": "exec.result", "status": "failed", "durationMs": 90_000,
             "usage": {"inputTokens": 5000, "outputTokens": 0, "totalTokens": 5000}},
            {"type": "arena_retry"},
            {"type": "exec.result", "status": "succeeded", "durationMs": 60_000,
             "usage": {"inputTokens": 6000, "outputTokens": 700, "totalTokens": 6700}},
        ])
        self.assertEqual(result["status"], "reported")
        self.assertEqual(result["totals"]["input_tokens"], 11000)
        self.assertEqual(result["totals"]["output_tokens"], 700)

    def test_untimed_logs_report_no_timing(self):
        result = self.export([
            {"type": "acp_turn_complete", "usage": {"input_tokens": 10, "output_tokens": 2}},
        ])
        self.assertIsNone(result["timing"])
        self.assertNotIn("timing", result["records"][0])

    def test_acp_silent_thinking_and_tool_steps_use_turn_minus_tool_spans(self):
        # Antigravity ACP (agy acp) emits coarse thought summaries and generates
        # write_file/edit_file tool-call code without streaming deltas, emitting
        # agent_message_chunk only for the short trailing confirmation. Dividing
        # all output tokens by the 800 ms trailing text stream would overstate
        # speed by an order of magnitude; subtracting tool_call execution spans
        # from the prompt turn window measures the real model inference duration.
        result = self.export([
            {"type": "arena_user_message", "content": "build game", "ts_ms": 1_000},
            {"type": "acp_turn_start", "session_id": "s1", "ts_ms": 4_000},
            {"type": "acp_session_update", "ts_ms": 9_000,
             "update": {"sessionUpdate": "tool_call", "status": "in_progress", "toolCallId": "write-1"}},
            {"type": "acp_session_update", "ts_ms": 11_000,
             "update": {"sessionUpdate": "tool_call_update", "status": "completed", "toolCallId": "write-1"}},
            {"type": "acp_session_update", "ts_ms": 23_200,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Created "}}},
            {"type": "acp_session_update", "ts_ms": 24_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "index.html."}}},
            {"type": "acp_turn_complete", "ts_ms": 24_000,
             "usage": {
                 "inputTokens": 16_000,
                 "outputTokens": 900,
                 "thoughtTokens": 300,
                 "cachedReadTokens": 12_000,
                 "cachedWriteTokens": 0,
                 "totalTokens": 28_900,
             }},
        ])
        self.assertEqual(result["totals"]["input_tokens"], 16_000)
        self.assertEqual(result["totals"]["output_tokens"], 900)
        self.assertEqual(result["totals"]["reasoning_tokens"], 300)
        self.assertEqual(result["totals"]["cached_input_tokens"], 12_000)
        self.assertEqual(result["totals"]["cache_read_tokens"], 12_000)
        turn = result["records"][0]["timing"]
        self.assertEqual(turn["observation"], "acp_turn_minus_tool_spans")
        # Prompt dispatched at 4s (excluding 3s cold-start), finished at 24s -> 20s turn.
        self.assertEqual(turn["turn_started_ms"], 4_000)
        self.assertEqual(turn["generation_ms"], 20_000)
        # Tool ran from 9s to 11s (2s), so model inference took 18s -> 900 / 18s = 50 tok/s.
        self.assertEqual(turn["tool_execution_ms"], 2_000)
        self.assertEqual(turn["active_generation_ms"], 18_000)
        self.assertEqual(turn["idle_ms"], 2_000)
        self.assertEqual(turn["output_tokens_per_second"], 50.0)
        self.assertEqual(turn["blended_output_tokens_per_second"], 45.0)
        self.assertEqual(result["timing"]["output_tokens_per_second"], 50.0)
        self.assertEqual(result["timing"]["tool_execution_ms"], 2_000)

    def test_single_chunk_acp_turn_still_reports_output_rate(self):
        result = self.export([
            {"type": "acp_turn_start", "session_id": "s1", "ts_ms": 2_000},
            {"type": "acp_session_update", "ts_ms": 4_400,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OK"}}},
            {"type": "acp_turn_complete", "ts_ms": 4_500,
             "usage": {"inputTokens": 100, "outputTokens": 25, "totalTokens": 125}},
        ])
        turn = result["records"][0]["timing"]
        self.assertEqual(turn["generation_ms"], 2_500)
        self.assertEqual(turn["active_generation_ms"], 2_500)
        self.assertEqual(turn["output_tokens_per_second"], 10.0)

    def test_unavailable_is_not_zero_and_invalid_counts_are_ignored(self):
        result = self.export([{"type": "result", "usage": {"input_tokens": True, "output_tokens": -1}}])
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["totals"]["total_tokens"])

    def test_failed_turn_keeps_reported_usage_without_final_result(self):
        result = self.export([{"type": "assistant", "message": {"usage": {"input_tokens": 10, "output_tokens": 2}}}])
        self.assertEqual(result["totals"]["total_tokens"], 12)

    def test_zcode_terminal_trace_usage(self):
        result = self.export([{
            "type": "arena_zcode_trace", "event": "turn.completed",
            "usage": json.dumps({"prompt_tokens": 10, "completion_tokens": 3}),
        }])
        self.assertEqual(result["totals"]["total_tokens"], 13)

    def test_missing_provider_usage_gets_labeled_local_estimate(self):
        result = self.export([
            {"type": "arena_user_message", "content": "Build breakfast table"},
            {
                "type": "acp_session_update",
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "需要先创建场景"},
                },
            },
            {
                "type": "acp_session_update",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Done"},
                },
            },
        ])

        self.assertEqual(result["status"], "estimated")
        self.assertTrue(result["estimation"]["lower_bound"])
        self.assertGreater(result["totals"]["total_tokens"], 0)

    def test_game_aggregate_marks_reported_and_estimated_attempts_mixed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reported = root / "reported.usage.json"
            estimated = root / "estimated.usage.json"
            reported.write_text(json.dumps({
                "attempt_id": "reported",
                "status": "reported",
                "totals": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            }), encoding="utf-8")
            estimated.write_text(json.dumps({
                "attempt_id": "estimated",
                "status": "estimated",
                "totals": {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
            }), encoding="utf-8")

            result = aggregate_usage([reported, estimated])

        self.assertEqual(result["status"], "mixed")
        self.assertEqual(result["totals"]["total_tokens"], 23)

    def test_gpt6_registered_for_evaluation_and_authoring(self):
        from app.config import get_harness_spec
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        self.assertIn("gpt-6-astra", get_harness_spec("codex+gpt-6-astra").args_template)
        specs = {spec.id: spec for spec in AUTHORING_ADAPTER_SPECS}
        self.assertEqual(specs["codex+gpt-6-astra"].acp_model_id, "gpt-6-astra")
        self.assertFalse(any(name.startswith("codex-acp+") for name in specs))
        from arena_authoring.services.authoring_adapters import get_authoring_adapter_spec
        legacy = get_authoring_adapter_spec("codex-acp+gpt-6-astra")
        self.assertEqual(legacy.acp_model_id, "gpt-6-astra")

    def _mimo_log(self, directory: Path, frames: list[dict]) -> Path:
        """Write a log exactly the way the MiMo lane writes one.

        Frames go through the real ``normalize_trace_frame`` and are wrapped in
        the same ``arena_mimo_trace`` envelope ``authoring_execution`` uses, so
        this exercises the production shape rather than a hand-written row the
        pipeline could never emit.
        """
        from arena_authoring.services.mimo import normalize_trace_frame

        log = directory / "attempt-mimo.jsonl"
        lines = [json.dumps({
            "type": "arena_user_message", "role": "user", "content": "build the game",
        })]
        for frame in frames:
            row = normalize_trace_frame(frame)
            if row is not None:
                lines.append(json.dumps({"type": "arena_mimo_trace", **row}, ensure_ascii=False))
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return log

    def test_mimo_turn_usage_is_collected_from_its_real_trace_rows(self):
        # MiMo's terminal SSE events are idle/error/closed; it never emits a
        # "turn.completed" event, and its usage counts only survive as a real
        # mapping because normalize_trace_frame lifts them out of ``data``.
        with tempfile.TemporaryDirectory() as directory:
            log = self._mimo_log(Path(directory), [
                {"event": "meta", "data": {"api": 1}},
                {"event": "busy", "data": {}},
                {"event": "ui", "data": {"ui": {"kind": "text", "text": "done"}}},
                {"event": "idle", "data": {"usage": {"input_tokens": 120, "output_tokens": 30}}},
            ])
            destination = export_token_usage(log, attempt_id="attempt-mimo", round_position=1)
            payload = json.loads(destination.read_text(encoding="utf-8"))

        self.assertEqual(payload["status"], "reported")
        self.assertIsNone(payload["estimation"])
        self.assertEqual(payload["totals"]["input_tokens"], 120)
        self.assertEqual(payload["totals"]["output_tokens"], 30)
        self.assertEqual(payload["totals"]["total_tokens"], 150)
        self.assertEqual([record["source"] for record in payload["records"]], ["turn.completed"])

    def test_a_mimo_error_terminal_also_reports_the_usage_it_carried(self):
        with tempfile.TemporaryDirectory() as directory:
            log = self._mimo_log(Path(directory), [
                {"event": "error", "data": {"text": "exploded", "usage": {"total_tokens": 42}}},
            ])
            payload = json.loads(
                export_token_usage(log, attempt_id="attempt-mimo").read_text(encoding="utf-8")
            )

        self.assertEqual(payload["status"], "reported")
        self.assertEqual(payload["totals"]["total_tokens"], 42)

    def test_a_mimo_turn_without_reported_usage_falls_back_to_a_labeled_estimate(self):
        # This is the sanctioned fallback: whether MiMo reports usage at all is
        # unknown, and an honest "estimated" must not regress into a false
        # "reported" zero.
        with tempfile.TemporaryDirectory() as directory:
            log = self._mimo_log(Path(directory), [
                {"event": "busy", "data": {}},
                {"event": "ui", "data": {"ui": {"kind": "text", "text": "done"}}},
                {"event": "idle", "data": {}},
            ])
            payload = json.loads(
                export_token_usage(log, attempt_id="attempt-mimo").read_text(encoding="utf-8")
            )

        self.assertEqual(payload["status"], "estimated")
        self.assertTrue(payload["estimation"]["lower_bound"])
        self.assertGreater(payload["totals"]["total_tokens"], 0)
        self.assertEqual([record["source"] for record in payload["records"]], ["local_estimate"])

    def test_the_mimo_terminal_event_names_stay_in_step_with_the_adapter(self):
        from arena_authoring.services import mimo, token_usage

        # The exporter mirrors these names rather than importing the adapter,
        # so a rename there must not silently reopen the dead branch.
        self.assertEqual(token_usage.MIMO_TERMINAL_EVENTS, mimo.TERMINAL_EVENTS)
        self.assertLessEqual(
            mimo.TERMINAL_EVENTS,
            token_usage.TERMINAL_TRACE_EVENTS["arena_mimo_trace"],
        )

    def test_the_dsh_step_usage_row_name_stays_in_step_with_the_runner(self):
        from arena_authoring.services import dsh_web, token_usage

        # Same mirroring rule: dsh_web writes the per-step usage rows and the
        # exporter recognises them by name.  When the two drift apart every
        # round silently falls back to the text estimate.
        self.assertEqual(token_usage.DSH_USAGE_EVENT, dsh_web.USAGE_TRACE_EVENT)

    def test_zcode_and_dsh_gates_are_unchanged_by_the_mimo_event_names(self):
        from arena_authoring.services import token_usage

        for kind in ("arena_zcode_trace", "arena_dsh_trace"):
            self.assertEqual(
                token_usage.TERMINAL_TRACE_EVENTS[kind],
                frozenset({"turn.completed", "turn.failed"}),
                kind,
            )
        # A zcode row named after a MiMo terminal event must still be ignored.
        result = self.export([{
            "type": "arena_zcode_trace", "event": "idle",
            "usage": {"input_tokens": 10, "output_tokens": 3},
        }])
        self.assertEqual(result["status"], "unavailable")

    def test_non_acp_harnesses_with_retry_stamps_do_not_get_fake_acp_timing(self):
        cli_result = self.export([
            {"type": "arena_user_message", "content": "build it", "ts_ms": 1_000},
            {"type": "result", "usage": {"input_tokens": 100, "output_tokens": 40}},
            {"type": "arena_retry", "retry_number": 1, "reason": "exit_1", "ts_ms": 5_000},
            {"type": "result", "usage": {"input_tokens": 120, "output_tokens": 60}},
        ])
        self.assertEqual(cli_result["totals"]["output_tokens"], 100)
        self.assertIsNone(cli_result["timing"])
        for record in cli_result["records"]:
            self.assertNotIn("timing", record)

        zcode_result = self.export([
            {"type": "arena_user_message", "content": "build it", "ts_ms": 1_000},
            {
                "type": "arena_zcode_trace",
                "event": "turn.failed",
                "ts_ms": 4_000,
                "usage": {"prompt_tokens": 80, "completion_tokens": 20},
            },
            {"type": "arena_retry", "retry_number": 1, "reason": "timeout", "ts_ms": 5_000},
            {
                "type": "arena_zcode_trace",
                "event": "turn.completed",
                "usage": {"prompt_tokens": 150, "completion_tokens": 50},
            },
        ])
        self.assertEqual(zcode_result["totals"]["output_tokens"], 70)
        self.assertIsNone(zcode_result["timing"])
        for record in zcode_result["records"]:
            self.assertNotIn("timing", record)

    def test_streaming_acp_turn_with_silent_tool_call_keeps_delta_observation(self):
        events = [
            {"type": "arena_user_message", "content": "inspect and build", "ts_ms": 500},
            {"type": "acp_turn_start", "session_id": "s1", "ts_ms": 1_000},
            # Initial quick tool call with no preceding text/thought delta.
            {"type": "acp_session_update", "ts_ms": 1_400,
             "update": {"sessionUpdate": "tool_call", "status": "in_progress", "toolCallId": "read-1"}},
            {"type": "acp_session_update", "ts_ms": 2_400,
             "update": {"sessionUpdate": "tool_call_update", "status": "completed", "toolCallId": "read-1"}},
        ]
        for stamp in range(3_000, 13_001, 1_000):
            events.append({
                "type": "acp_session_update",
                "ts_ms": stamp,
                "update": {
                    "sessionUpdate": "agent_thought_chunk" if stamp == 3_000 else "agent_message_chunk",
                    "content": {"type": "text", "text": "chunk"},
                },
            })
        events.extend([
            # Second silent tool call mid-turn (longer than the 5s streaming gap).
            {"type": "acp_session_update", "ts_ms": 13_500,
             "update": {"sessionUpdate": "tool_call", "status": "in_progress", "toolCallId": "cmd-1"}},
            {"type": "acp_session_update", "ts_ms": 19_500,
             "update": {"sessionUpdate": "tool_call_update", "status": "completed", "toolCallId": "cmd-1"}},
            {"type": "acp_session_update", "ts_ms": 20_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "done "}}},
            {"type": "acp_session_update", "ts_ms": 22_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "ok"}}},
            {"type": "acp_turn_complete", "ts_ms": 22_200,
             "usage": {"inputTokens": 500, "outputTokens": 1_200, "thoughtTokens": 200, "totalTokens": 1_700}},
        ])
        result = self.export(events)
        turn = result["records"][0]["timing"]
        self.assertEqual(turn["observation"], "acp_session_updates")
        self.assertEqual(turn["active_generation_ms"], 12_000)
        self.assertEqual(turn["output_tokens_per_second"], 100.0)
        self.assertEqual(result["timing"]["observation"], "acp_session_updates")

    def test_corrupt_mid_log_progress_delta_does_not_double_count_earlier_turns(self):
        from arena_authoring.services.attempt_logs import HEADER

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "attempt-compact.jsonl"
            lines = [
                HEADER,
                json.dumps({
                    "type": "acp_turn_complete",
                    "usage": {"inputTokens": 600, "outputTokens": 400, "totalTokens": 1_000},
                }),
                json.dumps({
                    "type": "acp_session_update",
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "status": "in_progress",
                        "toolCallId": "t1",
                        "rawOutput": "x" * 200,
                    },
                }),
                '{"type":"arena_tool_progress_delta","prefix":99999,"suffix":0,"middle":"broken"}',
                json.dumps({
                    "type": "acp_turn_complete",
                    "usage": {"inputTokens": 600, "outputTokens": 400, "totalTokens": 1_000},
                }),
            ]
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            payload = json.loads(export_token_usage(log, attempt_id="compact").read_text(encoding="utf-8"))

        self.assertEqual(len(payload["records"]), 2)
        self.assertEqual(payload["totals"]["total_tokens"], 2_000)

    def test_mixed_observation_timing_uses_mixed_rate_definition(self):
        from arena_authoring.services.token_usage import (
            _DELTA_RATE_DEFINITION,
            _MIXED_RATE_DEFINITION,
            _TURN_MINUS_TOOLS_RATE_DEFINITION,
        )

        result = self.export([
            {"type": "acp_turn_start", "session_id": "s1", "ts_ms": 1_000},
            {"type": "acp_session_update", "ts_ms": 2_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "a"}}},
            {"type": "acp_session_update", "ts_ms": 4_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "b"}}},
            {"type": "acp_turn_complete", "ts_ms": 4_200,
             "usage": {"inputTokens": 50, "outputTokens": 200, "totalTokens": 250}},
            {"type": "acp_turn_start", "session_id": "s1", "ts_ms": 10_000},
            {"type": "acp_session_update", "ts_ms": 12_000,
             "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "ok"}}},
            {"type": "acp_turn_complete", "ts_ms": 12_500,
             "usage": {"inputTokens": 50, "outputTokens": 50, "totalTokens": 100}},
        ])
        self.assertEqual(result["timing"]["observation"], "mixed")
        self.assertEqual(result["timing"]["rate_definition"], _MIXED_RATE_DEFINITION)
        self.assertNotIn(
            result["timing"]["rate_definition"],
            {_DELTA_RATE_DEFINITION, _TURN_MINUS_TOOLS_RATE_DEFINITION},
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a1.usage.json"
            second = root / "a2.usage.json"
            first.write_text(json.dumps({
                "attempt_id": "a1",
                "status": "reported",
                "totals": {"input_tokens": 50, "output_tokens": 200, "total_tokens": 250},
                "timing": {
                    "observation": "acp_session_updates",
                    "generation_ms": 2_000,
                    "active_generation_ms": 2_000,
                    "tool_execution_ms": 0,
                },
            }), encoding="utf-8")
            second.write_text(json.dumps({
                "attempt_id": "a2",
                "status": "reported",
                "totals": {"input_tokens": 50, "output_tokens": 50, "total_tokens": 100},
                "timing": {
                    "observation": "acp_turn_minus_tool_spans",
                    "generation_ms": 2_500,
                    "active_generation_ms": 2_500,
                    "tool_execution_ms": 0,
                },
            }), encoding="utf-8")
            aggregated = aggregate_usage([first, second])

        self.assertEqual(aggregated["timing"]["observation"], "mixed")
        self.assertEqual(aggregated["timing"]["rate_definition"], _MIXED_RATE_DEFINITION)
