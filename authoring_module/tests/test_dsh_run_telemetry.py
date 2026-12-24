"""Regression tests for dsh run telemetry and service resilience.

Two separate concerns are covered here:

* The run record must state what actually ran (preset variant, model, context
  window, reasoning effort) and how long it took, and token usage must come
  from the gateway rather than a text estimate.
* A dsh service that dies, or is left behind by an earlier run, must not turn
  one outage into a whole batch of failed rounds.

The usage tests deliberately drive dsh's *observed* payload shape rather than a
literal event name, because dsh has already moved token counts between
``data.usage``, ``data.chunk.usage`` and ``data.stream[].chunk.usage``.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arena_authoring.services import authoring_results, dsh_web, token_usage


def _event(event_type: str, data: dict) -> dict:
    return {"type": event_type, "seq": 1, "data": data}


# --- token usage ---------------------------------------------------------

# The nesting dsh 0.1.7-rc.2 actually emits, captured from a real session log.
_DEEPSEEK_NESTED = _event("assistant/attempt", {
    "turn": 1, "step": 1,
    "stream": [{"type": "chunk", "chunk": {"type": "usage", "usage": {
        "inputTokens": 1574, "outputTokens": 14011,
        "cacheReadTokens": 512, "cacheWriteTokens": 7, "totalTokens": 16097,
    }}}],
})

_ANTHROPIC_FLAT = _event("assistant", {
    "message": {"usage": {
        "input_tokens": 100, "output_tokens": 200,
        "cachedReadTokens": 40, "cachedWriteTokens": 5,
    }},
})


class TestExtractTokenUsage:
    def test_finds_usage_at_dsh_current_nesting(self):
        assert dsh_web._extract_token_usage(_DEEPSEEK_NESTED["data"]) == {
            "inputTokens": 1574, "outputTokens": 14011,
            "cacheReadTokens": 512, "cacheWriteTokens": 7, "totalTokens": 16097,
        }

    def test_finds_flat_usage(self):
        assert dsh_web._extract_token_usage(_ANTHROPIC_FLAT["data"]) is not None

    @pytest.mark.parametrize("data", [
        {"turn": 1, "step": 3, "name": "bash", "arguments": "ls -la"},
        {"text": "the answer is 42 tokens"},
        {"seq": 7, "reason": {"kind": "error"}},
        {},
    ])
    def test_ignores_non_usage_payloads(self, data):
        assert dsh_web._extract_token_usage(data) is None

    def test_rejects_non_mapping_scalars(self):
        assert dsh_web._extract_token_usage("usage: 100") is None
        assert dsh_web._extract_token_usage(42) is None
        assert dsh_web._extract_token_usage(None) is None

    def test_walks_lists_because_stream_arrays_carry_the_usage(self):
        # dsh 0.1.7-rc.2 puts the counts under data.stream[].chunk.usage, so a
        # list is a container to search, not a payload to reject.
        assert dsh_web._extract_token_usage(
            [{"chunk": {"usage": {"inputTokens": 8, "outputTokens": 9}}}]
        ) == {"inputTokens": 8, "outputTokens": 9}

    def test_bounded_depth_does_not_walk_forever(self):
        deep = current = {}
        for _ in range(dsh_web._USAGE_SEARCH_DEPTH + 5):
            current["child"] = {}
            current = current["child"]
        current["inputTokens"] = 5
        assert dsh_web._extract_token_usage(deep) is None


class TestNormalizeUsageSpellings:
    """DeepSeek says ``cache*Tokens``; Anthropic says ``cached*Tokens``.

    Listing only the Anthropic spelling silently reported every DeepSeek
    round's cached tokens as null.
    """

    def test_deepseek_cache_tokens(self):
        counts = token_usage.normalize_usage({
            "inputTokens": 1574, "outputTokens": 14011,
            "cacheReadTokens": 512, "cacheWriteTokens": 7, "totalTokens": 16097,
        })
        assert counts["cached_input_tokens"] == 512
        assert counts["cache_write_tokens"] == 7
        assert counts["total_tokens"] == 16097

    def test_anthropic_cache_tokens_still_match(self):
        counts = token_usage.normalize_usage({
            "input_tokens": 100, "output_tokens": 200,
            "cachedReadTokens": 40, "cachedWriteTokens": 5,
        })
        assert counts["cached_input_tokens"] == 40
        assert counts["cache_write_tokens"] == 5

    def test_deepseek_reasoning_tokens(self):
        counts = token_usage.normalize_usage({"inputTokens": 1, "reasoningTokens": 9})
        assert counts["reasoning_tokens"] == 9


class TestExportReportsRealUsage:
    def test_status_is_reported_not_estimated(self, tmp_path):
        log = tmp_path / "attempt.jsonl"
        usage = dsh_web._extract_token_usage(_DEEPSEEK_NESTED["data"])
        log.write_text("\n".join([
            json.dumps({"type": "arena_user_message", "content": "go"}),
            json.dumps({"type": "arena_dsh_trace", "seq": 1,
                        "event": "turn.completed", "usage": usage}),
        ]), encoding="utf-8")

        written = json.loads(token_usage.export_token_usage(log).read_text())

        assert written["status"] == "reported"
        assert written["totals"]["input_tokens"] == 1574
        assert written["totals"]["output_tokens"] == 14011
        assert written["totals"]["cached_input_tokens"] == 512

    def test_the_step_usage_rows_dsh_actually_writes_are_recorded(self, tmp_path):
        """``read_trace`` labels each step's usage row ``event="usage"``.

        Regression: the exporter recognised only ``turn.completed`` on an
        ``arena_dsh_trace`` row, so every row the runner actually produced was
        dropped and each round fell back to the text estimate — the archived
        ``token-usage.json`` said ``estimated`` with ``output_tokens`` 0 even
        though the real counts were sitting in the attempt log.
        """
        log = tmp_path / "attempt.jsonl"
        usage = dsh_web._extract_token_usage(_DEEPSEEK_NESTED["data"])
        log.write_text("\n".join([
            json.dumps({"type": "arena_user_message", "content": "go"}),
            json.dumps({"type": "arena_dsh_trace", "seq": 1,
                        "event": dsh_web.USAGE_TRACE_EVENT, "usage": usage}),
        ]), encoding="utf-8")

        written = json.loads(token_usage.export_token_usage(log).read_text())

        assert written["status"] == "reported"
        assert written["totals"]["input_tokens"] == 1574
        assert written["totals"]["cached_input_tokens"] == 512
        assert written["records"][0]["source"] == dsh_web.USAGE_TRACE_EVENT

    def test_step_usage_rows_accumulate_across_a_turn(self, tmp_path):
        """One turn writes many step rows; the attempt total is their sum."""
        log = tmp_path / "attempt.jsonl"
        usage = dsh_web._extract_token_usage(_DEEPSEEK_NESTED["data"])
        log.write_text("\n".join([
            json.dumps({"type": "arena_dsh_trace", "seq": seq,
                        "event": dsh_web.USAGE_TRACE_EVENT, "usage": usage})
            for seq in (1, 2, 3)
        ]), encoding="utf-8")

        written = json.loads(token_usage.export_token_usage(log).read_text())

        assert written["status"] == "reported"
        assert written["totals"]["input_tokens"] == 3 * 1574
        assert written["totals"]["output_tokens"] == 3 * 14011

    def test_an_unknown_trace_row_is_still_ignored(self, tmp_path):
        """Only the known step row opens the gate; other names stay ignored."""
        log = tmp_path / "attempt.jsonl"
        log.write_text(json.dumps({
            "type": "arena_dsh_trace", "seq": 1, "event": "something_else",
            "usage": {"input_tokens": 10, "output_tokens": 3},
        }), encoding="utf-8")

        written = json.loads(token_usage.export_token_usage(log).read_text())

        assert written["status"] != "reported"


# --- run record ----------------------------------------------------------

class TestRunRecord:
    def _log(self, tmp_path, **extra):
        log = tmp_path / "attempt.jsonl"
        log.write_text("\n".join([
            json.dumps({"type": "arena_user_message", "content": "go"}),
            json.dumps({"type": "arena_session_continuity", "mode": "native_resumed",
                        "session_id": "s2", "previous_session_id": "s1", "reason": None}),
            json.dumps({
                "type": "arena_dsh_turn", "session_id": "s", "preset": "minimal",
                "seq": 9, "round_position": 3, "reason": "completed",
                "elapsed_seconds": 1832.44,
                "model": {"provider": "deepseek-official", "id": "deepseek-v4-flash"},
            }),
            json.dumps({"type": "arena_dsh_service_config", "binary_version": "0.1.7-rc.2",
                        "config": {"status": "reported", "llm": {"reasoning_effort": "max"}}}),
        ] + [json.dumps(item) for item in extra.get("lines", [])]), encoding="utf-8")
        return log

    def test_elapsed_is_keyed_by_round(self, tmp_path):
        elapsed, _ = authoring_results._elapsed_and_config([self._log(tmp_path)])
        assert elapsed == {3: 1832.44}

    def test_collects_preset_model_and_service_config(self, tmp_path):
        _, config = authoring_results._elapsed_and_config([self._log(tmp_path)])
        assert config["preset"] == "minimal"
        assert config["model"] == {"provider": "deepseek-official", "id": "deepseek-v4-flash"}
        assert config["binary_version"] == "0.1.7-rc.2"
        assert config["service"]["llm"]["reasoning_effort"] == "max"

    def test_harness_run_comes_from_lane_snapshot(self, tmp_path):
        elapsed, _ = authoring_results._elapsed_and_config([self._log(tmp_path)])
        record = authoring_results._harness_run(elapsed, {
            "execution_mode": "dsh_session", "binary": "dsh",
            "probe": {"version": "0.1.7-rc.2"},
            "selected_model_provider": "deepseek-official",
            "selected_model_id": "deepseek-v4-flash",
            "dsh_preset": "minimal",
        })
        assert record["dsh_preset"] == "minimal"
        assert record["model"] == "deepseek-v4-flash"
        assert record["binary_version"] == "0.1.7-rc.2"
        assert record["elapsed_seconds_by_round"] == {3: 1832.44}

    def test_continuity_reads_and_tolerates_missing_file(self, tmp_path):
        log = self._log(tmp_path)
        assert authoring_results._continuity(log) == [{
            "mode": "native_resumed", "session_id": "s2",
            "previous_session_id": "s1", "reason": None,
        }]
        assert authoring_results._continuity(tmp_path / "absent.jsonl") == []

    def test_config_unavailable_is_reported_not_guessed(self, tmp_path):
        log = tmp_path / "attempt.jsonl"
        log.write_text(json.dumps({
            "type": "arena_dsh_service_config", "binary_version": None,
            "config": {"status": "unavailable", "reason": "dsh not on PATH"},
        }), encoding="utf-8")
        _, config = authoring_results._elapsed_and_config([log])
        assert config["service"]["status"] == "unavailable"


# --- service resilience --------------------------------------------------

class TestServiceState:
    def test_stale_state_is_retired_when_probe_fails(self, tmp_path, monkeypatch):
        """A dead service must not make every later lane re-probe and race.

        Each racing lane that loses the port spawn failed its round with
        service_unreachable even though a healthy service was up seconds
        later, so the record is moved aside once its probe fails.
        """
        manager = dsh_web._DshWebServiceManager()
        home = tmp_path / "dsh-home"
        home.mkdir()
        (home / ".arena-web-state.json").write_text(
            json.dumps({"port": 3082, "cookie": "stale"}), encoding="utf-8",
        )
        monkeypatch.setattr(type(manager), "home", property(lambda self: home))
        monkeypatch.setattr(manager, "_probe", _always_false)

        assert asyncio.run(manager._adopt_recorded_service()) is None
        assert not (home / ".arena-web-state.json").exists()
        assert list(home.glob(".arena-web-state-stale-*.json"))


async def _always_false(_client) -> bool:
    return False



# --- export robustness ---------------------------------------------------

class TestExportCannotKillTheBatch:
    """A reporting defect must not end the run.

    ``materialize_target_result`` raising used to propagate out of the batch
    CLI, killing the runner process. Every in-flight lane was then orphaned
    and reported ``service_unreachable`` — one bad report turned into a whole
    batch of failures, which is what happened to the deepseek run.
    """

    async def test_one_failing_target_does_not_stop_the_others(self, monkeypatch):
        from arena_authoring.services import authoring_results

        targets = [SimpleNamespace(id="good-1", game_key="A"),
                   SimpleNamespace(id="bad", game_key="B"),
                   SimpleNamespace(id="good-2", game_key="C")]

        class _Result:
            id = "batch"

            def __init__(self, id_):
                self.id = id_

        class _DB:
            async def execute(self, *args, **kwargs):
                return _Rows(targets)

        class _Rows:
            def __init__(self, items):
                self._items = items

            def scalars(self):
                return self

            def __iter__(self):
                return iter(self._items)

        async def fake_materialize(_db, target_id):
            if target_id == "bad":
                raise AttributeError("'list' object has no attribute 'items'")
            return Path(f"/tmp/{target_id}")

        monkeypatch.setattr(authoring_results, "materialize_target_result", fake_materialize)
        results = await authoring_results.materialize_batch_results(_DB(), "batch")

        assert len(results) == 2
        assert all("bad" not in str(item) for item in results)
