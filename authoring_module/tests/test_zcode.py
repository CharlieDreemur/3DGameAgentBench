import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from arena_authoring.services import zcode


class ZcodeConfigurationTests(unittest.TestCase):
    def test_runtime_model_uses_environment_reference_instead_of_secret(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "provider": {
                    "builtin:bigmodel": {
                        "name": "Bigmodel - API Key",
                        "kind": "anthropic",
                        "options": {
                            "apiKey": "fixture-secret-must-not-leak",
                            "baseURL": "https://example.invalid/api/anthropic",
                        },
                        "models": {
                            "GLM-5.3-Flash": {
                                "limit": {"context": 1000000, "output": 131072},
                            },
                        },
                    },
                },
            }), encoding="utf-8")
            runtime = zcode._runtime_configuration(
                "builtin:bigmodel",
                "GLM-5.3-Flash",
                {"ARENA_ZCODE_CONFIG": str(config)},
            )

        serialized = json.dumps(runtime.runtime_model)
        self.assertNotIn("fixture-secret-must-not-leak", serialized)
        self.assertEqual(runtime.api_key, "fixture-secret-must-not-leak")
        provider = runtime.runtime_model["provider"]
        self.assertEqual(provider["apiKey"], {
            "source": "env",
            "name": zcode.RUNTIME_API_KEY_ENV,
        })
        self.assertEqual(runtime.runtime_model["model"]["modelId"], "GLM-5.3-Flash")
        self.assertEqual(provider["models"][0]["contextWindow"], 1000000)

    def test_runtime_model_accepts_official_zcode_api_key_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "provider": {
                    "zai-coding": {
                        "name": "Z.AI Coding",
                        "kind": "openai-compatible",
                        "options": {
                            "baseURL": "https://api.z.ai/api/coding/paas/v4",
                            "apiKeyRequired": True,
                        },
                        "models": {"GLM-5.3-Flash": {"name": "GLM-5.3-Flash"}},
                    },
                },
            }), encoding="utf-8")
            runtime = zcode._runtime_configuration(
                "zai-coding",
                "GLM-5.3-Flash",
                {
                    "ARENA_ZCODE_CONFIG": str(config),
                    "ZCODE_API_KEY": "fixture-environment-secret",
                },
            )

        self.assertEqual(runtime.api_key, "fixture-environment-secret")
        self.assertNotIn("fixture-environment-secret", json.dumps(runtime.runtime_model))
        self.assertEqual(runtime.runtime_model["provider"]["kind"], "openai-compatible")

    def test_lane_session_mapping_is_model_and_workspace_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            state = root / "state"
            workspace.mkdir()
            client = zcode.ZcodeClient.__new__(zcode.ZcodeClient)
            client._runtime_model = {
                "model": {"providerId": "provider-one", "modelId": "GLM-5.3-Flash"},
            }
            client._save_session("lane-one", "sess_fixture", workspace, state)
            self.assertEqual(
                client._saved_session("lane-one", workspace, state),
                "sess_fixture",
            )
            client._runtime_model = {
                "model": {"providerId": "provider-one", "modelId": "another-model"},
            }
            self.assertIsNone(client._saved_session("lane-one", workspace, state))

    def test_wrapped_429_is_classified_as_retryable_with_bounded_hint(self):
        code, message, status, retry_after_ms = zcode._failure_details({
            "error": {
                "code": "model_request_failed",
                "message": "OpenAI-compatible API returned HTTP 429: rate limit exceeded",
                "status": 429,
                "retryAfter": 0.25,
            },
        })
        reason = zcode._normalized_failure_reason(code, message, status)
        turn = zcode.ZcodeTurn(
            text=message,
            reason=reason,
            session_id="sess_fixture",
            final_seq=12,
            trace=(),
            error_code=code,
            error_message=message,
            error_status=status,
            provider_retry_after_ms=retry_after_ms,
        )
        self.assertEqual(reason, "model_rate_limited")
        self.assertTrue(turn.rate_limited)
        self.assertTrue(turn.retryable)
        self.assertEqual(turn.retry_after_seconds, 0.25)

    def test_undici_timeout_is_classified_as_retryable(self):
        turn = zcode.ZcodeTurn(
            text="headers timeout",
            reason="provider_error",
            session_id="sess_fixture",
            final_seq=13,
            trace=(),
            error_code="UND_ERR_HEADERS_TIMEOUT",
        )
        self.assertTrue(turn.retryable)

    def test_retry_notifications_do_not_count_as_event_progress(self):
        self.assertFalse(zcode._event_makes_progress({"type": "model.retry.delay.resolved"}))
        self.assertFalse(zcode._event_makes_progress({"type": "model.network.retry_scheduled"}))
        self.assertFalse(zcode._event_makes_progress({"type": "usage.tool.write.failed"}))
        self.assertTrue(zcode._event_makes_progress({"type": "tool.updated"}))

    def test_mcp_registration_without_model_event_hits_startup_watchdog(self):
        async def exercise():
            client = zcode.ZcodeClient.__new__(zcode.ZcodeClient)
            client._lane_locks = {}
            client._active_sessions = set()
            client._runtime_model = {"model": {"providerId": "provider", "modelId": "GLM-5.3-Flash"}}
            event_batches = [
                [],
                [
                    {
                        "type": "turn.started",
                        "seq": 1,
                        "turnId": "turn-1",
                        "payload": {"inputId": "arena-attempt"},
                    },
                    {"type": "mcp.tools.registered", "seq": 2, "turnId": "turn-1"},
                ],
                [],
            ]

            async def events(_session_id, after_seq=None):
                return event_batches.pop(0) if event_batches else []

            client.ensure_session = AsyncMock(return_value="sess-fixture")
            client._events = events
            client.request = AsyncMock(return_value={})
            client._snapshot = AsyncMock(return_value={})
            client.cancel = AsyncMock()
            client.force_close_session = AsyncMock()
            with (
                patch.object(
                    zcode,
                    "settings",
                    SimpleNamespace(
                        zcode_tool_timeout_seconds=30,
                        zcode_cancel_grace_seconds=0,
                        zcode_startup_inactivity_seconds=180,
                    ),
                ),
                patch.object(zcode, "POLL_INTERVAL_SECONDS", 0),
                patch.object(zcode.time, "monotonic", side_effect=[0.0, 0.0, 181.0, 181.0, 181.0]),
            ):
                with self.assertRaises(zcode.ZcodeError) as caught:
                    await client.run_round(
                        lane_id="lane",
                        attempt_id="attempt",
                        workspace=Path.cwd(),
                        state_directory=Path.cwd(),
                        prompt="fixture",
                        inactivity_seconds=3600,
                        hard_cap_seconds=7200,
                    )
            return caught.exception, client.cancel, client.force_close_session

        error, cancel, force_close = asyncio.run(exercise())
        self.assertEqual(error.code, "wall_timeout")
        self.assertIn("no model/tool event", str(error))
        cancel.assert_awaited_once_with("sess-fixture")
        force_close.assert_awaited_once_with("sess-fixture")

    def test_run_round_surfaces_wrapped_provider_failure_metadata(self):
        async def exercise():
            client = zcode.ZcodeClient.__new__(zcode.ZcodeClient)
            client._lane_locks = {}
            client._runtime_model = {"model": {"providerId": "provider", "modelId": "model"}}
            client.ensure_session = AsyncMock(return_value="sess-fixture")
            client.request = AsyncMock(return_value={})
            client._snapshot = AsyncMock(return_value={"projection": {}})
            client.cancel = AsyncMock()
            client._events = AsyncMock(side_effect=[
                [],
                [{
                    "type": "turn.failed",
                    "seq": 7,
                    "turnId": "turn-1",
                    "payload": {"inputId": "arena-attempt", "error": {
                        "code": "model_request_failed",
                        "message": "HTTP_429 rate limit",
                        "status": 429,
                        "providerRetryAfterMs": 400,
                    }},
                }],
            ])
            return await client.run_round(
                lane_id="lane",
                attempt_id="attempt",
                workspace=Path.cwd(),
                state_directory=Path.cwd(),
                prompt="fixture",
                inactivity_seconds=1,
            )

        turn = asyncio.run(exercise())
        self.assertEqual(turn.reason, "model_rate_limited")
        self.assertEqual(turn.error_code, "model_request_failed")
        self.assertEqual(turn.error_status, 429)
        self.assertEqual(turn.retry_after_seconds, 0.4)
        self.assertTrue(turn.retryable)


class ZcodeBrowserValidationTests(unittest.TestCase):
    def test_standard_webgl_page_does_not_require_private_arena_state(self):
        chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        if not chrome.is_file():
            self.skipTest("Google Chrome is not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint"
            evidence_directory = root / "evidence"
            entry = checkpoint / "rounds" / "cp1" / "index.html"
            entry.parent.mkdir(parents=True)
            entry.write_text("""<!doctype html>
<html><body><canvas id="game" width="640" height="360"></canvas><script>
const canvas = document.querySelector('#game');
const gl = canvas.getContext('webgl');
if (!gl) throw new Error('WebGL unavailable');
let red = 0;
function render() {
  red = (red + 0.01) % 1;
  gl.clearColor(red, 0.2, 0.4, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  requestAnimationFrame(render);
}
render();
</script></body></html>""", encoding="utf-8")
            with (
                patch.object(zcode.settings, "zcode_browser_validation", True),
                patch.object(zcode.settings, "zcode_browser_executable", chrome),
                patch.object(zcode.settings, "zcode_browser_timeout_seconds", 10),
            ):
                evidence = asyncio.run(zcode.validate_rendered_checkpoint(
                    checkpoint,
                    "rounds/cp1/index.html",
                    evidence_directory,
                    "fixture",
                ))

            self.assertTrue(evidence["ok"])
            self.assertFalse(evidence["state_available"])
            self.assertTrue(evidence["canvas"]["webgl"])
            self.assertGreaterEqual(evidence["frames_750ms"], 5)
            self.assertTrue((evidence_directory / "render-fixture.json").is_file())
            self.assertTrue((evidence_directory / "render-fixture.png").is_file())


class ZcodeTraceTests(unittest.TestCase):
    def test_tool_payloads_are_clipped_and_compaction_is_explicit(self):
        tool = zcode.normalize_trace_event({
            "type": "tool.updated",
            "seq": 12,
            "turnId": "turn-1",
            "payload": {
                "kind": "result",
                "toolCallId": "call-1",
                "toolName": "bash",
                "result": "x" * 200,
            },
        }, text_cap=20)
        compact = zcode.normalize_trace_event({
            "type": "part.upserted",
            "seq": 13,
            "turnId": "turn-1",
            "payload": {"part": {
                "type": "timeline",
                "timelineType": "context_compaction",
                "trigger": "auto",
                "preCompactTokenCount": 900000,
                "postCompactTokenCount": 120000,
            }},
        })
        self.assertEqual(tool["event"], "tool.updated")
        self.assertTrue(tool["result"].endswith("…"))
        self.assertLessEqual(len(tool["result"]), 21)
        self.assertEqual(compact["event"], "context_compaction")
        self.assertEqual(compact["trigger"], "auto")
        self.assertEqual(compact["pre_tokens"], 900000)


class ZcodeConcurrencyTests(unittest.TestCase):
    def test_service_clients_are_scoped_to_event_loop(self):
        manager = zcode._ZcodeServiceManager()
        created = []

        class FakeClient:
            alive = True

            async def close(self):
                self.alive = False

        async def fake_start(_cls, _binary, _runtime, _environment):
            client = FakeClient()
            created.append(client)
            return client

        async def acquire():
            return await manager.client(
                binary="zcode",
                provider_key="zai-coding",
                model_id="GLM-5.3-Flash",
                environment={},
            )

        runtime = zcode._RuntimeConfiguration(
            runtime_model={}, api_key="fixture-secret", signature="fixture-signature",
        )
        with patch.object(zcode, "_runtime_configuration", return_value=runtime), patch.object(
            zcode.ZcodeClient, "start", new=classmethod(fake_start),
        ):
            first = asyncio.run(acquire())
            second = asyncio.run(acquire())

        self.assertIsNot(first, second)
        self.assertEqual(len(created), 2)
        self.assertEqual(len(manager._clients), 2)
        manager._clients.clear()

    def test_same_lane_is_serial_while_different_lanes_overlap(self):
        async def exercise():
            client = zcode.ZcodeClient.__new__(zcode.ZcodeClient)
            client._lane_locks = {}
            client._runtime_model = {"model": {"providerId": "p", "modelId": "m"}}
            inputs = {}
            active = {}
            max_per_session = {}
            total_active = 0
            max_total = 0
            sequence = 0

            async def ensure_session(lane_id, workspace, state_directory):
                return f"sess_{lane_id}"

            async def events(session_id, after_seq=None):
                nonlocal total_active, sequence
                if after_seq is None:
                    return []
                await asyncio.sleep(0.02)
                sequence += 1
                return [{
                    "type": "turn.completed",
                    "seq": sequence,
                    "turnId": f"turn-{sequence}",
                    "payload": {
                        "inputId": inputs[session_id],
                        "response": session_id,
                        "resultType": "success",
                        "tokenCount": 1,
                    },
                }]

            async def request(method, params, **kwargs):
                nonlocal total_active, max_total
                if method == "session/send":
                    session_id = params["sessionId"]
                    inputs[session_id] = params["inputId"]
                    active[session_id] = active.get(session_id, 0) + 1
                    max_per_session[session_id] = max(max_per_session.get(session_id, 0), active[session_id])
                    total_active += 1
                    max_total = max(max_total, total_active)
                return {}

            async def snapshot(session_id):
                nonlocal total_active
                active[session_id] -= 1
                total_active -= 1
                return {"projection": {"contextUsed": 10, "contextWindow": 100}}

            async def cancel(session_id):
                return None

            client.ensure_session = ensure_session
            client._events = events
            client.request = request
            client._snapshot = snapshot
            client.cancel = cancel
            root = Path(tempfile.gettempdir())

            async def run(lane, attempt):
                return await client.run_round(
                    lane_id=lane,
                    attempt_id=attempt,
                    workspace=root,
                    state_directory=root,
                    prompt="fixture",
                    inactivity_seconds=1,
                )

            turns = await asyncio.gather(
                run("lane-a", "one"),
                run("lane-a", "two"),
                run("lane-b", "three"),
            )
            return turns, max_per_session, max_total

        turns, max_per_session, max_total = asyncio.run(exercise())
        self.assertTrue(all(turn.succeeded for turn in turns))
        self.assertEqual(max_per_session["sess_lane-a"], 1)
        self.assertEqual(max_per_session["sess_lane-b"], 1)
        self.assertGreaterEqual(max_total, 2)

    def test_tool_watchdog_cancels_a_stuck_tool_call(self):
        async def exercise():
            client = zcode.ZcodeClient.__new__(zcode.ZcodeClient)
            client._lane_locks = {}
            client._active_sessions = set()
            client._runtime_model = {"model": {"providerId": "provider", "modelId": "GLM-5.3-Flash"}}
            event_batches = [
                [],
                [
                    {
                        "type": "turn.started",
                        "seq": 1,
                        "turnId": "turn-1",
                        "payload": {"inputId": "arena-attempt"},
                    },
                    {
                        "type": "tool.updated",
                        "seq": 2,
                        "turnId": "turn-1",
                        "payload": {"kind": "started", "toolCallId": "call-1", "toolName": "bash"},
                    },
                ],
                [],
            ]

            async def ensure_session(lane_id, workspace, state_directory):
                return "sess-fixture"

            async def events(session_id, after_seq=None):
                return event_batches.pop(0) if event_batches else []

            client.ensure_session = ensure_session
            client._events = events
            client.request = AsyncMock(return_value={})
            client._snapshot = AsyncMock(return_value={})
            client.cancel = AsyncMock()
            client.force_close_session = AsyncMock()
            with (
                patch.object(zcode, "settings", SimpleNamespace(zcode_tool_timeout_seconds=30)),
                patch.object(zcode, "POLL_INTERVAL_SECONDS", 0),
                patch.object(zcode.time, "monotonic", side_effect=[0.0, 0.0, 0.0, 31.0]),
            ):
                with self.assertRaises(zcode.ZcodeError) as caught:
                    await client.run_round(
                        lane_id="lane",
                        attempt_id="attempt",
                        workspace=Path.cwd(),
                        state_directory=Path.cwd(),
                        prompt="fixture",
                        inactivity_seconds=300,
                        hard_cap_seconds=600,
                    )
            return caught.exception, client.cancel, client.force_close_session

        error, cancel, force_close = asyncio.run(exercise())
        self.assertEqual(error.code, "wall_timeout")
        self.assertIn("call-1", str(error))
        cancel.assert_awaited_once_with("sess-fixture")
        force_close.assert_awaited_once_with("sess-fixture")

    def test_tool_watchdog_accepts_official_tool_call_lifecycle_events(self):
        async def exercise():
            client = zcode.ZcodeClient.__new__(zcode.ZcodeClient)
            client._lane_locks = {}
            client._active_sessions = set()
            client._runtime_model = {"model": {"providerId": "provider", "modelId": "GLM-5.3-Flash"}}
            event_batches = [
                [],
                [
                    {
                        "type": "turn.started",
                        "seq": 1,
                        "turnId": "turn-1",
                        "payload": {"inputId": "arena-attempt"},
                    },
                    {
                        "type": "tool.call.started",
                        "seq": 2,
                        "turnId": "turn-1",
                        "toolCallId": "call-1",
                    },
                ],
                [
                    {
                        "type": "tool.call.completed",
                        "seq": 3,
                        "turnId": "turn-1",
                        "toolCallId": "call-1",
                    },
                    {
                        "type": "turn.completed",
                        "seq": 4,
                        "turnId": "turn-1",
                        "payload": {
                            "inputId": "arena-attempt",
                            "response": "done",
                            "resultType": "success",
                            "tokenCount": 1,
                        },
                    },
                ],
            ]

            async def ensure_session(lane_id, workspace, state_directory):
                return "sess-fixture"

            async def events(session_id, after_seq=None):
                return event_batches.pop(0) if event_batches else []

            client.ensure_session = ensure_session
            client._events = events
            client.request = AsyncMock(return_value={})
            client._snapshot = AsyncMock(return_value={"projection": {}})
            client.cancel = AsyncMock()
            client.force_close_session = AsyncMock()
            with patch.object(zcode, "POLL_INTERVAL_SECONDS", 0):
                return await client.run_round(
                    lane_id="lane",
                    attempt_id="attempt",
                    workspace=Path.cwd(),
                    state_directory=Path.cwd(),
                    prompt="fixture",
                    inactivity_seconds=300,
                    hard_cap_seconds=600,
                ), client.cancel, client.force_close_session

        turn, cancel, force_close = asyncio.run(exercise())
        self.assertTrue(turn.succeeded)
        cancel.assert_not_awaited()
        force_close.assert_not_awaited()

    def test_task_output_wait_is_not_misclassified_as_a_stuck_tool(self):
        async def exercise():
            client = zcode.ZcodeClient.__new__(zcode.ZcodeClient)
            client._lane_locks = {}
            client._active_sessions = set()
            client._runtime_model = {"model": {"providerId": "provider", "modelId": "GLM-5.3-Flash"}}
            event_batches = [
                [],
                [
                    {
                        "type": "turn.started",
                        "seq": 1,
                        "turnId": "turn-1",
                        "payload": {"inputId": "arena-attempt"},
                    },
                    {
                        "type": "tool.updated",
                        "seq": 2,
                        "turnId": "turn-1",
                        "payload": {
                            "kind": "started",
                            "toolCallId": "call-task-output",
                            "toolName": "TaskOutput",
                        },
                    },
                ],
                [],
                [
                    {
                        "type": "turn.completed",
                        "seq": 3,
                        "turnId": "turn-1",
                        "payload": {
                            "inputId": "arena-attempt",
                            "response": "done",
                            "resultType": "success",
                            "tokenCount": 1,
                        },
                    },
                ],
            ]

            async def ensure_session(lane_id, workspace, state_directory):
                return "sess-fixture"

            async def events(session_id, after_seq=None):
                return event_batches.pop(0) if event_batches else []

            client.ensure_session = ensure_session
            client._events = events
            client.request = AsyncMock(return_value={})
            client._snapshot = AsyncMock(return_value={"projection": {}})
            client.cancel = AsyncMock()
            client.force_close_session = AsyncMock()
            clock = {"calls": 0}

            def monotonic():
                clock["calls"] += 1
                return 601.0 if clock["calls"] >= 5 else 0.0

            with (
                patch.object(zcode, "POLL_INTERVAL_SECONDS", 0),
                patch.object(zcode.time, "monotonic", side_effect=monotonic),
            ):
                return await client.run_round(
                    lane_id="lane",
                    attempt_id="attempt",
                    workspace=Path.cwd(),
                    state_directory=Path.cwd(),
                    prompt="fixture",
                    inactivity_seconds=1000,
                    hard_cap_seconds=2000,
                ), client.cancel, client.force_close_session

        turn, cancel, force_close = asyncio.run(exercise())
        self.assertTrue(turn.succeeded)
        cancel.assert_not_awaited()
        force_close.assert_not_awaited()


class ZcodeProcessTests(unittest.TestCase):
    def test_app_server_accepts_protocol_rows_larger_than_asyncio_default(self):
        async def exercise():
            stdout = asyncio.StreamReader()
            stderr = asyncio.StreamReader()
            stdout.feed_eof()
            stderr.feed_eof()
            process = type("FakeProcess", (), {
                "pid": 12345,
                "returncode": 0,
                "stdout": stdout,
                "stderr": stderr,
                "stdin": None,
            })()
            runtime = zcode._RuntimeConfiguration(
                runtime_model={},
                api_key="fixture-secret",
                signature="fixture-signature",
            )
            spawn = AsyncMock(return_value=process)
            with patch(
                "arena_authoring.services.zcode.asyncio.create_subprocess_exec",
                new=spawn,
            ):
                client = await zcode.ZcodeClient.start(sys.executable, runtime, {})
                await asyncio.gather(client._reader_task, client._stderr_task)
            return spawn.await_args.kwargs

        kwargs = asyncio.run(exercise())
        self.assertEqual(kwargs["limit"], zcode.PROTOCOL_LINE_LIMIT_BYTES)
        self.assertGreater(kwargs["limit"], 64 * 1024)
        self.assertTrue(kwargs["start_new_session"])

    def test_managed_playwright_browser_is_preferred_when_available(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_home = Path(directory)
            managed = fake_home / "Library/Caches/ms-playwright/chromium-9999/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
            managed.parent.mkdir(parents=True)
            managed.touch()
            with (
                patch.object(zcode.settings, "zcode_browser_executable", None),
                patch.object(Path, "home", return_value=fake_home),
            ):
                self.assertEqual(zcode._render_browser_executable(), str(managed.resolve()))


if __name__ == "__main__":
    unittest.main()
