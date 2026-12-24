import asyncio
import json
import os
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import httpx

from arena_authoring.services import mimo


class MimoEndpointDiscoveryTests(unittest.TestCase):
    def _userdata(self, directory: str, payload: object | str) -> dict[str, str]:
        path = Path(directory) / "desktop-api.json"
        text = payload if isinstance(payload, str) else json.dumps(payload)
        path.write_text(text, encoding="utf-8")
        return {"ARENA_MIMO_USERDATA": directory}

    def test_endpoint_is_read_from_user_data_without_touching_install_path(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = self._userdata(directory, {
                "api": 1,
                "port": 7681,
                "token": "fixture-token-must-not-leak",
                "pid": os.getpid(),
            })
            endpoint = mimo.discover_endpoint(environment)

        self.assertEqual(endpoint.port, 7681)
        self.assertEqual(endpoint.token, "fixture-token-must-not-leak")
        self.assertEqual(endpoint.base_url, "http://127.0.0.1:7681")

    def test_missing_file_reports_desktop_not_running(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(mimo.MimoError) as caught:
                mimo.discover_endpoint({"ARENA_MIMO_USERDATA": directory})
        self.assertEqual(caught.exception.code, "mimo_desktop_not_running")

    def test_malformed_json_reports_invalid_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = self._userdata(directory, "{not json")
            with self.assertRaises(mimo.MimoError) as caught:
                mimo.discover_endpoint(environment)
        self.assertEqual(caught.exception.code, "mimo_endpoint_invalid")

    def test_unsupported_api_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = self._userdata(directory, {
                "api": 2, "port": 7681, "token": "t", "pid": os.getpid(),
            })
            with self.assertRaises(mimo.MimoError) as caught:
                mimo.discover_endpoint(environment)
        self.assertEqual(caught.exception.code, "mimo_api_unsupported")

    def test_dead_pid_is_treated_as_not_running(self):
        # MiMo removes this file on clean shutdown, but a crash leaves it
        # pointing at a dead port that another process may since have taken.
        with tempfile.TemporaryDirectory() as directory:
            environment = self._userdata(directory, {
                "api": 1, "port": 7681, "token": "t", "pid": 0x7FFFFFFF,
            })
            with self.assertRaises(mimo.MimoError) as caught:
                mimo.discover_endpoint(environment)
        self.assertEqual(caught.exception.code, "mimo_desktop_not_running")

    def test_invalid_port_and_empty_token_are_rejected(self):
        for payload in (
            {"api": 1, "port": 0, "token": "t", "pid": os.getpid()},
            {"api": 1, "port": 99999, "token": "t", "pid": os.getpid()},
            {"api": 1, "port": 7681, "token": "", "pid": os.getpid()},
        ):
            with tempfile.TemporaryDirectory() as directory:
                environment = self._userdata(directory, payload)
                with self.assertRaises(mimo.MimoError) as caught:
                    mimo.discover_endpoint(environment)
            self.assertEqual(caught.exception.code, "mimo_endpoint_invalid")

    def test_userdata_directory_never_depends_on_install_location(self):
        directory = mimo.userdata_directory({
            "APPDATA": r"C:\Users\fixture\AppData\Roaming",
            "HOME": "/home/fixture",
        })
        self.assertNotIn("Xiaomi MiMo.exe", str(directory))
        self.assertIn("Xiaomi MiMo", str(directory))


class MimoClientTests(unittest.TestCase):
    def _client(self, handler) -> "mimo.MimoClient":
        endpoint = mimo.MimoEndpoint(port=7681, token="fixture-token", pid=os.getpid())
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return mimo.MimoClient(endpoint, http)

    def test_health_sends_bearer_token_and_returns_engine_state(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("authorization")
            return httpx.Response(200, json={"ok": True, "api": 1, "app": "1.2.3", "engine": "ready"})

        client = self._client(handler)
        health = asyncio.run(client.health())
        asyncio.run(client.close())

        self.assertEqual(health["engine"], "ready")
        self.assertEqual(health["app"], "1.2.3")
        self.assertEqual(seen["url"], "http://127.0.0.1:7681/v1/health")
        self.assertEqual(seen["auth"], "Bearer fixture-token")

    def test_not_logged_in_engine_requires_authentication(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True, "api": 1, "app": "1.2.3", "engine": "not-logged-in"})

        client = self._client(handler)
        with self.assertRaises(mimo.MimoError) as caught:
            asyncio.run(client.health())
        asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "authentication_required")

    def test_transport_failure_is_service_unreachable(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        client = self._client(handler)
        with self.assertRaises(mimo.MimoError) as caught:
            asyncio.run(client.health())
        asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "mimo_service_unreachable")

    def test_unauthorized_response_is_reported_as_authentication_required(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"code": "unauthorized", "message": "no"})

        client = self._client(handler)
        with self.assertRaises(mimo.MimoError) as caught:
            asyncio.run(client.health())
        asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "authentication_required")

    def test_list_sessions_accepts_both_id_shapes(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertIn("limit=200", str(request.url))
            return httpx.Response(200, json=[
                {"id": "ses_alpha"},
                {"sessionID": "ses_beta"},
                {"unexpected": "shape"},
            ])

        client = self._client(handler)
        sessions = asyncio.run(client.list_sessions())
        asyncio.run(client.close())
        self.assertEqual(sessions, ["ses_alpha", "ses_beta"])

    def test_token_is_exposed_only_as_a_redaction(self):
        client = self._client(lambda request: httpx.Response(200, json={}))
        self.assertEqual(client.redactions(), ("fixture-token",))
        asyncio.run(client.close())


class MimoSessionClaimTests(unittest.TestCase):
    def _client(self, sessions: list[str]) -> "mimo.MimoClient":
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=[{"id": value} for value in sessions])

        endpoint = mimo.MimoEndpoint(port=7681, token="fixture-token", pid=os.getpid())
        return mimo.MimoClient(endpoint, httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    def test_two_lanes_never_claim_the_same_session(self):
        client = self._client(["ses_one", "ses_two"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = asyncio.run(client.ensure_session(
                "lane-a", root / "wsa", root / "sa", "mimo-x-pro-preview",
            ))
            second = asyncio.run(client.ensure_session(
                "lane-b", root / "wsb", root / "sb", "mimo-x-pro-preview",
            ))
        asyncio.run(client.close())
        self.assertNotEqual(first, second)
        self.assertEqual({first, second}, {"ses_one", "ses_two"})

    def test_a_saved_claim_is_reused_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, state = root / "ws", root / "state"
            first_client = self._client(["ses_one", "ses_two"])
            first = asyncio.run(first_client.ensure_session(
                "lane-a", workspace, state, "mimo-x-pro-preview",
            ))
            asyncio.run(first_client.close())

            # A fresh client models an arena restart: the in-memory claim
            # table is empty but the durable binding must still win.
            second_client = self._client(["ses_one", "ses_two"])
            second = asyncio.run(second_client.ensure_session(
                "lane-a", workspace, state, "mimo-x-pro-preview",
            ))
            asyncio.run(second_client.close())
        self.assertEqual(first, second)

    def test_a_saved_claim_is_ignored_when_the_model_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, state = root / "ws", root / "state"
            client = self._client(["ses_one", "ses_two"])
            asyncio.run(client.ensure_session("lane-a", workspace, state, "mimo-x-pro-preview"))
            self.assertIsNone(client.saved_session(
                "lane-a", workspace, state, "mimo-x-flash-preview",
            ))
            asyncio.run(client.close())

    def test_a_vanished_session_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, state = root / "ws", root / "state"
            first_client = self._client(["ses_one"])
            asyncio.run(first_client.ensure_session(
                "lane-a", workspace, state, "mimo-x-pro-preview",
            ))
            asyncio.run(first_client.close())

            # The user deleted ses_one in MiMo; only ses_nine remains.
            second_client = self._client(["ses_nine"])
            claimed = asyncio.run(second_client.ensure_session(
                "lane-a", workspace, state, "mimo-x-pro-preview",
            ))
            asyncio.run(second_client.close())
        self.assertEqual(claimed, "ses_nine")

    def test_an_exhausted_pool_reports_no_free_session(self):
        client = self._client(["ses_one"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asyncio.run(client.ensure_session(
                "lane-a", root / "wsa", root / "sa", "mimo-x-pro-preview",
            ))
            with self.assertRaises(mimo.MimoError) as caught:
                asyncio.run(client.ensure_session(
                    "lane-b", root / "wsb", root / "sb", "mimo-x-pro-preview",
                ))
        asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "mimo_no_free_session")

    def test_a_session_bound_to_another_workspace_is_never_claimed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json=[{
                    "id": "ses_wrong",
                    "directory": str((root / "other-workspace").resolve()),
                }])

            endpoint = mimo.MimoEndpoint(port=7681, token="fixture-token", pid=os.getpid())
            client = mimo.MimoClient(
                endpoint,
                httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            )
            with self.assertRaises(mimo.MimoError) as caught:
                asyncio.run(client.ensure_session(
                    "lane-a", root / "workspace", root / "state", "mimo-x-pro-preview",
                ))
            asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "mimo_no_free_session")

    def test_a_rebuild_claims_a_different_session(self):
        client = self._client(["ses_one", "ses_two"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, state = root / "ws", root / "state"
            original = asyncio.run(client.ensure_session(
                "lane-a", workspace, state, "mimo-x-pro-preview",
            ))
            rebuilt = asyncio.run(client.ensure_session(
                "lane-a", workspace, state, "mimo-x-pro-preview",
                exclude=frozenset({original}),
            ))
        asyncio.run(client.close())
        self.assertNotEqual(rebuilt, original)

    def test_the_persisted_binding_is_readable_after_the_branch_id_changed(self):
        # A rebuild rebases the lane onto a NEW conversation-branch id, so the
        # durable binding is keyed on the previous one.  ``saved_session`` is
        # correctly lane-scoped and finds nothing; the exclusion needs "the
        # session this lane last used" or a rebuild reclaims dirty history.
        client = self._client(["ses_one", "ses_two"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, state = root / "ws", root / "state"
            original = asyncio.run(client.ensure_session(
                "lane-a-branch-one", workspace, state, "mimo-x-pro-preview",
            ))
            self.assertIsNone(client.saved_session(
                "lane-a-branch-two", workspace, state, "mimo-x-pro-preview",
            ))
            persisted = client.persisted_session_id(state)
            self.assertEqual(persisted, original)
            rebuilt = asyncio.run(client.ensure_session(
                "lane-a-branch-two", workspace, state, "mimo-x-pro-preview",
                exclude=frozenset({persisted}),
            ))
        asyncio.run(client.close())
        self.assertNotEqual(rebuilt, original)

    def test_a_missing_or_corrupt_state_file_has_no_persisted_binding(self):
        client = self._client(["ses_one"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state"
            self.assertIsNone(client.persisted_session_id(state))
            state.mkdir()
            (state / mimo.SESSION_STATE_FILE).write_text("{not json", encoding="utf-8")
            self.assertIsNone(client.persisted_session_id(state))
            (state / mimo.SESSION_STATE_FILE).write_text(
                json.dumps({"version": mimo.SESSION_STATE_VERSION + 1, "session_id": "ses_old"}),
                encoding="utf-8",
            )
            self.assertIsNone(client.persisted_session_id(state))
        asyncio.run(client.close())

    def test_the_state_file_never_contains_the_token(self):
        client = self._client(["ses_one"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state"
            asyncio.run(client.ensure_session("lane-a", root / "ws", state, "mimo-x-pro-preview"))
            written = (state / mimo.SESSION_STATE_FILE).read_text(encoding="utf-8")
        asyncio.run(client.close())
        self.assertNotIn("fixture-token", written)

    def test_a_symlinked_state_directory_is_rejected(self):
        client = self._client(["ses_one"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real_target = root / "real-state"
            real_target.mkdir()
            link = root / "state-link"
            try:
                os.symlink(real_target, link, target_is_directory=True)
            except (OSError, NotImplementedError) as error:
                asyncio.run(client.close())
                self.skipTest(f"cannot create a directory symlink in this environment: {error}")
            with self.assertRaises(mimo.MimoError) as caught:
                asyncio.run(client.ensure_session("lane-a", root / "ws", link, "mimo-x-pro-preview"))
        asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "workspace_invalid")

    def test_two_concurrent_claims_never_collide(self):
        client = self._client(["ses_one", "ses_two"])

        async def claim_both() -> tuple[str, str]:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                return await asyncio.gather(
                    client.ensure_session("lane-a", root / "wsa", root / "sa", "mimo-x-pro-preview"),
                    client.ensure_session("lane-b", root / "wsb", root / "sb", "mimo-x-pro-preview"),
                )

        first, second = asyncio.run(claim_both())
        asyncio.run(client.close())
        self.assertNotEqual(first, second)
        self.assertEqual({first, second}, {"ses_one", "ses_two"})


class MimoFrameTests(unittest.TestCase):
    def test_frames_are_parsed_and_the_remainder_is_preserved(self):
        buffer = (
            "event: meta\ndata: {\"api\": 1}\n\n"
            ": ping\n\n"
            "event: busy\ndata: {\"type\": \"busy\"}\n\n"
            "event: idle\ndata: {\"ty"
        )
        frames, remainder = mimo.parse_sse_lines(buffer)

        self.assertEqual([frame["event"] for frame in frames], ["meta", "busy"])
        self.assertEqual(frames[0]["data"], {"api": 1})
        self.assertEqual(remainder, "event: idle\ndata: {\"ty")

    def test_a_split_frame_completes_on_the_next_chunk(self):
        frames, remainder = mimo.parse_sse_lines("event: idle\ndata: {\"ty")
        self.assertEqual(frames, [])
        frames, remainder = mimo.parse_sse_lines(remainder + "pe\": \"idle\"}\n\n")
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["data"], {"type": "idle"})
        self.assertEqual(remainder, "")

    def test_crlf_delimiters_yield_the_same_frames_as_lf(self):
        # The SSE spec permits CRLF.  Splitting on "\n\n" alone would produce
        # no frames at all from a CRLF stream, buffer forever, and surface as
        # a wall_timeout against a perfectly healthy MiMo.
        payload = "event: idle\ndata: {\"type\": \"idle\"}\n\n"
        lf_frames, lf_remainder = mimo.parse_sse_lines(payload)
        crlf_frames, crlf_remainder = mimo.parse_sse_lines(payload.replace("\n", "\r\n"))

        self.assertEqual(len(crlf_frames), 1)
        self.assertEqual(crlf_frames, lf_frames)
        self.assertEqual(crlf_remainder, lf_remainder)
        self.assertEqual(crlf_remainder, "")

    def test_a_crlf_frame_split_mid_json_completes_on_the_next_chunk(self):
        frames, remainder = mimo.parse_sse_lines("event: idle\r\ndata: {\"ty")
        self.assertEqual(frames, [])
        frames, remainder = mimo.parse_sse_lines(remainder + "pe\": \"idle\"}\r\n\r\n")
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0], {"event": "idle", "data": {"type": "idle"}})
        self.assertEqual(remainder, "")

    def test_a_chunk_boundary_between_cr_and_lf_does_not_invent_a_frame(self):
        # Only "\r\n" is folded, never a lone "\r": treating a trailing CR as
        # a newline would split a frame the stream had not finished sending.
        frames, remainder = mimo.parse_sse_lines("event: idle\r\ndata: {}\r")
        self.assertEqual(frames, [])
        frames, remainder = mimo.parse_sse_lines(remainder + "\n\r\n")
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0], {"event": "idle", "data": {}})
        self.assertEqual(remainder, "")

    def test_idle_is_the_success_terminal_and_error_is_a_failure(self):
        self.assertEqual(mimo.frame_is_terminal({"event": "idle", "data": {}}), "success")
        self.assertEqual(mimo.frame_is_terminal({"event": "error", "data": {}}), "error")
        self.assertEqual(mimo.frame_is_terminal({"event": "closed", "data": {}}), "error")
        self.assertIsNone(mimo.frame_is_terminal({"event": "busy", "data": {}}))
        self.assertIsNone(mimo.frame_is_terminal({"event": "ui", "data": {}}))

    def test_retry_and_keepalive_frames_do_not_count_as_progress(self):
        # A healthy native retry emits frames every few seconds; treating
        # them as progress would keep an otherwise idle watchdog alive.
        self.assertFalse(mimo.frame_makes_progress({"event": "meta", "data": {}}))
        self.assertFalse(mimo.frame_makes_progress({
            "event": "status", "data": {"status": {"type": "retry"}},
        }))
        self.assertTrue(mimo.frame_makes_progress({"event": "busy", "data": {}}))
        self.assertTrue(mimo.frame_makes_progress({"event": "ui", "data": {"kind": "text"}}))
        self.assertTrue(mimo.frame_makes_progress({"event": "text-partial", "data": {}}))

    def test_trace_rows_are_clipped_and_carry_no_raw_payload(self):
        row = mimo.normalize_trace_frame({
            "event": "ui",
            "data": {"ui": {"kind": "tool", "title": "x" * 5000}},
        })
        self.assertEqual(row["event"], "ui")
        self.assertLessEqual(len(json.dumps(row)), 2000)

    def test_keepalive_and_partial_text_are_not_traced(self):
        self.assertIsNone(mimo.normalize_trace_frame({"event": "ping", "data": None}))
        self.assertIsNone(mimo.normalize_trace_frame({"event": "text-partial", "data": {}}))

    def test_a_non_json_data_payload_is_kept_as_the_raw_string(self):
        frames, remainder = mimo.parse_sse_lines("event: ui\ndata: {not json\n\n")
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["data"], "{not json")
        self.assertEqual(remainder, "")

    def test_an_oversized_kind_is_clipped_and_stays_a_string(self):
        row = mimo.normalize_trace_frame({
            "event": "ui",
            "data": {"ui": {"kind": "x" * 9000, "title": "y"}},
        })
        self.assertIsInstance(row["kind"], str)
        self.assertLess(len(row["kind"]), 200)

    def test_usage_survives_as_a_mapping_the_exporter_can_read(self):
        # Left inside ``data`` it would only survive as a clipped JSON string,
        # which the token-usage gate cannot read.
        row = mimo.normalize_trace_frame({
            "event": "idle",
            "data": {"usage": {"input_tokens": 120, "output_tokens": 30}},
        })
        self.assertEqual(row["usage"], {"input_tokens": 120, "output_tokens": 30})

    def test_a_usage_object_is_bounded_and_never_passed_through_raw(self):
        row = mimo.normalize_trace_frame({
            "event": "idle",
            "data": {"usage": {
                **{f"k{index}": index for index in range(200)},
                "x" * 5000: 1,
                "nested": {"deep": [1, 2, 3]},
                "negative": -5,
                "boolish": True,
                "input_tokens": 7,
            }},
        })
        usage = row["usage"]
        self.assertLessEqual(len(usage), mimo.USAGE_KEY_LIMIT)
        self.assertTrue(all(isinstance(value, int) for value in usage.values()))
        self.assertNotIn("nested", usage)
        self.assertNotIn("negative", usage)
        self.assertNotIn("boolish", usage)
        self.assertTrue(all(len(key) <= mimo.USAGE_KEY_CAP for key in usage))

    def test_a_frame_without_usage_carries_no_usage_key(self):
        row = mimo.normalize_trace_frame({"event": "idle", "data": {"state": "done"}})
        self.assertNotIn("usage", row)

    def test_a_usage_mapping_reduces_to_one_count_without_double_adding(self):
        self.assertEqual(mimo.usage_token_count(None), 0)
        self.assertEqual(mimo.usage_token_count({}), 0)
        # A reported total wins over the parts.
        self.assertEqual(mimo.usage_token_count({
            "total_tokens": 150, "input_tokens": 120, "output_tokens": 30,
        }), 150)
        self.assertEqual(mimo.usage_token_count({"input_tokens": 120, "output_tokens": 30}), 150)
        # Two spellings of the same count must not be summed twice.
        self.assertEqual(mimo.usage_token_count({
            "input_tokens": 120, "inputTokens": 120, "output_tokens": 30,
        }), 150)


class MimoTurnDriverTests(unittest.TestCase):
    def _route(
        self,
        request: httpx.Request,
        frames: str,
        *,
        turn_status: int = 202,
        record=None,
    ) -> httpx.Response:
        """The default desktop-api responses, shared by every driver fixture."""
        path = request.url.path
        if path.endswith("/sessions"):
            return httpx.Response(200, json=[{"id": "ses_one"}, {"id": "ses_two"}])
        if path.endswith("/health"):
            return httpx.Response(200, json={"ok": True, "api": 1, "app": "1.0", "engine": "ready"})
        if path.endswith("/events"):
            if record is not None:
                record.append(("events", str(request.url)))
            return httpx.Response(
                200, content=frames.encode("utf-8"),
                headers={"Content-Type": "text/event-stream"},
            )
        if path.endswith("/turns"):
            if record is not None:
                record.append(("turns", json.loads(request.content.decode("utf-8"))))
            return httpx.Response(turn_status, json={"ok": True})
        if path.endswith("/messages"):
            if record is not None:
                record.append(("messages", str(request.url)))
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected path {path}")

    def _client_for(self, handler) -> "mimo.MimoClient":
        endpoint = mimo.MimoEndpoint(port=7681, token="fixture-token", pid=os.getpid())
        return mimo.MimoClient(endpoint, httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    def _client(self, frames: str, *, turn_status: int = 202, record=None) -> "mimo.MimoClient":
        def handler(request: httpx.Request) -> httpx.Response:
            return self._route(request, frames, turn_status=turn_status, record=record)

        return self._client_for(handler)

    def _run(self, client, **overrides):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "ws"
            workspace.mkdir()
            keywords = {
                "lane_id": "lane-a",
                "attempt_id": "attempt-1",
                "workspace": workspace,
                "state_directory": root / "state",
                "model_id": "mimo-x-pro-preview",
                "prompt": "build the game",
                "inactivity_seconds": 30.0,
                "hard_cap_seconds": 30.0,
            }
            keywords.update(overrides)
            return asyncio.run(client.run_round(**keywords))

    def test_the_stream_is_subscribed_before_the_turn_is_posted(self):
        # A fast turn's idle frame is lost if the POST happens first.
        record: list = []
        client = self._client(
            "event: busy\ndata: {}\n\nevent: idle\ndata: {}\n\n", record=record,
        )
        self._run(client)
        asyncio.run(client.close())
        kinds = [item[0] for item in record if item[0] in {"events", "turns"}]
        self.assertEqual(kinds[:2], ["events", "turns"])

    def test_idle_completes_the_turn_and_full_access_perm_is_sent(self):
        record: list = []
        client = self._client(
            "event: busy\ndata: {}\n\n"
            "event: ui\ndata: {\"ui\": {\"kind\": \"text\", \"text\": \"done\"}}\n\n"
            "event: idle\ndata: {}\n\n",
            record=record,
        )
        turn = self._run(client)
        asyncio.run(client.close())

        self.assertTrue(turn.succeeded)
        self.assertEqual(turn.reason, "success")
        self.assertEqual(turn.session_id, "ses_one")
        body = next(item[1] for item in record if item[0] == "turns")
        self.assertEqual(body["perm"], mimo.FULL_ACCESS_PERM)
        self.assertEqual(body["model"], "mimo-x-pro-preview")
        self.assertEqual(body["message"], "build the game")
        self.assertEqual(body["origin"], "arena-attempt-1")
        self.assertIn("ws", body["dir"])

    def test_leading_idle_is_ignored_until_the_posted_turn_becomes_active(self):
        client = self._client(
            "event: idle\ndata: {}\n\n"
            "event: busy\ndata: {}\n\n"
            "event: ui\ndata: {\"ui\": {\"kind\": \"text\", \"text\": \"done\"}}\n\n"
            "event: idle\ndata: {}\n\n",
        )
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertTrue(turn.succeeded)
        self.assertEqual(turn.text, "done")
        self.assertEqual([row["event"] for row in turn.trace], ["idle", "busy", "ui", "idle"])

    def test_the_workspace_is_passed_as_dir_on_both_the_stream_and_the_turn(self):
        record: list = []
        client = self._client(
            "event: busy\ndata: {}\n\nevent: idle\ndata: {}\n\n", record=record,
        )
        self._run(client)
        asyncio.run(client.close())
        events_url = next(item[1] for item in record if item[0] == "events")
        self.assertIn("dir=", events_url)

    def test_an_error_frame_is_a_retryable_failure(self):
        client = self._client(
            "event: busy\ndata: {}\n\n"
            "event: error\ndata: {\"text\": \"provider exploded\"}\n\n",
        )
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertFalse(turn.succeeded)
        self.assertTrue(turn.retryable)

    def test_a_full_access_permission_frame_can_auto_resolve(self):
        client = self._client(
            "event: busy\ndata: {}\n\n"
            "event: permission\ndata: {\"req\": {}}\n\n"
            "event: ui\ndata: {\"ui\": {\"kind\": \"text\", \"text\": \"done\"}}\n\n"
            "event: idle\ndata: {}\n\n",
        )
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertTrue(turn.succeeded)
        self.assertEqual(turn.text, "done")

    def test_a_leading_permission_from_the_previous_turn_is_ignored(self):
        client = self._client(
            "event: permission\ndata: {\"req\": {}}\n\n"
            "event: busy\ndata: {}\n\n"
            "event: idle\ndata: {}\n\n",
        )
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertTrue(turn.succeeded)

    def test_a_busy_session_is_reported_rather_than_silently_interleaved(self):
        posts: list = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/turns"):
                posts.append(1)
            return self._route(request, "event: idle\ndata: {}\n\n", turn_status=409)

        client = self._client_for(handler)
        # The real 2s/4s backoff would spend six seconds asleep to prove a
        # behaviour that does not depend on the delay's length.
        with unittest.mock.patch.object(mimo, "BUSY_RETRY_DELAY_SECONDS", 0.01):
            with self.assertRaises(mimo.MimoError) as caught:
                self._run(client)
        asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "mimo_session_busy")
        self.assertEqual(len(posts), mimo.BUSY_RETRY_LIMIT)

    def test_a_teardown_error_cannot_undo_an_already_successful_turn(self):
        # Closing the response can raise after ``idle`` was already read.  The
        # round finished; reporting it as retryable would replay the prompt into
        # a session that already holds the answer.
        class ClosingErrorStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"event: ui\ndata: {\"ui\": {\"kind\": \"text\", \"text\": \"done\"}}\n\n"
                yield b"event: idle\ndata: {}\n\n"

            async def aclose(self) -> None:
                raise httpx.ReadError("connection reset during teardown")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/events"):
                return httpx.Response(
                    200, stream=ClosingErrorStream(),
                    headers={"Content-Type": "text/event-stream"},
                )
            return self._route(request, "")

        client = self._client_for(handler)
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertIs(turn.succeeded, True)
        self.assertEqual(turn.reason, "success")
        self.assertEqual(turn.text, "done")

    def test_the_busy_backoff_is_not_billed_against_the_inactivity_budget(self):
        # The backoff elapses before MiMo has any work to report, so charging it
        # to the inactivity budget would diagnose an accepted turn as silence.
        posts: list = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/turns"):
                posts.append(1)
                if len(posts) == 1:
                    return httpx.Response(409, json={"code": "busy"})
                return httpx.Response(202, json={"ok": True})
            return self._route(
                request,
                "event: ui\ndata: {\"ui\": {\"kind\": \"text\", \"text\": \"ok\"}}\n\n"
                "event: idle\ndata: {}\n\n",
            )

        client = self._client_for(handler)
        with unittest.mock.patch.object(mimo, "BUSY_RETRY_DELAY_SECONDS", 0.05):
            turn = self._run(client, inactivity_seconds=0.02)
        asyncio.run(client.close())
        self.assertEqual(len(posts), 2)
        self.assertIs(turn.succeeded, True)
        self.assertEqual(turn.reason, "success")

    def test_a_stream_that_ends_without_idle_consults_the_message_history(self):
        # The SSE stream has no cursor, unlike ZCode's afterSeq, so a stream
        # that dies cannot be resumed exactly; the message history is the
        # only way to learn whether the turn already finished.
        record: list = []
        client = self._client("event: busy\ndata: {}\n\n", record=record)
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertIn("messages", [item[0] for item in record])
        self.assertFalse(turn.succeeded)
        self.assertEqual(turn.reason, "stream_closed")

    def test_a_recovered_answer_is_a_success_not_a_retryable_stream_closed(self):
        # Forcing stream_closed here would be retried, posting a continuation
        # into a session that already holds the answer, and the recovered text
        # would be dropped when the turn is reset.
        history_reads = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal history_reads
            if request.url.path.endswith("/messages"):
                history_reads += 1
                messages = [{"text": "the previous answer"}]
                if history_reads > 1:
                    messages.append({"text": "the finished answer"})
                return httpx.Response(200, json=messages)
            return self._route(request, "event: busy\ndata: {}\n\n")

        client = self._client_for(handler)
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertEqual(turn.reason, "success")
        self.assertTrue(turn.succeeded)
        self.assertFalse(turn.retryable)
        self.assertEqual(turn.text, "the finished answer")

    def test_a_previous_rounds_history_cannot_complete_the_current_turn(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/messages"):
                return httpx.Response(200, json=[{"text": "the previous answer"}])
            return self._route(request, "event: busy\ndata: {}\n\n")

        client = self._client_for(handler)
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertEqual(turn.reason, "stream_closed")
        self.assertTrue(turn.retryable)
        self.assertEqual(turn.text, "")

    def test_an_empty_history_still_reports_a_retryable_stream_closed(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/messages"):
                return httpx.Response(200, json=[])
            return self._route(request, "event: busy\ndata: {}\n\n")

        client = self._client_for(handler)
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertEqual(turn.reason, "stream_closed")
        self.assertTrue(turn.retryable)
        self.assertEqual(turn.text, "")

    def test_a_terminal_frames_usage_becomes_the_turn_token_count(self):
        client = self._client(
            "event: ui\ndata: {\"ui\": {\"kind\": \"text\", \"text\": \"done\"}}\n\n"
            "event: idle\ndata: {\"usage\": {\"input_tokens\": 120, \"output_tokens\": 30}}\n\n",
        )
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertEqual(turn.token_count, 150)
        usage_rows = [row for row in turn.trace if "usage" in row]
        self.assertEqual(len(usage_rows), 1)
        self.assertEqual(usage_rows[0]["usage"], {"input_tokens": 120, "output_tokens": 30})

    def test_a_turn_without_reported_usage_keeps_a_zero_token_count(self):
        client = self._client("event: busy\ndata: {}\n\nevent: idle\ndata: {}\n\n")
        turn = self._run(client)
        asyncio.run(client.close())
        self.assertEqual(turn.token_count, 0)

    def test_a_closed_client_is_a_coded_retryable_error_not_a_bare_runtime_error(self):
        # The manager closes the client it replaces when the endpoint changes
        # (a MiMo restart).  A detached round still holding it used to get
        # httpx's own uncoded RuntimeError, which escaped run_round's guards
        # and was reported as runner_failed: "the arena itself is broken".
        client = self._client("event: idle\ndata: {}\n\n")
        asyncio.run(client.close())
        self.assertFalse(client.alive)

        with self.assertRaises(mimo.MimoError) as caught:
            self._run(client)
        self.assertEqual(caught.exception.code, "mimo_service_unreachable")
        self.assertIn("mimo_service_unreachable", mimo.RETRYABLE_TURN_REASONS)
        self.assertNotIn("fixture-token", str(caught.exception))

    def test_a_closed_client_reports_the_same_code_from_a_plain_request(self):
        client = self._client("event: idle\ndata: {}\n\n")
        asyncio.run(client.close())
        with self.assertRaises(mimo.MimoError) as caught:
            asyncio.run(client.health())
        self.assertEqual(caught.exception.code, "mimo_service_unreachable")

    def test_a_genuine_mimo_error_keeps_its_own_code_through_the_new_clause(self):
        # MimoError subclasses RuntimeError, so a RuntimeError clause ordered
        # before it would relabel every real failure as unreachable.
        client = self._client("event: idle\ndata: {}\n\n")

        async def scenario():
            with unittest.mock.patch.object(
                client, "health",
                new=unittest.mock.AsyncMock(
                    side_effect=mimo.MimoError("mimo_engine_not_ready", "starting up"),
                ),
            ):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / "ws").mkdir()
                    return await client.run_round(
                        lane_id="lane-a",
                        attempt_id="attempt-1",
                        workspace=root / "ws",
                        state_directory=root / "state",
                        model_id="mimo-x-pro-preview",
                        prompt="go",
                        inactivity_seconds=30.0,
                        hard_cap_seconds=30.0,
                    )

        with self.assertRaises(mimo.MimoError) as caught:
            asyncio.run(scenario())
        asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "mimo_engine_not_ready")

    def test_a_live_client_reports_itself_alive(self):
        client = self._client("event: idle\ndata: {}\n\n")
        self.assertTrue(client.alive)
        asyncio.run(client.close())
        self.assertFalse(client.alive)

    def test_an_inactive_turn_hits_the_wall_timeout(self):
        client = self._client("event: busy\ndata: {}\n\n")
        with self.assertRaises(mimo.MimoError) as caught:
            self._run(client, inactivity_seconds=0.0, hard_cap_seconds=30.0)
        asyncio.run(client.close())
        self.assertEqual(caught.exception.code, "wall_timeout")

    def test_the_trace_carries_frames_but_never_the_token(self):
        client = self._client(
            "event: ui\ndata: {\"ui\": {\"kind\": \"text\", \"text\": \"hello\"}}\n\n"
            "event: idle\ndata: {}\n\n",
        )
        turn = self._run(client)
        asyncio.run(client.close())
        serialized = json.dumps(turn.trace, ensure_ascii=False)
        self.assertIn("\"ui\"", serialized)
        self.assertNotIn("fixture-token", serialized)

    def test_the_same_lane_is_serial_while_different_lanes_overlap(self):
        client = self._client("event: busy\ndata: {}\n\nevent: idle\ndata: {}\n\n")

        async def scenario():
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for name in ("wsa", "wsb"):
                    (root / name).mkdir()

                async def run(lane: str, workspace: str):
                    return await client.run_round(
                        lane_id=lane,
                        attempt_id=f"attempt-{lane}",
                        workspace=root / workspace,
                        state_directory=root / f"state-{lane}",
                        model_id="mimo-x-pro-preview",
                        prompt="go",
                        inactivity_seconds=30.0,
                        hard_cap_seconds=30.0,
                    )

                same = await asyncio.gather(run("lane-a", "wsa"), run("lane-a", "wsa"))
                different = await asyncio.gather(run("lane-a", "wsa"), run("lane-b", "wsb"))
                return same, different

        same, different = asyncio.run(scenario())
        asyncio.run(client.close())
        self.assertEqual({turn.session_id for turn in same}, {"ses_one"})
        self.assertEqual({turn.session_id for turn in different}, {"ses_one", "ses_two"})


class SharedBrowserValidationTests(unittest.TestCase):
    def test_the_validator_is_shared_and_adapter_neutral(self):
        from arena_authoring.services import browser_validation, zcode

        # Both adapters must reach the same implementation, and the module
        # must not depend on either adapter.
        self.assertTrue(callable(browser_validation.validate_rendered_checkpoint))
        self.assertTrue(callable(zcode.validate_rendered_checkpoint))
        source = Path(browser_validation.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import zcode", source)
        self.assertNotIn("from arena_authoring.services.mimo", source)

    def test_skipping_validation_is_reported_explicitly(self):
        from arena_authoring.services import browser_validation

        with tempfile.TemporaryDirectory() as directory:
            evidence = browser_validation.validate_rendered_checkpoint(
                Path(directory), "index.html", Path(directory), "attempt-1", enabled=False,
            )
            result = asyncio.run(evidence)
        self.assertEqual(result, {"ok": True, "skipped": True})

    def test_the_zcode_wrapper_still_raises_zcode_error(self):
        from arena_authoring.services import zcode

        # authoring_execution catches zcode.ZcodeError around this call.
        # The setting is patched rather than relied on: the wrapper defaults to
        # settings.zcode_browser_validation, so with
        # ARENA_ZCODE_BROWSER_VALIDATION=false in the environment the validator
        # would short-circuit and never raise.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "missing-checkpoint"
            with unittest.mock.patch.object(
                zcode.settings, "zcode_browser_validation", True,
            ):
                with self.assertRaises(zcode.ZcodeError):
                    asyncio.run(zcode.validate_rendered_checkpoint(
                        root, "index.html", Path(directory), "attempt-1",
                    ))


class MimoServiceManagerTests(unittest.TestCase):
    def _endpoint_environment(self, directory: str) -> dict[str, str]:
        (Path(directory) / "desktop-api.json").write_text(json.dumps({
            "api": 1, "port": 7681, "token": "fixture-token", "pid": os.getpid(),
        }), encoding="utf-8")
        return {"ARENA_MIMO_USERDATA": directory}

    def test_one_client_is_reused_within_a_loop_and_rebuilt_across_loops(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = self._endpoint_environment(directory)

            async def scenario():
                first = await mimo.mimo_client(environment=environment)
                second = await mimo.mimo_client(environment=environment)
                return first is second

            self.assertTrue(asyncio.run(scenario()))

            clients = []

            async def other_loop():
                clients.append(await mimo.mimo_client(environment=environment))

            asyncio.run(other_loop())
            asyncio.run(other_loop())
            # Each fresh loop gets its own client; asyncio primitives must not be
            # shared between the control and execution loops.
            self.assertIsNot(clients[0], clients[1])
            asyncio.run(mimo.shutdown_mimo_service())

    def test_shutdown_is_safe_when_no_client_was_ever_created(self):
        asyncio.run(mimo.shutdown_mimo_service())

    def test_validate_configuration_requires_a_running_desktop(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(mimo.MimoError) as caught:
                asyncio.run(mimo.validate_configuration({"ARENA_MIMO_USERDATA": directory}))
        self.assertEqual(caught.exception.code, "mimo_desktop_not_running")

    def test_an_endpoint_change_forces_a_new_client_and_closes_the_old_one(self):
        # After a MiMo restart the port (and likely the token) differ, so the
        # manager must never keep sending the old bearer token to whatever now
        # owns the old port.
        with tempfile.TemporaryDirectory() as directory:
            environment = self._endpoint_environment(directory)

            async def scenario():
                first = await mimo.mimo_client(environment=environment)
                (Path(directory) / "desktop-api.json").write_text(json.dumps({
                    "api": 1, "port": 7682, "token": "fixture-token", "pid": os.getpid(),
                }), encoding="utf-8")
                second = await mimo.mimo_client(environment=environment)
                return first, second

            first, second = asyncio.run(scenario())
            self.assertIsNot(first, second)
            self.assertTrue(first._http.is_closed)
            asyncio.run(mimo.shutdown_mimo_service())

    def test_shutdown_closes_every_client_even_when_one_close_raises(self):
        # One client's close() raising must not orphan the rest: shutdown()
        # clears its bookkeeping dicts up front, so a propagating error used
        # to leak every entry that had not been closed yet.
        with tempfile.TemporaryDirectory() as directory:
            environment = self._endpoint_environment(directory)

            foreign_loop = asyncio.new_event_loop()
            foreign_thread = threading.Thread(target=foreign_loop.run_forever, daemon=True)
            foreign_thread.start()
            try:
                async def scenario():
                    current_client = await mimo.mimo_client(environment=environment)
                    current_client.close = unittest.mock.AsyncMock(side_effect=RuntimeError("boom"))
                    foreign_client = asyncio.run_coroutine_threadsafe(
                        mimo.mimo_client(environment=environment), foreign_loop,
                    ).result(timeout=5)
                    await mimo.shutdown_mimo_service()
                    return foreign_client

                foreign_client = asyncio.run(scenario())
                self.assertTrue(foreign_client._http.is_closed)
            finally:
                foreign_loop.call_soon_threadsafe(foreign_loop.stop)
                foreign_thread.join(timeout=5)
                foreign_loop.close()


class MimoRegistrationTests(unittest.TestCase):
    def test_both_text_models_are_registered_as_authoring_only_adapters(self):
        from arena_authoring.services import authoring_adapters

        for adapter_id, model_id in (
            ("mimo+mimo-x-pro-preview", "mimo-x-pro-preview"),
            ("mimo+mimo-x-flash-preview", "mimo-x-flash-preview"),
        ):
            spec = authoring_adapters.get_authoring_adapter_spec(adapter_id)
            self.assertIsNotNone(spec, adapter_id)
            self.assertEqual(spec.execution_mode, "mimo_session")
            self.assertEqual(spec.selected_model_id, model_id)
            self.assertTrue(spec.capabilities["filesystem"])
            self.assertTrue(spec.binary, "a falsy binary fails registry validation")

    def test_mimo_is_absent_from_the_evaluation_presets(self):
        from arena_authoring.config import HARNESS_PRESETS

        self.assertNotIn("mimo+mimo-x-pro-preview", HARNESS_PRESETS)

    def test_the_registry_still_validates_after_adding_mimo(self):
        from arena_authoring.services import authoring_adapters

        specs = authoring_adapters.registered_authoring_adapters()
        identifiers = [spec.id for spec in specs]
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_watchdog_settings_exist_with_mimo_names(self):
        from arena_authoring.config import settings

        for name in (
            "mimo_turn_hard_cap_seconds",
            "mimo_attempt_hard_cap_seconds",
            "mimo_continuation_hard_cap_seconds",
            "mimo_continuation_inactivity_seconds",
            "mimo_retry_initial_delay_seconds",
            "mimo_retry_max_delay_seconds",
            "mimo_pool_minimum",
        ):
            self.assertTrue(hasattr(settings, name), name)

    def test_a_setup_guide_explains_the_session_pool_requirement(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SETUP_GUIDES

        guide = AUTHORING_ADAPTER_SETUP_GUIDES["mimo"]
        joined = " ".join(guide.configuration_steps)
        self.assertIn("会话", joined)


class MimoProbeTests(unittest.TestCase):
    def _spec(self):
        from arena_authoring.services import authoring_adapters

        return authoring_adapters.get_authoring_adapter_spec("mimo+mimo-x-pro-preview")

    def test_the_probe_never_starts_a_process(self):
        from unittest.mock import AsyncMock, patch

        from arena_authoring.services import authoring_adapters

        with patch(
            "arena_authoring.services.mimo.validate_configuration",
            new=AsyncMock(return_value="MiMo Desktop 1.2.3"),
        ), patch(
            "arena_authoring.services.authoring_adapters._start_owned_probe",
            new=AsyncMock(side_effect=AssertionError("must not spawn a process")),
        ):
            probe = asyncio.run(authoring_adapters.probe_authoring_adapter(self._spec()))

        self.assertTrue(probe.available)
        self.assertEqual(probe.version, "MiMo Desktop 1.2.3")

    def test_a_stopped_desktop_is_reported_as_unavailable(self):
        from unittest.mock import AsyncMock, patch

        from arena_authoring.services import authoring_adapters, mimo

        with patch(
            "arena_authoring.services.mimo.validate_configuration",
            new=AsyncMock(side_effect=mimo.MimoError("mimo_desktop_not_running", "off")),
        ):
            probe = asyncio.run(authoring_adapters.probe_authoring_adapter(self._spec()))

        self.assertFalse(probe.available)
        self.assertEqual(probe.reason, "mimo_desktop_not_running")

    def test_a_signed_out_desktop_is_available_but_not_eligible(self):
        from unittest.mock import AsyncMock, patch

        from arena_authoring.services import authoring_adapters, mimo

        with patch(
            "arena_authoring.services.mimo.validate_configuration",
            new=AsyncMock(side_effect=mimo.MimoError("authentication_required", "sign in")),
        ):
            availability = asyncio.run(
                authoring_adapters.authoring_adapter_status(self._spec())
            )

        self.assertTrue(availability.available)
        self.assertFalse(availability.eligible)
        self.assertEqual(availability.reason, "authentication_required")

    def test_an_unexpected_non_mimo_error_is_reported_not_raised(self):
        from unittest.mock import AsyncMock, patch

        from arena_authoring.services import authoring_adapters

        with patch(
            "arena_authoring.services.mimo.validate_configuration",
            new=AsyncMock(side_effect=OSError("boom")),
        ):
            probe = asyncio.run(authoring_adapters.probe_authoring_adapter(self._spec()))

        self.assertFalse(probe.available)
        self.assertEqual(probe.reason, "version_probe_failed")


class MimoParserLaneTests(unittest.TestCase):
    def test_a_parser_turn_reports_its_diagnostic_without_the_token(self):
        from unittest.mock import AsyncMock, patch

        from arena_authoring.services import authoring_imports, mimo

        class FakeClient:
            def redactions(self):
                return ("fixture-token",)

            async def run_round(self, **keywords):
                return mimo.MimoTurn(
                    text="wrote draft.json",
                    reason="success",
                    session_id="ses_parser",
                    trace=({"event": "ui", "kind": "text", "ui": "saw fixture-token"},),
                )

        with tempfile.TemporaryDirectory() as directory, patch(
            "arena_authoring.services.mimo.mimo_client",
            new=AsyncMock(return_value=FakeClient()),
        ):
            diagnostic = asyncio.run(
                authoring_imports._run_mimo_adapter(self._spec(), Path(directory), "parse this")
            )

        self.assertEqual(diagnostic["returncode"], 0)
        self.assertNotIn("fixture-token", json.dumps(diagnostic))

    def _spec(self):
        return SimpleNamespace(
            id="mimo+mimo-x-pro-preview",
            binary="mimo-desktop-api",
            environment_allowlist=("PATH",),
            execution_mode="mimo_session",
            selected_model_id="mimo-x-pro-preview",
            selected_model_provider=None,
        )

    def test_a_failed_parser_turn_raises_an_import_error(self):
        from unittest.mock import AsyncMock, patch

        from arena_authoring.services import authoring_imports, mimo

        with tempfile.TemporaryDirectory() as directory, patch(
            "arena_authoring.services.mimo.mimo_client",
            new=AsyncMock(side_effect=mimo.MimoError("wall_timeout", "stalled")),
        ):
            with self.assertRaises(authoring_imports.AuthoringImportError) as caught:
                asyncio.run(
                    authoring_imports._run_mimo_adapter(self._spec(), Path(directory), "parse this")
                )

        self.assertEqual(caught.exception.code, "timed_out")

    def test_a_failed_parser_turn_keeps_its_trace_and_still_redacts_the_token(self):
        # The failure path used to rebuild the collector, discarding every row
        # already fed to it, so a FAILED turn reported no diagnostics at all --
        # exactly when they are needed.
        from unittest.mock import AsyncMock, patch

        from arena_authoring.services import authoring_imports, mimo

        class FakeClient:
            def redactions(self):
                return ("fixture-token",)

            async def run_round(self, **keywords):
                raise mimo.MimoError(
                    "wall_timeout",
                    "stalled",
                    (
                        {"event": "busy"},
                        {"event": "ui", "kind": "tool", "ui": "ran fixture-token"},
                    ),
                )

        with tempfile.TemporaryDirectory() as directory, patch(
            "arena_authoring.services.mimo.mimo_client",
            new=AsyncMock(return_value=FakeClient()),
        ):
            with self.assertRaises(authoring_imports.AuthoringImportError) as caught:
                asyncio.run(
                    authoring_imports._run_mimo_adapter(self._spec(), Path(directory), "parse this")
                )

        diagnostic = caught.exception.diagnostic
        serialized = json.dumps(diagnostic, ensure_ascii=False)
        self.assertEqual(caught.exception.code, "timed_out")
        self.assertIn("arena_mimo_trace", serialized)
        self.assertIn("\\\"event\\\": \\\"busy\\\"", serialized)
        self.assertIn("wall_timeout", serialized)
        self.assertNotIn("fixture-token", serialized)
        self.assertIn("[redacted]", serialized)
