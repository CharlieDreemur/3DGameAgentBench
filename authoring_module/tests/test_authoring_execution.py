import asyncio
import dataclasses
import inspect
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from arena_authoring.config import AuthoringAdapterSpec, Settings
from arena_authoring.database import Base, get_db
from arena_authoring.main import app
from arena_authoring.services.attempt_logs import HEADER as ATTEMPT_LOG_HEADER, iter_log_lines
from arena_authoring.services.authoring_adapters import AuthoringAdapterAvailability, AuthoringAdapterProbe
from arena_authoring.services.authoring_lanes import settings as lane_settings


class AuthoringExecutionQuotaSettingsTests(unittest.TestCase):
    def _settings(self, overrides: dict[str, str] | None = None) -> Settings:
        with patch.dict(os.environ, overrides or {}, clear=True):
            return Settings()

    def test_exact_defaults_and_arena_environment_names(self):
        settings = self._settings()
        self.assertEqual(settings.authoring_attempt_wall_timeout_seconds, 14400)
        self.assertEqual(settings.authoring_attempt_retry_count, -1)
        self.assertEqual(settings.authoring_log_max_bytes, 24576)
        self.assertEqual(settings.authoring_checkpoint_max_bytes, 536870912)

    def test_inclusive_boundaries_and_invalid_overrides_fail_validation(self):
        fields = (
            ("authoring_attempt_wall_timeout_seconds", "ARENA_AUTHORING_ATTEMPT_WALL_TIMEOUT_SECONDS", 1, 86400),
            ("authoring_attempt_retry_count", "ARENA_AUTHORING_ATTEMPT_RETRY_COUNT", -1, 10),
            ("authoring_log_max_bytes", "ARENA_AUTHORING_LOG_MAX_BYTES", 1024, 24576),
            ("authoring_checkpoint_max_bytes", "ARENA_AUTHORING_CHECKPOINT_MAX_BYTES", 1048576, 4294967296),
        )
        for field, environment_name, minimum, maximum in fields:
            with self.subTest(field=field, boundary="minimum"):
                self.assertEqual(getattr(self._settings({environment_name: str(minimum)}), field), minimum)
            with self.subTest(field=field, boundary="maximum"):
                self.assertEqual(getattr(self._settings({environment_name: str(maximum)}), field), maximum)
            for invalid in ("not-an-integer", str(minimum - 1), str(maximum + 1)):
                with self.subTest(field=field, invalid=invalid):
                    with self.assertRaises(ValidationError):
                        self._settings({environment_name: invalid})


class AuthoringCodexConversationConfigTests(unittest.TestCase):
    def test_registered_codex_authoring_profiles_use_acp_sessions(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        codex_profiles = [spec for spec in AUTHORING_ADAPTER_SPECS if spec.id.startswith("codex+")]
        self.assertTrue(codex_profiles)
        for profile in codex_profiles:
            with self.subTest(adapter=profile.id):
                self.assertEqual(profile.execution_mode, "acp_process")
                self.assertEqual(profile.binary, "npx")
                self.assertEqual(profile.prompt_transport, "stdin")
                self.assertIsNotNone(profile.acp_model_id)


class _AuthoringExecutionFixture(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{self.root / 'execution.db'}")
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

        async def setup_database():
            async with self.engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)

        async def override_get_db():
            async with self.sessions() as session:
                yield session

        asyncio.run(setup_database())
        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)
        self.sandbox_patch = patch.object(lane_settings, "sandbox_dir", self.root / "sandbox")
        self.sandbox_patch.start()
        self.record_path = self.root / "harness-record.json"
        self.script_path = self.root / "fixture_harness.py"
        self.script_path.write_text(
            "import hashlib, json, os, pathlib, sys\n"
            "prompt = sys.stdin.buffer.read()\n"
            "record = pathlib.Path(os.environ['AUTHORING_EXECUTION_RECORD'])\n"
            "record.write_text(json.dumps({'stdin': prompt.decode(), 'cwd': os.getcwd(), 'argv': sys.argv[1:], 'env_keys': sorted(os.environ)}), encoding='utf-8')\n"
            "workspace = pathlib.Path.cwd()\n"
            "(workspace / 'assets').mkdir(exist_ok=True)\n"
            "digest = hashlib.sha256(prompt).hexdigest()\n"
            "(workspace / 'index.html').write_text(f'<!doctype html><meta name=\"build\" content=\"{digest}\"><script src=\"assets/game.js\"></script>', encoding='utf-8')\n"
            "(workspace / 'assets' / 'game.js').write_bytes(b'fixture-game-bytes')\n",
            encoding="utf-8",
        )
        self.adapter = AuthoringAdapterSpec(
            id="fixture-execution",
            display_name="Fixture Execution",
            kind="built_in",
            binary=sys.executable,
            argv=(str(self.script_path),),
            prompt_transport="stdin",
            cwd_binding="workspace",
            environment_policy_id="fixture-policy",
            environment_allowlist=("AUTHORING_EXECUTION_RECORD", "AUTHORING_EXECUTION_RELEASE"),
            version_probe_argv=("--version",),
            generation_parameters={},
            capabilities={"network": False},
        )
        self.adapter_registry_patch = patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter,))
        self.adapter_probe_patch = patch(
            "arena_authoring.services.authoring_adapters.probe_authoring_adapter",
            return_value=AuthoringAdapterProbe(available=True, version="fixture-cli 1.0"),
        )
        self.browser_preflight_patch = patch(
            "arena_authoring.services.browser_preflight.validate_workspace",
            new=AsyncMock(return_value=None),
        )
        self.adapter_registry_patch.start()
        self.adapter_probe_patch.start()
        self.browser_preflight_patch.start()
        self.environment_patch = patch.dict(os.environ, {"AUTHORING_EXECUTION_RECORD": str(self.record_path)})
        self.environment_patch.start()

    def tearDown(self):
        from arena_authoring.services import authoring_execution
        asyncio.run(authoring_execution.shutdown_authoring_execution())
        self.client.close()
        app.dependency_overrides.pop(get_db, None)
        self.environment_patch.stop()
        self.browser_preflight_patch.stop()
        self.adapter_probe_patch.stop()
        self.adapter_registry_patch.stop()
        self.sandbox_patch.stop()
        asyncio.run(self.engine.dispose())
        self.temporary_directory.cleanup()

    def ready_lane(self, count: int = 1) -> tuple[dict, dict]:
        draft = self.client.post("/api/drafts").json()
        rounds = []
        for position, sentinel in enumerate((
            "ROUND-ONE-EXACT-PROMPT",
            "ROUND-TWO-MUST-NOT-LEAK",
            "ROUND-THREE-MUST-NOT-LEAK",
            "ROUND-FOUR-MUST-NOT-LEAK",
            "ROUND-FIVE-MUST-NOT-LEAK",
        ), start=1):
            prompt = f"Perform task {position} and observe result {position}. {sentinel}"
            rounds.append({
                "turn_type": "build",
                "prompt": prompt,
            })
        saved = self.client.put(
            f"/api/drafts/{draft['id']}/snapshot",
            json={"base_revision": draft["revision"], "title": "Execution fixture", "rounds": rounds},
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json()["validation_status"], "ready", saved.text)
        adapters = (self.adapter,)
        selections = [{"adapter_id": self.adapter.id, "generation_parameters": {}}]
        if count == 2:
            second = AuthoringAdapterSpec(
                id="fixture-execution-two",
                display_name="Fixture Execution Two",
                kind="built_in",
                binary=sys.executable,
                argv=(str(self.script_path),),
                prompt_transport="stdin",
                cwd_binding="workspace",
                environment_policy_id="fixture-policy-two",
                environment_allowlist=("AUTHORING_EXECUTION_RECORD", "AUTHORING_EXECUTION_RELEASE"),
                version_probe_argv=("--version",),
                generation_parameters={},
                capabilities={"network": False},
            )
            adapters = (self.adapter, second)
            selections.append({"adapter_id": second.id, "generation_parameters": {}})
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", adapters), patch(
            "arena_authoring.services.authoring_adapters.probe_authoring_adapter",
            return_value=AuthoringAdapterProbe(available=True, version="fixture-cli 1.0"),
        ):
            lane_set = self.client.post(
                f"/api/drafts/{saved.json()['id']}/lane-sets",
                json={"base_revision": saved.json()["revision"], "selections": selections},
            )
        self.assertEqual(lane_set.status_code, 201, lane_set.text)
        return saved.json(), lane_set.json()

    def ready_lanes(self) -> tuple[dict, dict]:
        return self.ready_lane(count=2)

    def wait_for_lane_status(self, draft: dict, lane_set: dict, lane_id: str, statuses={"succeeded", "failed", "cancelled", "timed_out", "interrupted"}) -> dict:
        for _ in range(100):
            projection = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution").json()
            lane = next(item for item in projection["lanes"] if item["lane_id"] == lane_id)
            if lane["status"] in statuses:
                return lane
            time.sleep(0.02)
        self.fail("lane did not reach a terminal state")


class AuthoringExecutionTracerTests(_AuthoringExecutionFixture):
    def test_round_one_api_tracer_persists_attempt_and_checkpoint(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        response = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(response.status_code, 202, response.text)
        for _ in range(50):
            projection = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution")
            self.assertEqual(projection.status_code, 200, projection.text)
            body = projection.json()
            if body["lanes"][0]["status"] == "succeeded" and body["lanes"][0]["checkpoints"]:
                break
            time.sleep(0.02)
        self.assertEqual(body["lanes"][0]["status"], "succeeded")
        usage_files = list(self.root.rglob("attempt-*.usage.json"))
        self.assertEqual(len(usage_files), 1)
        usage = json.loads(usage_files[0].read_text(encoding="utf-8"))
        self.assertEqual(usage["lane_id"], lane["id"])
        self.assertEqual(usage["status"], "estimated")
        self.assertEqual(usage["records"][0]["source"], "local_estimate")
        self.assertEqual(body["lanes"][0]["checkpoints"][0]["entry_path"], "index.html")
        # Two fixture files, one runner note, and three core three.js files.
        self.assertEqual(body["lanes"][0]["checkpoints"][0]["file_count"], 6)
        checkpoint = body["lanes"][0]["checkpoints"][0]
        self.assertTrue(checkpoint["preview_url"].endswith(f"/{checkpoint['id']}/index.html"))
        stale = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(stale.status_code, 409, stale.text)
        self.assertEqual(len(projection.json()["lanes"][0]["attempts"]), 1)

    def test_cancel_waits_for_the_owned_attempt_before_restoring_the_workspace(self):
        from arena_authoring.services import authoring_execution

        backend = dataclasses.replace(
            self.adapter,
            id="cursor-backend+default",
            display_name="Cursor Backend + Default Model",
            kind="remote_api",
            binary="https://api.cursor.com",
            argv=(),
            environment_policy_id="cursor-cloud-api-v1",
            environment_allowlist=("CURSOR_API_KEY",),
            version_probe_argv=(),
            execution_mode="cursor_cloud",
        )
        availability = AuthoringAdapterAvailability(
            backend, True, True, "Cursor Cloud Agents API v1", None,
        )
        started = threading.Event()
        observed_fresh_sessions = []

        async def fake_run(
            workspace, prompt, position, max_bytes, log_max_bytes, on_output, on_remote,
            fresh_session=False,
        ):
            observed_fresh_sessions.append(fresh_session)
            if len(observed_fresh_sessions) > 1:
                (workspace / "index.html").write_text("<!doctype html><title>retry</title>", encoding="utf-8")
                return 0, [], 0, 0, False
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(0.05)
                (workspace / "late-write.txt").write_text("must be removed", encoding="utf-8")
                raise

        original_adapter, self.adapter = self.adapter, backend
        try:
            with patch(
                "arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (backend,),
            ), patch(
                "arena_authoring.services.authoring_adapters.authoring_adapter_status",
                new=AsyncMock(return_value=availability),
            ), patch("arena_authoring.services.cursor_cloud.run_round", new=fake_run):
                draft, lane_set = self.ready_lane()
                lane = lane_set["lanes"][0]
                launched = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                    json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
                )
                self.assertEqual(launched.status_code, 202, launched.text)
                self.assertTrue(started.wait(1))
                cancelled = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{launched.json()['attempt_id']}/cancel",
                    json={
                        "expected_draft_revision": draft["revision"],
                        "expected_state_generation": launched.json()["state_generation"],
                    },
                )
                self.assertEqual(cancelled.status_code, 202, cancelled.text)
                time.sleep(0.1)
                workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
                self.assertFalse((workspace / "late-write.txt").exists())
                retried = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{launched.json()['attempt_id']}/retry",
                    json={
                        "expected_draft_revision": draft["revision"],
                        "expected_state_generation": cancelled.json()["state_generation"],
                    },
                )
                self.assertEqual(retried.status_code, 202, retried.text)
                terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
                self.assertEqual(terminal["status"], "succeeded", terminal)
                self.assertEqual(observed_fresh_sessions, [False, True])
        finally:
            self.adapter = original_adapter

    def test_incomplete_cancellation_stays_pending_until_workspace_recovery_succeeds(self):
        from arena_authoring.services import authoring_execution

        backend = dataclasses.replace(
            self.adapter,
            id="cursor-backend+default",
            display_name="Cursor Backend + Default Model",
            kind="remote_api",
            binary="https://api.cursor.com",
            argv=(),
            environment_policy_id="cursor-cloud-api-v1",
            environment_allowlist=("CURSOR_API_KEY",),
            version_probe_argv=(),
            execution_mode="cursor_cloud",
        )
        availability = AuthoringAdapterAvailability(
            backend, True, True, "Cursor Cloud Agents API v1", None,
        )
        started = threading.Event()

        async def fake_run(workspace, *args, **kwargs):
            (workspace / "partial.txt").write_text("dirty", encoding="utf-8")
            started.set()
            await asyncio.Event().wait()

        original_adapter, self.adapter = self.adapter, backend
        try:
            with patch(
                "arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (backend,),
            ), patch(
                "arena_authoring.services.authoring_adapters.authoring_adapter_status",
                new=AsyncMock(return_value=availability),
            ), patch("arena_authoring.services.cursor_cloud.run_round", new=fake_run):
                draft, lane_set = self.ready_lane()
                lane = lane_set["lanes"][0]
                launched = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                    json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
                )
                self.assertEqual(launched.status_code, 202, launched.text)
                self.assertTrue(started.wait(1))
                command = {
                    "expected_draft_revision": draft["revision"],
                    "expected_state_generation": launched.json()["state_generation"],
                }
                with patch.object(authoring_execution, "_reset_workspace", side_effect=OSError("disk busy")):
                    first = self.client.post(
                        f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{launched.json()['attempt_id']}/cancel",
                        json=command,
                    )
                self.assertEqual(first.status_code, 503, first.text)
                self.assertEqual(first.json()["detail"]["code"], "cancellation_incomplete")
                pending = self.client.get(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
                ).json()["lanes"][0]
                self.assertEqual(pending["status"], "cancelling")
                self.assertEqual(pending["active_attempt_id"], launched.json()["attempt_id"])
                self.assertEqual(pending["available_actions"], ["cancel"])

                finished = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{launched.json()['attempt_id']}/cancel",
                    json=command,
                )
                self.assertEqual(finished.status_code, 202, finished.text)
                terminal = self.client.get(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
                ).json()["lanes"][0]
                self.assertEqual(terminal["status"], "cancelled")
                workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
                self.assertFalse((workspace / "partial.txt").exists())
        finally:
            self.adapter = original_adapter

    def test_remote_stop_failure_keeps_cancellation_retryable(self):
        from arena_authoring.services import authoring_execution

        backend = dataclasses.replace(
            self.adapter,
            id="cursor-backend+default",
            display_name="Cursor Backend + Default Model",
            kind="remote_api",
            binary="https://api.cursor.com",
            argv=(),
            environment_policy_id="cursor-cloud-api-v1",
            environment_allowlist=("CURSOR_API_KEY",),
            version_probe_argv=(),
            execution_mode="cursor_cloud",
        )
        availability = AuthoringAdapterAvailability(
            backend, True, True, "Cursor Cloud Agents API v1", None,
        )
        started = threading.Event()

        async def fake_run(workspace, *args, **kwargs):
            (workspace / "partial.txt").write_text("dirty", encoding="utf-8")
            started.set()
            await asyncio.Event().wait()

        original_adapter, self.adapter = self.adapter, backend
        try:
            with patch(
                "arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (backend,),
            ), patch(
                "arena_authoring.services.authoring_adapters.authoring_adapter_status",
                new=AsyncMock(return_value=availability),
            ), patch("arena_authoring.services.cursor_cloud.run_round", new=fake_run), patch(
                "arena_authoring.services.cursor_cloud.cancel_remote",
                new=AsyncMock(side_effect=[RuntimeError("remote unavailable"), None]),
            ):
                draft, lane_set = self.ready_lane()
                lane = lane_set["lanes"][0]
                launched = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                    json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
                )
                self.assertEqual(launched.status_code, 202, launched.text)
                self.assertTrue(started.wait(1))
                attempt_id = launched.json()["attempt_id"]
                authoring_execution._LIVE_ATTEMPTS[attempt_id].remote = (
                    "agent-id", "run-id", "https://api.cursor.com",
                )
                command = {
                    "expected_draft_revision": draft["revision"],
                    "expected_state_generation": launched.json()["state_generation"],
                }

                first = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{attempt_id}/cancel",
                    json=command,
                )
                self.assertEqual(first.status_code, 503, first.text)
                self.assertEqual(first.json()["detail"]["code"], "cancellation_incomplete")
                pending = self.client.get(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
                ).json()["lanes"][0]
                self.assertEqual(pending["status"], "cancelling")
                self.assertIn(attempt_id, authoring_execution._LIVE_ATTEMPTS)

                finished = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{attempt_id}/cancel",
                    json=command,
                )
                self.assertEqual(finished.status_code, 202, finished.text)
                terminal = self.client.get(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
                ).json()["lanes"][0]
                self.assertEqual(terminal["status"], "cancelled")
        finally:
            self.adapter = original_adapter

    def test_cursor_backend_runs_without_starting_a_local_cli(self):
        backend = dataclasses.replace(
            self.adapter,
            id="cursor-backend+default",
            display_name="Cursor Backend + Default Model",
            kind="remote_api",
            binary="https://api.cursor.com",
            argv=(),
            environment_policy_id="cursor-cloud-api-v1",
            environment_allowlist=("CURSOR_API_KEY",),
            version_probe_argv=(),
            execution_mode="cursor_cloud",
        )
        availability = AuthoringAdapterAvailability(
            backend, True, True, "Cursor Cloud Agents API v1", None,
        )

        async def fake_run(workspace, prompt, position, max_bytes, log_max_bytes, on_output, on_remote):
            self.assertIn("ROUND-ONE-EXACT-PROMPT", prompt)
            (workspace / "index.html").write_text("<!doctype html><title>backend</title>", encoding="utf-8")
            line = json.dumps({"type": "result", "is_error": False, "result": "Built with Cursor Backend."})
            on_output(([line], 1, len(line.encode()) + 1, False))
            return 0, [line], 1, len(line.encode()) + 1, False

        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (backend,)), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status", new=AsyncMock(return_value=availability),
        ), patch("arena_authoring.services.cursor_cloud.run_round", new=fake_run), patch(
            "arena_authoring.services.authoring_execution._run_owned_process", new=AsyncMock(side_effect=AssertionError("local CLI must not run")),
        ):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build",
                "prompt": f"Perform task {position} and observe result {position}. " + ("ROUND-ONE-EXACT-PROMPT" if position == 1 else f"ROUND-{position}"),
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "Backend fixture", "rounds": rounds},
            ).json()
            lane_response = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": saved["revision"], "selections": [{"adapter_id": backend.id, "generation_parameters": {}}]},
            )
            self.assertEqual(lane_response.status_code, 201, lane_response.text)
            lane_set = lane_response.json()
            lane = lane_set["lanes"][0]
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": saved["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded")
            self.assertEqual(terminal["checkpoints"][0]["entry_path"], "index.html")

    def test_cursor_run_failure_waits_for_an_explicit_fresh_retry(self):
        from arena_authoring.services import authoring_execution, cursor_cloud

        backend = dataclasses.replace(
            self.adapter,
            id="cursor-backend+default",
            display_name="Cursor Backend + Default Model",
            kind="remote_api",
            binary="https://api.cursor.com",
            argv=(),
            environment_policy_id="cursor-cloud-api-v1",
            environment_allowlist=("CURSOR_API_KEY",),
            version_probe_argv=(),
            execution_mode="cursor_cloud",
        )
        availability = AuthoringAdapterAvailability(
            backend, True, True, "Cursor Cloud Agents API v1", None,
        )
        calls = []

        async def fake_run(workspace, prompt, position, max_bytes, log_max_bytes, on_output, on_remote):
            calls.append(prompt)
            (workspace / "dirty.txt").write_text("partial", encoding="utf-8")
            raise cursor_cloud.CursorCloudError("cursor_backend_run_failed")

        original_adapter, self.adapter = self.adapter, backend
        try:
            with patch(
                "arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (backend,),
            ), patch(
                "arena_authoring.services.authoring_adapters.authoring_adapter_status",
                new=AsyncMock(return_value=availability),
            ), patch("arena_authoring.services.cursor_cloud.run_round", new=fake_run):
                draft, lane_set = self.ready_lane()
                lane = lane_set["lanes"][0]
                launched = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                    json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
                )
                self.assertEqual(launched.status_code, 202, launched.text)
                terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
                self.assertEqual(terminal["status"], "failed", terminal)
                self.assertEqual(terminal["attempts"][0]["terminal_reason"], "cursor_backend_run_failed")
                self.assertEqual(len(calls), 1)
                workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
                self.assertFalse((workspace / "dirty.txt").exists())
        finally:
            self.adapter = original_adapter

    def test_cursor_ambiguous_request_failure_never_auto_submits_the_round_twice(self):
        from arena_authoring.services import cursor_cloud

        backend = dataclasses.replace(
            self.adapter,
            id="cursor-backend+default",
            display_name="Cursor Backend + Default Model",
            kind="remote_api",
            binary="https://api.cursor.com",
            argv=(),
            environment_policy_id="cursor-cloud-api-v1",
            environment_allowlist=("CURSOR_API_KEY",),
            version_probe_argv=(),
            execution_mode="cursor_cloud",
        )
        availability = AuthoringAdapterAvailability(
            backend, True, True, "Cursor Cloud Agents API v1", None,
        )
        calls = []

        async def fake_run(*args, **kwargs):
            calls.append("submitted")
            raise cursor_cloud.CursorCloudError("cursor_backend_request_failed")

        original_adapter, self.adapter = self.adapter, backend
        try:
            with patch(
                "arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (backend,),
            ), patch(
                "arena_authoring.services.authoring_adapters.authoring_adapter_status",
                new=AsyncMock(return_value=availability),
            ), patch("arena_authoring.services.cursor_cloud.run_round", new=fake_run):
                draft, lane_set = self.ready_lane()
                lane = lane_set["lanes"][0]
                launched = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                    json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
                )
                self.assertEqual(launched.status_code, 202, launched.text)
                terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])

            self.assertEqual(terminal["status"], "failed", terminal)
            self.assertEqual(terminal["attempts"][0]["terminal_reason"], "cursor_backend_request_failed")
            self.assertEqual(calls, ["submitted"])
        finally:
            self.adapter = original_adapter

    def test_cursor_historical_rebuild_is_rejected_before_the_accepted_chain_is_mutated(self):
        from arena_authoring.services import authoring_execution

        backend = dataclasses.replace(
            self.adapter,
            id="cursor-backend+default",
            display_name="Cursor Backend + Default Model",
            kind="remote_api",
            binary="https://api.cursor.com",
            argv=(),
            environment_policy_id="cursor-cloud-api-v1",
            environment_allowlist=("CURSOR_API_KEY",),
            version_probe_argv=(),
            execution_mode="cursor_cloud",
        )
        availability = AuthoringAdapterAvailability(
            backend, True, True, "Cursor Cloud Agents API v1", None,
        )
        calls = []

        async def fake_run(workspace, prompt, position, *args, **kwargs):
            calls.append(position)
            (workspace / "index.html").write_text(
                f"<!doctype html><title>cursor cp{position}</title>", encoding="utf-8",
            )
            return 0, [], 0, 0, False

        original_adapter, self.adapter = self.adapter, backend
        try:
            with patch(
                "arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (backend,),
            ), patch(
                "arena_authoring.services.authoring_adapters.authoring_adapter_status",
                new=AsyncMock(return_value=availability),
            ), patch("arena_authoring.services.cursor_cloud.run_round", new=fake_run):
                draft, lane_set = self.ready_lane()
                lane = lane_set["lanes"][0]
                generation = 0
                for position in (1, 2):
                    started = self.client.post(
                        f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                        json={"expected_draft_revision": draft["revision"], "expected_state_generation": generation},
                    )
                    self.assertEqual(started.status_code, 202, started.text)
                    terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
                    self.assertEqual(terminal["status"], "succeeded", terminal)
                    generation = terminal["state_generation"]
                workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
                before_tree = authoring_execution._tree_state(workspace)
                before_checkpoints = [item["id"] for item in terminal["checkpoints"]]
                cp1 = terminal["checkpoints"][0]

                rebuilt = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
                    json={
                        "expected_draft_revision": draft["revision"],
                        "expected_state_generation": generation,
                        "predecessor_checkpoint_id": cp1["id"],
                    },
                )

                self.assertEqual(rebuilt.status_code, 422, rebuilt.text)
                self.assertEqual(rebuilt.json()["detail"]["code"], "cursor_rebuild_predecessor_unavailable")
                unchanged = self.client.get(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
                ).json()["lanes"][0]
                self.assertEqual([item["id"] for item in unchanged["checkpoints"]], before_checkpoints)
                self.assertEqual(unchanged["state_generation"], generation)
                self.assertEqual(authoring_execution._tree_state(workspace), before_tree)
                self.assertEqual(calls, [1, 2])
        finally:
            self.adapter = original_adapter

    def test_acp_backend_receives_user_prompt_and_uses_lane_state(self):
        acp = dataclasses.replace(
            self.adapter,
            id="codex+gpt-5.6-sol",
            display_name="Codex ACP + GPT-5.6-Sol",
            binary="agent",
            argv=("acp",),
            execution_mode="acp_process",
            acp_model_id="gpt-5.6-sol",
            acp_mode_id="agent-full-access",
        )
        availability = AuthoringAdapterAvailability(acp, True, True, "ACP test agent 1.0", None)
        observed = []

        async def fake_run(**kwargs):
            observed.append(kwargs)
            (kwargs["workspace"] / "index.html").write_text(
                f"<!doctype html><title>acp {kwargs['round_position']}</title>", encoding="utf-8",
            )
            kwargs["on_event"]({
                "type": "acp_session_update",
                "session_id": "session-1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "messageId": "message-1",
                    "content": {"type": "text", "text": 'Built through ACP. {fixture-secret} "quoted"'},
                    "values": ["fixture-secret", 100, True, None],
                },
            })
            for suffix in ("一", "一二"):
                kwargs["on_event"]({
                    "type": "acp_session_update",
                    "session_id": "session-1",
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tool-1",
                        "status": "in_progress",
                        "content": [{"type": "text", "text": "工具输出" * 100 + "fixture-secret" + suffix}],
                    },
                })
            return "end_turn"

        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (acp,)), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status", new=AsyncMock(return_value=availability),
        ), patch("arena_authoring.services.acp_provider.run_round", new=fake_run), patch(
            "arena_authoring.services.authoring_execution._run_owned_process", new=AsyncMock(side_effect=AssertionError("direct CLI must not run")),
        ), patch(
            "arena_authoring.services.authoring_execution._restore_checkpoint",
            side_effect=AssertionError("native session continuation must keep its live workspace"),
        ):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build",
                "prompt": f"Perform task {position} and observe result {position}. " + ("ACP-EXACT-USER-MESSAGE" if position == 1 else f"ROUND-{position}") + '\n{\n}\n"\nfixture-secret',
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "ACP fixture", "rounds": rounds},
            ).json()
            lane_set = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": saved["revision"], "selections": [{"adapter_id": acp.id, "generation_parameters": {}}]},
            ).json()
            self.assertIn("lanes", lane_set, lane_set)
            lane = lane_set["lanes"][0]
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": saved["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            first = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(first["status"], "succeeded")
            continued = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
                json={"expected_draft_revision": saved["revision"], "expected_state_generation": first["state_generation"]},
            )
            self.assertEqual(continued.status_code, 202, continued.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded")

        self.assertEqual(len(observed), 2)
        self.assertIn("ACP-EXACT-USER-MESSAGE", observed[0]["prompt"])
        self.assertNotIn("ACP-EXACT-USER-MESSAGE", observed[1]["prompt"])
        self.assertNotIn("Previous round 1", observed[1]["prompt"])
        self.assertIn("This is one continuing conversation", observed[1]["prompt"])
        self.assertEqual(observed[0]["model_id"], "gpt-5.6-sol")
        self.assertEqual(observed[0]["mode_id"], "agent-full-access")
        self.assertEqual(observed[0]["state_directory"].name, "state")

        # Prompt lines containing JSON punctuation must not corrupt persisted
        # events, even though the existing redaction list still includes them.
        logs = list((observed[0]["state_directory"].parent / "logs").glob("attempt-*.jsonl"))
        self.assertEqual(len(logs), 2)
        for log in logs:
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], ATTEMPT_LOG_HEADER)
            delta = next(json.loads(line) for line in lines if line.startswith('{"type":"arena_tool_progress_delta",'))
            self.assertEqual(delta["update"]["status"], "in_progress")
            events = [json.loads(line) for line in iter_log_lines(lines)]
            event = next(item for item in events if "update" in item)
            self.assertEqual(event["update"]["values"], ["[redacted]", 100, True, None])
            self.assertEqual(
                event["update"]["content"]["text"],
                "Built through ACP. [redacted][redacted][redacted] [redacted]quoted[redacted]",
            )
            tool_events = [item["update"] for item in events
                           if item.get("update", {}).get("sessionUpdate") == "tool_call_update"]
            self.assertEqual(
                [item["content"][0]["text"] for item in tool_events],
                ["工具输出" * 100 + "[redacted]" + suffix for suffix in ("一", "一二")],
            )

    def test_zcode_backend_reuses_session_client_retries_rate_limits_and_records_turn_trace(self):
        from arena_authoring.services import zcode

        adapter = dataclasses.replace(
            self.adapter,
            id="zcode+GLM-5.3-Flash",
            display_name="ZCode + GLM-5.3-Flash",
            binary="zcode",
            argv=(),
            prompt_transport="argv_append",
            environment_policy_id="local-trusted-zcode",
            environment_allowlist=(),
            execution_mode="zcode_session",
            selected_model_id="GLM-5.3-Flash",
            selected_model_provider="builtin:bigmodel",
        )
        availability = AuthoringAdapterAvailability(adapter, True, True, "0.16.5", None)
        observed = []

        class FakeClient:
            successful_rounds = 0

            async def run_round(self, **kwargs):
                observed.append(kwargs)
                if len(observed) == 1:
                    return zcode.ZcodeTurn(
                        text="provider temporarily rate limited",
                        reason="model_rate_limited",
                        session_id="sess_fixture_zcode",
                        final_seq=9,
                        trace=({"seq": 9, "event": "turn.failed"},),
                        error_code="model_request_failed",
                        error_message="HTTP 429: rate limit exceeded",
                        error_status=429,
                        provider_retry_after_ms=250,
                    )
                self.successful_rounds += 1
                (kwargs["workspace"] / "index.html").write_text(
                    f"<!doctype html><title>zcode round {self.successful_rounds}</title>",
                    encoding="utf-8",
                )
                return zcode.ZcodeTurn(
                    text=f"Built through ZCode round {self.successful_rounds}.",
                    reason="success",
                    session_id="sess_fixture_zcode",
                    final_seq=len(observed) * 10,
                    trace=({
                        "seq": len(observed) * 10 - 1,
                        "event": "tool.updated",
                        "name": "write",
                    },),
                    token_count=100 + len(observed),
                    history_round_count=len(observed),
                    context_used=1000 * len(observed),
                    context_window=1000000,
                )

        fake_client = FakeClient()
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (adapter,)), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch("arena_authoring.services.zcode.zcode_client", new=AsyncMock(return_value=fake_client)), patch(
            "arena_authoring.services.zcode.validate_rendered_checkpoint",
            new=AsyncMock(return_value={"ok": True, "canvas": {"webgl": True}}),
        ) as validate_render, patch(
            "arena_authoring.services.authoring_execution._run_owned_process",
            new=AsyncMock(side_effect=AssertionError("direct CLI must not run")),
        ), patch(
            "arena_authoring.services.authoring_execution.settings.authoring_attempt_retry_count", 1,
        ), patch(
            "arena_authoring.services.authoring_execution._retry_pause",
            new=AsyncMock(),
        ):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build",
                "prompt": (
                    f"Perform task {position} and observe result {position}. "
                    + ("ZCODE-EXACT-FIRST-MESSAGE" if position == 1 else f"ZCODE-ROUND-{position}")
                ),
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "ZCode fixture", "rounds": rounds},
            ).json()
            lane_set = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={
                    "base_revision": saved["revision"],
                    "selections": [{"adapter_id": adapter.id, "generation_parameters": {}}],
                },
            ).json()
            lane = lane_set["lanes"][0]
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": saved["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            first = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(first["status"], "succeeded", first)
            continued = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
                json={
                    "expected_draft_revision": saved["revision"],
                    "expected_state_generation": first["state_generation"],
                },
            )
            self.assertEqual(continued.status_code, 202, continued.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)

        self.assertEqual(len(observed), 3)
        # The execution layer must pass through the configured native-turn cap;
        # an old two-hour clamp caused legitimate official ZCode turns to fail.
        self.assertTrue(all(item["hard_cap_seconds"] > 2 * 3600 for item in observed))
        self.assertIn("ZCODE-EXACT-FIRST-MESSAGE", observed[0]["prompt"])
        self.assertIn("Continue the interrupted turn", observed[1]["prompt"])
        self.assertTrue(observed[1]["attempt_id"].endswith("-retry-1"))
        self.assertNotIn("ZCODE-EXACT-FIRST-MESSAGE", observed[2]["prompt"])
        self.assertIn("This is one continuing conversation", observed[2]["prompt"])
        self.assertEqual(observed[0]["state_directory"].name, "state")
        self.assertEqual(validate_render.await_count, 2)
        for attempt in terminal["attempts"]:
            log_path = self.root / "sandbox" / "authoring-lanes" / lane_set["id"] / "lane-1" / "logs" / f"attempt-{attempt['id']}.jsonl"
            log = log_path.read_text(encoding="utf-8")
            self.assertIn('"type": "arena_zcode_trace"', log)
            self.assertIn('"session_id": "sess_fixture_zcode"', log)
            self.assertIn('"type": "arena_browser_validation"', log)
        attempt_logs = [
            (
                self.root
                / "sandbox"
                / "authoring-lanes"
                / lane_set["id"]
                / "lane-1"
                / "logs"
                / f"attempt-{attempt['id']}.jsonl"
            ).read_text(encoding="utf-8")
            for attempt in terminal["attempts"]
        ]
        retry_log = next(log for log in attempt_logs if '"type": "arena_retry"' in log)
        self.assertIn('"reason": "model_rate_limited"', retry_log)
        self.assertIn('"delay_seconds": 0.25', retry_log)
        self.assertIn('"error_status": 429', retry_log)

    def test_mimo_backend_drives_rounds_over_the_desktop_api_and_records_its_trace(self):
        from arena_authoring.services import mimo

        adapter = SimpleNamespace(
            id="mimo+mimo-x-pro-preview",
            display_name="MiMo Desktop + MiMo-X-Pro-Preview",
            binary="mimo-desktop-api",
            argv=(),
            prompt_transport="argv_append",
            cwd_binding="workspace",
            environment_policy_id="local-trusted-mimo",
            environment_allowlist=("PATH",),
            version_probe_argv=(),
            generation_parameters={},
            capabilities={"filesystem": True, "network": True},
            prompt_flag=None,
            cwd_flag=None,
            execution_mode="mimo_session",
            acp_model_id=None,
            acp_mode_id=None,
            acp_thought_level=None,
            session_id_flag=None,
            selected_model_id="mimo-x-pro-preview",
            selected_model_provider=None,
            dsh_preset=None,
            kind="local_trusted",
        )

        observed: list[dict] = []

        class FakeClient:
            def __init__(self):
                self.rounds = 0

            async def run_round(self, **keywords):
                self.rounds += 1
                observed.append(keywords)
                workspace = keywords["workspace"]
                (workspace / "index.html").write_text(
                    f"<!doctype html><title>mimo round {self.rounds}</title>",
                    encoding="utf-8",
                )
                return mimo.MimoTurn(
                    text=f"Built through MiMo round {self.rounds}.",
                    reason="success",
                    session_id="ses_fixture",
                    trace=({"event": "ui", "kind": "text"},),
                )

        fake_client = FakeClient()
        with patch(
            "arena_authoring.services.authoring_adapters.get_authoring_adapter_spec",
            return_value=adapter,
        ), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status",
            new=AsyncMock(return_value=SimpleNamespace(
                spec=adapter, available=True, eligible=True,
                version="MiMo Desktop 1.0", reason=None, isolation_report=None,
            )),
        ), patch(
            "arena_authoring.services.mimo.mimo_client",
            new=AsyncMock(return_value=fake_client),
        ), patch(
            "arena_authoring.services.browser_validation.validate_rendered_checkpoint",
            new=AsyncMock(return_value={"ok": True, "canvas": {"webgl": True}}),
        ) as validate_render, patch(
            "arena_authoring.services.authoring_execution._run_owned_process",
            new=AsyncMock(side_effect=AssertionError("direct CLI must not run")),
        ), patch(
            "arena_authoring.services.authoring_execution._retry_pause",
            new=AsyncMock(),
        ):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build",
                "prompt": (
                    f"Perform task {position} and observe result {position}. "
                    + ("MIMO-EXACT-FIRST-MESSAGE" if position == 1 else f"MIMO-ROUND-{position}")
                ),
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "MiMo fixture", "rounds": rounds},
            ).json()
            lane_set = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={
                    "base_revision": saved["revision"],
                    "selections": [{"adapter_id": adapter.id, "generation_parameters": {}}],
                },
            ).json()
            lane = lane_set["lanes"][0]
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": saved["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            first = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(first["status"], "succeeded")
            continued = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
                json={
                    "expected_draft_revision": saved["revision"],
                    "expected_state_generation": first["state_generation"],
                },
            )
            self.assertEqual(continued.status_code, 202, continued.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded")

        self.assertEqual(fake_client.rounds, 2)
        self.assertEqual(len(observed), 2)
        self.assertIn("MIMO-EXACT-FIRST-MESSAGE", observed[0]["prompt"])
        self.assertEqual(observed[0]["model_id"], "mimo-x-pro-preview")
        self.assertEqual(observed[0]["state_directory"].name, "state")
        # Round two is a new request in the same claimed session, so it must
        # not repeat round one's text.
        self.assertNotIn("MIMO-EXACT-FIRST-MESSAGE", observed[1]["prompt"])
        self.assertEqual(validate_render.await_count, 2)
        for attempt in terminal["attempts"]:
            log_path = (
                self.root / "sandbox" / "authoring-lanes" / lane_set["id"]
                / "lane-1" / "logs" / f"attempt-{attempt['id']}.jsonl"
            )
            log = log_path.read_text(encoding="utf-8")
            self.assertIn('"type": "arena_mimo_trace"', log)
            self.assertIn('"type": "arena_mimo_turn"', log)
            self.assertIn('"session_id": "ses_fixture"', log)
            self.assertIn('"type": "arena_browser_validation"', log)

    def test_mimo_terminal_error_message_reaches_the_attempt_log(self):
        from arena_authoring.services import mimo

        adapter = SimpleNamespace(
            id="mimo+mimo-x-pro-preview",
            display_name="MiMo Desktop + MiMo-X-Pro-Preview",
            binary="mimo-desktop-api",
            argv=(),
            prompt_transport="argv_append",
            cwd_binding="workspace",
            environment_policy_id="local-trusted-mimo",
            environment_allowlist=("PATH",),
            version_probe_argv=(),
            generation_parameters={},
            capabilities={"filesystem": True, "network": True},
            prompt_flag=None,
            cwd_flag=None,
            execution_mode="mimo_session",
            acp_model_id=None,
            acp_mode_id=None,
            session_id_flag=None,
            selected_model_id="mimo-x-pro-preview",
            selected_model_provider=None,
            dsh_preset=None,
            kind="local_trusted",
        )

        class FakeClient:
            async def run_round(self, **keywords):
                raise mimo.MimoError(
                    "mimo_session_creation_failed",
                    "Cannot verify the newly created MiMo session",
                )

        with patch(
            "arena_authoring.services.authoring_adapters.get_authoring_adapter_spec",
            return_value=adapter,
        ), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status",
            new=AsyncMock(return_value=SimpleNamespace(
                spec=adapter, available=True, eligible=True,
                version="MiMo Desktop 1.0", reason=None, isolation_report=None,
            )),
        ), patch(
            "arena_authoring.services.mimo.mimo_client",
            new=AsyncMock(return_value=FakeClient()),
        ), patch(
            "arena_authoring.services.authoring_execution._run_owned_process",
            new=AsyncMock(side_effect=AssertionError("direct CLI must not run")),
        ), patch(
            "arena_authoring.services.authoring_execution._retry_pause",
            new=AsyncMock(),
        ):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build" if position == 1 else "add",
                "prompt": f"Perform task {position}; round 1 never reaches the model.",
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "MiMo failure fixture", "rounds": rounds},
            ).json()
            lane_set = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={
                    "base_revision": saved["revision"],
                    "selections": [{"adapter_id": adapter.id, "generation_parameters": {}}],
                },
            ).json()
            lane = lane_set["lanes"][0]
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": saved["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "failed")

        attempt = terminal["attempts"][0]
        self.assertEqual(attempt["terminal_reason"], "mimo_session_creation_failed")
        log_path = (
            self.root / "sandbox" / "authoring-lanes" / lane_set["id"]
            / "lane-1" / "logs" / f"attempt-{attempt['id']}.jsonl"
        )
        log = log_path.read_text(encoding="utf-8")
        self.assertIn('"type": "arena_mimo_error"', log)
        self.assertIn('"reason": "mimo_session_creation_failed"', log)
        self.assertIn("Cannot verify the newly created MiMo session", log)

    def test_zcode_rebuild_uses_a_new_conversation_branch(self):
        from arena_authoring.services import zcode

        adapter = dataclasses.replace(
            self.adapter,
            id="zcode+GLM-5.3-Flash",
            display_name="ZCode + GLM-5.3-Flash",
            binary="zcode",
            argv=(),
            prompt_transport="argv_append",
            environment_policy_id="local-trusted-zcode",
            environment_allowlist=(),
            execution_mode="zcode_session",
            selected_model_id="GLM-5.3-Flash",
            selected_model_provider="builtin:bigmodel",
        )
        availability = AuthoringAdapterAvailability(adapter, True, True, "0.16.5", None)
        observed = []

        class FakeClient:
            async def run_round(self, **kwargs):
                observed.append(kwargs)
                (kwargs["workspace"] / "index.html").write_text(
                    f"<!doctype html><title>call {len(observed)}</title>", encoding="utf-8",
                )
                return zcode.ZcodeTurn(
                    text="complete", reason="success", session_id=f"sess_{len(observed)}",
                    final_seq=len(observed), trace=(),
                )

        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (adapter,)), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch(
            "arena_authoring.services.zcode.zcode_client", new=AsyncMock(return_value=FakeClient()),
        ), patch(
            "arena_authoring.services.zcode.validate_rendered_checkpoint",
            new=AsyncMock(return_value={"ok": True}),
        ):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build",
                "prompt": f"ROUND-{position}-USER",
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "ZCode rebuild fixture", "rounds": rounds},
            ).json()
            lane_set = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": saved["revision"], "selections": [{"adapter_id": adapter.id, "generation_parameters": {}}]},
            ).json()
            lane = lane_set["lanes"][0]
            state_generation = 0
            for position in (1, 2, 3):
                started = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                    json={"expected_draft_revision": saved["revision"], "expected_state_generation": state_generation},
                )
                self.assertEqual(started.status_code, 202, started.text)
                terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
                self.assertEqual(terminal["status"], "succeeded", terminal)
                state_generation = terminal["state_generation"]

            cp1 = next(item for item in terminal["checkpoints"] if item["round_position"] == 1)
            rebuilt = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
                json={
                    "expected_draft_revision": saved["revision"],
                    "expected_state_generation": state_generation,
                    "predecessor_checkpoint_id": cp1["id"],
                },
            )
            self.assertEqual(rebuilt.status_code, 202, rebuilt.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)

        self.assertEqual([item["lane_id"] for item in observed[:3]], [lane["id"]] * 3)
        self.assertNotEqual(observed[3]["lane_id"], lane["id"])
        self.assertIn("ROUND-1-USER", observed[3]["prompt"])
        self.assertNotIn("ROUND-3-USER", observed[3]["prompt"])

    def test_mimo_rebuild_excludes_the_session_the_lane_last_claimed(self):
        import httpx

        from arena_authoring.services import mimo

        adapter = dataclasses.replace(
            self.adapter,
            id="mimo+mimo-x-pro-preview",
            display_name="MiMo Desktop + MiMo-X-Pro-Preview",
            binary="mimo-desktop-api",
            argv=(),
            prompt_transport="argv_append",
            environment_policy_id="local-trusted-mimo",
            environment_allowlist=(),
            execution_mode="mimo_session",
            selected_model_id="mimo-x-pro-preview",
        )
        availability = AuthoringAdapterAvailability(adapter, True, True, "MiMo Desktop 1.0", None)
        observed = []
        pool = ("ses_one", "ses_two")

        class FakeClient:
            """Fake only the transport; the claim and state file are real.

            A rebuild must be excluded through the durable binding, so this
            drives the genuine ``ensure_session`` / ``persisted_session_id``
            code against a real state directory. A fresh inner client per
            round models an arena restart, where the in-memory claim table is
            empty and the exclusion is the only thing preventing the rebuild
            from reclaiming dirty history.
            """

            @staticmethod
            def _state_client() -> mimo.MimoClient:
                def handler(request: httpx.Request) -> httpx.Response:
                    return httpx.Response(200, json=[{"id": value} for value in pool])

                return mimo.MimoClient(
                    mimo.MimoEndpoint(port=7681, token="fixture-token", pid=os.getpid()),
                    httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                )

            def persisted_session_id(self, state_directory):
                # Reading the durable binding needs no transport at all.
                return mimo.MimoClient.persisted_session_id(self, state_directory)

            def saved_session(self, lane_id, workspace, state_directory, model_id):
                # Delegated so that a regression to the lane-scoped reader
                # fails on the exclusion assertion rather than on a missing
                # attribute.
                return mimo.MimoClient.saved_session(
                    self, lane_id, workspace, state_directory, model_id,
                )

            def _state_path(self, state_directory):
                return mimo.MimoClient._state_path(self, state_directory)

            async def run_round(self, **keywords):
                observed.append(keywords)
                inner = self._state_client()
                try:
                    session_id = await inner.ensure_session(
                        keywords["lane_id"],
                        keywords["workspace"],
                        keywords["state_directory"],
                        keywords["model_id"],
                        exclude=keywords["exclude_sessions"],
                    )
                finally:
                    await inner.close()
                (keywords["workspace"] / "index.html").write_text(
                    f"<!doctype html><title>call {len(observed)}</title>", encoding="utf-8",
                )
                return mimo.MimoTurn(
                    text=f"Built through MiMo call {len(observed)}.",
                    reason="success",
                    session_id=session_id,
                    trace=({"event": "ui", "kind": "text"},),
                )

        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (adapter,)), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch(
            "arena_authoring.services.mimo.mimo_client", new=AsyncMock(return_value=FakeClient()),
        ), patch(
            "arena_authoring.services.browser_validation.validate_rendered_checkpoint",
            new=AsyncMock(return_value={"ok": True}),
        ):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build",
                "prompt": f"ROUND-{position}-USER",
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "MiMo rebuild fixture", "rounds": rounds},
            ).json()
            lane_set = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={
                    "base_revision": saved["revision"],
                    "selections": [{"adapter_id": adapter.id, "generation_parameters": {}}],
                },
            ).json()
            lane = lane_set["lanes"][0]
            state_generation = 0
            for position in (1, 2, 3):
                started = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                    json={
                        "expected_draft_revision": saved["revision"],
                        "expected_state_generation": state_generation,
                    },
                )
                self.assertEqual(started.status_code, 202, started.text)
                terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
                self.assertEqual(terminal["status"], "succeeded", terminal)
                state_generation = terminal["state_generation"]

            cp1 = next(item for item in terminal["checkpoints"] if item["round_position"] == 1)
            rebuilt = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
                json={
                    "expected_draft_revision": saved["revision"],
                    "expected_state_generation": state_generation,
                    "predecessor_checkpoint_id": cp1["id"],
                },
            )
            self.assertEqual(rebuilt.status_code, 202, rebuilt.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)

        self.assertEqual(len(observed), 4)
        # The first three rounds are one conversation on one claimed session.
        self.assertEqual([item["lane_id"] for item in observed[:3]], [lane["id"]] * 3)
        self.assertEqual({item["exclude_sessions"] for item in observed[:3]}, {frozenset()})
        # The rebuild rebases onto a new branch id, so a lane_id-scoped lookup
        # would find nothing; the exclusion must still name the dirty session.
        self.assertNotEqual(observed[3]["lane_id"], lane["id"])
        self.assertEqual(observed[3]["exclude_sessions"], frozenset({"ses_one"}))
        rebuilt_session = json.loads(
            (observed[3]["state_directory"] / mimo.SESSION_STATE_FILE).read_text(encoding="utf-8")
        )["session_id"]
        self.assertEqual(rebuilt_session, "ses_two")

    def test_rebuild_starts_a_fresh_acp_session_with_only_checkpoint_history(self):
        acp = dataclasses.replace(
            self.adapter,
            id="codex+gpt-5.6-sol",
            display_name="Codex ACP + GPT-5.6-Sol",
            binary="fixture-server",
            argv=("serve",),
            execution_mode="acp_process",
            acp_model_id="gpt-5.6-sol",
            acp_mode_id="agent-full-access",
        )
        availability = AuthoringAdapterAvailability(acp, True, True, "ACP test agent 1.0", None)
        observed = []

        async def fake_run(**kwargs):
            observed.append(kwargs)
            workspace = kwargs["workspace"]
            entry = workspace / "index.html"
            previous = entry.read_text(encoding="utf-8") if entry.exists() else "<!doctype html>"
            entry.write_text(previous + f"|call-{len(observed)}", encoding="utf-8")
            if len(observed) == 1:
                for index in range(260):
                    text = "EARLY-AGENT-DESIGN-DECISION" if index == 0 else f"FILLER-{index:03d}"
                    kwargs["on_event"]({
                        "type": "acp_session_update",
                        "session_id": "session-1",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "messageId": f"history-{index}",
                            "content": {"type": "text", "text": text},
                        },
                    })
            kwargs["on_event"]({
                "type": "acp_session_update",
                "session_id": f"session-{len(observed)}",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "messageId": f"message-{len(observed)}",
                    "content": {"type": "text", "text": f"AGENT-ROUND-{kwargs['round_position']}-CALL-{len(observed)}"},
                },
            })
            return "end_turn"

        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (acp,)), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status", new=AsyncMock(return_value=availability),
        ), patch("arena_authoring.services.acp_provider.run_round", new=fake_run):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build",
                "prompt": f"ROUND-{position}-USER",
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "ACP rebuild fixture", "rounds": rounds},
            ).json()
            lane_set = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": saved["revision"], "selections": [{"adapter_id": acp.id, "generation_parameters": {}}]},
            ).json()
            self.assertIn("lanes", lane_set, lane_set)
            lane = lane_set["lanes"][0]
            state_generation = 0
            for position in (1, 2, 3):
                started = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                    json={"expected_draft_revision": saved["revision"], "expected_state_generation": state_generation},
                )
                self.assertEqual(started.status_code, 202, started.text)
                terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
                self.assertEqual(terminal["status"], "succeeded", terminal)
                state_generation = terminal["state_generation"]

            cp1 = next(item for item in terminal["checkpoints"] if item["round_position"] == 1)
            rebuilt = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
                json={
                    "expected_draft_revision": saved["revision"],
                    "expected_state_generation": state_generation,
                    "predecessor_checkpoint_id": cp1["id"],
                },
            )
            self.assertEqual(rebuilt.status_code, 202, rebuilt.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)

        self.assertEqual(len(observed), 4)
        self.assertFalse(any(item.get("fresh_session", False) for item in observed[:3]))
        self.assertTrue(observed[3].get("fresh_session", False))
        self.assertIn("ROUND-1-USER", observed[3]["prompt"])
        self.assertIn("EARLY-AGENT-DESIGN-DECISION", observed[3]["prompt"])
        self.assertIn("AGENT-ROUND-1-CALL-1", observed[3]["prompt"])
        self.assertIn("ROUND-2-USER", observed[3]["prompt"])
        self.assertNotIn("ROUND-3-USER", observed[3]["prompt"])
        self.assertNotIn("AGENT-ROUND-2-CALL-2", observed[3]["prompt"])
        self.assertNotIn("AGENT-ROUND-3-CALL-3", observed[3]["prompt"])

    def test_failed_session_round_restores_predecessor_and_resumes_exact_session_first(self):
        from arena_authoring.services import acp_provider, authoring_execution

        acp = dataclasses.replace(
            self.adapter,
            id="codex+gpt-5.6-sol",
            display_name="Codex ACP + GPT-5.6-Sol",
            binary="fixture-server",
            argv=("serve",),
            execution_mode="acp_process",
            acp_model_id="gpt-5.6-sol",
            acp_mode_id="agent-full-access",
        )
        availability = AuthoringAdapterAvailability(acp, True, True, "ACP test agent 1.0", None)
        observed = []
        fail_round_two = True

        async def fake_run(**kwargs):
            nonlocal fail_round_two
            observed.append(kwargs)
            entry = kwargs["workspace"] / "index.html"
            if kwargs["round_position"] == 1:
                entry.write_text("<!doctype html>CP1-STABLE", encoding="utf-8")
                return "end_turn"
            if fail_round_two:
                fail_round_two = False
                entry.write_text("<!doctype html>CP2-PARTIAL-DIRTY", encoding="utf-8")
                raise acp_provider.AcpProviderError("process_failed")
            self.assertEqual(entry.read_text(encoding="utf-8"), "<!doctype html>CP1-STABLE")
            entry.write_text("<!doctype html>CP1-STABLE|CP2-RETRIED", encoding="utf-8")
            return "end_turn"

        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (acp,)), patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status", new=AsyncMock(return_value=availability),
        ), patch("arena_authoring.services.acp_provider.run_round", new=fake_run):
            draft = self.client.post("/api/drafts").json()
            rounds = [{
                "turn_type": "build",
                "prompt": f"ROUND-{position}-USER",
            } for position in range(1, 6)]
            saved = self.client.put(
                f"/api/drafts/{draft['id']}/snapshot",
                json={"base_revision": draft["revision"], "title": "ACP failure fixture", "rounds": rounds},
            ).json()
            lane_set = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": saved["revision"], "selections": [{"adapter_id": acp.id, "generation_parameters": {}}]},
            ).json()
            self.assertIn("lanes", lane_set, lane_set)
            lane = lane_set["lanes"][0]
            first = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": saved["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(first.status_code, 202, first.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            second = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
                json={
                    "expected_draft_revision": saved["revision"],
                    "expected_state_generation": terminal["state_generation"],
                },
            )
            self.assertEqual(second.status_code, 202, second.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "failed", terminal)
            workspace, _ = authoring_execution._lane_paths(lane_set["id"], 1)
            self.assertEqual((workspace / "index.html").read_text(encoding="utf-8"), "<!doctype html>CP1-STABLE")
            retry = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{second.json()['attempt_id']}/retry",
                json={
                    "expected_draft_revision": saved["revision"],
                    "expected_state_generation": terminal["state_generation"],
                },
            )
            self.assertEqual(retry.status_code, 202, retry.text)
            terminal = self.wait_for_lane_status(saved, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)

        self.assertEqual(len(observed), 3)
        self.assertFalse(observed[1].get("fresh_session", False))
        self.assertFalse(observed[2].get("fresh_session", False))
        self.assertTrue(observed[2]["resume_interrupted"])
        self.assertTrue(observed[2]["allow_session_reconstruction"])
        self.assertIn("ROUND-2-USER", observed[2]["prompt"])
        self.assertIn("ROUND-1-USER", observed[2]["reconstruction_prompt"])
        self.assertIn("ROUND-2-USER", observed[2]["reconstruction_prompt"])


class AuthoringExecutionProjectionDefaultsTests(_AuthoringExecutionFixture):
    def test_never_run_lane_projects_ready_defaults_over_http(self):
        from arena_authoring.models import AuthoringLaneExecution

        draft, lane_set = self.ready_lane()

        async def execution_row_count():
            async with self.sessions() as session:
                return len((await session.execute(select(AuthoringLaneExecution))).scalars().all())

        self.assertEqual(asyncio.run(execution_row_count()), 0)
        response = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution")
        self.assertEqual(response.status_code, 200, response.text)
        lane = response.json()["lanes"][0]
        self.assertEqual(lane["status"], "ready")
        self.assertEqual(lane["next_round_position"], 1)
        self.assertEqual(lane["state_generation"], 0)
        self.assertIsNone(lane["active_attempt_id"])
        self.assertEqual(lane["attempts"], [])
        self.assertEqual(lane["checkpoints"], [])
        self.assertEqual(lane["available_actions"], ["start"])
        self.assertIsNone(lane["blocking_reason"])
        self.assertIsNone(lane["preview_url"])

    def test_never_run_lane_state_generation_is_accepted_by_the_start_path(self):
        draft, lane_set = self.ready_lane()
        projection = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution")
        self.assertEqual(projection.status_code, 200, projection.text)
        lane = projection.json()["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['lane_id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": lane["state_generation"]},
        )
        self.assertEqual(started.status_code, 202, started.text)
        self.wait_for_lane_status(draft, lane_set, lane["lane_id"])


class AuthoringPromptIsolationTests(_AuthoringExecutionFixture):
    def test_first_round_prompt_requires_immediate_unattended_implementation(self):
        from arena_authoring.services import authoring_execution

        lane_set = SimpleNamespace(frozen_snapshot_json={
            "rounds": [{"position": 1, "prompt": "Build the game."}],
        })

        prompt = asyncio.run(authoring_execution._prompt_with_history(
            None,
            lane_set,
            "lane-1",
            1,
        ))

        normalized = " ".join(prompt.split())
        self.assertIn("Do not enter plan mode", normalized)
        self.assertIn("do not finish the turn until a complete runnable index.html exists", normalized)
        self.assertIn("response text is discarded", normalized)
        self.assertIn("# Current round 1 task\n\nBuild the game.", prompt)

    def test_acp_agent_message_chunks_are_retained_for_later_rounds(self):
        from arena_authoring.services import authoring_execution

        lines = [
            json.dumps({"type": "acp_session_update", "session_id": "session-1", "update": {"sessionUpdate": "agent_message_chunk", "messageId": "message-1", "content": {"type": "text", "text": "Built "}}}),
            json.dumps({"type": "acp_session_update", "session_id": "session-1", "update": {"sessionUpdate": "tool_call", "toolCallId": "tool-1", "title": "write file"}}),
            json.dumps({"type": "acp_session_update", "session_id": "session-1", "update": {"sessionUpdate": "agent_message_chunk", "messageId": "message-1", "content": {"type": "text", "text": "round one."}}}),
        ]
        self.assertEqual(authoring_execution._agent_history(lines), ["Built round one."])

    def test_cursor_stream_json_assistant_deltas_are_retained_for_later_rounds(self):
        from arena_authoring.services import authoring_execution

        lines = [
            json.dumps({"type": "assistant", "session_id": "cursor-1", "message": {"content": [{"type": "text", "text": "Built "}]}}),
            json.dumps({"type": "tool_call", "subtype": "completed", "call_id": "tool-1", "tool_call": {"writeToolCall": {"args": {"path": "index.html"}}}}),
            json.dumps({"type": "assistant", "session_id": "cursor-1", "message": {"content": [{"type": "text", "text": "round one."}]}}),
        ]
        self.assertEqual(authoring_execution._agent_history(lines), ["Built round one."])

    def test_frozen_snapshot_resolves_all_structured_prompt_transports(self):
        from arena_authoring.services import authoring_execution

        workspace = self.root / "transport-workspace"
        workspace.mkdir()
        common = {
            "id": "fixture",
            "binary": sys.executable,
            "environment_allowlist": [],
            "cwd_binding": "workspace",
            "cwd_flag": None,
        }
        cases = (
            ({**common, "argv": ["-c", "pass"], "prompt_transport": "stdin", "prompt_flag": None}, ["-c", "pass"], b"prompt"),
            ({**common, "argv": ["run"], "prompt_transport": "argv_append", "prompt_flag": None}, ["run", "prompt"], None),
            ({**common, "argv": ["-p", "--json"], "prompt_transport": "argv_after_flag", "prompt_flag": "-p"}, ["-p", "prompt", "--json"], None),
        )
        for snapshot, expected_argv, expected_stdin in cases:
            with self.subTest(transport=snapshot["prompt_transport"]):
                lane = SimpleNamespace(adapter_snapshot_json=snapshot, generation_parameters_json={})
                _, argv, _, stdin = authoring_execution._snapshot_invocation(lane, workspace, "prompt")
                self.assertEqual(argv, expected_argv)
                self.assertEqual(stdin, expected_stdin)

        native_lane = SimpleNamespace(
            adapter_snapshot_json={
                **common,
                "argv": ["--print"],
                "prompt_transport": "argv_append",
                "prompt_flag": None,
                "session_id_flag": "--session-id",
            },
            generation_parameters_json={},
        )
        _, argv, _, _ = authoring_execution._snapshot_invocation(
            native_lane, workspace, "prompt", native_session_id="session-123",
        )
        self.assertEqual(argv, ["--print", "--session-id", "session-123", "prompt"])

        grok_lane = SimpleNamespace(
            adapter_snapshot_json={
                **common,
                "id": "grokbuild+grok-4.6",
                "binary": "grok",
                "argv": ["-p", "--always-approve", "-m", "grok-4.6"],
                "prompt_transport": "argv_after_flag",
                "prompt_flag": "-p",
                "session_id_flag": "--session-id",
            },
            generation_parameters_json={},
        )
        new_id = "11111111-1111-1111-1111-111111111111"
        _, argv, _, _ = authoring_execution._snapshot_invocation(
            grok_lane, workspace, "prompt", native_session_id=new_id,
        )
        self.assertEqual(
            argv,
            ["-p", "prompt", "--always-approve", "-m", "grok-4.6", "--session-id", new_id],
        )

    def test_frozen_generation_parameters_materialize_for_authoring_cli(self):
        from arena_authoring.services import authoring_execution

        workspace = self.root / "generation-workspace"
        workspace.mkdir()
        lane = SimpleNamespace(
            adapter_snapshot_json={
                "id": "kimi+kimi-k3",
                "binary": "kimi",
                "argv": ["-p"],
                "prompt_transport": "argv_after_flag",
                "prompt_flag": "-p",
                "cwd_binding": "workspace",
                "cwd_flag": None,
                "environment_allowlist": [],
            },
            generation_parameters_json={
                "max_tokens": {"source": "explicit", "value": 4096},
                "temperature": {"source": "explicit", "value": 0.4},
            },
        )
        _, argv, env, stdin = authoring_execution._snapshot_invocation(lane, workspace, "prompt")
        self.assertEqual(argv, ["-p", "prompt"])
        self.assertEqual(env["KIMI_MODEL_MAX_COMPLETION_TOKENS"], "4096")
        self.assertEqual(env["KIMI_MODEL_TEMPERATURE"], "0.4")
        self.assertIsNone(stdin)

    def test_deepseek_invocation_records_provenance_without_a_spawned_process(self):
        from arena_authoring.services import authoring_execution

        lane_root = self.root / "dsh-lane"
        workspace = lane_root / "workspace"
        workspace.mkdir(parents=True)
        lane = SimpleNamespace(
            adapter_snapshot_json={
                "id": "deepseek-harness+model-fixture",
                "binary": "dsh",
                "argv": ["--profile", "headless"],
                "prompt_transport": "argv_append",
                "prompt_flag": None,
                "cwd_binding": "workspace",
                "cwd_flag": None,
                "environment_allowlist": [],
                "execution_mode": "dsh_session",
                "selected_model_provider": "deepseek-official",
                "selected_model_id": "deepseek-v4-pro",
            },
            generation_parameters_json={},
        )
        with patch("arena_authoring.services.authoring_adapters.resolve_authoring_command", side_effect=lambda binary, argv, env: (binary, argv)):
            binary, argv, env, stdin = authoring_execution._snapshot_invocation(
                lane, workspace, "build", attempt_id="attempt-123",
            )
        # DeepSeek Harness rounds run through the arena-owned dsh web service:
        # no patch overlay, no persistent flags, and no prompt on the argv — the
        # recorded invocation is provenance only.
        self.assertEqual(binary, "dsh")
        self.assertEqual(argv, ["--profile", "headless"])
        self.assertNotIn("--patch", argv)
        self.assertNotIn("--persistent", argv)
        self.assertNotIn("build", argv)
        self.assertIsNone(stdin)

    def test_argv_prompt_runs_to_a_published_checkpoint_without_stdin(self):
        original = self.adapter
        self.adapter = dataclasses.replace(
            original,
            prompt_transport="argv_append",
        )
        try:
            draft, lane_set = self.ready_lane()
        finally:
            self.adapter = original
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        record = json.loads(self.record_path.read_text(encoding="utf-8"))
        self.assertEqual(record["stdin"], "")
        self.assertEqual(len(record["argv"]), 1)
        self.assertIn("Build the playable product at index.html in the workspace root", record["argv"][0])
        self.assertTrue(record["argv"][0].endswith("Perform task 1 and observe result 1. ROUND-ONE-EXACT-PROMPT"))
        self.assertEqual(len(terminal["checkpoints"]), 1)

    def test_round_one_process_receives_workspace_contract_and_current_prompt_only(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        response = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(response.status_code, 202, response.text)
        for _ in range(50):
            if self.record_path.exists():
                break
            time.sleep(0.02)
        record = json.loads(self.record_path.read_text(encoding="utf-8"))
        for _ in range(50):
            status = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution").json()["lanes"][0]["status"]
            if status in {"succeeded", "failed", "cancelled", "timed_out"}:
                break
            time.sleep(0.02)
        self.assertIn("Build the playable product at index.html in the workspace root", record["stdin"])
        self.assertTrue(record["stdin"].endswith("Perform task 1 and observe result 1. ROUND-ONE-EXACT-PROMPT"))
        self.assertNotIn("ROUND-TWO-MUST-NOT-LEAK", record["stdin"])
        self.assertNotIn("ROUND-THREE-MUST-NOT-LEAK", record["stdin"])
        self.assertNotIn("User request:", record["stdin"])


class AuthoringExecutionAPITests(_AuthoringExecutionFixture):
    def _start_url(self, draft: dict, lane_set: dict) -> str:
        return f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane_set['lanes'][0]['id']}/rounds/1/attempts"

    def test_start_and_reload_use_id_only_public_contract(self):
        draft, lane_set = self.ready_lane()
        response = self.client.post(
            self._start_url(draft, lane_set),
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(set(response.json()), {"attempt_id", "state_generation"})
        reloaded = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution")
        self.assertEqual(reloaded.status_code, 200, reloaded.text)
        rendered = json.dumps({"start": response.json(), "projection": reloaded.json()})
        for private in ("binary", "argv", "cwd", "environment", "owner_token", "workspace", "checkpoint_path", str(self.root)):
            self.assertNotIn(private, rendered)

    def test_cross_namespace_and_unavailable_adapter_fail_before_launch(self):
        draft, lane_set = self.ready_lane()
        other = self.client.post("/api/drafts").json()
        cross_draft = self.client.post(
            self._start_url({"id": other["id"]}, lane_set),
            json={"expected_draft_revision": 1, "expected_state_generation": 0},
        )
        self.assertEqual(cross_draft.status_code, 404, cross_draft.text)
        with patch(
            "arena_authoring.services.authoring_adapters.authoring_adapter_status",
            new=AsyncMock(return_value=type("Status", (), {"eligible": False, "version": None})()),
        ):
            unavailable = self.client.post(
                self._start_url(draft, lane_set),
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
            )
        self.assertEqual(unavailable.status_code, 503, unavailable.text)
        self.assertFalse(self.record_path.exists())

    def test_start_rejects_every_private_launch_metadata_family_before_service(self):
        draft, lane_set = self.ready_lane()
        payload = {"expected_draft_revision": draft["revision"], "expected_state_generation": 0}
        private_families = {
            "binary": "attacker-cli", "argv": ["--unsafe"], "cwd": "C:/secret", "env": {"TOKEN": "secret"},
            "probe": ["--version"], "probe_argv": ["--version"], "version_probe": "secret",
            "adapter_config": {"x": 1}, "environment_allowlist": ["TOKEN"], "allowlist": ["TOKEN"],
            "workspace_path": "C:/secret", "state_path": "C:/secret", "log_path": "C:/secret", "checkpoint_path": "C:/secret",
            "shell": True, "command": "unsafe", "command_string": "unsafe",
        }
        with patch("arena_authoring.services.authoring_execution.start_round_attempt", new=AsyncMock()) as start:
            for field, value in private_families.items():
                with self.subTest(field=field):
                    response = self.client.post(self._start_url(draft, lane_set), json={**payload, field: value})
                    self.assertEqual(response.status_code, 422, response.text)
                    start.assert_not_awaited()

    def test_retry_cancel_and_resume_reject_every_private_metadata_family_before_service(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        payload = {"expected_draft_revision": draft["revision"], "expected_state_generation": 0}
        urls = (
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/00000000-0000-0000-0000-000000000000/cancel",
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/00000000-0000-0000-0000-000000000000/retry",
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/resume",
        )
        for url in urls:
            with self.subTest(url=url), patch("arena_authoring.services.authoring_execution.cancel_attempt", new=AsyncMock()) as cancel, patch(
                "arena_authoring.services.authoring_execution.retry_attempt", new=AsyncMock()
            ) as retry, patch("arena_authoring.services.authoring_execution.resume_lane", new=AsyncMock()) as resume:
                response = self.client.post(url, json={**payload, "binary": "attacker-cli"})
                self.assertEqual(response.status_code, 422, response.text)
                cancel.assert_not_awaited()
                retry.assert_not_awaited()
                resume.assert_not_awaited()
        self.assertFalse(self.record_path.exists())


class AuthoringLiveOutputAndWorkspaceTests(_AuthoringExecutionFixture):
    def test_running_process_publishes_bounded_live_output_before_exit(self):
        from arena_authoring.services import authoring_execution

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            release = root / "release.txt"
            snapshots = []
            program = (
                "import pathlib, sys, time\n"
                "print('LIVE: round one is building', flush=True)\n"
                f"while not pathlib.Path({str(release)!r}).exists(): time.sleep(0.02)\n"
            )

            async def run():
                task = asyncio.create_task(
                    authoring_execution._run_owned_process(
                        sys.executable,
                        ["-c", program],
                        root,
                        {},
                        b"",
                        on_output=snapshots.append,
                    )
                )
                try:
                    for _ in range(100):
                        if any("LIVE: round one is building" in line for snapshot in snapshots for line in snapshot[0]):
                            break
                        if task.done():
                            break
                        await asyncio.sleep(0.02)
                    self.assertFalse(task.done(), "the harness must still be running when its first line is projected")
                    self.assertTrue(any("LIVE: round one is building" in line for snapshot in snapshots for line in snapshot[0]))
                    release.touch()
                    return await task
                finally:
                    release.touch()
                    if not task.done():
                        await task
                    else:
                        try:
                            task.result()
                        except Exception:
                            pass

            result = asyncio.run(run())
            self.assertEqual(result[0], 0)

    def test_open_workspace_route_resolves_only_the_owned_lane_path(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        expected_workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        with patch.object(authoring_execution, "_launch_workspace", create=True) as launch:
            response = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/workspace/open"
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"opened": True})
        launch.assert_called_once_with(expected_workspace)


class AuthoringOwnedProcessTreeTests(unittest.TestCase):
    def test_successful_parent_exit_still_reaps_background_descendants(self):
        from arena_authoring.services import authoring_execution

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            heartbeat = root / "background-heartbeat.txt"
            stop = root / "stop.txt"
            child = """from pathlib import Path
import sys, time
heartbeat, stop = map(Path, sys.argv[1:])
while not stop.exists():
    heartbeat.open('a').write('x')
    time.sleep(0.02)
"""
            parent = (
                "import subprocess, sys, time\n"
                f"subprocess.Popen([sys.executable, '-c', {child!r}, {str(heartbeat)!r}, {str(stop)!r}], "
                "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                "time.sleep(0.1)\n"
            )

            try:
                result = asyncio.run(authoring_execution._run_owned_process(
                    sys.executable, ["-c", parent], root, {}, b"",
                ))
                self.assertEqual(result[0], 0)
                self.assertTrue(heartbeat.exists())
                before = heartbeat.stat().st_size
                time.sleep(0.2)
                self.assertEqual(heartbeat.stat().st_size, before)
            finally:
                stop.touch()
                time.sleep(0.1)

    def test_cancel_timeout_and_shutdown_reap_child_and_grandchild(self):
        from arena_authoring.services import authoring_execution

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            heartbeat = root / "heartbeat.txt"
            stop = root / "stop.txt"
            child = """from pathlib import Path
import sys, time
heartbeat, stop = map(Path, sys.argv[1:])
while not stop.exists():
    heartbeat.open('a').write('x')
    time.sleep(0.02)
"""
            parent = (
                "import os, subprocess, sys, time\n"
                f"subprocess.Popen([sys.executable, '-c', {child!r}, {str(heartbeat)!r}, {str(stop)!r}])\n"
                f"while not os.path.exists({str(stop)!r}):\n"
                "    time.sleep(0.02)\n"
            )

            async def cancel_running_tree():
                task = asyncio.create_task(
                    authoring_execution._run_owned_process(
                        sys.executable, ["-c", parent], root, {}, b"",
                    )
                )
                for _ in range(50):
                    if heartbeat.exists():
                        break
                    await asyncio.sleep(0.02)
                self.assertTrue(heartbeat.exists())
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                before = heartbeat.stat().st_size
                await asyncio.sleep(0.2)
                self.assertEqual(heartbeat.stat().st_size, before)

            try:
                asyncio.run(cancel_running_tree())
            finally:
                stop.touch()
                time.sleep(0.2)

    def test_cancel_exit_race_has_one_terminal_winner(self):
        from arena_authoring.services import authoring_execution

        async def race():
            task = asyncio.create_task(
                authoring_execution._run_owned_process(
                    sys.executable, ["-c", "import time; time.sleep(0.02)"], Path.cwd(), {}, b"",
                )
            )
            await asyncio.sleep(0.01)
            task.cancel()
            try:
                return await task
            except asyncio.CancelledError:
                return None

        self.assertIsNone(asyncio.run(race()))


class AuthoringExecutionQuotaTests(unittest.TestCase):
    def test_inactivity_timeout_resets_on_output_and_log_limit_is_preserved(self):
        from arena_authoring.services import authoring_execution

        async def run_limited_processes():
            with patch.object(
                authoring_execution,
                "settings",
                SimpleNamespace(authoring_attempt_wall_timeout_seconds=1, authoring_log_max_bytes=1024),
                create=True,
            ):
                timeout_result = await authoring_execution._run_owned_process(
                    sys.executable, ["-c", "import time; time.sleep(1.1)"], Path.cwd(), {}, b"",
                )
                heartbeat_result = await authoring_execution._run_owned_process(
                    sys.executable,
                    ["-c", "import time\nfor _ in range(6):\n print('reply', flush=True); time.sleep(.25)"],
                    Path.cwd(), {}, b"",
                )
                log_result = await authoring_execution._run_owned_process(
                    sys.executable, ["-c", "print('x' * 2048)"], Path.cwd(), {}, b"",
                )
            return timeout_result, heartbeat_result, log_result

        timeout_result, heartbeat_result, log_result = asyncio.run(run_limited_processes())
        self.assertIsNone(timeout_result[0])
        self.assertEqual(heartbeat_result[0], 0)
        self.assertTrue(log_result[4])
        self.assertLessEqual(sum(len(line.encode("utf-8")) + 1 for line in log_result[1]), 1024)

    def test_dsh_web_watchdog_resets_on_event_progress_and_times_out_when_frozen(self):
        from arena_authoring.services import dsh_web

        async def run():
            client = dsh_web.DshWebClient.__new__(dsh_web.DshWebClient)
            progress = [
                {"running": True, "projections": {"asOfSeq": 10}},
                {"running": True, "projections": {"asOfSeq": 11}},
                {"running": False, "projections": {"asOfSeq": 12}},
            ]

            async def advancing(session_id):
                return progress.pop(0)

            client.session_row = advancing
            with patch.object(dsh_web, "POLL_INTERVAL_SECONDS", 0.01):
                final = await client.wait_turn("session-x", inactivity_seconds=5.0, quiet_seconds=0.0)
                self.assertEqual(final, 12)

            frozen = {"running": True, "projections": {"asOfSeq": 30}}

            async def stalled(session_id):
                return frozen

            client.session_row = stalled
            with patch.object(dsh_web, "POLL_INTERVAL_SECONDS", 0.01):
                with self.assertRaises(dsh_web.DshWebError) as caught:
                    await client.wait_turn("session-x", inactivity_seconds=0.05, quiet_seconds=0.0)
                self.assertEqual(caught.exception.code, "wall_timeout")

        asyncio.run(run())

    def test_dsh_web_read_turn_extracts_last_assistant_text_and_reason(self):
        from arena_authoring.services import dsh_web

        page = {
            "records": [
                {"type": "event", "event": {"type": "assistant/message", "data": {"message": {"content": [{"type": "text", "text": "partial"}]}}}},
                {"type": "event", "event": {"type": "assistant/message", "data": {"message": {"content": [{"type": "text", "text": "final answer"}]}}}},
                {"type": "event", "event": {"type": "turn/end", "data": {"reason": {"kind": "completed"}}}},
            ]
        }

        async def run():
            client = dsh_web.DshWebClient.__new__(dsh_web.DshWebClient)

            async def rpc(namespace, method, args):
                self.assertEqual((namespace, method), ("session", "page"))
                return page

            client.rpc = rpc
            return await client.read_turn("session-x", 42)

        turn = asyncio.run(run())
        self.assertEqual(turn.text, "final answer")
        self.assertEqual(turn.reason, "completed")

    def test_dsh_rebuild_branch_uses_a_distinct_session_id(self):
        from arena_authoring.services import dsh_web

        lane_id = "lane-1"
        self.assertEqual(dsh_web.lane_session_id(lane_id), "session-arena-lane-1")
        self.assertEqual(
            dsh_web.lane_session_id(lane_id, "lane-1-rebuild-2"),
            "session-arena-lane-1-rebuild-2",
        )


class AuthoringExecutionLogSecurityTests(_AuthoringExecutionFixture):
    def test_harness_command_vocabulary_does_not_rewrite_event_types(self):
        from arena_authoring.services.authoring_execution import _BoundedRedactingLogCollector

        secret = "fixture-allowlisted-secret-9f2e"
        collector = _BoundedRedactingLogCollector(8192, 20, [str(self.root)])
        # argv/environment seeds arrive with the vocabulary filter applied.
        collector.add_redactions(["acp", "exec", "-m", "1", secret], min_chars=8)
        collector.feed_event({"type": "acp_turn_complete", "usage": {"input_tokens": 10}})
        collector.feed_event({
            "type": "acp_session_update",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": secret}},
        })
        lines, *_ = collector.snapshot()
        first, second = (json.loads(line) for line in lines)
        self.assertEqual(first["type"], "acp_turn_complete")
        self.assertEqual(second["type"], "acp_session_update")
        self.assertEqual(second["update"]["content"]["text"], "[redacted]")

    def test_local_process_argv_seed_keeps_mcode_result_event_type(self):
        from arena_authoring.services import authoring_execution

        secret = "fixture-allowlisted-secret-9f2e"
        stub = self.root / "stub-mcode"
        stub.write_text(
            "import json, os\n"
            "print(json.dumps({'type': 'exec.result', 'status': 'succeeded', "
            "'usage': {'inputTokens': 10, 'outputTokens': 20, 'totalTokens': 30}}))\n"
            "print(os.environ['MCODE_TEST_SECRET'])\n",
            encoding="utf-8",
        )

        async def run():
            return await authoring_execution._run_owned_process(
                sys.executable,
                # The subcommand "exec" is exactly what used to be scrubbed out of the log.
                [str(stub), "exec", "--output-format", "json"],
                self.root,
                {"MCODE_TEST_SECRET": secret},
                b"",
            )

        result = asyncio.run(run())
        lines = result[1]
        self.assertIn('"type": "exec.result"', "\n".join(lines))
        self.assertNotIn(secret, "\n".join(lines))
        self.assertIn("[redacted]", "\n".join(lines))

    def test_allowlisted_secret_and_server_launch_metadata_never_persist_or_project(self):
        from arena_authoring.services import authoring_execution

        secret = "fixture-allowlisted-secret-9f2e"
        secured_adapter = dataclasses.replace(
            self.adapter,
            environment_allowlist=(*self.adapter.environment_allowlist, "AUTHORING_EXECUTION_SECRET"),
        )
        self.script_path.write_text(
            "import os, pathlib, sys\n"
            "print('GAMEPLAY: sword combo landed')\n"
            "print(os.environ['AUTHORING_EXECUTION_SECRET'])\n"
            "print(os.getcwd())\n"
            "print(sys.executable)\n"
            "print(sys.argv[0])\n"
            "pathlib.Path('index.html').write_text('<!doctype html>')\n",
            encoding="utf-8",
        )
        self.environment_patch.stop()
        self.environment_patch = patch.dict(os.environ, {
            "AUTHORING_EXECUTION_RECORD": str(self.record_path),
            "AUTHORING_EXECUTION_SECRET": secret,
        })
        self.environment_patch.start()
        original_adapter, self.adapter = self.adapter, secured_adapter
        try:
            draft, lane_set = self.ready_lane()
        finally:
            self.adapter = original_adapter
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        projection = self.wait_for_lane_status(draft, lane_set, lane["id"])
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])

        async def persisted_log():
            async with self.sessions() as session:
                attempt = await session.scalar(select(authoring_execution.AuthoringRoundAttempt))
                return attempt.log_tail_json

        rendered = json.dumps({"projection": projection, "persisted": asyncio.run(persisted_log())})
        for sensitive in (secret, str(workspace), sys.executable, str(self.script_path)):
            self.assertNotIn(sensitive, rendered)
        self.assertIn("GAMEPLAY: sword combo landed", rendered)
        self.assertIn("[redacted]", rendered)

    def test_dual_stream_output_is_drained_and_retained_within_the_byte_cap(self):
        from arena_authoring.services import authoring_execution

        program = (
            "import sys; "
            "sys.stdout.write('x' * 1500000 + '\\nKEEP-STDOUT\\n'); "
            "sys.stderr.write('y' * 1500000 + '\\nKEEP-STDERR\\n')"
        )

        async def run():
            with patch.object(
                authoring_execution,
                "settings",
                SimpleNamespace(authoring_attempt_wall_timeout_seconds=5, authoring_log_max_bytes=1024),
                create=True,
            ):
                return await authoring_execution._run_owned_process(
                    sys.executable, ["-c", program], self.root, {}, b"",
                )

        result = asyncio.run(run())
        retained_bytes = sum(len(line.encode("utf-8")) + 1 for line in result[1])
        self.assertEqual(result[0], 0)
        self.assertTrue(result[4])
        self.assertLessEqual(retained_bytes, 1024)
        self.assertLessEqual(result[3], 1024)
        self.assertIn("KEEP-STDERR", result[1])
        self.assertNotIn("chunks: list[bytes]", inspect.getsource(authoring_execution._run_owned_process))


class AuthoringLaneConcurrencyTests(_AuthoringExecutionFixture):
    def test_same_lane_serial_two_lanes_overlap(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lanes()
        first, second = lane_set["lanes"]
        release = self.root / "release.txt"
        self.script_path.write_text(
            "import os, pathlib, sys, time\n"
            "sys.stdin.buffer.read()\n"
            "workspace = pathlib.Path.cwd()\n"
            "(workspace / 'started').write_text('started')\n"
            "while not pathlib.Path(os.environ['AUTHORING_EXECUTION_RELEASE']).exists(): time.sleep(0.02)\n"
            "(workspace / 'index.html').write_text('<!doctype html>')\n",
            encoding="utf-8",
        )
        self.environment_patch.stop()
        self.environment_patch = patch.dict(os.environ, {
            "AUTHORING_EXECUTION_RECORD": str(self.record_path),
            "AUTHORING_EXECUTION_RELEASE": str(release),
        })
        self.environment_patch.start()
        async def start(lane):
            async with self.sessions() as session:
                return await authoring_execution.start_round_attempt(
                    session, draft["id"], lane_set["id"], lane["id"], 1, draft["revision"], 0,
                )

        async def exercise():
            available = SimpleNamespace(eligible=True, version="fixture-cli 1.0")
            with patch.object(authoring_execution.authoring_adapters, "get_authoring_adapter_spec", return_value=self.adapter), patch.object(
                authoring_execution.authoring_adapters, "authoring_adapter_status", new=AsyncMock(return_value=available),
            ):
                first_task = asyncio.create_task(start(first))
                second_task = asyncio.create_task(start(second))
                first_result, second_result = await asyncio.gather(first_task, second_task)
                for _ in range(50):
                    first_workspace, _ = authoring_execution._lane_paths(lane_set["id"], 1)
                    second_workspace, _ = authoring_execution._lane_paths(lane_set["id"], 2)
                    if (first_workspace / "started").exists() and (second_workspace / "started").exists():
                        break
                    await asyncio.sleep(0.02)
                self.assertTrue((first_workspace / "started").exists())
                self.assertTrue((second_workspace / "started").exists())
                async with self.sessions() as session:
                    with self.assertRaises(authoring_execution.AuthoringExecutionError) as rejected:
                        await authoring_execution.start_round_attempt(
                            session, draft["id"], lane_set["id"], first["id"], 1, draft["revision"], 1,
                        )
                    self.assertEqual(rejected.exception.code, "stale_state")
            release.touch()
            for result in (first_result, second_result):
                future = authoring_execution._LIVE_ATTEMPTS.get(result["attempt_id"])
                if future and future.task:
                    await asyncio.wrap_future(future.task)

        asyncio.run(exercise())


class AuthoringExecutionStateMachineTests(_AuthoringExecutionFixture):
    def test_checkpoint_restore_never_reseeds_over_an_authored_source_file(self):
        from arena_authoring.services import authoring_execution, authoring_lanes

        self.script_path.write_text(
            "import pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "starter = pathlib.Path('starter.txt')\n"
            "starter.write_text(starter.read_text(encoding='utf-8') + '|round', encoding='utf-8')\n"
            "pathlib.Path('index.html').write_text('<!doctype html><title>game</title>', encoding='utf-8')\n",
            encoding="utf-8",
        )

        def seed_original(workspace):
            (workspace / "starter.txt").write_text("original", encoding="utf-8")

        with patch.object(authoring_lanes, "_seed_lane_source_bundle", side_effect=seed_original):
            draft, lane_set = self.ready_lane()
            lane = lane_set["lanes"][0]
            generation = 0
            for position in (1, 2):
                started = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                    json={
                        "expected_draft_revision": draft["revision"],
                        "expected_state_generation": generation,
                    },
                )
                self.assertEqual(started.status_code, 202, started.text)
                terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
                self.assertEqual(terminal["status"], "succeeded", terminal)
                generation = terminal["state_generation"]

        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        self.assertEqual(
            (workspace / "starter.txt").read_text(encoding="utf-8"),
            "original|round|round",
        )

    def test_round_one_start_failure_keeps_existing_lane_workspace_and_binding_reopenable(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        workspace = self.root / "sandbox" / "authoring-lanes" / lane_set["id"] / "lane-1" / "workspace"
        stable = workspace / "stable-before-start.txt"
        stable.write_text("keep me", encoding="utf-8")

        with patch("arena_authoring.services.authoring_execution.authoring_lanes.seed_lane_workspace", side_effect=PermissionError("simulated staging failure")):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
            )

        self.assertEqual(started.status_code, 422, started.text)
        self.assertEqual(started.json()["detail"]["code"], "workspace_invalid")
        self.assertEqual(stable.read_text(encoding="utf-8"), "keep me")
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        projection = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution").json()["lanes"][0]
        self.assertEqual((projection["status"], projection["next_round_position"], projection["state_generation"]), ("ready", 1, 0))

    def test_cancelling_round_one_keeps_lane_set_reopenable(self):
        from arena_authoring.services import authoring_lanes

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        release = self.root / "release-round-one.txt"
        self.script_path.write_text(
            "import os, pathlib, sys, time\n"
            "sys.stdin.buffer.read()\n"
            "workspace = pathlib.Path.cwd()\n"
            "(workspace / 'partial-round-one.txt').write_text('partial', encoding='utf-8')\n"
            "while not pathlib.Path(os.environ['AUTHORING_EXECUTION_RELEASE']).exists(): time.sleep(0.02)\n",
            encoding="utf-8",
        )
        self.environment_patch.stop()
        self.environment_patch = patch.dict(os.environ, {
            "AUTHORING_EXECUTION_RECORD": str(self.record_path),
            "AUTHORING_EXECUTION_RELEASE": str(release),
        })
        self.environment_patch.start()
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        workspace = self.root / "sandbox" / "authoring-lanes" / lane_set["id"] / "lane-1" / "workspace"
        for _ in range(50):
            if (workspace / "partial-round-one.txt").exists():
                break
            time.sleep(0.02)
        self.assertTrue((workspace / "partial-round-one.txt").exists())

        cancelled = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{started.json()['attempt_id']}/cancel",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": started.json()["state_generation"]},
        )
        self.assertEqual(cancelled.status_code, 202, cancelled.text)
        self.assertFalse((workspace / "partial-round-one.txt").exists())
        self.assertTrue((workspace / authoring_lanes.WORKSPACE_NOTE_NAME).is_file())
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(reopened.json()["id"], lane_set["id"])

    def test_cancelling_future_round_keeps_lane_set_reopenable_and_resumable(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for position in (1, 2, 3):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
            )
            self.assertEqual(started.status_code, 202, started.text)
            completed = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(completed["status"], "succeeded", completed)
            state_generation = completed["state_generation"]

        release = self.root / "release-round-four.txt"
        self.script_path.write_text(
            "import os, pathlib, sys, time\n"
            "sys.stdin.buffer.read()\n"
            "workspace = pathlib.Path.cwd()\n"
            "(workspace / 'partial-round-four.txt').write_text('partial', encoding='utf-8')\n"
            "while not pathlib.Path(os.environ['AUTHORING_EXECUTION_RELEASE']).exists(): time.sleep(0.02)\n"
            "(workspace / 'index.html').write_text('<!doctype html><title>round four</title>', encoding='utf-8')\n",
            encoding="utf-8",
        )
        self.environment_patch.stop()
        self.environment_patch = patch.dict(os.environ, {
            "AUTHORING_EXECUTION_RECORD": str(self.record_path),
            "AUTHORING_EXECUTION_RELEASE": str(release),
        })
        self.environment_patch.start()
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/4/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
        )
        self.assertEqual(started.status_code, 202, started.text)
        workspace = self.root / "sandbox" / "authoring-lanes" / lane_set["id"] / "lane-1" / "workspace"
        for _ in range(50):
            if (workspace / "partial-round-four.txt").exists():
                break
            time.sleep(0.02)
        self.assertTrue((workspace / "partial-round-four.txt").exists())

        cancelled = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{started.json()['attempt_id']}/cancel",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": started.json()["state_generation"]},
        )
        self.assertEqual(cancelled.status_code, 202, cancelled.text)
        self.assertFalse((workspace / "partial-round-four.txt").exists())
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(reopened.json()["id"], lane_set["id"])

        cancelled_projection = self.client.get(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
        ).json()["lanes"][0]
        self.assertEqual(cancelled_projection["status"], "cancelled")
        self.assertEqual(cancelled_projection["next_round_position"], 4)
        resumed = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/resume",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": cancelled.json()["state_generation"]},
        )
        self.assertEqual(resumed.status_code, 202, resumed.text)
        release.touch()
        finished = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(finished["status"], "succeeded", finished)
        self.assertEqual(finished["next_round_position"], 5)

    def test_publishing_is_irreversible_and_cancel_keeps_current_projection(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        entered, release = threading.Event(), threading.Event()
        publish_checkpoint = authoring_execution._publish_checkpoint

        def hold_publication(*args):
            entered.set()
            if not release.wait(timeout=2):
                raise RuntimeError("test publication barrier timed out")
            return publish_checkpoint(*args)

        with patch.object(authoring_execution, "_publish_checkpoint", side_effect=hold_publication):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            self.assertTrue(entered.wait(timeout=2))
            try:
                publishing = self.client.get(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
                ).json()["lanes"][0]
                self.assertEqual(publishing["status"], "publishing")
                self.assertEqual(publishing["available_actions"], ["refresh_state"])
                cancelled = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{started.json()['attempt_id']}/cancel",
                    json={"expected_draft_revision": draft["revision"], "expected_state_generation": started.json()["state_generation"]},
                )
                self.assertEqual(cancelled.status_code, 409, cancelled.text)
            finally:
                release.set()
        completed = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(completed["status"], "succeeded", completed)

    def test_round_two_restores_checkpoint_one_and_sends_prior_history(self):
        from arena_authoring.services import authoring_execution, authoring_lanes

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        first = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(first.status_code, 202, first.text)
        first_state = self.wait_for_lane_status(draft, lane_set, lane["id"])
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], 1)
        (workspace / "mutation.txt").write_text("must be replaced", encoding="utf-8")
        second = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": first_state["state_generation"]},
        )
        self.assertEqual(second.status_code, 202, second.text)
        self.wait_for_lane_status(draft, lane_set, lane["id"])
        record = json.loads(self.record_path.read_text(encoding="utf-8"))
        self.assertIn("ROUND-ONE-EXACT-PROMPT", record["stdin"])
        self.assertIn("ROUND-TWO-MUST-NOT-LEAK", record["stdin"])
        self.assertNotIn("ROUND-THREE-MUST-NOT-LEAK", record["stdin"])
        self.assertIn("Continue modifying the existing playable product at index.html", record["stdin"])
        self.assertTrue(record["stdin"].endswith("Perform task 2 and observe result 2. ROUND-TWO-MUST-NOT-LEAK"))
        self.assertFalse((workspace / "mutation.txt").exists())
        for name, source in authoring_lanes.WORKSPACE_VENDOR_SOURCES.items():
            self.assertEqual((workspace / "vendor" / "three" / name).read_bytes(), source.read_bytes(), name)
        self.assertTrue((workspace / authoring_lanes.WORKSPACE_NOTE_NAME).is_file())

    def test_later_round_must_update_the_shared_root_product(self):
        """A new per-round page must not pass while the playable product stays unchanged."""
        from arena_authoring.services import authoring_execution

        self.script_path.write_text(
            "import pathlib, sys\n"
            "prompt = sys.stdin.buffer.read().decode()\n"
            "workspace = pathlib.Path.cwd()\n"
            "if 'ROUND-ONE-EXACT-PROMPT' in prompt and 'Current round 2 task' not in prompt:\n"
            "    (workspace / 'index.html').write_text('<!doctype html>round one', encoding='utf-8')\n"
            "else:\n"
            "    fork = workspace / 'rounds' / 'cp2' / 'index.html'\n"
            "    fork.parent.mkdir(parents=True, exist_ok=True)\n"
            "    fork.write_text('<!doctype html>round two fragment', encoding='utf-8')\n",
            encoding="utf-8",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        first = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(first.status_code, 202, first.text)
        first_state = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(first_state["status"], "succeeded", first_state)

        second = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": first_state["state_generation"],
            },
        )
        self.assertEqual(second.status_code, 202, second.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "failed", terminal)
        self.assertEqual(terminal["attempts"][0]["terminal_reason"], "shared_product_unchanged")
        self.assertEqual([checkpoint["round_position"] for checkpoint in terminal["checkpoints"]], [1])
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], 1)
        self.assertEqual((workspace / "index.html").read_text(encoding="utf-8"), "<!doctype html>round one")
        self.assertFalse((workspace / "rounds").exists())

    def test_round_one_allows_its_current_per_round_snapshot(self):
        from arena_authoring.services import authoring_execution

        self.script_path.write_text(
            "import pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "pathlib.Path('index.html').write_text('<!doctype html>root product', encoding='utf-8')\n"
            "fork = pathlib.Path('rounds/cp1/index.html')\n"
            "fork.parent.mkdir(parents=True)\n"
            "fork.write_text('<!doctype html>parallel product', encoding='utf-8')\n",
            encoding="utf-8",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        self.assertEqual([checkpoint["round_position"] for checkpoint in terminal["checkpoints"]], [1])
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        self.assertEqual((workspace / "rounds" / "cp1" / "index.html").read_text(encoding="utf-8"), "<!doctype html>parallel product")

    def test_round_one_rejects_a_missing_local_script_dependency(self):
        self.script_path.write_text(
            "import pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "pathlib.Path('index.html').write_text(\"<!doctype html><script src='assets/missing.js'></script>\", encoding='utf-8')\n",
            encoding="utf-8",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "failed", terminal)
        self.assertEqual(terminal["attempts"][0]["terminal_reason"], "local_dependency_missing")
        self.assertEqual(terminal["checkpoints"], [])

    def test_round_one_rejects_an_external_runtime_dependency(self):
        self.script_path.write_text(
            "import pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "pathlib.Path('index.html').write_text(\"<!doctype html><script src='https://cdn.example/game.js'></script>\", encoding='utf-8')\n",
            encoding="utf-8",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "failed", terminal)
        self.assertEqual(terminal["attempts"][0]["terminal_reason"], "external_url_forbidden")
        self.assertEqual(terminal["checkpoints"], [])

    def test_browser_startup_failure_prevents_checkpoint_publication(self):
        from arena_authoring.services import browser_preflight

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        with patch(
            "arena_authoring.services.browser_preflight.validate_workspace",
            new=AsyncMock(side_effect=browser_preflight.BrowserPreflightError("browser_startup_failed")),
        ):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "failed", terminal)
        self.assertEqual(terminal["attempts"][0]["terminal_reason"], "browser_startup_failed")
        self.assertEqual(terminal["checkpoints"], [])

    def test_later_round_edits_one_root_product_and_freezes_immutable_snapshots(self):
        from arena_authoring.services import authoring_execution

        self.script_path.write_text(
            "import pathlib, sys\n"
            "prompt = sys.stdin.buffer.read().decode()\n"
            "entry = pathlib.Path('index.html')\n"
            "before = entry.read_text(encoding='utf-8') if entry.exists() else '<!doctype html>'\n"
            "marker = 'cp2' if 'Current round 2 task' in prompt else 'cp1'\n"
            "entry.write_text(before + marker, encoding='utf-8')\n",
            encoding="utf-8",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for position in (1, 2):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                json={
                    "expected_draft_revision": draft["revision"],
                    "expected_state_generation": state_generation,
                },
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            state_generation = terminal["state_generation"]

        workspace, checkpoints = authoring_execution._lane_paths(lane_set["id"], 1)
        self.assertEqual((workspace / "index.html").read_text(encoding="utf-8"), "<!doctype html>cp1cp2")
        self.assertFalse((workspace / "rounds").exists())
        frozen = sorted(checkpoints.glob("cp-*-*"), key=lambda path: int(path.name.split("-", 2)[1]))
        self.assertEqual(len(frozen), 2)
        self.assertEqual((frozen[0] / "index.html").read_text(encoding="utf-8"), "<!doctype html>cp1")
        self.assertEqual((frozen[1] / "index.html").read_text(encoding="utf-8"), "<!doctype html>cp1cp2")
        self.assertEqual([item["entry_path"] for item in terminal["checkpoints"]], ["index.html", "index.html"])

    def test_later_round_allows_an_intentional_compact_rewrite_without_size_heuristics(self):
        self.script_path.write_text(
            "import pathlib, sys\n"
            "prompt = sys.stdin.buffer.read().decode()\n"
            "entry = pathlib.Path('index.html')\n"
            "if 'Current round 2 task' in prompt:\n"
            "    entry.write_text('<!doctype html>' + 'x' * 1000, encoding='utf-8')\n"
            "else:\n"
            "    entry.write_text('<!doctype html>' + 'x' * 80000, encoding='utf-8')\n",
            encoding="utf-8",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        first = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(first.status_code, 202, first.text)
        first_state = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(first_state["status"], "succeeded", first_state)
        second = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": first_state["state_generation"],
            },
        )
        self.assertEqual(second.status_code, 202, second.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        self.assertEqual([item["round_position"] for item in terminal["checkpoints"]], [1, 2])

    def test_round_two_includes_prior_codex_agent_messages(self):
        from arena_authoring.models import AuthoringRoundAttempt

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        first = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(first.status_code, 202, first.text)
        first_state = self.wait_for_lane_status(draft, lane_set, lane["id"])

        async def seed_history():
            async with self.sessions() as session:
                attempt = await session.scalar(select(AuthoringRoundAttempt).where(AuthoringRoundAttempt.id == first.json()["attempt_id"]))
                attempt.log_tail_json = [json.dumps({
                    "type": "item.completed",
                    "item": {"id": "message-1", "type": "agent_message", "text": "Round one implementation summary."},
                })]
                await session.commit()

        asyncio.run(seed_history())
        second = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": first_state["state_generation"]},
        )
        self.assertEqual(second.status_code, 202, second.text)
        self.wait_for_lane_status(draft, lane_set, lane["id"])
        record = json.loads(self.record_path.read_text(encoding="utf-8"))
        self.assertIn("## Previous round 1 Agent messages", record["stdin"])
        self.assertIn("Round one implementation summary.", record["stdin"])

    def test_later_round_allows_a_new_current_round_product(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        self.script_path.write_text(
            "import pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "pathlib.Path('index.html').write_text('<!doctype html>original cp1', encoding='utf-8')\n",
            encoding="utf-8",
        )
        first = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(first.status_code, 202, first.text)
        first_state = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(first_state["status"], "succeeded", first_state)

        self.script_path.write_text(
            "import pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "pathlib.Path('index.html').write_text('<!doctype html>updated cp2', encoding='utf-8')\n"
            "entry = pathlib.Path('rounds/cp2/index.html')\n"
            "entry.parent.mkdir(parents=True, exist_ok=True)\n"
            "entry.write_text('<!doctype html>cp2', encoding='utf-8')\n",
            encoding="utf-8",
        )
        second = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": first_state["state_generation"]},
        )
        self.assertEqual(second.status_code, 202, second.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        self.assertEqual([checkpoint["round_position"] for checkpoint in terminal["checkpoints"]], [1, 2])
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], 1)
        self.assertEqual((workspace / "index.html").read_text(encoding="utf-8"), "<!doctype html>updated cp2")
        self.assertEqual((workspace / "rounds" / "cp2" / "index.html").read_text(encoding="utf-8"), "<!doctype html>cp2")

    def test_restore_from_a_seedless_predecessor_still_leaves_the_workspace_seeded(self):
        """The round-1 round-trip would pass even without the re-seed; this case would not."""
        from arena_authoring.models import AuthoringCheckpoint, AuthoringRoundAttempt
        from arena_authoring.services import authoring_checkpoints, authoring_execution, authoring_lanes

        source = self.root / "predecessor"
        source.mkdir()
        (source / "index.html").write_bytes(b"<!doctype html>round one")
        checkpoints = self.root / "predecessor-checkpoints"
        attempt = AuthoringRoundAttempt(
            id="55555555-5555-5555-5555-555555555555",
            round_position=1,
            prompt_sha256="3" * 64,
        )
        publication = authoring_checkpoints.publish_checkpoint(source, checkpoints, attempt, "lane-1")
        self.assertEqual(publication.file_count, 1)
        checkpoint = AuthoringCheckpoint(
            id=publication.id, lane_id="lane-1", round_position=attempt.round_position,
            attempt_id=attempt.id, predecessor_checkpoint_id=None, prompt_sha256=attempt.prompt_sha256,
            manifest_sha256=publication.manifest_sha256, artifact_sha256=publication.artifact_sha256,
            entry_path=publication.entry_path, file_count=publication.file_count, publish_state="ready",
        )
        workspace = self.root / "restored-workspace"
        workspace.mkdir()
        authoring_execution._restore_checkpoint(workspace, checkpoints, checkpoint)
        self.assertFalse((workspace / authoring_lanes.WORKSPACE_NOTE_NAME).exists())

        authoring_lanes.seed_lane_workspace(workspace)
        for name, vendored in authoring_lanes.WORKSPACE_VENDOR_SOURCES.items():
            self.assertEqual((workspace / "vendor" / "three" / name).read_bytes(), vendored.read_bytes(), name)
        self.assertTrue((workspace / authoring_lanes.WORKSPACE_NOTE_NAME).is_file())

    def test_restore_checkpoint_survives_windows_directory_replace_failure(self):
        from arena_authoring.models import AuthoringCheckpoint, AuthoringRoundAttempt
        from arena_authoring.services import authoring_checkpoints, authoring_execution

        source = self.root / "windows-predecessor"
        source.mkdir()
        (source / "index.html").write_bytes(b"<!doctype html>verified predecessor")
        checkpoints = self.root / "windows-predecessor-checkpoints"
        attempt = AuthoringRoundAttempt(
            id="66666666-6666-4666-8666-666666666666",
            round_position=1,
            prompt_sha256="4" * 64,
        )
        publication = authoring_checkpoints.publish_checkpoint(source, checkpoints, attempt, "lane-1")
        checkpoint = AuthoringCheckpoint(
            id=publication.id, lane_id="lane-1", round_position=1,
            attempt_id=attempt.id, predecessor_checkpoint_id=None, prompt_sha256=attempt.prompt_sha256,
            manifest_sha256=publication.manifest_sha256, artifact_sha256=publication.artifact_sha256,
            entry_path=publication.entry_path, file_count=publication.file_count, publish_state="ready",
        )
        lane_root = self.root / "windows-lane"
        workspace = lane_root / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "stale.txt").write_text("old workspace", encoding="utf-8")
        real_replace = os.replace

        def fail_replacement_promotion(source_path, destination_path):
            if Path(source_path).name.startswith("workspace.restore-"):
                raise PermissionError("simulated Windows directory replacement failure")
            return real_replace(source_path, destination_path)

        with patch("arena_authoring.services.authoring_execution.os.replace", side_effect=fail_replacement_promotion):
            authoring_execution._restore_checkpoint(workspace, checkpoints, checkpoint)

        self.assertEqual((workspace / "index.html").read_bytes(), b"<!doctype html>verified predecessor")
        self.assertFalse((workspace / "stale.txt").exists())
        self.assertFalse(any((lane_root / "state").glob("workspace.restore-*")))
        self.assertFalse(any((lane_root / "state").glob("workspace.backup-*")))

    def test_reset_workspace_keeps_old_workspace_when_staging_fails(self):
        from arena_authoring.services import authoring_execution

        lane_root = self.root / "reset-lane"
        workspace = lane_root / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "stable.txt").write_text("keep me", encoding="utf-8")

        with patch("arena_authoring.services.authoring_execution.authoring_lanes.seed_lane_workspace", side_effect=PermissionError("simulated staging failure")):
            with self.assertRaises(PermissionError):
                authoring_execution._reset_workspace(workspace)

        self.assertEqual((workspace / "stable.txt").read_text(encoding="utf-8"), "keep me")
        self.assertFalse(any((lane_root / "state").glob("workspace.reset-*")))
        self.assertFalse(any((lane_root / "state").glob("workspace.backup-*")))


class AuthoringAttemptLedgerTests(_AuthoringExecutionFixture):
    def test_native_session_rebuild_uses_a_new_identity_then_keeps_it(self):
        recorder = self.root / "native_session_harness.py"
        recorder.write_text(
            "import json, os, pathlib, sys\n"
            "prompt = sys.stdin.buffer.read().decode()\n"
            "record = pathlib.Path(os.environ['AUTHORING_EXECUTION_RECORD'])\n"
            "rows = json.loads(record.read_text(encoding='utf-8')) if record.exists() else []\n"
            "rows.append({'argv': sys.argv[1:], 'prompt': prompt})\n"
            "record.write_text(json.dumps(rows), encoding='utf-8')\n"
            "workspace = pathlib.Path.cwd()\n"
            "entry = workspace / 'index.html'\n"
            "previous = entry.read_text(encoding='utf-8') if entry.exists() else '<!doctype html>'\n"
            "entry.write_text(previous + '|round', encoding='utf-8')\n",
            encoding="utf-8",
        )
        self.adapter = dataclasses.replace(
            self.adapter,
            argv=(str(recorder),),
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for position in (1, 2, 3):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            state_generation = terminal["state_generation"]

        cp1 = next(item for item in terminal["checkpoints"] if item["round_position"] == 1)
        rebuilt = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": state_generation,
                "predecessor_checkpoint_id": cp1["id"],
            },
        )
        self.assertEqual(rebuilt.status_code, 202, rebuilt.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        continued = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/3/attempts",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": terminal["state_generation"],
            },
        )
        self.assertEqual(continued.status_code, 202, continued.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)

        rows = json.loads(self.record_path.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 5)
        session_ids = [row["argv"][1] for row in rows]
        self.assertEqual(session_ids[0], session_ids[1])
        self.assertEqual(session_ids[1], session_ids[2])
        self.assertNotEqual(session_ids[2], session_ids[3])
        self.assertEqual(session_ids[3], session_ids[4])
        self.assertIn("ROUND-ONE-EXACT-PROMPT", rows[3]["prompt"])
        self.assertNotIn("ROUND-THREE-MUST-NOT-LEAK", rows[3]["prompt"])

    def test_rebuild_from_earlier_checkpoint_replaces_downstream_chain_and_keeps_attempts(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for round_position in (1, 2, 3):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{round_position}/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            state_generation = terminal["state_generation"]

        original_attempt_ids = {attempt["id"] for attempt in terminal["attempts"]}
        original_cp2 = next(checkpoint for checkpoint in terminal["checkpoints"] if checkpoint["round_position"] == 2)
        cp1 = next(checkpoint for checkpoint in terminal["checkpoints"] if checkpoint["round_position"] == 1)
        rebuilt = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": state_generation,
                "predecessor_checkpoint_id": cp1["id"],
            },
        )
        self.assertEqual(rebuilt.status_code, 202, rebuilt.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        self.assertEqual([checkpoint["round_position"] for checkpoint in terminal["checkpoints"]], [1, 2])
        self.assertNotEqual(terminal["checkpoints"][1]["id"], original_cp2["id"])
        self.assertTrue(original_attempt_ids.issubset({attempt["id"] for attempt in terminal["attempts"]}))
        self.assertEqual(len(terminal["attempts"]), 4)
        self.assertEqual(terminal["next_round_position"], 3)

    def test_failed_rebuild_start_restores_the_original_database_chain_and_workspace(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for position in (1, 2):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            state_generation = terminal["state_generation"]

        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        before = {
            path.relative_to(workspace).as_posix(): path.read_bytes()
            for path in workspace.rglob("*") if path.is_file()
        }
        cp1 = next(item for item in terminal["checkpoints"] if item["round_position"] == 1)
        with patch.object(
            authoring_execution,
            "_snapshot_invocation",
            side_effect=authoring_execution.AuthoringExecutionError("adapter_unavailable"),
        ):
            rebuilt = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
                json={
                    "expected_draft_revision": draft["revision"],
                    "expected_state_generation": state_generation,
                    "predecessor_checkpoint_id": cp1["id"],
                },
            )
        self.assertEqual(rebuilt.status_code, 503, rebuilt.text)
        unchanged = self.client.get(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
        ).json()["lanes"][0]
        self.assertEqual([item["round_position"] for item in unchanged["checkpoints"]], [1, 2])
        after = {
            path.relative_to(workspace).as_posix(): path.read_bytes()
            for path in workspace.rglob("*") if path.is_file()
        }
        self.assertEqual(after, before)

    def test_failed_rebuild_recovery_keeps_the_original_workspace_backup(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for position in (1, 2):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            state_generation = terminal["state_generation"]

        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        original_entry = (workspace / "index.html").read_bytes()
        cp1 = next(item for item in terminal["checkpoints"] if item["round_position"] == 1)
        real_promote = authoring_execution._promote_workspace
        promote_calls = 0

        def fail_the_rollback(current, replacement):
            nonlocal promote_calls
            promote_calls += 1
            if promote_calls == 2:
                raise OSError("restore blocked")
            return real_promote(current, replacement)

        with patch.object(
            authoring_execution,
            "_snapshot_invocation",
            side_effect=authoring_execution.AuthoringExecutionError("adapter_unavailable"),
        ), patch.object(authoring_execution, "_promote_workspace", side_effect=fail_the_rollback):
            rebuilt = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
                json={
                    "expected_draft_revision": draft["revision"],
                    "expected_state_generation": state_generation,
                    "predecessor_checkpoint_id": cp1["id"],
                },
            )

        self.assertEqual(rebuilt.status_code, 503, rebuilt.text)
        self.assertEqual(rebuilt.json()["detail"]["code"], "workspace_recovery_failed")
        unchanged = self.client.get(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
        ).json()["lanes"][0]
        self.assertEqual([item["round_position"] for item in unchanged["checkpoints"]], [1, 2])
        backups = list((workspace.parent / "state").glob("workspace.rebuild-rollback-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / "index.html").read_bytes(), original_entry)

    def test_rebuild_scheduler_failure_commits_one_recoverable_new_chain(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for position in (1, 2):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            state_generation = terminal["state_generation"]

        cp1 = next(item for item in terminal["checkpoints"] if item["round_position"] == 1)
        with patch.object(authoring_execution, "_submit_attempt", side_effect=RuntimeError("scheduler stopped")):
            rebuilt = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
                json={
                    "expected_draft_revision": draft["revision"],
                    "expected_state_generation": state_generation,
                    "predecessor_checkpoint_id": cp1["id"],
                },
            )

        self.assertEqual(rebuilt.status_code, 202, rebuilt.text)
        projection = self.client.get(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution"
        ).json()["lanes"][0]
        rebuild_attempt = next(
            item for item in projection["attempts"] if item["id"] == rebuilt.json()["attempt_id"]
        )
        self.assertEqual(projection["status"], "failed")
        self.assertEqual(rebuild_attempt["terminal_reason"], "runner_unavailable")
        self.assertEqual([item["round_position"] for item in projection["checkpoints"]], [1])
        self.assertEqual(projection["next_round_position"], 2)
        self.assertEqual(projection["available_actions"], ["retry"])
        workspace, checkpoints = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        predecessor_root = authoring_execution._checkpoint_path(
            checkpoints,
            SimpleNamespace(round_position=1, attempt_id=cp1["attempt_id"]),
        )
        self.assertEqual(authoring_execution._tree_state(workspace), authoring_execution._tree_state(predecessor_root))

    def test_failed_rebuild_start_keeps_the_original_native_session_branch(self):
        from arena_authoring.services import authoring_execution

        recorder = self.root / "native_rebuild_rollback.py"
        recorder.write_text(
            "import json, os, pathlib, sys\n"
            "record = pathlib.Path(os.environ['AUTHORING_EXECUTION_RECORD'])\n"
            "rows = json.loads(record.read_text(encoding='utf-8')) if record.exists() else []\n"
            "rows.append(sys.argv[1:])\n"
            "record.write_text(json.dumps(rows), encoding='utf-8')\n"
            "entry = pathlib.Path('index.html')\n"
            "prior = entry.read_text(encoding='utf-8') if entry.exists() else '<!doctype html>'\n"
            "entry.write_text(prior + '|round', encoding='utf-8')\n",
            encoding="utf-8",
        )
        self.adapter = dataclasses.replace(
            self.adapter,
            argv=(str(recorder),),
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for position in (1, 2):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            state_generation = terminal["state_generation"]

        cp1 = next(item for item in terminal["checkpoints"] if item["round_position"] == 1)
        with patch.object(
            authoring_execution,
            "_snapshot_invocation",
            side_effect=authoring_execution.AuthoringExecutionError("adapter_unavailable"),
        ):
            rebuilt = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/rebuild",
                json={
                    "expected_draft_revision": draft["revision"],
                    "expected_state_generation": state_generation,
                    "predecessor_checkpoint_id": cp1["id"],
                },
            )
        self.assertEqual(rebuilt.status_code, 503, rebuilt.text)
        continued = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/3/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
        )
        self.assertEqual(continued.status_code, 202, continued.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        session_ids = [row[1] for row in json.loads(self.record_path.read_text(encoding="utf-8"))]
        self.assertEqual(session_ids, [lane["id"], lane["id"], lane["id"]])

    def test_corrupt_branch_metadata_starts_a_fresh_session_with_valid_prefix_history(self):
        from arena_authoring.services import authoring_execution

        recorder = self.root / "native_corrupt_branch.py"
        recorder.write_text(
            "import json, os, pathlib, sys\n"
            "record = pathlib.Path(os.environ['AUTHORING_EXECUTION_RECORD'])\n"
            "rows = json.loads(record.read_text(encoding='utf-8')) if record.exists() else []\n"
            "prompt = sys.stdin.buffer.read().decode()\n"
            "rows.append({'argv': sys.argv[1:], 'prompt': prompt})\n"
            "record.write_text(json.dumps(rows), encoding='utf-8')\n"
            "entry = pathlib.Path('index.html')\n"
            "prior = entry.read_text(encoding='utf-8') if entry.exists() else '<!doctype html>'\n"
            "entry.write_text(prior + '|round', encoding='utf-8')\n",
            encoding="utf-8",
        )
        self.adapter = dataclasses.replace(
            self.adapter,
            argv=(str(recorder),),
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        state_generation = 0
        for position in (1, 2):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/{position}/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
            self.assertEqual(terminal["status"], "succeeded", terminal)
            state_generation = terminal["state_generation"]

        state_directory = authoring_execution._lane_state_path(lane_set["id"], lane["ordinal"])
        (state_directory / "conversation-branch.json").write_text("not-json", encoding="utf-8")
        continued = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/3/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": state_generation},
        )
        self.assertEqual(continued.status_code, 202, continued.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        rows = json.loads(self.record_path.read_text(encoding="utf-8"))
        self.assertEqual(rows[0]["argv"][1], lane["id"])
        self.assertEqual(rows[1]["argv"][1], lane["id"])
        self.assertNotEqual(rows[2]["argv"][1], lane["id"])
        self.assertIn("ROUND-ONE-EXACT-PROMPT", rows[2]["prompt"])
        self.assertIn("ROUND-TWO-MUST-NOT-LEAK", rows[2]["prompt"])
        self.assertNotIn("ROUND-FOUR-MUST-NOT-LEAK", rows[2]["prompt"])

    def test_rebuild_rejects_a_checkpoint_that_is_not_the_requested_predecessor(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        rejected = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/rebuild",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": terminal["state_generation"],
                "predecessor_checkpoint_id": terminal["checkpoints"][0]["id"],
            },
        )
        self.assertEqual(rejected.status_code, 422, rejected.text)
        unchanged = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/execution").json()["lanes"][0]
        self.assertEqual(len(unchanged["attempts"]), 1)
        self.assertEqual(len(unchanged["checkpoints"]), 1)

    def test_retry_appends_attempt_and_preserves_failure_cancel_timeout_evidence(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        start = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(start.status_code, 202, start.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        retry = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{start.json()['attempt_id']}/retry",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": terminal["state_generation"]},
        )
        self.assertEqual(retry.status_code, 409, retry.text)

    def test_failed_round_keeps_the_exit_code_and_log_that_explain_it(self):
        """Without the process evidence a failed round is undiagnosable from the workbench."""
        failing = self.root / "failing_harness.py"
        failing.write_text(
            "import sys\n"
            "sys.stdin.buffer.read()\n"
            "print('HARNESS: usage limit reached')\n"
            "sys.exit(3)\n",
            encoding="utf-8",
        )
        self.adapter = dataclasses.replace(self.adapter, argv=(str(failing),))
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "failed", terminal)
        attempt = terminal["attempts"][0]
        self.assertEqual(attempt["terminal_reason"], "process_failed")
        self.assertEqual(attempt["exit_code"], 3)
        self.assertIn("HARNESS: usage limit reached", " ".join(attempt["log_tail"]))

    def test_native_session_process_failure_waits_for_an_explicit_fresh_retry(self):
        from arena_authoring.services import authoring_execution

        retrying = self.root / "retrying_harness.py"
        retrying.write_text(
            "import json, os, pathlib, sys\n"
            "record = pathlib.Path(os.environ['AUTHORING_EXECUTION_RECORD'])\n"
            "rows = json.loads(record.read_text(encoding='utf-8')) if record.exists() else []\n"
            "rows.append(sys.stdin.buffer.read().decode())\n"
            "record.write_text(json.dumps(rows), encoding='utf-8')\n"
            "workspace = pathlib.Path.cwd()\n"
            "(workspace / 'dirty.txt').write_text('partial', encoding='utf-8')\n"
            "sys.exit(7)\n",
            encoding="utf-8",
        )
        self.adapter = dataclasses.replace(
            self.adapter,
            argv=(str(retrying),),
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        with patch.object(authoring_execution, "_retry_pause", new=AsyncMock()):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])

        self.assertEqual(terminal["status"], "failed", terminal)
        prompts = json.loads(self.record_path.read_text(encoding="utf-8"))
        self.assertEqual(len(prompts), 1)
        self.assertIn("ROUND-ONE-EXACT-PROMPT", prompts[0])
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        self.assertFalse((workspace / "dirty.txt").exists())

    def test_failed_rollback_is_visible_and_retry_recovers_before_running_again(self):
        from arena_authoring.services import authoring_execution

        marker = self.root / "cp2-failed-once"
        retrying = self.root / "rollback_retry_harness.py"
        retrying.write_text(
            "import pathlib, sys\n"
            "prompt = sys.stdin.buffer.read().decode()\n"
            f"marker = pathlib.Path({str(marker)!r})\n"
            "workspace = pathlib.Path.cwd()\n"
            "entry = workspace / 'index.html'\n"
            "if 'ROUND-TWO-MUST-NOT-LEAK' in prompt and not marker.exists():\n"
            "    marker.write_text('failed', encoding='utf-8')\n"
            "    (workspace / 'dirty.txt').write_text('partial cp2', encoding='utf-8')\n"
            "    sys.exit(7)\n"
            "prior = entry.read_text(encoding='utf-8') if entry.exists() else '<!doctype html>'\n"
            "entry.write_text(prior + '|complete', encoding='utf-8')\n",
            encoding="utf-8",
        )
        self.adapter = dataclasses.replace(
            self.adapter,
            argv=(str(retrying),),
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]

        first = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(first.status_code, 202, first.text)
        completed = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(completed["status"], "succeeded", completed)

        with patch.object(authoring_execution, "_restore_checkpoint", side_effect=OSError("disk busy")):
            second = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/2/attempts",
                json={
                    "expected_draft_revision": draft["revision"],
                    "expected_state_generation": completed["state_generation"],
                },
            )
            self.assertEqual(second.status_code, 202, second.text)
            failed = self.wait_for_lane_status(draft, lane_set, lane["id"])

        self.assertEqual(failed["status"], "failed", failed)
        failed_attempt = next(
            item for item in failed["attempts"] if item["id"] == second.json()["attempt_id"]
        )
        self.assertEqual(failed_attempt["terminal_reason"], "workspace_recovery_failed")
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        dirty = workspace / "dirty.txt"
        self.assertTrue(dirty.exists())

        stale = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{failed_attempt['id']}/retry",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": failed["state_generation"] - 1,
            },
        )
        self.assertEqual(stale.status_code, 409, stale.text)
        self.assertTrue(dirty.exists())

        retried = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{failed_attempt['id']}/retry",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": failed["state_generation"],
            },
        )
        self.assertEqual(retried.status_code, 202, retried.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        self.assertEqual([item["round_position"] for item in terminal["checkpoints"]], [1, 2])
        self.assertFalse(dirty.exists())

    def test_round_one_recovery_retry_restores_the_starter_before_running_again(self):
        from arena_authoring.services import authoring_execution

        marker = self.root / "cp1-failed-once"
        retrying = self.root / "cp1_rollback_retry_harness.py"
        retrying.write_text(
            "import pathlib, sys\n"
            f"marker = pathlib.Path({str(marker)!r})\n"
            "workspace = pathlib.Path.cwd()\n"
            "entry = workspace / 'index.html'\n"
            "if not marker.exists():\n"
            "    marker.write_text('failed', encoding='utf-8')\n"
            "    entry.write_text('partial cp1', encoding='utf-8')\n"
            "    sys.exit(7)\n"
            "if entry.read_text(encoding='utf-8') != '<!doctype html><title>starter</title>':\n"
            "    sys.exit(9)\n"
            "entry.write_text('<!doctype html><title>complete</title>', encoding='utf-8')\n",
            encoding="utf-8",
        )
        self.adapter = dataclasses.replace(
            self.adapter,
            argv=(str(retrying),),
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        bundle = workspace.parent / "state" / "source-bundle"
        (bundle / "content" / "seed").mkdir(parents=True)
        (bundle / "bundle.json").write_text(
            json.dumps({"payload_files": [{"relative": "seed/index.html"}]}),
            encoding="utf-8",
        )
        (bundle / "content" / "seed" / "index.html").write_text(
            "<!doctype html><title>starter</title>", encoding="utf-8",
        )

        real_reset = authoring_execution._reset_workspace
        reset_calls = 0

        def fail_the_rollback(path):
            nonlocal reset_calls
            reset_calls += 1
            if reset_calls == 2:
                raise authoring_execution.authoring_lanes.LaneSetupError("source_bundle_invalid")
            return real_reset(path)

        with patch.object(authoring_execution, "_reset_workspace", side_effect=fail_the_rollback):
            started = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
                json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
            )
            self.assertEqual(started.status_code, 202, started.text)
            failed = self.wait_for_lane_status(draft, lane_set, lane["id"])

        failed_attempt = next(
            item for item in failed["attempts"] if item["id"] == started.json()["attempt_id"]
        )
        self.assertEqual(failed_attempt["terminal_reason"], "workspace_recovery_failed")
        self.assertEqual((workspace / "index.html").read_text(encoding="utf-8"), "partial cp1")

        retried = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/attempts/{failed_attempt['id']}/retry",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": failed["state_generation"],
            },
        )
        self.assertEqual(retried.status_code, 202, retried.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        self.assertEqual((workspace / "index.html").read_text(encoding="utf-8"), "<!doctype html><title>complete</title>")

    def test_duplicate_and_stale_commands_are_inert(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        response = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/resume",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 99},
        )
        self.assertEqual(response.status_code, 409, response.text)


class AuthoringRecoveryTests(_AuthoringExecutionFixture):
    def test_restart_finishes_durable_cancellation_before_exposing_terminal_state(self):
        from arena_authoring.models import AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        completed = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(completed["status"], "succeeded", completed)
        predecessor_id = completed["checkpoints"][0]["id"]
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        dirty = workspace / "cancelled-partial.txt"
        dirty.write_text("must not survive restart", encoding="utf-8")

        async def seed_and_recover():
            async with self.sessions() as session:
                execution = await session.scalar(
                    select(AuthoringLaneExecution).where(AuthoringLaneExecution.lane_id == lane["id"])
                )
                generation = execution.state_generation
                execution.status = "cancelling"
                execution.next_round_position = 2
                execution.active_attempt_id = "orphan-cancellation"
                session.add(AuthoringRoundAttempt(
                    id="orphan-cancellation",
                    lane_id=lane["id"],
                    round_position=2,
                    attempt_ordinal=1,
                    status="cancelling",
                    prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id,
                    adapter_version="fixture-cli 1.0",
                    environment_policy_id="fixture-policy",
                    owner_token="owner",
                    predecessor_checkpoint_id=predecessor_id,
                ))
                await session.commit()
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
                projection = await authoring_execution.get_execution_projection(
                    session, draft["id"], lane_set["id"],
                )
                return generation, projection["lanes"][0]

        generation, recovered = asyncio.run(seed_and_recover())
        recovered_attempt = next(
            item for item in recovered["attempts"] if item["id"] == "orphan-cancellation"
        )
        self.assertEqual(recovered["status"], "cancelled")
        self.assertEqual(recovered_attempt["status"], "cancelled")
        self.assertEqual(recovered_attempt["terminal_reason"], "cancelled")
        self.assertEqual(recovered["state_generation"], generation + 1)
        self.assertEqual(recovered["next_round_position"], 2)
        self.assertIsNone(recovered["active_attempt_id"])
        self.assertFalse(dirty.exists())

    def test_restart_recovers_exit_zero_legacy_index_missing_workspace(self):
        from arena_authoring.models import AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], 1)
        bundle = workspace.parent / "state" / "source-bundle"
        (bundle / "content" / "seed").mkdir(parents=True)
        (bundle / "bundle.json").write_text(
            json.dumps({"payload_files": [{"relative": "seed/index.html"}]}),
            encoding="utf-8",
        )
        (bundle / "content" / "seed" / "index.html").write_text(
            "<!doctype html><title>starter must not be republished</title>",
            encoding="utf-8",
        )
        entry = workspace / "rounds" / "cp1" / "index.html"
        entry.parent.mkdir(parents=True)
        entry.write_text("<!doctype html><title>legacy long horizon round</title>", encoding="utf-8")

        async def seed_and_recover():
            async with self.sessions() as session:
                execution = AuthoringLaneExecution(
                    lane_id=lane["id"], status="failed", next_round_position=1,
                    active_attempt_id=None, state_generation=2,
                )
                attempt = AuthoringRoundAttempt(
                    lane_id=lane["id"], round_position=1, attempt_ordinal=1,
                    status="failed", prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id, adapter_version="fixture-cli 1.0",
                    environment_policy_id="fixture-policy", owner_token="legacy-owner",
                    exit_code=0, terminal_reason="index_missing",
                )
                session.add_all((execution, attempt))
                await session.commit()
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(session, draft["id"], lane_set["id"])

        lane_projection = asyncio.run(seed_and_recover())["lanes"][0]
        self.assertEqual(lane_projection["status"], "succeeded")
        self.assertEqual(lane_projection["next_round_position"], 2)
        self.assertEqual(lane_projection["attempts"][0]["status"], "succeeded")
        self.assertIsNone(lane_projection["attempts"][0]["terminal_reason"])
        self.assertEqual(len(lane_projection["checkpoints"]), 1)
        self.assertEqual(lane_projection["checkpoints"][0]["entry_path"], "rounds/cp1/index.html")
        self.assertIn("/rounds/cp1/index.html", lane_projection["checkpoints"][0]["preview_url"])

    def test_restart_never_promotes_restored_predecessor_as_failed_next_round(self):
        from arena_authoring.models import (
            AuthoringAttemptEvent,
            AuthoringLaneExecution,
            AuthoringRoundAttempt,
        )
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        first = self.wait_for_lane_status(draft, lane_set, lane["id"])
        predecessor_id = first["checkpoints"][0]["id"]
        failed_attempt_id = "modern-failed-round-two"

        async def seed_and_recover():
            async with self.sessions() as session:
                execution = await session.scalar(select(AuthoringLaneExecution).where(
                    AuthoringLaneExecution.lane_id == lane["id"]
                ))
                execution.status = "failed"
                execution.next_round_position = 2
                execution.active_attempt_id = None
                attempt = AuthoringRoundAttempt(
                    id=failed_attempt_id,
                    lane_id=lane["id"],
                    round_position=2,
                    attempt_ordinal=1,
                    status="failed",
                    prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id,
                    adapter_version="fixture-cli 1.0",
                    environment_policy_id="fixture-policy",
                    owner_token="modern-owner",
                    predecessor_checkpoint_id=predecessor_id,
                    exit_code=0,
                    terminal_reason="index_missing",
                )
                session.add(attempt)
                session.add(AuthoringAttemptEvent(
                    attempt_id=failed_attempt_id,
                    sequence=1,
                    event_type="terminal",
                    to_status="failed",
                    reason_code="index_missing",
                    state_generation=execution.state_generation,
                ))
                await session.commit()
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(
                    session, draft["id"], lane_set["id"],
                )

        recovered = asyncio.run(seed_and_recover())["lanes"][0]
        self.assertEqual(recovered["status"], "failed")
        self.assertEqual([item["round_position"] for item in recovered["checkpoints"]], [1])
        failed = next(item for item in recovered["attempts"] if item["id"] == failed_attempt_id)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["terminal_reason"], "index_missing")

    def test_restart_never_promotes_eventless_predecessor_as_failed_next_round(self):
        from arena_authoring.models import AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        first = self.wait_for_lane_status(draft, lane_set, lane["id"])
        predecessor_id = first["checkpoints"][0]["id"]

        async def seed_and_recover():
            async with self.sessions() as session:
                execution = await session.scalar(select(AuthoringLaneExecution).where(
                    AuthoringLaneExecution.lane_id == lane["id"]
                ))
                execution.status = "failed"
                execution.next_round_position = 2
                execution.active_attempt_id = None
                session.add(AuthoringRoundAttempt(
                    id="eventless-failed-round-two",
                    lane_id=lane["id"],
                    round_position=2,
                    attempt_ordinal=1,
                    status="failed",
                    prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id,
                    adapter_version="fixture-cli 1.0",
                    environment_policy_id="fixture-policy",
                    owner_token="legacy-owner",
                    predecessor_checkpoint_id=predecessor_id,
                    exit_code=0,
                    terminal_reason="index_missing",
                ))
                await session.commit()
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(
                    session, draft["id"], lane_set["id"],
                )

        recovered = asyncio.run(seed_and_recover())["lanes"][0]
        self.assertEqual(recovered["status"], "failed")
        self.assertEqual([item["round_position"] for item in recovered["checkpoints"]], [1])

    def test_restart_revalidates_browser_failure_without_rerunning_zcode(self):
        from arena_authoring.config import settings as execution_settings
        from arena_authoring.models import AuthoringLane, AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        entry = workspace / "rounds" / "cp1" / "index.html"
        entry.parent.mkdir(parents=True)
        entry.write_text("<!doctype html><canvas></canvas>", encoding="utf-8")

        async def seed_and_recover():
            async with self.sessions() as session:
                stored_lane = await session.get(AuthoringLane, lane["id"])
                stored_lane.adapter_snapshot_json = {
                    **stored_lane.adapter_snapshot_json,
                    "execution_mode": "zcode_session",
                }
                execution = AuthoringLaneExecution(
                    lane_id=lane["id"], status="failed", next_round_position=1,
                    active_attempt_id=None, state_generation=2,
                )
                attempt = AuthoringRoundAttempt(
                    lane_id=lane["id"], round_position=1, attempt_ordinal=1,
                    status="failed", prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id, adapter_version="fixture-cli 1.0",
                    environment_policy_id="fixture-policy", owner_token="browser-owner",
                    exit_code=0, terminal_reason="browser_validation_failed",
                )
                session.add_all((execution, attempt))
                await session.commit()
            with patch(
                "arena_authoring.services.browser_validation.validate_rendered_checkpoint",
                new=AsyncMock(return_value={"ok": True, "canvas": {"backend": "webgl"}}),
            ) as validate:
                async with self.sessions() as session:
                    await authoring_execution.recover_authoring_execution(session)
                self.assertEqual(validate.await_count, 1)
                self.assertEqual(
                    validate.await_args.kwargs["enabled"],
                    execution_settings.zcode_browser_validation,
                )
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(
                    session,
                    draft["id"],
                    lane_set["id"],
                )

        lane_projection = asyncio.run(seed_and_recover())["lanes"][0]
        self.assertEqual(lane_projection["status"], "succeeded")
        self.assertEqual(lane_projection["next_round_position"], 2)
        self.assertEqual(lane_projection["attempts"][0]["status"], "succeeded")
        self.assertEqual(len(lane_projection["checkpoints"]), 1)

    def test_restart_revalidation_honours_the_mimo_browser_switch_not_the_zcode_one(self):
        from arena_authoring.models import AuthoringLane, AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        entry = workspace / "rounds" / "cp1" / "index.html"
        entry.parent.mkdir(parents=True)
        entry.write_text("<!doctype html><canvas></canvas>", encoding="utf-8")

        async def seed_and_recover():
            async with self.sessions() as session:
                stored_lane = await session.get(AuthoringLane, lane["id"])
                stored_lane.adapter_snapshot_json = {
                    **stored_lane.adapter_snapshot_json,
                    "execution_mode": "mimo_session",
                }
                execution = AuthoringLaneExecution(
                    lane_id=lane["id"], status="failed", next_round_position=1,
                    active_attempt_id=None, state_generation=2,
                )
                attempt = AuthoringRoundAttempt(
                    lane_id=lane["id"], round_position=1, attempt_ordinal=1,
                    status="failed", prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id, adapter_version="fixture-cli 1.0",
                    environment_policy_id="fixture-policy", owner_token="browser-owner",
                    exit_code=0, terminal_reason="browser_validation_failed",
                )
                session.add_all((execution, attempt))
                await session.commit()
            # The two switches are given opposite values so the assertion can
            # only pass if the MiMo lane reads the MiMo one.
            with patch(
                "arena_authoring.services.browser_validation.validate_rendered_checkpoint",
                new=AsyncMock(return_value={"ok": True, "skipped": True}),
            ) as validate, patch.object(
                authoring_execution.settings, "mimo_browser_validation", False,
            ), patch.object(
                authoring_execution.settings, "zcode_browser_validation", True,
            ):
                async with self.sessions() as session:
                    await authoring_execution.recover_authoring_execution(session)
                self.assertEqual(validate.await_count, 1)
                self.assertIs(validate.await_args.kwargs["enabled"], False)
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(
                    session, draft["id"], lane_set["id"],
                )

        lane_projection = asyncio.run(seed_and_recover())["lanes"][0]
        self.assertEqual(lane_projection["status"], "succeeded")
        self.assertEqual(len(lane_projection["checkpoints"]), 1)

    def test_restart_marks_orphan_interrupted_and_resumes_last_valid_checkpoint(self):
        from arena_authoring.models import AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        self.adapter = dataclasses.replace(
            self.adapter,
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]

        async def seed_and_recover():
            async with self.sessions() as session:
                execution = AuthoringLaneExecution(lane_id=lane["id"], status="running", next_round_position=1, active_attempt_id="orphan", state_generation=3)
                attempt = AuthoringRoundAttempt(lane_id=lane["id"], round_position=1, attempt_ordinal=1, status="running", prompt_sha256="0" * 64, adapter_id=self.adapter.id, adapter_version="fixture", environment_policy_id="fixture", owner_token="owner")
                session.add_all((execution, attempt))
                await session.commit()
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(session, draft["id"], lane_set["id"])

        projection = asyncio.run(seed_and_recover())
        self.assertEqual(projection["lanes"][0]["status"], "interrupted")
        self.assertEqual(projection["lanes"][0]["next_round_position"], 1)

    def test_batch_recovery_makes_orphaned_active_attempt_resumable(self):
        from arena_authoring.models import AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        self.adapter = dataclasses.replace(
            self.adapter,
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        attempt_id = "orphan-batch-attempt"

        async def recover():
            async with self.sessions() as session:
                session.add(AuthoringLaneExecution(
                    lane_id=lane["id"], status="running", next_round_position=1,
                    active_attempt_id=attempt_id, state_generation=3,
                ))
                session.add(AuthoringRoundAttempt(
                    id=attempt_id, lane_id=lane["id"], round_position=1,
                    attempt_ordinal=1, status="running", prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id, adapter_version="fixture",
                    environment_policy_id="fixture", owner_token="owner",
                ))
                await session.commit()
            async with self.sessions() as session:
                self.assertTrue(await authoring_execution.recover_orphaned_attempt(
                    session, lane["id"], attempt_id,
                ))
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(
                    session, draft["id"], lane_set["id"],
                )

        projection = asyncio.run(recover())["lanes"][0]
        self.assertEqual(projection["status"], "interrupted")
        self.assertIsNone(projection["active_attempt_id"])
        self.assertEqual(projection["attempts"][0]["status"], "interrupted")
        self.assertEqual(projection["attempts"][0]["terminal_reason"], "runner_lost")

    def test_batch_recovery_does_not_resume_cursor_cloud_orphan(self):
        from arena_authoring.models import AuthoringLane, AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        attempt_id = "orphan-cursor-attempt"

        async def recover():
            async with self.sessions() as session:
                stored_lane = await session.get(AuthoringLane, lane["id"])
                stored_lane.adapter_snapshot_json = {
                    **stored_lane.adapter_snapshot_json,
                    "execution_mode": "cursor_cloud",
                }
                session.add(AuthoringLaneExecution(
                    lane_id=lane["id"], status="running", next_round_position=1,
                    active_attempt_id=attempt_id, state_generation=3,
                ))
                session.add(AuthoringRoundAttempt(
                    id=attempt_id, lane_id=lane["id"], round_position=1,
                    attempt_ordinal=1, status="running", prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id, adapter_version="fixture",
                    environment_policy_id="fixture", owner_token="owner",
                ))
                await session.commit()
            async with self.sessions() as session:
                self.assertTrue(await authoring_execution.recover_orphaned_attempt(
                    session, lane["id"], attempt_id,
                ))
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(
                    session, draft["id"], lane_set["id"],
                )

        projection = asyncio.run(recover())["lanes"][0]
        self.assertEqual(projection["status"], "failed")
        self.assertEqual(projection["attempts"][0]["status"], "failed")
        self.assertEqual(projection["attempts"][0]["terminal_reason"], "runner_lost")

    def test_batch_recovery_preserves_durable_cancellation(self):
        from arena_authoring.models import AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        attempt_id = "orphan-cancelling-attempt"
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        dirty = workspace / "partial-work.txt"
        dirty.write_text("must be rolled back", encoding="utf-8")

        async def recover():
            async with self.sessions() as session:
                session.add(AuthoringLaneExecution(
                    lane_id=lane["id"], status="cancelling", next_round_position=1,
                    active_attempt_id=attempt_id, state_generation=3,
                ))
                session.add(AuthoringRoundAttempt(
                    id=attempt_id, lane_id=lane["id"], round_position=1,
                    attempt_ordinal=1, status="cancelling", prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id, adapter_version="fixture",
                    environment_policy_id="fixture", owner_token="owner",
                ))
                await session.commit()
            async with self.sessions() as session:
                self.assertTrue(await authoring_execution.recover_orphaned_attempt(
                    session, lane["id"], attempt_id,
                ))
            async with self.sessions() as session:
                return await authoring_execution.get_execution_projection(
                    session, draft["id"], lane_set["id"],
                )

        projection = asyncio.run(recover())["lanes"][0]
        self.assertEqual(projection["status"], "cancelled")
        self.assertEqual(projection["attempts"][0]["status"], "cancelled")
        self.assertFalse(dirty.exists())

    def test_interrupted_resume_keeps_partial_workspace_and_uses_continuation_prompt(self):
        from arena_authoring.models import AuthoringLaneExecution, AuthoringRoundAttempt
        from arena_authoring.services import authoring_execution

        self.adapter = dataclasses.replace(
            self.adapter,
            execution_mode="native_cli_session",
            session_id_flag="--session-id",
        )
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        workspace, _ = authoring_execution._lane_paths(lane_set["id"], lane["ordinal"])
        partial = workspace / "partial-work.txt"
        partial.write_text("keep me", encoding="utf-8")

        async def seed_and_recover():
            async with self.sessions() as session:
                execution = await session.get(AuthoringLaneExecution, lane["id"])
                if execution is None:
                    execution = AuthoringLaneExecution(lane_id=lane["id"])
                    session.add(execution)
                execution.status = "running"
                execution.active_attempt_id = "orphan-resume"
                execution.state_generation = 1
                session.add(AuthoringRoundAttempt(
                    id="orphan-resume",
                    lane_id=lane["id"],
                    round_position=1,
                    attempt_ordinal=1,
                    status="running",
                    prompt_sha256="0" * 64,
                    adapter_id=self.adapter.id,
                    adapter_version="fixture-cli 1.0",
                    environment_policy_id="fixture-policy",
                    owner_token="owner",
                ))
                await session.commit()
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
                projection = await authoring_execution.get_execution_projection(session, draft["id"], lane_set["id"])
                return projection["lanes"][0]

        interrupted = asyncio.run(seed_and_recover())
        self.assertEqual(interrupted["status"], "interrupted")
        resumed = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/resume",
            json={
                "expected_draft_revision": draft["revision"],
                "expected_state_generation": interrupted["state_generation"],
            },
        )
        self.assertEqual(resumed.status_code, 202, resumed.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded", terminal)
        self.assertEqual(partial.read_text(encoding="utf-8"), "keep me")
        prompt = json.loads(self.record_path.read_text(encoding="utf-8"))["stdin"]
        self.assertIn("The previous turn was interrupted", prompt)
        self.assertIn("ROUND-ONE-EXACT-PROMPT", prompt)

    def test_invalid_required_checkpoint_blocks_cursor_with_typed_reason_and_no_mutation_adoption(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        self.wait_for_lane_status(draft, lane_set, lane["id"])
        _, checkpoints = authoring_execution._lane_paths(lane_set["id"], 1)
        next(checkpoints.iterdir()).joinpath("index.html").write_text("forged", encoding="utf-8")

        async def recover():
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
                return await authoring_execution.get_execution_projection(session, draft["id"], lane_set["id"])

        projection = asyncio.run(recover())["lanes"][0]
        self.assertEqual(projection["status"], "blocked")
        self.assertEqual(projection["blocking_reason"]["code"], "checkpoint_invalid")
        self.assertEqual(projection["available_actions"], ["refresh_state"])

    def test_cancel_one_lane_does_not_touch_other_lane(self):
        from arena_authoring.services import authoring_execution

        draft, lane_set = self.ready_lanes()
        first, second = lane_set["lanes"]
        release = self.root / "release.txt"
        self.script_path.write_text(
            "import os, pathlib, sys, time\n"
            "sys.stdin.buffer.read()\n"
            "workspace = pathlib.Path.cwd()\n"
            "(workspace / 'started').write_text('started')\n"
            "while not pathlib.Path(os.environ['AUTHORING_EXECUTION_RELEASE']).exists(): time.sleep(0.02)\n"
            "(workspace / 'index.html').write_text('<!doctype html>')\n",
            encoding="utf-8",
        )
        self.environment_patch.stop()
        self.environment_patch = patch.dict(os.environ, {
            "AUTHORING_EXECUTION_RECORD": str(self.record_path),
            "AUTHORING_EXECUTION_RELEASE": str(release),
        })
        self.environment_patch.start()

        async def start(lane):
            async with self.sessions() as session:
                return await authoring_execution.start_round_attempt(
                    session, draft["id"], lane_set["id"], lane["id"], 1, draft["revision"], 0,
                )

        async def exercise():
            available = SimpleNamespace(eligible=True, version="fixture-cli 1.0")
            with patch.object(authoring_execution.authoring_adapters, "get_authoring_adapter_spec", return_value=self.adapter), patch.object(
                authoring_execution.authoring_adapters, "authoring_adapter_status", new=AsyncMock(return_value=available),
            ):
                first_task = asyncio.create_task(start(first))
                second_task = asyncio.create_task(start(second))
                first_result, second_result = await asyncio.gather(first_task, second_task)
                for _ in range(50):
                    first_workspace, _ = authoring_execution._lane_paths(lane_set["id"], 1)
                    second_workspace, _ = authoring_execution._lane_paths(lane_set["id"], 2)
                    if (first_workspace / "started").exists() and (second_workspace / "started").exists():
                        break
                    await asyncio.sleep(0.02)
                async with self.sessions() as session:
                    await authoring_execution.cancel_attempt(session, draft["id"], lane_set["id"], first_result["attempt_id"], draft["revision"], first_result["state_generation"])
                release.touch()
                second_live = authoring_execution._LIVE_ATTEMPTS.get(second_result["attempt_id"])
                if second_live and second_live.task:
                    await asyncio.wrap_future(second_live.task)
            async with self.sessions() as session:
                projection = await authoring_execution.get_execution_projection(session, draft["id"], lane_set["id"])
            statuses = {lane["lane_id"]: lane["status"] for lane in projection["lanes"]}
            self.assertEqual(statuses[first["id"]], "cancelled")
            self.assertEqual(statuses[second["id"]], "succeeded")

        asyncio.run(exercise())


class DshWebTraceTests(unittest.TestCase):
    def _page(self):
        return {
            "hasMore": False,
            "records": [
                {"type": "chunkrun", "startSeq": 5},
                {"type": "event", "event": {"type": "tool/call", "seq": 4, "data": {
                    "turn": 1, "step": 1, "name": "bash",
                    "arguments": "{\"command\": \"ls\"}",
                }}},
                {"type": "event", "event": {"type": "tool/call", "seq": 10, "data": {
                    "turn": 2, "step": 3, "name": "edit",
                    "arguments": "x" * 2000,
                }}},
                {"type": "event", "event": {"type": "tool/result", "seq": 11, "data": {
                    "turn": 2, "step": 3,
                    "message": {"source": {"kind": "tool", "callId": "call-2"},
                                "content": [{"type": "tool-result", "toolCallId": "call-2",
                                             "content": [{"type": "text", "text": "done"}]}]},
                }}},
                {"type": "event", "event": {"type": "turn/end", "seq": 12, "data": {
                    "reason": {"kind": "completed"},
                }}},
            ],
        }

    def test_trace_keeps_only_the_attempt_window_and_clips_payloads(self):
        from arena_authoring.services import dsh_web

        page = self._page()

        async def run():
            client = dsh_web.DshWebClient.__new__(dsh_web.DshWebClient)

            async def rpc(namespace, method, args):
                self.assertEqual(args["request"]["throughSeq"], 12)
                return page

            client.rpc = rpc
            return await client.read_trace("session-x", through_seq=12, since_seq=9, text_cap=100)

        trace = asyncio.run(run())
        kinds = [entry["event"] for entry in trace]
        self.assertEqual(kinds, ["tool_call", "tool_result", "turn_end"])
        self.assertEqual(trace[0]["name"], "edit")
        self.assertTrue(trace[0]["arguments"].endswith("…"))
        self.assertLessEqual(len(trace[0]["arguments"]), 101)
        self.assertEqual(trace[1]["call_id"], "call-2")
        self.assertEqual(trace[1]["result"], "done")
        self.assertEqual(trace[2]["reason"], "completed")


class StripRoundHistoryTests(unittest.TestCase):
    """_strip_round_history archives model-created rounds/ copies, env-gated."""

    def _workspace(self, root: Path) -> Path:
        workspace = root / "lane-1" / "workspace"
        (workspace / "rounds" / "cp1").mkdir(parents=True)
        (workspace / "rounds" / "cp1" / "index.html").write_text("copy", encoding="utf-8")
        (workspace / "index.html").write_text("product", encoding="utf-8")
        return workspace

    def test_disabled_by_default_leaves_rounds_in_place(self):
        from arena_authoring.services.authoring_execution import _round_history_state, _strip_round_history

        with tempfile.TemporaryDirectory() as tmp:
            workspace = self._workspace(Path(tmp))
            with patch.dict(os.environ, {}, clear=True):
                _strip_round_history(workspace, "attempt-1")
            self.assertTrue((workspace / "rounds").is_dir())
            self.assertNotEqual(_round_history_state(workspace), [])

    def test_enabled_archives_rounds_and_keeps_product(self):
        from arena_authoring.services.authoring_execution import _round_history_state, _strip_round_history

        with tempfile.TemporaryDirectory() as tmp:
            workspace = self._workspace(Path(tmp))
            with patch.dict(os.environ, {"ARENA_STRIP_ROUND_HISTORY": "1"}):
                _strip_round_history(workspace, "attempt-1")
                _strip_round_history(workspace, "attempt-1b")
            self.assertFalse((workspace / "rounds").exists())
            self.assertEqual(_round_history_state(workspace), [])
            self.assertEqual(
                (workspace / "index.html").read_text(encoding="utf-8"),
                "product",
            )
            archived = workspace.parent / "round-history-archive" / "attempt-1" / "cp1" / "index.html"
            self.assertEqual(archived.read_text(encoding="utf-8"), "copy")


class DshNoSpawnGuardTests(unittest.TestCase):
    """ARENA_DSH_NO_SPAWN makes every dsh client call adopt-only."""

    def test_guard_disables_spawning(self):
        import arena_authoring.services.dsh_web as dsh_web

        manager = dsh_web._DshWebServiceManager()
        with patch.dict(os.environ, {"ARENA_DSH_NO_SPAWN": "1"}), \
                patch.object(manager, "_adopt_recorded_service", new=AsyncMock(return_value=None)), \
                patch.object(manager, "_spawn_service", new=AsyncMock()) as never:
            with self.assertRaises(dsh_web.DshWebError) as raised:
                asyncio.run(manager.client())
            self.assertEqual(raised.exception.code, "service_not_running")
            never.assert_not_called()

    def test_unset_guard_keeps_default_spawn_path(self):
        import arena_authoring.services.dsh_web as dsh_web

        manager = dsh_web._DshWebServiceManager()
        sentinel = object()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARENA_DSH_NO_SPAWN", None)
            with patch.object(manager, "_adopt_recorded_service", new=AsyncMock(return_value=sentinel)), \
                    patch.object(manager, "_spawn_service", new=AsyncMock()):
                self.assertIs(asyncio.run(manager.client()), sentinel)
