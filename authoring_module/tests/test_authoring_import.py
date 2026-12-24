import asyncio
import dataclasses
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from arena_authoring.config import AuthoringAdapterSpec
from arena_authoring.database import Base, get_db
from arena_authoring.main import app
from arena_authoring.services import authoring_imports


class AuthoringImportAPITests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "authoring-import.db"
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{database_path}")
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
        self.draft = self.client.post("/api/drafts").json()

    @staticmethod
    def adapter(adapter_id="fixture-import"):
        return AuthoringAdapterSpec(
            id=adapter_id,
            display_name="Fixture Import",
            kind="local_trusted",
            binary="fixture-cli",
            argv=("run",),
            prompt_transport="stdin",
            cwd_binding="workspace",
            environment_policy_id="fixture-policy",
            environment_allowlist=("PATH",),
            version_probe_argv=("--version",),
            generation_parameters={},
            capabilities={"filesystem": True, "network": False},
        )

    @staticmethod
    def imported_document():
        return {
            "title": "Imported fighter task",
            "rounds": [{
                "turn_type": "build" if index == 1 else "add",
                "prompt": f"Round {index} requirement",
            } for index in range(1, 6)],
        }

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.pop(get_db, None)
        asyncio.run(self.engine.dispose())
        self.temporary_directory.cleanup()

    def test_import_rejects_unknown_adapter_without_mutating_draft(self):
        response = self.client.post(
            f"/api/drafts/{self.draft['id']}/import-preview",
            json={
                "base_revision": self.draft["revision"],
                "adapter_id": "missing-adapter",
                "source_text": "# Round 1\nBuild a game.",
            },
        )

        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["detail"]["code"], "adapter_unavailable")
        reopened = self.client.get(f"/api/drafts/{self.draft['id']}").json()
        self.assertEqual(reopened["revision"], self.draft["revision"])
        self.assertEqual(reopened["rounds"], self.draft["rounds"])

    def test_import_rejects_stale_revision_before_launch(self):
        response = self.client.post(
            f"/api/drafts/{self.draft['id']}/import-preview",
            json={
                "base_revision": self.draft["revision"] + 1,
                "adapter_id": "codex+gpt-5.6-sol",
                "source_text": "# Round 1\nBuild a game.",
            },
        )

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["detail"]["code"], "stale_revision")

    def test_import_uses_selected_adapter_and_returns_unsaved_strict_document(self):
        captured = {}

        async def write_result(spec, workspace):
            captured["adapter_id"] = spec.id
            captured["workspace"] = workspace
            captured["source"] = (workspace / "source.md").read_text(encoding="utf-8")
            (workspace / "draft.json").write_text(
                json.dumps(self.imported_document()), encoding="utf-8"
            )

        spec = self.adapter()
        availability = SimpleNamespace(eligible=True, version="fixture 1.0")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec
        ), patch.object(
            authoring_imports.authoring_adapters,
            "authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch.object(authoring_imports, "_run_adapter", new=write_result):
            response = self.client.post(
                f"/api/drafts/{self.draft['id']}/import-preview",
                json={
                    "base_revision": self.draft["revision"],
                    "adapter_id": spec.id,
                    "source_text": "# Round 1\nA large imported task document.",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["adapter_id"], spec.id)
        self.assertEqual(body["adapter_version"], "fixture 1.0")
        self.assertEqual(body["title"], "Imported fighter task")
        self.assertEqual(len(body["rounds"]), 5)
        self.assertEqual(body["rounds"][4]["prompt"], "Round 5 requirement")
        self.assertEqual(captured["adapter_id"], spec.id)
        self.assertEqual(captured["source"], "# Round 1\nA large imported task document.")
        self.assertFalse(captured["workspace"].exists())
        reopened = self.client.get(f"/api/drafts/{self.draft['id']}").json()
        self.assertEqual(reopened["revision"], self.draft["revision"])
        self.assertEqual(reopened["rounds"], self.draft["rounds"])

    def test_import_rejects_harness_output_with_extra_fields(self):
        attempts = 0

        async def write_invalid_result(spec, workspace):
            nonlocal attempts
            attempts += 1
            document = self.imported_document()
            document["unexpected"] = "not allowed"
            (workspace / "draft.json").write_text(json.dumps(document), encoding="utf-8")

        spec = self.adapter()
        availability = SimpleNamespace(eligible=True, version="fixture 1.0")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec
        ), patch.object(
            authoring_imports.authoring_adapters,
            "authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch.object(authoring_imports, "_run_adapter", new=write_invalid_result):
            response = self.client.post(
                f"/api/drafts/{self.draft['id']}/import-preview",
                json={
                    "base_revision": self.draft["revision"],
                    "adapter_id": spec.id,
                    "source_text": "# Round 1\nA large imported task document.",
                },
            )

        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(response.json()["detail"]["code"], "invalid_output")
        self.assertEqual(attempts, authoring_imports.IMPORT_MAX_ATTEMPTS)

    def test_acp_parser_uses_native_session_instead_of_raw_process(self):
        observed = {}

        async def run_round(**kwargs):
            observed.update(kwargs)
            (kwargs["workspace"] / "draft.json").write_text(
                json.dumps(self.imported_document()), encoding="utf-8"
            )
            return "end_turn"

        spec = dataclasses.replace(
            self.adapter("fixture-acp"),
            binary="fixture-acp-server",
            argv=("serve",),
            execution_mode="acp_process",
            acp_model_id="fixture-model",
            acp_mode_id="agent",
        )
        availability = SimpleNamespace(eligible=True, version="fixture ACP 1.0")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec
        ), patch.object(
            authoring_imports.authoring_adapters,
            "authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch.object(
            authoring_imports.acp_provider, "run_round", new=run_round
        ), patch.object(
            authoring_imports.acp_provider, "close_session", new=AsyncMock()
        ) as close_session, patch.object(
            authoring_imports.owned_process,
            "start_owned_process",
            new=AsyncMock(side_effect=AssertionError("ACP parser must not use raw stdin process")),
        ):
            parsed = asyncio.run(authoring_imports.parse_document(
                spec.id, "# Round 1\nParse through the native ACP session."
            ))

        self.assertEqual(parsed["title"], "Imported fighter task")
        self.assertEqual(observed["binary"], "fixture-acp-server")
        self.assertEqual(observed["argv"], ["serve"])
        self.assertEqual(observed["round_position"], 1)
        self.assertEqual(observed["adapter_identity"], spec.id)
        self.assertEqual(observed["model_id"], "fixture-model")
        self.assertEqual(observed["mode_id"], "agent")
        close_session.assert_awaited_once_with(observed["state_directory"])

    def test_codex_parser_launch_uses_isolated_plugin_free_home(self):
        captured = {}

        async def run_round(**kwargs):
            captured["env"] = kwargs["env"]
            (kwargs["workspace"] / "draft.json").write_text(
                json.dumps(self.imported_document()), encoding="utf-8"
            )
            return "end_turn"

        spec = dataclasses.replace(
            self.adapter("codex+fixture-model"), execution_mode="acp_process"
        )
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec
        ), patch.object(
            authoring_imports.authoring_adapters,
            "authoring_adapter_status",
            new=AsyncMock(return_value=SimpleNamespace(eligible=True, version="1.0")),
        ), patch.object(
            authoring_imports.acp_provider, "run_round", new=run_round
        ), patch.object(
            authoring_imports.acp_provider, "close_session", new=AsyncMock()
        ):
            asyncio.run(authoring_imports.parse_document(spec.id, "source"))

        self.assertEqual(captured["env"]["CODEX_HOME"], str((sandbox / "codex-home").resolve()))
        self.assertTrue((sandbox / "codex-home").is_dir())

    def test_codex_upgrade_failure_is_not_retried_as_missing_output(self):
        spec = dataclasses.replace(self.adapter("fixture-acp"), execution_mode="acp_process")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec,
        ), patch.object(
            authoring_imports.authoring_adapters, "authoring_adapter_status",
            new=AsyncMock(return_value=SimpleNamespace(eligible=True, version="1.0")),
        ), patch.object(
            authoring_imports.acp_provider, "run_round",
            new=AsyncMock(side_effect=authoring_imports.acp_provider.AcpProviderError("codex_upgrade_required")),
        ) as run, patch.object(authoring_imports.acp_provider, "close_session", new=AsyncMock()):
            with self.assertRaises(authoring_imports.AuthoringImportError) as caught:
                asyncio.run(authoring_imports.parse_document(spec.id, "source"))
            self.assertEqual(caught.exception.code, "codex_upgrade_required")
            self.assertEqual(run.await_count, 1)

    def test_capacity_failure_backoff_retries_then_succeeds(self):
        calls = []

        async def capacity_then_success(**kwargs):
            calls.append(kwargs)
            if len(calls) < 3:
                raise authoring_imports.acp_provider.AcpProviderError("model_at_capacity")
            (kwargs["workspace"] / "draft.json").write_text(
                json.dumps(self.imported_document()), encoding="utf-8"
            )
            return "end_turn"

        spec = dataclasses.replace(self.adapter("fixture-acp"), execution_mode="acp_process")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec,
        ), patch.object(
            authoring_imports.authoring_adapters, "authoring_adapter_status",
            new=AsyncMock(return_value=SimpleNamespace(eligible=True, version="1.0")),
        ), patch.object(
            authoring_imports.acp_provider, "run_round", new=capacity_then_success,
        ), patch.object(
            authoring_imports.acp_provider, "close_session", new=AsyncMock(),
        ), patch.object(
            authoring_imports.acp_provider, "close_session", new=AsyncMock(),
        ), patch.object(
            authoring_imports.capacity_backoff, "CAPACITY_RETRY_RAMP", (0, 0, 0),
        ), patch.object(
            authoring_imports.capacity_backoff, "CAPACITY_RETRY_STEADY_DELAY", 0,
        ), patch.object(
            authoring_imports.capacity_backoff, "announce_capacity_retry",
        ) as announce:
            parsed = asyncio.run(authoring_imports.parse_document(spec.id, "source"))

        self.assertEqual(parsed["title"], "Imported fighter task")
        self.assertEqual(len(calls), 3)
        self.assertEqual(
            [call.kwargs["retry"] for call in announce.call_args_list], [1, 2]
        )
        self.assertEqual(
            [call.kwargs["delay_seconds"] for call in announce.call_args_list], [0, 0]
        )

    def test_capacity_retry_counter_resets_after_non_capacity_attempt(self):
        calls = []

        async def mixed_failures(**kwargs):
            calls.append(kwargs)
            count = len(calls)
            if count in (1, 2, 4):
                raise authoring_imports.acp_provider.AcpProviderError("model_at_capacity")
            if count == 3:
                # Reaches the model but produces no draft.json → invalid_output.
                return "end_turn"
            (kwargs["workspace"] / "draft.json").write_text(
                json.dumps(self.imported_document()), encoding="utf-8"
            )
            return "end_turn"

        spec = dataclasses.replace(self.adapter("fixture-acp"), execution_mode="acp_process")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec,
        ), patch.object(
            authoring_imports.authoring_adapters, "authoring_adapter_status",
            new=AsyncMock(return_value=SimpleNamespace(eligible=True, version="1.0")),
        ), patch.object(
            authoring_imports.acp_provider, "run_round", new=mixed_failures,
        ), patch.object(
            authoring_imports.acp_provider, "close_session", new=AsyncMock(),
        ), patch.object(
            authoring_imports.capacity_backoff, "CAPACITY_RETRY_RAMP", (0, 0),
        ), patch.object(
            authoring_imports.capacity_backoff, "CAPACITY_RETRY_STEADY_DELAY", 0,
        ), patch.object(
            authoring_imports.capacity_backoff, "announce_capacity_retry",
        ) as announce:
            parsed = asyncio.run(authoring_imports.parse_document(spec.id, "source"))

        self.assertEqual(parsed["title"], "Imported fighter task")
        self.assertEqual(len(calls), 5)
        # Retry numbers restart at 1 after the invalid_output attempt reached
        # the model: [1, 2, reset, 1, success].
        self.assertEqual(
            [call.kwargs["retry"] for call in announce.call_args_list], [1, 2, 1]
        )

    def test_capacity_retries_continue_past_ramp_into_steady_loop(self):
        calls = []

        async def long_outage_then_success(**kwargs):
            calls.append(kwargs)
            if len(calls) < 5:
                raise authoring_imports.acp_provider.AcpProviderError("model_at_capacity")
            (kwargs["workspace"] / "draft.json").write_text(
                json.dumps(self.imported_document()), encoding="utf-8"
            )
            return "end_turn"

        spec = dataclasses.replace(self.adapter("fixture-acp"), execution_mode="acp_process")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec,
        ), patch.object(
            authoring_imports.authoring_adapters, "authoring_adapter_status",
            new=AsyncMock(return_value=SimpleNamespace(eligible=True, version="1.0")),
        ), patch.object(
            authoring_imports.acp_provider, "run_round", new=long_outage_then_success,
        ), patch.object(
            authoring_imports.acp_provider, "close_session", new=AsyncMock(),
        ), patch.object(
            authoring_imports.capacity_backoff, "CAPACITY_RETRY_RAMP", (0,),
        ), patch.object(
            authoring_imports.capacity_backoff, "CAPACITY_RETRY_STEADY_DELAY", 0,
        ), patch.object(
            authoring_imports.capacity_backoff, "announce_capacity_retry",
        ) as announce:
            parsed = asyncio.run(authoring_imports.parse_document(spec.id, "source"))

        self.assertEqual(parsed["title"], "Imported fighter task")
        # Four capacity failures with a one-step ramp: the steady loop keeps
        # retrying instead of giving up after the ramp is exhausted.
        self.assertEqual(len(calls), 5)
        self.assertEqual(
            [call.kwargs["retry"] for call in announce.call_args_list], [1, 2, 3, 4]
        )

    def test_parser_retries_invalid_output_then_returns_valid_document(self):
        workspaces = []

        async def write_flaky_result(spec, workspace):
            workspaces.append(workspace)
            document = self.imported_document()
            if len(workspaces) == 1:
                document["unexpected"] = "not allowed"
            (workspace / "draft.json").write_text(json.dumps(document), encoding="utf-8")

        spec = self.adapter()
        availability = SimpleNamespace(eligible=True, version="fixture 1.0")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec
        ), patch.object(
            authoring_imports.authoring_adapters,
            "authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch.object(authoring_imports, "_run_adapter", new=write_flaky_result):
            parsed = asyncio.run(authoring_imports.parse_document(
                spec.id, "# Round 1\nA task that needs one parser retry."
            ))

        self.assertEqual(parsed["title"], "Imported fighter task")
        self.assertEqual(len(workspaces), 2)
        self.assertTrue(all(not workspace.exists() for workspace in workspaces))
        diagnostic_files = list((
            sandbox / "authoring-imports" / "diagnostics"
        ).glob("*.json"))
        self.assertEqual(len(diagnostic_files), 1)
        attempts = json.loads(diagnostic_files[0].read_text(encoding="utf-8"))["attempts"]
        self.assertEqual([item["code"] for item in attempts], ["invalid_output", "success"])
        self.assertEqual(attempts[0]["draft"]["state"], "present")

    def test_parser_retries_process_failure_without_relaunching_after_success(self):
        attempts = 0

        async def fail_then_succeed(spec, workspace):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise authoring_imports.AuthoringImportError("process_failed")
            (workspace / "draft.json").write_text(
                json.dumps(self.imported_document()), encoding="utf-8"
            )

        spec = self.adapter()
        availability = SimpleNamespace(eligible=True, version="fixture 1.0")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec
        ), patch.object(
            authoring_imports.authoring_adapters,
            "authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch.object(authoring_imports, "_run_adapter", new=fail_then_succeed):
            parsed = asyncio.run(authoring_imports.parse_document(
                spec.id, "# Round 1\nA task that needs one process retry."
            ))

        self.assertEqual(parsed["title"], "Imported fighter task")
        self.assertEqual(attempts, 2)

    def test_parser_success_uses_exactly_one_attempt(self):
        attempts = 0

        async def write_result(spec, workspace):
            nonlocal attempts
            attempts += 1
            (workspace / "draft.json").write_text(
                json.dumps(self.imported_document()), encoding="utf-8"
            )

        spec = self.adapter()
        availability = SimpleNamespace(eligible=True, version="fixture 1.0")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.object(authoring_imports.settings, "sandbox_dir", sandbox), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec
        ), patch.object(
            authoring_imports.authoring_adapters,
            "authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ), patch.object(authoring_imports, "_run_adapter", new=write_result):
            parsed = asyncio.run(authoring_imports.parse_document(
                spec.id, "# Round 1\nA task that succeeds immediately."
            ))

        self.assertEqual(parsed["title"], "Imported fighter task")
        self.assertEqual(attempts, 1)
        diagnostics = sandbox / "authoring-imports" / "diagnostics"
        self.assertFalse(diagnostics.exists())

    def test_exhausted_parser_failure_retains_only_bounded_redacted_diagnostics(self):
        secret = "fixture-import-secret-9f2e"
        source_text = "PRIVATE SOURCE BODY THAT MUST NOT PERSIST"
        program = (
            "import os, pathlib, sys; "
            "print('PARSER-STDOUT-MARKER'); "
            "print(pathlib.Path('source.md').read_text()); "
            "print(os.environ['AUTHORING_IMPORT_TEST_SECRET'], file=sys.stderr); "
            "print('x' * 10000); "
            "pathlib.Path('draft.json').write_text(os.environ['AUTHORING_IMPORT_TEST_SECRET']); "
            "raise SystemExit(7)"
        )
        spec = dataclasses.replace(
            self.adapter(),
            binary=sys.executable,
            argv=("-c", program),
            environment_allowlist=("PATH", "AUTHORING_IMPORT_TEST_SECRET"),
        )
        availability = SimpleNamespace(eligible=True, version="fixture 1.0")
        sandbox = Path(self.temporary_directory.name) / "sandbox"
        with patch.dict(os.environ, {"AUTHORING_IMPORT_TEST_SECRET": secret}), patch.object(
            authoring_imports.settings, "sandbox_dir", sandbox
        ), patch.object(
            authoring_imports.settings, "authoring_log_max_bytes", 4096
        ), patch.object(
            authoring_imports.authoring_adapters, "get_authoring_adapter_spec", return_value=spec
        ), patch.object(
            authoring_imports.authoring_adapters,
            "authoring_adapter_status",
            new=AsyncMock(return_value=availability),
        ):
            with self.assertRaises(authoring_imports.AuthoringImportError) as raised:
                asyncio.run(authoring_imports.parse_document(spec.id, source_text))

        self.assertEqual(raised.exception.code, "process_failed")
        diagnostic_files = list((
            sandbox / "authoring-imports" / "diagnostics"
        ).glob("*.json"))
        self.assertEqual(len(diagnostic_files), 1)
        diagnostic_bytes = diagnostic_files[0].read_bytes()
        self.assertLessEqual(len(diagnostic_bytes), 4096)
        rendered = diagnostic_bytes.decode("utf-8")
        self.assertIn("PARSER-STDOUT-MARKER", rendered)
        self.assertIn("[redacted]", rendered)
        self.assertNotIn(secret, rendered)
        self.assertNotIn(source_text, rendered)
        payload = json.loads(rendered)
        self.assertEqual(len(payload["attempts"]), authoring_imports.IMPORT_MAX_ATTEMPTS)
        self.assertTrue(payload["diagnostics_truncated"])
        retained_sources = list((sandbox / "authoring-imports").glob("*/source.md"))
        self.assertEqual(retained_sources, [])

    def test_zcode_parser_uses_shared_session_service_instead_of_direct_cli(self):
        from arena_authoring.services import zcode

        spec = dataclasses.replace(
            self.adapter("zcode+GLM-5.3-Flash"),
            binary="/Applications/ZCode.app/Contents/Resources/glm/zcode.cjs",
            argv=(),
            prompt_transport="argv_append",
            execution_mode="zcode_session",
            selected_model_id="GLM-5.3-Flash",
            selected_model_provider="builtin:bigmodel",
        )
        observed = {}

        class FakeClient:
            async def run_round(self, **kwargs):
                observed.update(kwargs)
                return zcode.ZcodeTurn(
                    text="draft written",
                    reason="success",
                    session_id="sess_import_fixture",
                    final_seq=4,
                    trace=({"seq": 3, "event": "tool.updated", "name": "write"},),
                    token_count=42,
                    history_round_count=1,
                )

        with tempfile.TemporaryDirectory() as directory, patch(
            "arena_authoring.services.zcode.zcode_client",
            new=AsyncMock(return_value=FakeClient()),
        ), patch(
            "arena_authoring.services.owned_process.start_owned_process",
            new=AsyncMock(side_effect=AssertionError("direct CLI must not run")),
        ):
            diagnostic = asyncio.run(authoring_imports._run_adapter(
                spec,
                Path(directory),
                "write draft.json",
            ))

        self.assertEqual(diagnostic["returncode"], 0)
        self.assertEqual(observed["prompt"], "write draft.json")
        self.assertEqual(observed["workspace"], Path(directory))
        self.assertEqual(observed["state_directory"].name, ".arena-zcode-state")
        self.assertTrue(any("arena_zcode_trace" in line for line in diagnostic["stdout_tail"]))


if __name__ == "__main__":
    unittest.main()
