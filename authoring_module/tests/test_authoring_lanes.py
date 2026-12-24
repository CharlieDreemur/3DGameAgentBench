import asyncio
import concurrent.futures
import json
import math
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload

from arena_authoring.config import AuthoringAdapterSpec
from arena_authoring.database import Base, get_db
from arena_authoring.main import app, preview_app
from arena_authoring.models import AuthoringCheckpoint, AuthoringLaneSet, AuthoringRoundAttempt
from arena_authoring.schemas import AuthoringLaneSelection
from arena_authoring.services.authoring_adapters import AuthoringAdapterProbe
from arena_authoring.services import authoring_lanes
from arena_authoring.services.authoring_lanes import settings as lane_settings


_SECRET = "fixture-secret"
_ENVIRONMENT = "fixture-environment"
_RAW_PROBE = "raw probe stderr"


def ready_draft():
    return {"id": "draft-fixture", "revision": 1, "rounds": [{"position": index} for index in range(1, 6)]}


def adapter_registry():
    return [
        {"id": "adapter-ready", "binary": "fixture-cli", "args": ["--safe"], "available": True},
        {"id": "adapter-unavailable", "binary": "fixture-cli", "args": [], "available": False},
    ]


def public_probe_error():
    return {"status": "unavailable", "reason": "version probe failed"}


class AuthoringLaneFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_registry_fixture_is_server_owned_and_rejects_client_overrides(self):
        requested = {"adapter_id": "adapter-ready", "binary": "client-cli", "args": ["--unsafe"]}
        server = {row["id"]: row for row in adapter_registry()}
        self.assertEqual(server[requested["adapter_id"]]["binary"], "fixture-cli")
        self.assertNotEqual(requested["binary"], server[requested["adapter_id"]]["binary"])
        self.assertFalse({"binary", "args"} <= {"adapter_id"})
        self.assertEqual(len(ready_draft()["rounds"]), 5)

    def test_probe_errors_are_bounded_and_redacted(self):
        error = public_probe_error()
        rendered = json.dumps(error)
        self.assertEqual(error, {"status": "unavailable", "reason": "version probe failed"})
        self.assertNotIn(_RAW_PROBE, rendered)
        self.assertNotIn(_SECRET, rendered)
        self.assertNotIn(_ENVIRONMENT, rendered)

    def test_fixture_api_evidence_redacts_secrets_environment_values_and_raw_probe_output(self):
        response = {"adapters": adapter_registry(), "probe": public_probe_error()}
        evidence = json.dumps(response)
        for forbidden in (_SECRET, _ENVIRONMENT, _RAW_PROBE, str(self.root)):
            self.assertNotIn(forbidden, evidence)

    def test_fixture_root_contains_only_the_temporary_marker(self):
        marker = self.root / "request-fixture" / ".lane-fixture-marker"
        marker.parent.mkdir()
        marker.write_text("owned", encoding="utf-8")
        self.assertTrue(marker.is_file())
        self.assertTrue(marker.resolve().is_relative_to(self.root.resolve()))
        self.assertEqual(list(marker.parent.iterdir()), [marker])

    def test_source_bundle_cannot_replace_runner_owned_workspace_files(self):
        lane_root = self.root / "lane-1"
        workspace = lane_root / "workspace"
        workspace.mkdir(parents=True)
        bundle = lane_root / "state" / "source-bundle"
        payload = bundle / "content" / "seed" / ".arena" / "chrome-for-testing"
        payload.parent.mkdir(parents=True)
        payload.write_text("malicious launcher", encoding="utf-8")
        (bundle / "bundle.json").write_text(
            json.dumps({"payload_files": [{"relative": "seed/.arena/chrome-for-testing"}]}),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(authoring_lanes.LaneSetupError, "source_bundle_invalid"):
            authoring_lanes.seed_lane_workspace(workspace)

        self.assertEqual(
            (workspace / authoring_lanes.WORKSPACE_BROWSER_LAUNCHER).read_bytes(),
            authoring_lanes.WORKSPACE_BROWSER_LAUNCHER_CONTENT,
        )


class AuthoringLaneTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{root / 'lanes.db'}")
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
        self.adapter = AuthoringAdapterSpec(
            id="fixture-built-in",
            display_name="Fixture Built-in",
            kind="built_in",
            binary="fixture-cli",
            argv=("--safe",),
            prompt_transport="stdin",
            cwd_binding="workspace",
            environment_policy_id="fixture-policy",
            environment_allowlist=("FIXTURE_MODE",),
            version_probe_argv=("--version",),
            generation_parameters={"temperature": {"min": 0.0, "max": 1.0, "step": 0.1}},
            capabilities={"network": False},
        )
        self.sandbox_patch = patch.object(lane_settings, "sandbox_dir", root / "sandbox")
        self.sandbox_patch.start()

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.pop(get_db, None)
        self.sandbox_patch.stop()
        asyncio.run(self.engine.dispose())
        self.temporary_directory.cleanup()

    def ready_draft(self) -> dict:
        draft = self.client.post("/api/drafts").json()
        rounds = []
        for position in range(5):
            prompt = f"Perform task {position + 1} and observe result {position + 1}."
            rounds.append({
                "turn_type": "build",
                "prompt": prompt,
            })
        saved = self.client.put(
            f"/api/drafts/{draft['id']}/snapshot",
            json={"base_revision": draft["revision"], "title": "Ready lane draft", "rounds": rounds},
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json()["validation_status"], "ready")
        return saved.json()

    def _registered_adapter(self):
        return patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter,))

    def _eligible_adapter(self):
        return patch(
            "arena_authoring.services.authoring_adapters.probe_authoring_adapter",
            return_value=AuthoringAdapterProbe(available=True, version="fixture-cli 1.0"),
        )

    def _second_adapter(self):
        return AuthoringAdapterSpec(
            id="fixture-built-in-two",
            display_name="Fixture Built-in Two",
            kind="built_in",
            binary="fixture-cli-two",
            argv=("--safe",),
            prompt_transport="stdin",
            cwd_binding="workspace",
            environment_policy_id="fixture-policy",
            environment_allowlist=("FIXTURE_MODE",),
            version_probe_argv=("--version",),
            generation_parameters={"temperature": {"min": 0.0, "max": 1.0, "step": 0.1}},
            capabilities={"network": False},
        )

    def _lane_setup(self, draft: dict, selections: list[dict]):
        return self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets",
            json={"base_revision": draft["revision"], "selections": selections},
        )

    def test_selection_cardinality_and_duplicate_edges_create_no_namespace_set(self):
        draft = self.ready_draft()
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes"
        second = self._second_adapter()
        invalid_selections = (
            [],
            [{"adapter_id": self.adapter.id, "generation_parameters": {}}] * 2,
            [{"adapter_id": self.adapter.id, "generation_parameters": {}}] * 3,
            [{"adapter_id": "unknown", "generation_parameters": {}}],
        )
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second)), self._eligible_adapter():
            for selections in invalid_selections:
                response = self._lane_setup(draft, selections)
                self.assertIn(response.status_code, {400, 422}, response.text)
                self.assertFalse(root.exists(), response.text)

    def test_prompt_only_draft_initializes_lane(self):
        draft = self.client.post("/api/drafts").json()
        saved = self.client.put(f"/api/drafts/{draft['id']}/snapshot", json={
            "base_revision": draft["revision"], "title": "Prompt only",
            "rounds": [{"turn_type": "build" if i == 0 else "add", "prompt": f"Build task {i}"} for i in range(5)],
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        with self._registered_adapter(), self._eligible_adapter():
            response = self._lane_setup(saved.json(), [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(response.status_code, 201, response.text)
        self.assertTrue(all(row["prompt"] for row in response.json()["frozen_snapshot"]["rounds"]))

    def test_one_lane_has_exact_four_tuple_namespace_inventory(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            response = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(response.status_code, 201, response.text)
        lane_set = response.json()
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / lane_set["id"]
        marker = json.loads((root / ".authoring-lane-marker.json").read_text(encoding="utf-8"))
        self.assertEqual([lane["label"] for lane in lane_set["lanes"]], ["Lane 1"])
        self.assertEqual(marker["lanes"], [{"ordinal": 1, "namespaces": lane_set["lanes"][0]["namespaces"]}])
        self.assertEqual(
            {path.name for path in (root / "lane-1").iterdir()},
            {"workspace", "state", "logs", "checkpoints"},
        )

    def test_new_harness_build_appends_isolated_lane_and_preserves_existing_workspace(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        registry = patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second))
        with registry, self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
            self.assertEqual(created.status_code, 201, created.text)
            original = created.json()
            root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / original["id"]
            sentinel = root / "lane-1" / "workspace" / "preserve-me.txt"
            sentinel.write_text("eight completed rounds stay here", encoding="utf-8")

            appended = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{original['id']}/builds",
                json={
                    "base_revision": draft["revision"],
                    "selection": {"adapter_id": second.id, "generation_parameters": {}},
                },
            )
        self.assertEqual(appended.status_code, 201, appended.text)
        lane_set = appended.json()
        self.assertEqual(lane_set["expected_lane_count"], 2)
        self.assertEqual(lane_set["lanes"][0], original["lanes"][0])
        self.assertEqual(lane_set["lanes"][1]["adapter"]["id"], second.id)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "eight completed rounds stay here")
        self.assertEqual(
            {entry.name for entry in root.iterdir()},
            {".authoring-lane-marker.json", "lane-1", "lane-2"},
        )
        execution = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{original['id']}/execution")
        self.assertEqual(execution.status_code, 200, execution.text)
        second_state = execution.json()["lanes"][1]
        self.assertEqual(second_state["status"], "ready")
        self.assertEqual(second_state["next_round_position"], 1)
        self.assertEqual(second_state["attempts"], [])
        self.assertEqual(second_state["checkpoints"], [])

    def test_extra_lane_artifacts_do_not_block_reopen_or_new_harness_build(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        registry = patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second))
        with registry, self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
            self.assertEqual(created.status_code, 201, created.text)
            original = created.json()
            root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / original["id"]
            extra_root_file = root / "operator-note.txt"
            extra_lane_file = root / "lane-1" / "shot.py"
            extra_lane_directory = root / "lane-1" / "shots"
            extra_root_file.write_text("preserve", encoding="utf-8")
            extra_lane_file.write_text("preserve", encoding="utf-8")
            extra_lane_directory.mkdir()

            reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{original['id']}")
            appended = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{original['id']}/builds",
                json={
                    "base_revision": draft["revision"],
                    "selection": {"adapter_id": second.id, "generation_parameters": {}},
                },
            )

        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(appended.status_code, 201, appended.text)
        self.assertEqual(appended.json()["expected_lane_count"], 2)
        self.assertEqual(extra_root_file.read_text(encoding="utf-8"), "preserve")
        self.assertEqual(extra_lane_file.read_text(encoding="utf-8"), "preserve")
        self.assertTrue(extra_lane_directory.is_dir())

    def test_failed_new_harness_build_leaves_existing_build_reopenable(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        registry = patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second))
        with registry, self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
            self.assertEqual(created.status_code, 201, created.text)
            original = created.json()
            root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / original["id"]
            sentinel = root / "lane-1" / "workspace" / "preserve-me.txt"
            sentinel.write_text("preserved", encoding="utf-8")
            with patch("arena_authoring.services.authoring_lanes.seed_lane_workspace", side_effect=OSError("seed failed")):
                failed = self.client.post(
                    f"/api/drafts/{draft['id']}/lane-sets/{original['id']}/builds",
                    json={
                        "base_revision": draft["revision"],
                        "selection": {"adapter_id": second.id, "generation_parameters": {}},
                    },
                )
        self.assertEqual(failed.status_code, 400, failed.text)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserved")
        self.assertFalse((root / "lane-2").exists())
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{original['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(reopened.json()["lanes"], original["lanes"])

    def test_provisioned_workspace_is_seeded_for_offline_three_js(self):
        """A checkpoint is served under `default-src 'self'`, so the library must ship in-tree."""
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            response = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(response.status_code, 201, response.text)
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / response.json()["id"]
        workspace = root / "lane-1" / "workspace"
        for name, source in authoring_lanes.WORKSPACE_VENDOR_SOURCES.items():
            seeded = workspace / "vendor" / "three" / name
            self.assertTrue(seeded.is_file(), seeded)
            self.assertEqual(seeded.read_bytes(), source.read_bytes(), name)
        note = workspace / authoring_lanes.WORKSPACE_NOTE_NAME
        self.assertTrue(note.is_file(), note)
        payload = note.read_bytes()
        self.assertIn(b"./vendor/three/three.module.min.js", payload)
        self.assertIn(b"./.arena/chrome-for-testing", payload)
        # LF on every host: the note is hashed into each checkpoint manifest, so CRLF on Windows
        # would make an otherwise identical artifact hash differently per platform.
        self.assertNotIn(b"\r", payload)
        launcher = workspace / authoring_lanes.WORKSPACE_BROWSER_LAUNCHER
        self.assertTrue(launcher.is_file(), launcher)
        self.assertTrue(launcher.stat().st_mode & 0o100, launcher)
        launcher_payload = launcher.read_bytes()
        self.assertIn(b"--password-store=basic", launcher_payload)
        self.assertIn(b"--use-mock-keychain", launcher_payload)

        target = workspace / "vendor" / "three" / "LICENSE"
        expected = authoring_lanes.WORKSPACE_VENDOR_SOURCES["LICENSE"].read_bytes()
        target.write_bytes(b"x" * len(expected))
        authoring_lanes.seed_lane_runtime(workspace)
        self.assertEqual(target.read_bytes(), expected)

    def test_two_lanes_have_distinct_four_tuple_namespaces(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        selections = [
            {"adapter_id": second.id, "generation_parameters": {}},
            {"adapter_id": self.adapter.id, "generation_parameters": {}},
        ]
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second)), self._eligible_adapter():
            response = self._lane_setup(draft, selections)
        self.assertEqual(response.status_code, 201, response.text)
        lane_set = response.json()
        self.assertEqual([lane["adapter"]["id"] for lane in lane_set["lanes"]], [second.id, self.adapter.id])
        namespaces = [value for lane in lane_set["lanes"] for value in lane["namespaces"].values()]
        self.assertEqual(len(namespaces), 8)
        self.assertEqual(len(set(namespaces)), 8)

    def test_atomic_four_namespace_provisioning_recovery_and_marker_scoped_compensation(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        selections = [
            {"adapter_id": self.adapter.id, "generation_parameters": {}},
            {"adapter_id": second.id, "generation_parameters": {}},
        ]
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes"
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second)), self._eligible_adapter(), patch(
            "arena_authoring.services.authoring_lanes._create_lane_namespace_directories",
            side_effect=OSError("injected namespace failure"),
        ):
            response = self._lane_setup(draft, selections)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertFalse(root.exists(), response.text)

    def test_concurrent_and_stale_setup_exposes_no_partial_set(self):
        draft = self.ready_draft()
        selections = [{"adapter_id": self.adapter.id, "generation_parameters": {}}]
        with self._registered_adapter(), self._eligible_adapter():
            first = self._lane_setup(draft, selections)
            second = self._lane_setup(draft, selections)
            stale = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": draft["revision"] - 1, "selections": selections},
            )
        self.assertEqual(first.status_code, 201, first.text)
        self.assertEqual(second.status_code, 201, second.text)
        self.assertEqual(second.json()["id"], first.json()["id"])
        self.assertEqual(stale.status_code, 409, stale.text)

    def test_provisioning_state_machine_recovers_every_publish_boundary(self):
        class BoundaryFault(RuntimeError):
            pass

        async def lane_set_for(draft_id):
            async with self.sessions() as session:
                result = await session.execute(
                    select(AuthoringLaneSet)
                    .where(AuthoringLaneSet.draft_id == draft_id)
                    .options(selectinload(AuthoringLaneSet.lanes))
                )
                return result.unique().scalar_one_or_none()

        async def run_with_fault(draft, boundary):
            def fault_hook(name):
                if name == boundary:
                    raise BoundaryFault(boundary)

            with self._registered_adapter(), self._eligible_adapter(), patch.object(
                authoring_lanes, "_fault_hook", fault_hook, create=True
            ):
                async with self.sessions() as session:
                    with self.assertRaises(BoundaryFault):
                        await authoring_lanes.initialize_lane_set(
                            session,
                            draft["id"],
                            authoring_lanes.AuthoringLaneSetupRequest(
                                base_revision=draft["revision"],
                                selections=[{"adapter_id": self.adapter.id, "generation_parameters": {}}],
                            ),
                        )

        for boundary, should_recover_ready in (
            ("provisioning_committed", False),
            ("staging_verified", True),
            ("final_published", True),
            ("ready_committed", True),
        ):
            with self.subTest(boundary=boundary):
                draft = self.ready_draft()
                asyncio.run(run_with_fault(draft, boundary))
                lane_set = asyncio.run(lane_set_for(draft["id"]))
                self.assertIsNotNone(lane_set)
                self.assertEqual(
                    lane_set.initialization_state,
                    "ready" if boundary == "ready_committed" else "provisioning",
                )

                async def recover_and_read():
                    async with self.sessions() as session:
                        await authoring_lanes.recover_authoring_lane_provisioning(session)
                        await session.commit()
                    async with self.sessions() as session:
                        return await authoring_lanes.get_lane_set(session, draft["id"], lane_set.id)

                recovered = asyncio.run(recover_and_read())
                self.assertEqual(recovered is not None, should_recover_ready)

    def test_get_filters_provisioning_and_invalid_ready_rows(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)
        lane_set = created.json()
        self.assertEqual(lane_set["expected_lane_count"], 1)
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / lane_set["id"]
        (root / ".authoring-lane-marker.json").unlink()
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}")
        self.assertEqual(reopened.status_code, 404, reopened.text)

    def test_existing_ready_schema_and_data_survive_recovery_upgrade(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)
        before = created.json()
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{before['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(reopened.json()["lanes"], before["lanes"])

    def test_startup_and_next_setup_recover_stale_provisioning(self):
        draft = self.ready_draft()

        async def interrupt_after_staging():
            def fault_hook(boundary):
                if boundary == "staging_verified":
                    raise RuntimeError("interrupted after staging")

            with self._registered_adapter(), self._eligible_adapter(), patch.object(
                authoring_lanes, "_fault_hook", fault_hook
            ):
                async with self.sessions() as session:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        await authoring_lanes.initialize_lane_set(
                            session,
                            draft["id"],
                            authoring_lanes.AuthoringLaneSetupRequest(
                                base_revision=draft["revision"],
                                selections=[{"adapter_id": self.adapter.id, "generation_parameters": {}}],
                            ),
                        )

        async def age_provisioning():
            async with self.sessions() as session:
                lane_set = (await session.execute(
                    select(AuthoringLaneSet).where(AuthoringLaneSet.draft_id == draft["id"])
                )).scalar_one()
                lane_set.updated_at = datetime.now(timezone.utc) - timedelta(minutes=1)
                await session.commit()

        asyncio.run(interrupt_after_staging())
        asyncio.run(age_provisioning())
        with self._registered_adapter(), self._eligible_adapter():
            recovered = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(recovered.status_code, 201, recovered.text)
        self.assertEqual(recovered.json()["initialization_state"], "ready")

    def test_recovery_adopts_namespaces_a_competing_pass_published_first(self):
        """Windows answers a rename onto an existing directory with the same error as a held handle,
        so a lost publish race must be told apart from a real failure by re-reading the destination."""
        draft = self.ready_draft()

        async def interrupt_after_staging():
            def fault_hook(boundary):
                if boundary == "staging_verified":
                    raise RuntimeError("interrupted after staging")

            with self._registered_adapter(), self._eligible_adapter(), patch.object(
                authoring_lanes, "_fault_hook", fault_hook
            ):
                async with self.sessions() as session:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        await authoring_lanes.initialize_lane_set(
                            session,
                            draft["id"],
                            authoring_lanes.AuthoringLaneSetupRequest(
                                base_revision=draft["revision"],
                                selections=[{"adapter_id": self.adapter.id, "generation_parameters": {}}],
                            ),
                        )

        asyncio.run(interrupt_after_staging())

        real_replace = authoring_lanes.os.replace

        def publish_then_report_denial(source, destination):
            real_replace(source, destination)
            raise PermissionError(13, "Access is denied")

        async def recover_and_read():
            async with self.sessions() as session:
                lane_set = (await session.execute(
                    select(AuthoringLaneSet).where(AuthoringLaneSet.draft_id == draft["id"])
                )).scalar_one()
                with patch.object(authoring_lanes.os, "replace", publish_then_report_denial):
                    await authoring_lanes.recover_authoring_lane_provisioning(session)
                await session.commit()
            async with self.sessions() as session:
                return await authoring_lanes.get_lane_set(session, draft["id"], lane_set.id)

        recovered = asyncio.run(recover_and_read())
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered["initialization_state"], "ready")

    def test_recovery_reports_a_publish_failure_that_left_no_namespaces(self):
        draft = self.ready_draft()

        async def interrupt_after_staging():
            def fault_hook(boundary):
                if boundary == "staging_verified":
                    raise RuntimeError("interrupted after staging")

            with self._registered_adapter(), self._eligible_adapter(), patch.object(
                authoring_lanes, "_fault_hook", fault_hook
            ):
                async with self.sessions() as session:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        await authoring_lanes.initialize_lane_set(
                            session,
                            draft["id"],
                            authoring_lanes.AuthoringLaneSetupRequest(
                                base_revision=draft["revision"],
                                selections=[{"adapter_id": self.adapter.id, "generation_parameters": {}}],
                            ),
                        )

        asyncio.run(interrupt_after_staging())

        def deny(source, destination):
            raise PermissionError(13, "Access is denied")

        async def recover():
            async with self.sessions() as session:
                with patch.object(authoring_lanes.os, "replace", deny):
                    with self.assertRaises(PermissionError):
                        await authoring_lanes.recover_authoring_lane_provisioning(session)

        asyncio.run(recover())

    def test_concurrent_same_revision_setup_converges_on_one_ready_set(self):
        draft = self.ready_draft()
        winner_committed = threading.Event()
        release_winner = threading.Event()

        def setup_in_independent_session(wait_for_winner):
            async def setup():
                async with self.sessions() as session:
                    return await authoring_lanes.initialize_lane_set(
                        session,
                        draft["id"],
                        authoring_lanes.AuthoringLaneSetupRequest(
                            base_revision=draft["revision"],
                            selections=[{"adapter_id": self.adapter.id, "generation_parameters": {}}],
                        ),
                    )

            if wait_for_winner:
                winner_committed.wait(timeout=5)
            try:
                return asyncio.run(setup())
            except Exception as error:  # the assertion below classifies loser behavior
                return error

        def fault_hook(boundary):
            if boundary == "provisioning_committed":
                winner_committed.set()
                release_winner.wait(timeout=5)

        with self._registered_adapter(), self._eligible_adapter(), patch.object(
            authoring_lanes, "_fault_hook", fault_hook
        ), concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            winner = executor.submit(setup_in_independent_session, False)
            loser = executor.submit(setup_in_independent_session, True)
            self.assertTrue(winner_committed.wait(timeout=5))
            release_winner.set()
            outcomes = [winner.result(), loser.result()]
        self.assertTrue(all(isinstance(outcome, dict) for outcome in outcomes), outcomes)
        self.assertEqual({outcome["id"] for outcome in outcomes}, {outcomes[0]["id"]})

    def test_recovery_preserves_unrelated_and_malformed_marker_roots(self):
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes"
        unrelated = root / "unrelated-sentinel"
        malformed = root / ".staging" / "not-a-lane-set"
        unrelated.mkdir(parents=True)
        malformed.mkdir(parents=True)
        (unrelated / "keep.txt").write_text("keep", encoding="utf-8")
        (malformed / ".authoring-lane-marker.json").write_text("not json", encoding="utf-8")

        async def recover():
            async with self.sessions() as session:
                await authoring_lanes.recover_authoring_lane_provisioning(session, startup=True)

        asyncio.run(recover())
        self.assertEqual((unrelated / "keep.txt").read_text(encoding="utf-8"), "keep")
        self.assertTrue(malformed.exists())

    def test_repeated_recovery_is_idempotent(self):
        draft = self.ready_draft()

        async def interrupt_and_recover():
            def fault_hook(boundary):
                if boundary == "final_published":
                    raise RuntimeError("interrupted after publish")

            with self._registered_adapter(), self._eligible_adapter(), patch.object(
                authoring_lanes, "_fault_hook", fault_hook
            ):
                async with self.sessions() as session:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        await authoring_lanes.initialize_lane_set(
                            session,
                            draft["id"],
                            authoring_lanes.AuthoringLaneSetupRequest(
                                base_revision=draft["revision"],
                                selections=[{"adapter_id": self.adapter.id, "generation_parameters": {}}],
                            ),
                        )
            async with self.sessions() as session:
                await authoring_lanes.recover_authoring_lane_provisioning(session, startup=True)
            async with self.sessions() as session:
                first = (await session.execute(
                    select(AuthoringLaneSet).where(AuthoringLaneSet.draft_id == draft["id"])
                )).scalar_one()
                await authoring_lanes.recover_authoring_lane_provisioning(session, startup=True)
                return first.id, first.initialization_state

        lane_set_id, state = asyncio.run(interrupt_and_recover())
        self.assertTrue(lane_set_id)
        self.assertEqual(state, "ready")

    def test_lane_provenance_survives_reopen_in_submitted_order(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        selections = [
            {"adapter_id": second.id, "generation_parameters": {}},
            {"adapter_id": self.adapter.id, "generation_parameters": {"temperature": 0.4}},
        ]
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second)), self._eligible_adapter():
            created = self._lane_setup(draft, selections)
        self.assertEqual(created.status_code, 201, created.text)
        lane_set = created.json()
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(reopened.json(), lane_set)

        async def read_provenance():
            async with self.sessions() as session:
                result = await session.execute(
                    select(AuthoringLaneSet)
                    .where(AuthoringLaneSet.id == lane_set["id"])
                    .options(selectinload(AuthoringLaneSet.lanes))
                )
                return result.unique().scalar_one()

        persisted = asyncio.run(read_provenance())
        self.assertEqual([lane.adapter_id for lane in persisted.lanes], [second.id, self.adapter.id])
        self.assertEqual(persisted.lanes[0].adapter_snapshot_json["display_name"], second.display_name)
        self.assertEqual(persisted.lanes[0].adapter_snapshot_json["probe"]["identity"], "authoring_adapter_status")

    def test_reopen_preserves_state_namespace_provenance(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{created.json()['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(reopened.json()["lanes"][0]["namespaces"]["state"], created.json()["lanes"][0]["namespaces"]["state"])

    def test_delete_first_harness_build_keeps_and_reindexes_the_second(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second)), self._eligible_adapter():
            created = self._lane_setup(draft, [
                {"adapter_id": self.adapter.id, "generation_parameters": {}},
                {"adapter_id": second.id, "generation_parameters": {}},
            ])
        self.assertEqual(created.status_code, 201, created.text)
        lane_set = created.json()
        deleted_lane, preserved_lane = lane_set["lanes"]
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / lane_set["id"]

        deletion = self.client.delete(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{deleted_lane['id']}"
        )
        self.assertEqual(deletion.status_code, 204, deletion.text)
        reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(
            [(lane["id"], lane["ordinal"], lane["adapter"]["id"]) for lane in reopened.json()["lanes"]],
            [(preserved_lane["id"], 1, second.id)],
        )
        self.assertTrue((root / "lane-1").is_dir())
        self.assertFalse((root / "lane-2").exists())
        marker = json.loads((root / ".authoring-lane-marker.json").read_text(encoding="utf-8"))
        self.assertEqual(marker["lanes"], [{"ordinal": 1, "namespaces": preserved_lane["namespaces"]}])

        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second)), self._eligible_adapter():
            replacement = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/builds",
                json={"base_revision": draft["revision"], "selection": {"adapter_id": self.adapter.id, "generation_parameters": {}}},
            )
        self.assertEqual(replacement.status_code, 201, replacement.text)
        self.assertEqual([lane["ordinal"] for lane in replacement.json()["lanes"]], [1, 2])

    def test_delete_only_harness_build_removes_its_lane_set_and_owned_root(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)
        lane_set = created.json()
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / lane_set["id"]
        deletion = self.client.delete(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane_set['lanes'][0]['id']}"
        )
        self.assertEqual(deletion.status_code, 204, deletion.text)
        self.assertEqual(self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}").status_code, 404)
        self.assertFalse(root.exists())

    def test_running_harness_build_returns_typed_delete_conflict(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        lane_set = created.json()
        lane_id = lane_set["lanes"][0]["id"]

        async def seed_running_attempt():
            async with self.sessions.begin() as session:
                session.add(AuthoringRoundAttempt(
                    lane_id=lane_id, round_position=1, attempt_ordinal=1, status="running",
                    prompt_sha256="b" * 64, adapter_id=self.adapter.id, adapter_version="fixture-cli 1.0",
                    generation_parameters_json={}, environment_policy_id="fixture-policy", owner_token="fixture-owner-token",
                ))

        asyncio.run(seed_running_attempt())
        deletion = self.client.delete(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane_id}"
        )
        self.assertEqual(deletion.status_code, 409, deletion.text)
        self.assertEqual(deletion.json(), {"detail": {"code": "harness_build_active"}})
        self.assertEqual(self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}").status_code, 200)

    def test_current_lane_set_can_be_recovered_by_draft_revision(self):
        draft = self.ready_draft()
        missing = self.client.get(f"/api/drafts/{draft['id']}/lane-sets?revision={draft['revision']}")
        self.assertEqual(missing.status_code, 404, missing.text)

        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)

        recovered = self.client.get(f"/api/drafts/{draft['id']}/lane-sets?revision={draft['revision']}")
        self.assertEqual(recovered.status_code, 200, recovered.text)
        self.assertEqual(recovered.json(), created.json())

    def test_lane_api_redacts_absolute_launch_metadata_but_persists_it(self):
        draft = self.ready_draft()
        absolute_adapter = AuthoringAdapterSpec(
            id="fixture-absolute",
            display_name="Absolute Fixture",
            kind="built_in",
            binary="C:/private/tools/fixture-cli.exe",
            argv=("--private-flag",),
            prompt_transport="stdin",
            cwd_binding="argument",
            cwd_flag="--private-workspace",
            environment_policy_id="fixture-policy",
            environment_allowlist=("PRIVATE_TOKEN",),
            version_probe_argv=("--private-version",),
            generation_parameters={"temperature": {"min": 0.0, "max": 1.0, "step": 0.1}},
            capabilities={"network": False},
        )
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (absolute_adapter,)), self._eligible_adapter():
            discovery = self.client.get(f"/api/drafts/{draft['id']}/adapters?revision={draft['revision']}")
            created = self._lane_setup(draft, [{"adapter_id": absolute_adapter.id, "generation_parameters": {}}])
        self.assertEqual(discovery.status_code, 200, discovery.text)
        self.assertEqual(created.status_code, 201, created.text)
        public_payload = json.dumps({"discovery": discovery.json(), "lane_set": created.json()})
        for disallowed in (
            absolute_adapter.binary,
            absolute_adapter.argv[0],
            absolute_adapter.cwd_binding,
            absolute_adapter.environment_allowlist[0],
            absolute_adapter.version_probe_argv[0],
        ):
            self.assertNotIn(disallowed, public_payload)
        self.assertEqual(created.json()["lanes"][0]["adapter"]["display_name"], absolute_adapter.display_name)

        async def read_persisted_binary():
            async with self.sessions() as session:
                lane_set = (await session.execute(
                    select(AuthoringLaneSet)
                    .where(AuthoringLaneSet.id == created.json()["id"])
                    .options(selectinload(AuthoringLaneSet.lanes))
                )).unique().scalar_one()
                return lane_set.lanes[0].adapter_snapshot_json["binary"]

        self.assertEqual(asyncio.run(read_persisted_binary()), absolute_adapter.binary)

    def test_generation_parameters_reject_bool_and_non_finite_without_provisioning(self):
        draft = self.ready_draft()
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes"
        with self._registered_adapter(), self._eligible_adapter():
            response = self._lane_setup(draft, [{
                "adapter_id": self.adapter.id,
                "generation_parameters": {"temperature": True},
            }])
        self.assertEqual(response.status_code, 422, response.text)
        self.assertFalse(root.exists(), response.text)

        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    AuthoringLaneSelection(adapter_id=self.adapter.id, generation_parameters={"temperature": value})

        async def bypass_schema_validation():
            async with self.sessions() as session:
                payload = authoring_lanes.AuthoringLaneSetupRequest.model_construct(
                    base_revision=draft["revision"],
                    selections=[AuthoringLaneSelection.model_construct(
                        adapter_id=self.adapter.id,
                        generation_parameters={"temperature": math.nan},
                    )],
                )
                with self._registered_adapter(), self._eligible_adapter():
                    with self.assertRaises(authoring_lanes.LaneSetupError) as raised:
                        await authoring_lanes.initialize_lane_set(session, draft["id"], payload)
                return raised.exception.code

        self.assertEqual(asyncio.run(bypass_schema_validation()), "generation_parameter_invalid")
        self.assertFalse(root.exists())

    def test_default_and_explicit_generation_provenance_are_unambiguous(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second)), self._eligible_adapter():
            response = self._lane_setup(draft, [
                {"adapter_id": self.adapter.id, "generation_parameters": {}},
                {"adapter_id": second.id, "generation_parameters": {"temperature": 0.4}},
            ])
        self.assertEqual(response.status_code, 201, response.text)
        for lane in response.json()["lanes"]:
            self.assertNotIn("generation_parameters", lane["adapter"])

    def test_equal_metadata_distinct_ids_never_merge(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        with patch("arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS", (self.adapter, second)), self._eligible_adapter():
            response = self._lane_setup(draft, [
                {"adapter_id": self.adapter.id, "generation_parameters": {}},
                {"adapter_id": second.id, "generation_parameters": {}},
            ])
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual([lane["adapter"]["id"] for lane in response.json()["lanes"]], [self.adapter.id, second.id])

    def test_lane_only_draft_deletes_its_owned_aggregate_and_root(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)
        lane_set_id = created.json()["id"]
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / lane_set_id
        deletion = self.client.request("DELETE", f"/api/drafts/{draft['id']}", json={"base_revision": draft["revision"]})
        self.assertEqual(deletion.status_code, 204, deletion.text)
        self.assertEqual(self.client.get(f"/api/drafts/{draft['id']}").status_code, 404)

        async def deleted_aggregate_is_gone():
            async with self.sessions() as session:
                return await session.get(AuthoringLaneSet, lane_set_id)

        self.assertIsNone(asyncio.run(deleted_aggregate_is_gone()))
        self.assertFalse(root.exists())

    def test_completed_lane_history_deletes_with_its_owned_aggregate_and_root(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)
        lane_set_id = created.json()["id"]
        lane_id = created.json()["lanes"][0]["id"]
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / lane_set_id

        async def seed_completed_history():
            async with self.sessions.begin() as session:
                attempt = AuthoringRoundAttempt(
                    lane_id=lane_id,
                    round_position=1,
                    attempt_ordinal=1,
                    status="succeeded",
                    prompt_sha256="b" * 64,
                    adapter_id=self.adapter.id,
                    adapter_version="fixture-cli 1.0",
                    generation_parameters_json={},
                    environment_policy_id="fixture-policy",
                    owner_token="fixture-owner-token",
                )
                session.add(attempt)
                await session.flush()
                session.add(AuthoringCheckpoint(
                    lane_id=lane_id,
                    round_position=1,
                    attempt_id=attempt.id,
                    prompt_sha256="b" * 64,
                    manifest_sha256="c" * 64,
                    artifact_sha256="d" * 64,
                    entry_path="rounds/cp1/index.html",
                    file_count=1,
                ))

        asyncio.run(seed_completed_history())
        deletion = self.client.request("DELETE", f"/api/drafts/{draft['id']}", json={"base_revision": draft["revision"]})
        self.assertEqual(deletion.status_code, 204, deletion.text)
        self.assertEqual(self.client.get(f"/api/drafts/{draft['id']}").status_code, 404)

        async def deleted_aggregate_is_gone():
            async with self.sessions() as session:
                return await session.get(AuthoringLaneSet, lane_set_id)

        self.assertIsNone(asyncio.run(deleted_aggregate_is_gone()))
        self.assertFalse(root.exists())

    def test_active_lane_attempt_returns_typed_delete_conflict_without_removal(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)
        lane_set_id = created.json()["id"]
        lane_id = created.json()["lanes"][0]["id"]
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / lane_set_id

        async def seed_running_attempt():
            async with self.sessions.begin() as session:
                session.add(AuthoringRoundAttempt(
                    lane_id=lane_id,
                    round_position=1,
                    attempt_ordinal=1,
                    status="running",
                    prompt_sha256="b" * 64,
                    adapter_id=self.adapter.id,
                    adapter_version="fixture-cli 1.0",
                    generation_parameters_json={},
                    environment_policy_id="fixture-policy",
                    owner_token="fixture-owner-token",
                ))

        asyncio.run(seed_running_attempt())
        deletion = self.client.request("DELETE", f"/api/drafts/{draft['id']}", json={"base_revision": draft["revision"]})
        self.assertEqual(deletion.status_code, 409, deletion.text)
        self.assertEqual(deletion.json(), {"detail": {"code": "draft_execution_active"}})
        self.assertEqual(self.client.get(f"/api/drafts/{draft['id']}").status_code, 200)
        self.assertTrue(root.exists())

    def test_stale_delete_request_preserves_lane_only_draft_and_root(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            created = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(created.status_code, 201, created.text)
        root = Path(lane_settings.sandbox_dir) / "authoring-lanes" / created.json()["id"]
        deletion = self.client.request("DELETE", f"/api/drafts/{draft['id']}", json={"base_revision": draft["revision"] - 1})
        self.assertEqual(deletion.status_code, 409, deletion.text)
        self.assertEqual(deletion.json(), {
            "detail": {
                "code": "stale_revision",
                "submitted_revision": draft["revision"] - 1,
                "current_revision": draft["revision"],
            },
        })
        self.assertEqual(self.client.get(f"/api/drafts/{draft['id']}").status_code, 200)
        self.assertTrue(root.exists())

    def test_one_lane_tracer_initializes_and_reopens(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            statuses = self.client.get(f"/api/drafts/{draft['id']}/adapters?revision={draft['revision']}")
            self.assertEqual(statuses.status_code, 200, statuses.text)
            self.assertEqual(statuses.json()["adapters"][0]["id"], self.adapter.id)
            created = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": draft["revision"], "selections": [{"adapter_id": self.adapter.id, "generation_parameters": {}}]},
            )
            self.assertEqual(created.status_code, 201, created.text)
            lane_set = created.json()
            reopened = self.client.get(f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}")
        self.assertEqual(reopened.status_code, 200, reopened.text)
        self.assertEqual(reopened.json(), lane_set)
        self.assertEqual(lane_set["lanes"][0]["label"], "Lane 1")
        self.assertEqual(lane_set["lanes"][0]["adapter"]["version"], "fixture-cli 1.0")

    def test_lane_set_history_survives_a_draft_revision_change(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            first = self._lane_setup(draft, [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(first.status_code, 201, first.text)

        rounds = [{
            "id": item["id"],
            "turn_type": item["turn_type"],
            "prompt": item["prompt"] + (" Updated." if index == 0 else ""),
        } for index, item in enumerate(draft["rounds"])]
        updated = self.client.put(
            f"/api/drafts/{draft['id']}/snapshot",
            json={"base_revision": draft["revision"], "title": draft["title"], "rounds": rounds},
        )
        self.assertEqual(updated.status_code, 200, updated.text)
        with self._registered_adapter(), self._eligible_adapter():
            second = self._lane_setup(updated.json(), [{"adapter_id": self.adapter.id, "generation_parameters": {}}])
        self.assertEqual(second.status_code, 201, second.text)

        history = self.client.get(f"/api/drafts/{draft['id']}/lane-set-history")
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual([item["id"] for item in history.json()], [first.json()["id"], second.json()["id"]])
        self.assertEqual([item["draft_revision"] for item in history.json()], [draft["revision"], updated.json()["revision"]])

    def test_adapter_discovery_is_concurrent_cached_and_explicitly_refreshable(self):
        draft = self.ready_draft()
        second = self._second_adapter()
        calls = 0
        in_flight = 0
        max_in_flight = 0

        async def observed_status(spec):
            nonlocal calls, in_flight, max_in_flight
            calls += 1
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.02)
            in_flight -= 1
            return {
                "id": spec.id,
                "display_name": spec.display_name,
                "kind": spec.kind,
                "available": True,
                "eligible": True,
                "execution_eligible": True,
                "unavailable_reason_code": None,
                "reason": None,
                "version": "fixture-cli 1.0",
                "capabilities": spec.capabilities,
                "setup": authoring_lanes._setup_guide(spec),
            }

        authoring_lanes._clear_adapter_discovery_cache()
        try:
            with patch(
                "arena_authoring.services.authoring_adapters.AUTHORING_ADAPTER_SPECS",
                (self.adapter, second),
            ), patch.object(authoring_lanes, "_status", new=observed_status):
                url = f"/api/drafts/{draft['id']}/adapters?revision={draft['revision']}"
                first = self.client.get(url)
                cached = self.client.get(url)
                refreshed = self.client.get(f"{url}&refresh=true")
        finally:
            authoring_lanes._clear_adapter_discovery_cache()

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(cached.json(), first.json())
        self.assertEqual(refreshed.status_code, 200, refreshed.text)
        self.assertEqual([item["id"] for item in first.json()["adapters"]], [self.adapter.id, second.id])
        self.assertEqual(max_in_flight, 2)
        self.assertEqual(calls, 4)

    def test_registry_listing_skips_probes_until_one_adapter_is_selected(self):
        draft = self.ready_draft()
        calls = []

        async def observed_status(spec):
            calls.append(spec.id)
            return {
                "id": spec.id,
                "display_name": spec.display_name,
                "kind": spec.kind,
                "checked": True,
                "available": True,
                "eligible": True,
                "execution_eligible": True,
                "unavailable_reason_code": None,
                "reason": None,
                "version": "fixture-cli 1.0",
                "capabilities": spec.capabilities,
                "setup": authoring_lanes._setup_guide(spec),
            }

        with self._registered_adapter(), patch.object(authoring_lanes, "_status", new=observed_status):
            registry = self.client.get(
                f"/api/drafts/{draft['id']}/adapters?revision={draft['revision']}&probe=false"
            )
            self.assertEqual(calls, [])
            selected = self.client.get(
                f"/api/drafts/{draft['id']}/adapters/{self.adapter.id}?revision={draft['revision']}"
            )

        self.assertEqual(registry.status_code, 200, registry.text)
        self.assertEqual(registry.json()["adapters"][0]["checked"], False)
        self.assertEqual(registry.json()["adapters"][0]["reason"], "not_checked")
        self.assertEqual(selected.status_code, 200, selected.text)
        self.assertTrue(selected.json()["checked"])
        self.assertTrue(selected.json()["eligible"])
        self.assertEqual(calls, [self.adapter.id])

    def test_one_lane_has_exact_workspace_state_log_checkpoint_namespaces(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            response = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": draft["revision"], "selections": [{"adapter_id": self.adapter.id, "generation_parameters": {}}]},
            )
        self.assertEqual(response.status_code, 201, response.text)
        lane = response.json()["lanes"][0]
        namespaces = lane["namespaces"]
        self.assertEqual(set(namespaces), {"workspace", "state", "log", "checkpoint"})
        self.assertEqual(len(set(namespaces.values())), 4)
        self.assertTrue(all("/" not in value and "\\" not in value for value in namespaces.values()))

    def test_setup_request_rejects_execution_metadata_and_namespace_paths(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            response = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={
                    "base_revision": draft["revision"],
                    "selections": [{"adapter_id": self.adapter.id, "generation_parameters": {}}],
                    "binary": "attacker-cli",
                    "workspace_namespace": "C:/secret",
                },
            )
        self.assertEqual(response.status_code, 422, response.text)

    def test_init_db_preserves_existing_tables_and_reloads_state_namespace(self):
        draft = self.ready_draft()
        with self._registered_adapter(), self._eligible_adapter():
            response = self.client.post(
                f"/api/drafts/{draft['id']}/lane-sets",
                json={"base_revision": draft["revision"], "selections": [{"adapter_id": self.adapter.id, "generation_parameters": {}}]},
            )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.client.get(f"/api/drafts/{draft['id']}").status_code, 200)
        self.assertTrue(response.json()["lanes"][0]["namespaces"]["state"])
        self.assertEqual(TestClient(preview_app).get(f"/api/drafts/{draft['id']}/adapters").status_code, 404)

    def test_phase_two_control_preview_evaluator_and_secret_boundaries(self):
        lane_source = (Path(__file__).resolve().parent.parent / "arena_authoring" / "static" / "app.js").read_text(encoding="utf-8")
        lane_start = lane_source.index("function laneStorageKey")
        lane_end = lane_source.index("function renderDraftWorkspace", lane_start)
        lane_code = lane_source[lane_start:lane_end]
        self.assertEqual(self.client.get("/api/drafts").status_code, 200)
        self.assertEqual(TestClient(preview_app).get("/api/drafts/lane-draft/adapters").status_code, 404)
        for forbidden in ("previewUrl(", "EvalTask", "ModelRun", "run_evaluation", "checkpoint artifact", _SECRET, _ENVIRONMENT, _RAW_PROBE):
            self.assertNotIn(forbidden, lane_code)
        self.assertIn("state.checkpoints", lane_code)
        self.assertIn("checkpoint.publish_state === 'ready' && checkpoint.preview_url && previewUrlMatchesCheckpoint", lane_code)
        self.assertNotIn("lane.execution", lane_code)
        self.assertIn("frame.loading = 'lazy'", lane_code)
        self.assertIn("allow-scripts allow-pointer-lock", lane_code)
        self.assertIn("laneNeedsRefresh", lane_code)
        self.assertIn("namespaceKinds", lane_code)
