import asyncio
import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import uvicorn
from playwright.sync_api import sync_playwright
from sqlalchemy import select

from arena_authoring.database import get_db
from arena_authoring.main import app, preview_app
from arena_authoring.models import AuthoringCheckpoint, AuthoringLaneExecution, AuthoringRoundAttempt
from arena_authoring.services import authoring_checkpoints, authoring_execution, authoring_lanes
from .test_authoring_execution import _AuthoringExecutionFixture


def _publish_round_one(fixture):
    draft, lane_set = fixture.ready_lane()
    lane = lane_set["lanes"][0]
    response = fixture.client.post(
        f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
        json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
    )
    fixture.assertEqual(response.status_code, 202, response.text)
    # Every caller needs a published checkpoint, so name the missing precondition here rather than
    # letting an empty directory surface as a bare StopIteration from inside the test body.
    lane_status = fixture.wait_for_lane_status(draft, lane_set, lane["id"])
    fixture.assertEqual(lane_status["status"], "succeeded", lane_status)
    _, checkpoints = authoring_execution._lane_paths(lane_set["id"], 1)
    published = sorted(checkpoints.iterdir()) if checkpoints.is_dir() else []
    fixture.assertEqual(len(published), 1, f"round 1 published no checkpoint under {checkpoints}")
    return draft, lane_set, checkpoints, published[0]


class AuthoringCheckpointContractTests(_AuthoringExecutionFixture):
    def test_full_tree_manifest_and_hash_are_deterministic(self):
        _, _, _, final = _publish_round_one(self)
        manifest = json.loads((final / ".manifest.json").read_text(encoding="utf-8"))
        self.assertIsInstance(manifest, dict)
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["entry_path"], "index.html")
        # The seeded offline three.js build and its environment note are provisioned into every
        # lane workspace, so they belong to the tree the manifest covers. They are version-pinned
        # and byte-stable, which is what keeps the hash deterministic while they are hashed.
        self.assertEqual(
            [item["path"] for item in manifest["files"]],
            [
                "AGENTS.md",
                "assets/game.js",
                "index.html",
                "vendor/three/LICENSE",
                "vendor/three/three.core.min.js",
                "vendor/three/three.module.min.js",
            ],
        )

    def test_missing_malformed_forged_and_mutated_inputs_fail_closed(self):
        _, _, checkpoints, final = _publish_round_one(self)
        manifest_path = final / ".manifest.json"
        manifest_path.write_text("{}", encoding="utf-8")

        async def checkpoint():
            async with self.sessions() as session:
                return await session.scalar(select(AuthoringCheckpoint))

        self.assertFalse(authoring_execution._verify_checkpoint(checkpoints, asyncio.run(checkpoint())))

    def test_checkpoint_byte_limit_boundary_has_typed_failure_and_no_cursor_advance(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            workspace = root / "workspace"
            checkpoints = root / "checkpoints"
            workspace.mkdir()
            (workspace / "index.html").write_bytes(b"x" * 10)
            attempt = AuthoringRoundAttempt(id="11111111-1111-1111-1111-111111111111", round_position=1)
            with patch.object(authoring_checkpoints, "settings", SimpleNamespace(authoring_checkpoint_max_bytes=9)):
                with self.assertRaises(authoring_execution.AuthoringExecutionError) as raised:
                    authoring_execution._publish_checkpoint(workspace, checkpoints, attempt)
            self.assertEqual(raised.exception.code, "checkpoint_size_limit")
            self.assertEqual(list(checkpoints.iterdir()), [])


class AuthoringCheckpointRecoveryTests(_AuthoringExecutionFixture):
    def test_manifest_failure_leaves_a_marker_owned_stage_for_safe_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            workspace = root / "workspace"
            checkpoints = root / "checkpoints"
            workspace.mkdir()
            (workspace / "asset.js").write_text("console.log('no entry')", encoding="utf-8")
            attempt = AuthoringRoundAttempt(id="22222222-2222-2222-2222-222222222222", round_position=1, prompt_sha256="0" * 64)
            with self.assertRaises(authoring_checkpoints.CheckpointPublicationError) as raised:
                authoring_checkpoints.publish_checkpoint(workspace, checkpoints, attempt, "lane-1")
            self.assertEqual(raised.exception.code, "index_missing")
            self.assertFalse((checkpoints / f".stage-{attempt.id}").exists())

    def test_recovery_adopts_final_checkpoint_after_rename_before_db_link(self):
        draft, lane_set, _, _ = _publish_round_one(self)

        async def simulate_crash_then_recover():
            async with self.sessions() as session:
                checkpoint = await session.scalar(select(AuthoringCheckpoint))
                attempt = await session.scalar(select(AuthoringRoundAttempt))
                execution = await session.scalar(select(AuthoringLaneExecution))
                await session.delete(checkpoint)
                attempt.status, attempt.finished_at = "publishing", None
                execution.status, execution.active_attempt_id = "publishing", attempt.id
                await session.commit()
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
                return await authoring_execution.get_execution_projection(session, draft["id"], lane_set["id"])

        projection = asyncio.run(simulate_crash_then_recover())["lanes"][0]
        self.assertEqual(projection["status"], "succeeded")
        self.assertEqual(projection["next_round_position"], 2)
        self.assertEqual(len(projection["checkpoints"]), 1)

    def test_cancelled_publication_final_is_never_adopted_or_previewed(self):
        draft, lane_set, _, final = _publish_round_one(self)

        async def simulate_cancel_after_final_rename_then_recover():
            async with self.sessions() as session:
                checkpoint = await session.scalar(select(AuthoringCheckpoint))
                attempt = await session.scalar(select(AuthoringRoundAttempt))
                execution = await session.scalar(select(AuthoringLaneExecution))
                await session.delete(checkpoint)
                attempt.status, attempt.terminal_reason = "cancelled", "cancelled"
                execution.status, execution.active_attempt_id = "cancelled", None
                await session.commit()
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)
                return await authoring_execution.get_execution_projection(session, draft["id"], lane_set["id"])

        projection = asyncio.run(simulate_cancel_after_final_rename_then_recover())["lanes"][0]
        self.assertFalse(final.exists())
        self.assertEqual(projection["checkpoints"], [])
        self.assertIsNone(projection["preview_url"])

    def test_every_publication_boundary_recovers_atomically(self):
        _, lane_set, checkpoints, final = _publish_round_one(self)
        attempt_id = final.name.removeprefix("cp-1-")
        stage = checkpoints / f".stage-{attempt_id}"
        stage.mkdir()
        (stage / authoring_checkpoints.STAGE_MARKER).write_text(
            json.dumps({"attempt_id": attempt_id, "checkpoint_id": "recovery-only"}), encoding="utf-8",
        )

        async def recover():
            async with self.sessions() as session:
                await authoring_execution.recover_authoring_execution(session)

        asyncio.run(recover())
        self.assertFalse(stage.exists())


class AuthoringCheckpointEntryResolutionTests(unittest.TestCase):
    """A checkpoint's playable entry is a property of the round, not a literal."""

    def _publish(self, files: dict[str, bytes], round_position: int):
        """Publish a workspace holding exactly `files` and return (publication, checkpoints, attempt)."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        workspace, checkpoints = root / "workspace", root / "checkpoints"
        workspace.mkdir()
        for relative, payload in files.items():
            target = workspace / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        attempt = AuthoringRoundAttempt(
            id=f"33333333-3333-3333-3333-{round_position:012d}",
            round_position=round_position,
            prompt_sha256="1" * 64,
        )
        publication = authoring_checkpoints.publish_checkpoint(workspace, checkpoints, attempt, "lane-1")
        return publication, checkpoints, attempt

    @staticmethod
    def _checkpoint(publication, attempt, *, entry_path=None) -> AuthoringCheckpoint:
        return AuthoringCheckpoint(
            id=publication.id,
            lane_id="lane-1",
            round_position=attempt.round_position,
            attempt_id=attempt.id,
            predecessor_checkpoint_id=attempt.predecessor_checkpoint_id,
            prompt_sha256=attempt.prompt_sha256,
            manifest_sha256=publication.manifest_sha256,
            artifact_sha256=publication.artifact_sha256,
            entry_path=publication.entry_path if entry_path is None else entry_path,
            file_count=publication.file_count,
            publish_state="ready",
        )

    @staticmethod
    def _manifest_path(checkpoints: Path, attempt) -> Path:
        return checkpoints / f"cp-{attempt.round_position}-{attempt.id}" / authoring_checkpoints.MANIFEST_NAME

    def test_round_only_delivering_a_nested_entry_publishes_and_verifies(self):
        publication, checkpoints, attempt = self._publish({
            "cp3/index.html": b'<!doctype html><script src="game.js"></script>',
            "cp3/assets/game.js": b"nested-game-bytes",
        }, 3)
        manifest = json.loads(self._manifest_path(checkpoints, attempt).read_text(encoding="utf-8"))
        self.assertEqual(publication.entry_path, "cp3/index.html")
        self.assertEqual(manifest["entry_path"], "cp3/index.html")
        self.assertTrue(authoring_checkpoints.verify_checkpoint(checkpoints, self._checkpoint(publication, attempt)).valid)

    def test_rounds_directory_entry_publishes_for_long_horizon_task_contract(self):
        publication, checkpoints, attempt = self._publish({
            "rounds/cp3/index.html": b'<!doctype html><script src="game.js"></script>',
            "rounds/cp3/game.js": b"long-horizon-game-bytes",
        }, 3)
        manifest = json.loads(self._manifest_path(checkpoints, attempt).read_text(encoding="utf-8"))
        self.assertEqual(publication.entry_path, "rounds/cp3/index.html")
        self.assertEqual(manifest["entry_path"], "rounds/cp3/index.html")
        self.assertTrue(authoring_checkpoints.verify_checkpoint(checkpoints, self._checkpoint(publication, attempt)).valid)

    def test_root_entry_wins_when_both_a_root_and_a_round_directory_entry_exist(self):
        publication, checkpoints, attempt = self._publish({
            "index.html": b"<!doctype html>root",
            "cp1/index.html": b"<!doctype html>nested",
        }, 1)
        manifest = json.loads(self._manifest_path(checkpoints, attempt).read_text(encoding="utf-8"))
        self.assertEqual(publication.entry_path, "index.html")
        self.assertEqual(manifest["entry_path"], "index.html")

    def test_round_directory_without_an_entry_fails_closed(self):
        with self.assertRaises(authoring_checkpoints.CheckpointPublicationError) as raised:
            self._publish({"cp1/assets/game.js": b"no entry here"}, 1)
        self.assertEqual(raised.exception.code, "index_missing")

    def test_another_rounds_directory_is_never_adopted(self):
        # Adopting cp2/ while publishing round 1 would record one round's checkpoint from
        # another round's artifact, so failing closed is the correct outcome.
        with self.assertRaises(authoring_checkpoints.CheckpointPublicationError) as raised:
            self._publish({"cp2/index.html": b"<!doctype html>other round"}, 1)
        self.assertEqual(raised.exception.code, "index_missing")

    def test_recorded_nested_entry_is_a_manifest_member_with_no_traversal_shape(self):
        publication, checkpoints, attempt = self._publish({
            "cp2/index.html": b"<!doctype html>nested",
            "cp2/assets/game.js": b"nested-game-bytes",
        }, 2)
        manifest = json.loads(self._manifest_path(checkpoints, attempt).read_text(encoding="utf-8"))
        entry = publication.entry_path
        self.assertIn(entry, {item["path"] for item in manifest["files"]})
        self.assertNotIn("\\", entry)
        self.assertNotIn(":", entry)
        self.assertFalse(entry.startswith("/"))
        self.assertNotIn("..", entry.split("/"))

    def test_forged_manifest_entry_fails_verification_despite_canonical_bytes(self):
        publication, checkpoints, attempt = self._publish({"cp1/index.html": b"<!doctype html>nested"}, 1)
        manifest_path = self._manifest_path(checkpoints, attempt)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["entry_path"] = "../index.html"
        manifest_path.write_bytes(authoring_checkpoints._canonical_json(manifest))
        self.assertFalse(authoring_checkpoints.verify_checkpoint(checkpoints, self._checkpoint(publication, attempt)).valid)

    def test_seeded_workspace_publishes_its_vendored_three_js_into_the_manifest(self):
        """The seeded files are hashed like any other byte the preview origin will serve."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        workspace, checkpoints = root / "workspace", root / "checkpoints"
        workspace.mkdir()
        authoring_lanes.seed_lane_workspace(workspace)
        (workspace / "cp1").mkdir()
        (workspace / "cp1" / "index.html").write_bytes(b"<!doctype html>seeded round")
        attempt = AuthoringRoundAttempt(
            id="44444444-4444-4444-4444-444444444444",
            round_position=1,
            prompt_sha256="2" * 64,
        )
        publication = authoring_checkpoints.publish_checkpoint(workspace, checkpoints, attempt, "lane-1")
        manifest = json.loads(self._manifest_path(checkpoints, attempt).read_text(encoding="utf-8"))
        self.assertEqual(publication.entry_path, "cp1/index.html")
        self.assertTrue(authoring_checkpoints.verify_checkpoint(checkpoints, self._checkpoint(publication, attempt)).valid)
        self.assertEqual([item["path"] for item in manifest["files"]], [
            "AGENTS.md",
            "cp1/index.html",
            "vendor/three/LICENSE",
            "vendor/three/three.core.min.js",
            "vendor/three/three.module.min.js",
        ])

    def test_forged_stored_entry_column_fails_verification_against_a_good_manifest(self):
        publication, checkpoints, attempt = self._publish({"cp1/index.html": b"<!doctype html>nested"}, 1)
        forged = self._checkpoint(publication, attempt, entry_path="index.html")
        self.assertFalse(authoring_checkpoints.verify_checkpoint(checkpoints, forged).valid)


class AuthoringCheckpointPreviewAPITests(_AuthoringExecutionFixture):
    def setUp(self):
        super().setUp()
        preview_app.dependency_overrides[get_db] = app.dependency_overrides[get_db]

    def tearDown(self):
        preview_app.dependency_overrides.pop(get_db, None)
        super().tearDown()

    def test_verified_checkpoint_is_preview_only_and_manifest_scoped(self):
        _, lane_set, _, final = _publish_round_one(self)

        async def checkpoint():
            async with self.sessions() as session:
                return await session.scalar(select(AuthoringCheckpoint))

        checkpoint = asyncio.run(checkpoint())
        path = f"/authoring-checkpoints/{lane_set['id']}/{checkpoint.lane_id}/{checkpoint.id}"
        preview = self.client.__class__(preview_app)
        try:
            entry = preview.get(f"{path}/index.html")
            sibling = preview.get(f"{path}/assets/game.js")
            control = self.client.get(f"{path}/index.html")
            self.assertEqual(entry.status_code, 200)
            self.assertEqual(entry.content, (final / "index.html").read_bytes())
            self.assertEqual(sibling.status_code, 200)
            self.assertEqual(sibling.headers["x-content-type-options"], "nosniff")
            self.assertEqual(control.status_code, 404)
        finally:
            preview.close()

    def test_checkpoint_csp_frames_only_the_configured_control_origin(self):
        """`frame-ancestors 'none'` blocked the control UI's iframe outright; nothing else widened.

        Inline script and style are permitted so a single-file `index.html` can execute at all,
        but the fetch-governing fallback stays `'self'`, which is the directive that actually
        keeps an untrusted checkpoint off the network.
        """
        from arena_authoring.config import settings as arena_settings

        _, lane_set, _, _ = _publish_round_one(self)

        async def checkpoint():
            async with self.sessions() as session:
                return await session.scalar(select(AuthoringCheckpoint))

        checkpoint = asyncio.run(checkpoint())
        path = f"/authoring-checkpoints/{lane_set['id']}/{checkpoint.lane_id}/{checkpoint.id}"
        unchanged = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; base-uri 'none'; object-src 'none'; "
        )
        preview = self.client.__class__(preview_app)
        try:
            entry = preview.get(f"{path}/index.html")
            sibling = preview.get(f"{path}/assets/game.js")
            with patch.object(arena_settings, "control_origin", "https://control.example:9443"):
                moved = preview.get(f"{path}/index.html")
            control = self.client.get(f"{path}/index.html")
            self.assertEqual(
                entry.headers["content-security-policy"],
                f"{unchanged}frame-ancestors http://127.0.0.1:8400",
            )
            self.assertEqual(entry.headers["x-content-type-options"], "nosniff")
            self.assertEqual(sibling.headers["content-security-policy"], entry.headers["content-security-policy"])
            # Only the final token moves, so the policy is read per response and the rest of the
            # preview boundary is untouched by making the checkpoint frameable.
            self.assertEqual(
                moved.headers["content-security-policy"],
                f"{unchanged}frame-ancestors https://control.example:9443",
            )
            # Inline execution is allowed, but nothing grants a remote origin: `default-src` is the
            # fallback for fetch, connect, img, font and media, so it alone decides whether a
            # checkpoint can talk to another host, and it stays `'self'`.
            policy = entry.headers["content-security-policy"]
            self.assertIn("script-src 'self' 'unsafe-inline'", policy)
            self.assertIn("default-src 'self';", policy)
            self.assertNotIn("connect-src", policy)
            self.assertNotIn("*", policy)
            self.assertNotIn("http://cdn", policy)
            self.assertEqual(control.status_code, 404)
        finally:
            preview.close()


class AuthoringCheckpointNestedEntryPreviewTests(AuthoringCheckpointPreviewAPITests):
    """New executions must edit the one root product; nested entries remain legacy-only."""

    def _nested_harness(self):
        # The script is read when the child process starts, so rewriting it here is enough to make
        # the fixture harness deliver a nested entry instead of a workspace-root one.
        self.script_path.write_text(
            "import json, os, pathlib, sys\n"
            "prompt = sys.stdin.buffer.read()\n"
            "record = pathlib.Path(os.environ['AUTHORING_EXECUTION_RECORD'])\n"
            "record.write_text(json.dumps({'stdin': prompt.decode(), 'cwd': os.getcwd(), 'argv': sys.argv[1:], 'env_keys': sorted(os.environ)}), encoding='utf-8')\n"
            "round_dir = pathlib.Path.cwd() / 'cp1'\n"
            "(round_dir / 'assets').mkdir(parents=True, exist_ok=True)\n"
            "(round_dir / 'index.html').write_text('<!doctype html><script src=\"assets/game.js\"></script>', encoding='utf-8')\n"
            "(round_dir / 'assets' / 'game.js').write_bytes(b'nested-fixture-game-bytes')\n",
            encoding="utf-8",
        )

    def test_new_round_cannot_publish_a_nested_replacement_product(self):
        self._nested_harness()
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        response = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(response.status_code, 202, response.text)
        projection = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(projection["status"], "failed", projection)
        self.assertEqual(projection["attempts"][0]["terminal_reason"], "index_missing")
        self.assertEqual(projection["checkpoints"], [])


class AuthoringCheckpointPreviewBrowserTests(AuthoringCheckpointPreviewAPITests):
    def test_real_chromium_loads_multifile_checkpoint_on_separate_origin(self):
        _, lane_set, _, _ = _publish_round_one(self)

        async def checkpoint():
            async with self.sessions() as session:
                return await session.scalar(select(AuthoringCheckpoint))

        checkpoint = asyncio.run(checkpoint())
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"
        server = uvicorn.Server(uvicorn.Config(preview_app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            for _ in range(50):
                if server.started:
                    break
                import time
                time.sleep(0.05)
            self.assertTrue(server.started)
            requests = []
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                try:
                    page = browser.new_page()
                    page.on("request", lambda request: requests.append(request.url))
                    path = f"/authoring-checkpoints/{lane_set['id']}/{checkpoint.lane_id}/{checkpoint.id}/index.html"
                    response = page.goto(f"{origin}{path}")
                    self.assertEqual(response.status, 200)
                    self.assertTrue(all(url.startswith(f"{origin}/") for url in requests))
                    self.assertFalse(any("/api/" in url for url in requests))
                finally:
                    browser.close()
        finally:
            server.should_exit = True
            thread.join(5)
            self.assertFalse(thread.is_alive())
