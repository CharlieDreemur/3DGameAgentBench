import asyncio
import json
import os
import shutil
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from arena_authoring.database import Base, get_db
from arena_authoring.main import app
from arena_authoring.routers import authoring_router
from arena_authoring.models import (
    AuthoringBatch,
    AuthoringBatchSource,
    AuthoringBatchTarget,
    DraftRound,
    DraftTask,
)
from arena_authoring.services import authoring_adapters, authoring_batch


def _write_game(root: Path, name: str, *, family: str = "round") -> Path:
    game = root / name
    game.mkdir(parents=True)
    for position in range(1, 6):
        filename = (
            f"round{position}_prompt.md"
            if family == "round"
            else f"c{position}_model_input.md"
        )
        (game / filename).write_text(
            f"Round {position}: build in C:\\legacy\\{name}\\round{position}",
            encoding="utf-8",
        )
    (game / "00_design.md").write_text("Shared design context", encoding="utf-8")
    (game / "root-input.json").write_text('{"fixture": true}', encoding="utf-8")
    (game / "assets").mkdir()
    (game / "assets" / "sprite.bin").write_bytes(b"sprite")
    (game / "seed").mkdir()
    (game / "seed" / "index.html").write_text("seed", encoding="utf-8")
    return game


class AuthoringBatchScannerTests(unittest.TestCase):
    def test_resume_cursor_stops_at_the_first_checkpoint_gap(self):
        self.assertEqual(
            authoring_batch._next_round_after_contiguous_checkpoints({1, 2, 4, 5}, 5),
            3,
        )
        self.assertEqual(
            authoring_batch._next_round_after_contiguous_checkpoints({1, 2, 3, 4, 5}, 5),
            6,
        )

    def test_existing_progress_is_inherited_only_for_mimo_or_opted_in_processes(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARENA_AUTHORING_RESUME_EXISTING", None)
            self.assertTrue(authoring_batch._resumes_existing_progress("mimo+mimo-x-pro-preview"))
            # A fresh model run must not inherit checkpoints from an older batch.
            self.assertFalse(authoring_batch._resumes_existing_progress("minimaxcli+minimax-m4"))
        with patch.dict(os.environ, {"ARENA_AUTHORING_RESUME_EXISTING": "1"}):
            self.assertTrue(authoring_batch._resumes_existing_progress("minimaxcli+minimax-m4"))

    def test_effective_round_prompt_keeps_one_shared_root_product(self):
        source = SimpleNamespace(game_key="G1", manifest_json={"workspace_roots": []})

        prompt = authoring_batch._effective_prompt(source, 4, "Add the next feature", [])

        self.assertIn("index.html in the workspace root", prompt)
        self.assertIn("Do not create per-round copies under rounds/cpN", prompt)
        self.assertNotIn("Create the playable deliverable at rounds/cp4/index.html", prompt)

    def test_launch_gate_spaces_new_target_admissions(self):
        async def exercise():
            gate = authoring_batch._LaunchGate(10)
            sleeps = []

            async def fake_sleep(delay):
                sleeps.append(delay)

            with (
                patch.object(authoring_batch.time, "monotonic", side_effect=[0.0, 0.0, 1.0, 10.0]),
                patch.object(authoring_batch.asyncio, "sleep", new=fake_sleep),
            ):
                await gate.wait_turn()
                await gate.wait_turn()
            return sleeps

        self.assertEqual(asyncio.run(exercise()), [9.0])

    def test_scanner_normalizes_both_prompt_families_and_preserves_payloads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "prompt-root"
            root.mkdir()
            first = _write_game(root, "alpha", family="round")
            _write_game(root, "beta", family="change")
            before = {
                path.relative_to(root).as_posix(): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            }

            resolved, collection_key, games = authoring_batch.scan_source_root(str(root))

            self.assertEqual(resolved, root.resolve())
            self.assertEqual(len(collection_key), 64)
            self.assertEqual([game.game_key for game in games], ["alpha", "beta"])
            self.assertEqual([game.round_count for game in games], [5, 5])
            self.assertEqual(games[0].prompt_files[0].relative, "round1_prompt.md")
            self.assertEqual(games[1].prompt_files[-1].relative, "c5_model_input.md")
            self.assertEqual(games[0].context_files[0].relative, "00_design.md")
            self.assertEqual(
                {item.relative for item in games[0].payload_files},
                {"root-input.json", "assets/sprite.bin", "seed/index.html"},
            )
            self.assertEqual(games[0].workspace_roots, ("assets", "root-input.json"))
            self.assertEqual(games[0].seed_root, "seed")
            self.assertEqual(games[0].warnings, ("legacy_workspace_paths",))
            self.assertTrue(first.is_dir())
            after = {
                path.relative_to(root).as_posix(): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            }
            self.assertEqual(after, before)

    def test_scanner_accepts_one_game_folder_directly(self):
        with tempfile.TemporaryDirectory() as temporary:
            collection = Path(temporary) / "prompt-root"
            game = _write_game(collection, "breakfast_table_dash_3d_817")

            resolved, direct_collection_key, games = authoring_batch.scan_source_root(str(game))
            parent_collection_key = authoring_batch.scan_source_root(str(collection))[1]

            self.assertEqual(resolved, game.resolve())
            self.assertEqual(direct_collection_key, parent_collection_key)
            self.assertEqual([item.game_key for item in games], ["breakfast_table_dash_3d_817"])

    def test_effective_prompt_targets_only_the_shared_root_product(self):
        source = SimpleNamespace(
            game_key="alpha",
            manifest_json={"workspace_roots": [], "seed_root": None},
        )

        prompt = authoring_batch._effective_prompt(source, 1, "Build the game.", [])

        self.assertIn("at index.html in the workspace root", prompt)
        self.assertIn("Do not create per-round copies", prompt)
        self.assertIn("response text is discarded", prompt)
        self.assertNotIn("rounds/cp1/index.html", prompt)

    def test_missing_product_continuation_demands_immediate_file_write(self):
        prompt = authoring_batch.authoring_execution._interrupted_continuation_prompt(
            "ORIGINAL",
            "index_missing",
        )

        self.assertIn("without creating index.html", prompt)
        self.assertIn("next tool call must create index.html", prompt)
        self.assertIn("Do not use read, search, shell", prompt)
        self.assertIn("ORIGINAL", prompt)

    def test_prompt_contract_version_invalidates_persisted_source_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "prompt-root"
            root.mkdir()
            _write_game(root, "alpha")

            first = authoring_batch.scan_source_root(str(root))[2][0].source_fingerprint
            with patch.object(
                authoring_batch,
                "BATCH_PROMPT_VERSION",
                authoring_batch.BATCH_PROMPT_VERSION + 1,
            ):
                second = authoring_batch.scan_source_root(str(root))[2][0].source_fingerprint

        self.assertNotEqual(first, second)

    def test_scanner_rejects_gaps_before_creating_any_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "prompt-root"
            game = root / "gap"
            game.mkdir(parents=True)
            for position in (1, 2, 4, 5, 6):
                (game / f"round{position}_prompt.md").write_text("prompt", encoding="utf-8")

            with self.assertRaisesRegex(authoring_batch.AuthoringBatchError, "source_round_sequence_invalid"):
                authoring_batch.scan_source_root(str(root))

    def test_terminal_projection_explains_parser_failure_and_recovery(self):
        batch = AuthoringBatch(
            id="batch-terminal",
            source_root="C:\\prompts",
            collection_key="fixture",
            parser_adapter_id="fixture-parser",
            target_adapter_ids_json=["fixture-target"],
            concurrency=1,
            status="failed",
            error_code="process_failed",
        )
        target = AuthoringBatchTarget(
            id="target-terminal",
            batch_id=batch.id,
            source_id="source",
            game_key="alpha",
            source_fingerprint="a" * 64,
            adapter_id="fixture-target",
            status="failed",
            current_round=0,
            total_rounds=5,
            error_code="process_failed",
        )

        lines, steps = authoring_batch._terminal_projection(batch, [target], {})

        self.assertIn("  parser retry=3/3 draft.json=missing", lines)
        self.assertIn("[FAILED] stage=draft_parse code=process_failed", lines)
        self.assertTrue(any("重新检测 Harness" in step for step in steps))


class AuthoringBatchAPITests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source_root = self.root / "prompt-root"
        self.source_root.mkdir()
        _write_game(self.source_root, "alpha")
        _write_game(self.source_root, "beta", family="change")
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{self.root / 'batch.db'}")
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

        async def setup_database():
            async with self.engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)

        async def override_get_db():
            async with self.sessions() as session:
                yield session

        asyncio.run(setup_database())
        app.dependency_overrides[get_db] = override_get_db
        self.batch_session_patch = patch.object(authoring_batch, "async_session", self.sessions)
        self.batch_session_patch.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.batch_session_patch.stop()
        app.dependency_overrides.pop(get_db, None)
        asyncio.run(self.engine.dispose())
        self.temporary_directory.cleanup()

    def _ready_draft(self, *, rounds: int = 8) -> DraftTask:
        async def create():
            async with self.sessions() as session:
                draft = DraftTask(title="Fighting game", revision=7, validation_status="ready")
                for position in range(1, rounds + 1):
                    round_item = DraftRound(
                        position=position,
                        turn_type="build" if position == 1 else "add",
                        prompt=f"Round {position}",
                    )
                    draft.rounds.append(round_item)
                session.add(draft)
                await session.commit()
                return draft

        return asyncio.run(create())

    def test_folder_picker_returns_selection_and_preserves_cancel(self):
        with patch.object(authoring_router, "_pick_local_directory", return_value=str(self.source_root)):
            selected = self.client.post("/api/drafts/folder-picker", json={"initial_path": None})
        with patch.object(authoring_router, "_pick_local_directory", return_value=None):
            cancelled = self.client.post("/api/drafts/folder-picker", json={
                "initial_path": str(self.source_root),
            })

        self.assertEqual(selected.status_code, 200, selected.text)
        self.assertEqual(selected.json(), {"path": str(self.source_root)})
        self.assertEqual(cancelled.status_code, 200, cancelled.text)
        self.assertEqual(cancelled.json(), {"path": None})

    def test_existing_draft_batch_runs_three_harnesses_through_all_eight_rounds(self):
        draft = self._ready_draft()
        # The fixture IDs are synthetic. Avoid probing the operator's installed CLIs.
        with patch.object(
            authoring_batch, "_ensure_dynamic_adapter_specs", new=AsyncMock()
        ), patch.object(
            authoring_batch, "_draft_adapter_is_eligible", new=AsyncMock(return_value=True)
        ), patch.object(authoring_batch, "schedule_batch") as schedule:
            response = self.client.post(f"/api/drafts/{draft.id}/batch-builds", json={
                "base_revision": 7,
                "target_adapter_ids": ["codex", "geminicli", "dsh"],
            })

        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["concurrency"], 3)
        self.assertEqual(body["target_adapter_ids"], ["codex", "geminicli", "dsh"])
        self.assertEqual(len(body["targets"]), 3)
        self.assertEqual({target["draft_id"] for target in body["targets"]}, {draft.id})
        self.assertEqual({target["total_rounds"] for target in body["targets"]}, {8})
        schedule.assert_called_once_with(body["id"])

    def test_existing_draft_batch_uses_draft_preparation_path(self):
        draft = self._ready_draft()

        async def exercise():
            with patch.object(
                authoring_batch, "_ensure_dynamic_adapter_specs", new=AsyncMock()
            ), patch.object(
                authoring_batch, "_draft_adapter_is_eligible", new=AsyncMock(return_value=True)
            ), patch.object(authoring_batch, "schedule_batch"):
                async with self.sessions() as session:
                    created = await authoring_batch.start_draft_batch(
                        session,
                        draft.id,
                        authoring_batch.AuthoringDraftBatchStartRequest(
                            base_revision=7,
                            target_adapter_ids=["codex", "geminicli", "dsh"],
                            through_round=8,
                        ),
                    )
            with patch.object(
                authoring_batch, "_prepare_draft_targets", new=AsyncMock()
            ) as prepare, patch.object(authoring_batch, "_run_target", new=AsyncMock()):
                await authoring_batch._run_batch(created["id"])
            return created, prepare

        created, prepare = asyncio.run(exercise())
        prepare.assert_awaited_once_with(created["id"], draft.id, ["codex", "geminicli", "dsh"])

    def test_start_freezes_sources_and_creates_game_harness_matrix(self):
        sandbox = self.root / "sandbox"
        with patch.object(authoring_batch.settings, "sandbox_dir", sandbox), patch.object(
            authoring_batch, "_adapter_is_eligible", new=AsyncMock(return_value=True)
        ), patch.object(authoring_batch, "schedule_batch") as schedule:
            response = self.client.post("/api/drafts/batches", json={
                "root_path": str(self.source_root),
                "parser_adapter_id": "fixture-parser",
                "target_adapter_ids": ["fixture-one", "fixture-two"],
                "game_keys": ["alpha", "beta"],
                "concurrency": 8,
                "through_round": 1,
            })

        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["status"], "queued")
        self.assertEqual(body["concurrency"], 8)
        self.assertEqual(len(body["targets"]), 4)
        self.assertEqual({item["total_rounds"] for item in body["targets"]}, {1})
        self.assertEqual(
            {(item["game_key"], item["adapter_id"]) for item in body["targets"]},
            {
                ("alpha", "fixture-one"), ("alpha", "fixture-two"),
                ("beta", "fixture-one"), ("beta", "fixture-two"),
            },
        )
        schedule.assert_called_once_with(body["id"])

        async def inspect_sources():
            async with self.sessions() as session:
                return list((await session.execute(select(AuthoringBatchSource))).scalars())

        sources = asyncio.run(inspect_sources())
        self.assertEqual(len(sources), 2)
        for source in sources:
            bundle = Path(source.bundle_path)
            self.assertTrue((bundle / "bundle.json").is_file())
            manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["source_fingerprint"], source.source_fingerprint)
            self.assertTrue((bundle / "content" / "root-input.json").is_file())
        self.assertFalse(any(path.name.startswith(".arena") for path in self.source_root.rglob("*")))

    def test_start_rejects_concurrency_below_one(self):
        response = self.client.post("/api/drafts/batches", json={
            "root_path": str(self.source_root),
            "parser_adapter_id": "fixture-parser",
            "target_adapter_ids": ["fixture-one"],
            "concurrency": 0,
        })

        self.assertEqual(response.status_code, 422, response.text)

    def test_passthrough_parser_imports_rounds_without_model_call(self):
        async def exercise():
            async with self.sessions() as session:
                with patch.object(authoring_batch.settings, "sandbox_dir", self.root / "sandbox"), patch.object(
                    authoring_batch, "_adapter_is_eligible", new=AsyncMock(return_value=True)
                ), patch.object(
                    authoring_batch, "_ensure_dynamic_adapter_specs", new=AsyncMock()
                ), patch.object(
                    authoring_batch.authoring_imports, "parse_document",
                    new=AsyncMock(side_effect=AssertionError("passthrough must not call the model")),
                ), patch.object(authoring_batch, "schedule_batch"):
                    await authoring_batch.start_batch(session, authoring_batch.AuthoringBatchStartRequest(
                        root_path=str(self.source_root),
                        parser_adapter_id=authoring_batch.PASSTHROUGH_PARSER_ID,
                        target_adapter_ids=["fixture-one"],
                        game_keys=["alpha"],
                        concurrency=1,
                    ))
                    source = (await session.execute(
                        select(AuthoringBatchSource).where(AuthoringBatchSource.game_key == "alpha")
                    )).scalar_one()
                    draft_id, _revision = await authoring_batch._ensure_source_draft(
                        source.id, authoring_batch.PASSTHROUGH_PARSER_ID,
                    )
                    draft = await session.get(DraftTask, draft_id)
                    rounds = (await session.execute(
                        select(DraftRound).where(DraftRound.draft_id == draft_id)
                        .order_by(DraftRound.position)
                    )).scalars().all()
                    snapshots = [
                        (item.position, item.turn_type, item.prompt)
                        for item in rounds
                    ]
                    return draft.validation_status, snapshots

        status, snapshots = asyncio.run(exercise())
        self.assertEqual(status, "ready")
        self.assertEqual([item[0] for item in snapshots], [0, 1, 2, 3, 4])
        self.assertEqual(snapshots[0][1], "build")
        self.assertEqual(snapshots[1][1], "modify")
        self.assertIn("Round 3", snapshots[2][2])

    def test_passthrough_import_accepts_single_round_game(self):
        """A scan-legal 1-round game must import instead of failing parsed_draft_invalid.

        """
        solo = self.source_root / "solo"
        solo.mkdir()
        (solo / "round1_prompt.md").write_text("Build the whole game in one round", encoding="utf-8")

        async def exercise():
            async with self.sessions() as session:
                with patch.object(authoring_batch.settings, "sandbox_dir", self.root / "sandbox"), patch.object(
                    authoring_batch, "_adapter_is_eligible", new=AsyncMock(return_value=True)
                ), patch.object(
                    authoring_batch, "_ensure_dynamic_adapter_specs", new=AsyncMock()
                ), patch.object(authoring_batch, "schedule_batch"):
                    await authoring_batch.start_batch(session, authoring_batch.AuthoringBatchStartRequest(
                        root_path=str(self.source_root),
                        parser_adapter_id=authoring_batch.PASSTHROUGH_PARSER_ID,
                        target_adapter_ids=["fixture-one"],
                        game_keys=["solo"],
                        concurrency=1,
                    ))
                    source = (await session.execute(
                        select(AuthoringBatchSource).where(AuthoringBatchSource.game_key == "solo")
                    )).scalar_one()
                    draft_id, _revision = await authoring_batch._ensure_source_draft(
                        source.id, authoring_batch.PASSTHROUGH_PARSER_ID,
                    )
                    draft = await session.get(DraftTask, draft_id)
                    rounds = (await session.execute(
                        select(DraftRound).where(DraftRound.draft_id == draft_id).order_by(DraftRound.position)
                    )).scalars().all()
                    return draft.validation_status, [(item.position, item.turn_type, item.prompt) for item in rounds]

        status, rounds = asyncio.run(exercise())
        self.assertEqual(status, "ready")
        self.assertEqual(len(rounds), 1)
        self.assertEqual(rounds[0][1], "build")
        self.assertIn("Build the whole game in one round", rounds[0][2])

    def test_batch_prepare_failure_isolated_to_its_target(self):
        async def exercise():
            async with self.sessions() as session:
                with patch.object(authoring_batch.settings, "sandbox_dir", self.root / "sandbox"), patch.object(
                    authoring_batch, "_adapter_is_eligible", new=AsyncMock(return_value=True)
                ), patch.object(
                    authoring_batch, "_ensure_dynamic_adapter_specs", new=AsyncMock()
                ), patch.object(authoring_batch, "schedule_batch"):
                    created = await authoring_batch.start_batch(session, authoring_batch.AuthoringBatchStartRequest(
                        root_path=str(self.source_root),
                        parser_adapter_id="fixture-parser",
                        target_adapter_ids=["fixture-one"],
                        game_keys=["alpha"],
                        concurrency=1,
                    ))
            with patch.object(
                authoring_batch,
                "_prepare_game_targets",
                new=AsyncMock(side_effect=authoring_batch.AuthoringBatchError("fixture_failure")),
            ):
                await authoring_batch._run_batch(created["id"])
            async with self.sessions() as session:
                batch = await authoring_batch.get_batch(session, created["id"])
                target = await session.scalar(select(AuthoringBatchTarget))
                return batch, target

        batch, target = asyncio.run(exercise())
        self.assertEqual(batch["status"], "partial")
        self.assertIsNone(batch["error_code"])
        self.assertEqual(target.status, "failed")
        self.assertEqual(target.error_code, "fixture_failure")
        self.assertIn("[FAILED] stage=draft_parse code=fixture_failure", batch["terminal_log"])
        self.assertTrue(any("重新检测 Harness" in step for step in batch["recovery_steps"]))

    def test_batch_prepare_failure_does_not_abort_other_games(self):
        async def exercise():
            async with self.sessions() as session:
                with patch.object(authoring_batch.settings, "sandbox_dir", self.root / "sandbox"), patch.object(
                    authoring_batch, "_adapter_is_eligible", new=AsyncMock(return_value=True)
                ), patch.object(
                    authoring_batch, "_ensure_dynamic_adapter_specs", new=AsyncMock()
                ), patch.object(authoring_batch, "schedule_batch"):
                    created = await authoring_batch.start_batch(session, authoring_batch.AuthoringBatchStartRequest(
                        root_path=str(self.source_root),
                        parser_adapter_id="fixture-parser",
                        target_adapter_ids=["fixture-one"],
                        concurrency=2,
                    ))
            events = []

            async def prepare(_batch_id, source_id, _adapter_ids):
                async with self.sessions() as session:
                    source = await session.get(AuthoringBatchSource, source_id)
                    if source.game_key == "alpha":
                        raise authoring_batch.AuthoringBatchError("fixture_failure")

            async def run(target_id, _semaphore, *_args):
                events.append(target_id)
                await authoring_batch._set_target(target_id, status="completed", finished_at=authoring_batch._now())

            with patch.object(authoring_batch, "_prepare_game_targets", side_effect=prepare), patch.object(
                authoring_batch, "_run_target", side_effect=run
            ):
                await authoring_batch._run_batch(created["id"])
            async with self.sessions() as session:
                targets = list((await session.execute(select(AuthoringBatchTarget).where(
                    AuthoringBatchTarget.batch_id == created["id"],
                ).order_by(AuthoringBatchTarget.game_key))).scalars())
                batch = await authoring_batch.get_batch(session, created["id"])
                return batch, targets, events

        batch, targets, events = asyncio.run(exercise())
        self.assertEqual(batch["status"], "partial")
        self.assertEqual([(target.game_key, target.status, target.error_code) for target in targets], [
            ("alpha", "failed", "fixture_failure"),
            ("beta", "completed", None),
        ])
        self.assertEqual(len(events), 1)

    def test_batch_starts_each_game_before_preparing_the_next_with_one_worker(self):
        async def exercise():
            async with self.sessions() as session:
                with patch.object(authoring_batch.settings, "sandbox_dir", self.root / "sandbox"), patch.object(
                    authoring_batch, "_adapter_is_eligible", new=AsyncMock(return_value=True)
                ), patch.object(authoring_batch, "schedule_batch"):
                    created = await authoring_batch.start_batch(session, authoring_batch.AuthoringBatchStartRequest(
                        root_path=str(self.source_root),
                        parser_adapter_id="fixture-parser",
                        target_adapter_ids=["fixture-one"],
                        game_keys=["alpha", "beta"],
                        concurrency=1,
                    ))
            target_games = {item["id"]: item["game_key"] for item in created["targets"]}
            events: list[str] = []

            async def prepare(_batch_id, source_id, _adapter_ids):
                async with self.sessions() as session:
                    source = await session.get(AuthoringBatchSource, source_id)
                    events.append(f"prepare:{source.game_key}")

            async def run(target_id, _semaphore, *_args):
                events.append(f"run:{target_games[target_id]}")

            with patch.object(authoring_batch, "_prepare_game_targets", side_effect=prepare), patch.object(
                authoring_batch, "_run_target", side_effect=run
            ):
                await authoring_batch._run_batch(created["id"])
            return events

        events = asyncio.run(exercise())
        self.assertEqual(events, ["prepare:alpha", "run:alpha", "prepare:beta", "run:beta"])

    def test_startup_recovery_finishes_a_previously_cancelled_batch(self):
        async def exercise():
            with patch.object(authoring_batch.settings, "sandbox_dir", self.root / "sandbox"), patch.object(
                authoring_batch, "_adapter_is_eligible", new=AsyncMock(return_value=True)
            ), patch.object(authoring_batch, "schedule_batch"):
                async with self.sessions() as session:
                    created = await authoring_batch.start_batch(session, authoring_batch.AuthoringBatchStartRequest(
                        root_path=str(self.source_root),
                        parser_adapter_id="fixture-parser",
                        target_adapter_ids=["fixture-one"],
                        game_keys=["alpha"],
                        concurrency=1,
                    ))
                    await authoring_batch.cancel_batch(session, created["id"])
                await authoring_batch.recover_batches()
                async with self.sessions() as session:
                    return await authoring_batch.get_batch(session, created["id"])

        batch = asyncio.run(exercise())
        self.assertEqual(batch["status"], "cancelled")
        self.assertEqual(batch["targets"][0]["status"], "cancelled")
        self.assertEqual(batch["targets"][0]["error_code"], "batch_cancelled")

    def test_startup_recovery_reloads_dynamic_adapter_catalog_before_scheduling(self):
        async def exercise():
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root),
                    collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["zcode+GLM-5.3-Flash"],
                    concurrency=6,
                    status="running",
                )
                session.add(batch)
                await session.commit()
                batch_id = batch.id
            with patch.object(
                authoring_batch,
                "_ensure_dynamic_adapter_specs",
                new=AsyncMock(),
            ) as ensure, patch.object(authoring_batch, "schedule_batch") as schedule:
                await authoring_batch.recover_batches()
            return batch_id, ensure.await_args, schedule.call_args

        batch_id, adapter_args, schedule_args = asyncio.run(exercise())
        self.assertEqual(
            adapter_args.args[0],
            ["fixture-parser", "zcode+GLM-5.3-Flash"],
        )
        self.assertEqual(schedule_args.args[0], batch_id)

    def test_interrupted_batch_target_resumes_instead_of_restarting_the_round(self):
        async def exercise():
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root),
                    collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["fixture-one"],
                    concurrency=1,
                    status="running",
                )
                session.add(batch)
                await session.flush()
                target = AuthoringBatchTarget(
                    batch_id=batch.id,
                    source_id="source",
                    game_key="alpha",
                    source_fingerprint="0" * 64,
                    adapter_id="fixture-one",
                    status="running",
                    draft_id="draft",
                    lane_set_id="lane-set",
                    lane_id="lane",
                    total_rounds=1,
                )
                session.add(target)
                await session.commit()

            interrupted = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "interrupted",
                    "next_round_position": 1,
                    "state_generation": 2,
                    "attempts": [{"terminal_reason": "interrupted"}],
                    "checkpoints": [],
                }],
            }
            completed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "succeeded",
                    "next_round_position": 2,
                    "state_generation": 3,
                    "attempts": [],
                    "checkpoints": [{
                        "round_position": 1,
                        "publish_state": "ready",
                        "preview_url": "/preview",
                    }],
                }],
            }
            with patch.object(authoring_batch, "_cancel_requested", new=AsyncMock(return_value=False)), patch.object(
                authoring_batch.authoring_execution,
                "get_lane_execution_projection",
                new=AsyncMock(side_effect=(interrupted, completed)),
            ), patch.object(
                authoring_batch.authoring_execution, "resume_lane", new=AsyncMock()
            ) as resume, patch.object(
                authoring_batch.authoring_execution, "start_round_attempt", new=AsyncMock()
            ) as start, patch.object(authoring_batch, "POLL_SECONDS", 0):
                await authoring_batch._run_target(target.id, asyncio.Semaphore(1))
            return resume.await_count, start.await_count

        resume_count, start_count = asyncio.run(exercise())
        self.assertEqual(resume_count, 1)
        self.assertEqual(start_count, 0)

    def test_failed_target_in_a_new_batch_resumes_its_exact_session(self):
        async def exercise():
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root),
                    collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["fixture-one"],
                    concurrency=1,
                    status="running",
                )
                session.add(batch)
                await session.flush()
                target = AuthoringBatchTarget(
                    batch_id=batch.id,
                    source_id="source",
                    game_key="alpha",
                    source_fingerprint="0" * 64,
                    adapter_id="fixture-one",
                    status="queued",
                    draft_id="draft",
                    lane_set_id="lane-set",
                    lane_id="lane",
                    total_rounds=1,
                )
                session.add(target)
                await session.commit()

            failed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "failed",
                    "next_round_position": 1,
                    "state_generation": 2,
                    "attempts": [{"terminal_reason": "process_failed"}],
                    "checkpoints": [],
                }],
            }
            completed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "succeeded",
                    "next_round_position": 2,
                    "state_generation": 3,
                    "attempts": [],
                    "checkpoints": [{
                        "round_position": 1,
                        "publish_state": "ready",
                        "preview_url": "/preview",
                        "published_at": None,
                    }],
                }],
            }
            with patch.object(
                authoring_batch,
                "_cancel_requested",
                new=AsyncMock(return_value=False),
            ), patch.object(
                authoring_batch.authoring_execution,
                "get_lane_execution_projection",
                new=AsyncMock(side_effect=(failed, completed)),
            ), patch.object(
                authoring_batch.authoring_execution,
                "resume_lane",
                new=AsyncMock(),
            ) as resume, patch.object(
                authoring_batch.authoring_execution,
                "start_round_attempt",
                new=AsyncMock(),
            ) as start:
                await authoring_batch._run_target(target.id, asyncio.Semaphore(1))
            return resume.await_count, start.await_count

        self.assertEqual(asyncio.run(exercise()), (1, 0))

    def test_current_target_retries_exact_session_then_reconstructs_it(self):
        async def exercise():
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root),
                    collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["fixture-one"],
                    concurrency=1,
                    status="running",
                )
                session.add(batch)
                await session.flush()
                target = AuthoringBatchTarget(
                    batch_id=batch.id,
                    source_id="source",
                    game_key="alpha",
                    source_fingerprint="0" * 64,
                    adapter_id="fixture-one",
                    status="running",
                    draft_id="draft",
                    lane_set_id="lane-set",
                    lane_id="lane",
                    total_rounds=1,
                    started_at=authoring_batch._now(),
                )
                session.add(target)
                await session.commit()

            failed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "failed",
                    "next_round_position": 1,
                    "state_generation": 2,
                    "attempts": [{
                        "attempt_ordinal": 1,
                        "terminal_reason": "index_missing",
                    }],
                    "checkpoints": [],
                }],
            }
            failed_again = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "failed",
                    "next_round_position": 1,
                    "state_generation": 3,
                    "attempts": [{
                        "attempt_ordinal": 2,
                        "terminal_reason": "index_missing",
                    }],
                    "checkpoints": [],
                }],
            }
            completed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "succeeded",
                    "next_round_position": 2,
                    "state_generation": 4,
                    "attempts": [],
                    "checkpoints": [{
                        "round_position": 1,
                        "publish_state": "ready",
                        "preview_url": "/preview",
                        "published_at": None,
                    }],
                }],
            }
            with patch.object(
                authoring_batch,
                "_cancel_requested",
                new=AsyncMock(return_value=False),
            ), patch.object(
                authoring_batch.authoring_execution,
                "get_lane_execution_projection",
                new=AsyncMock(side_effect=(failed, failed_again, completed)),
            ), patch.object(
                authoring_batch.authoring_execution,
                "resume_lane",
                new=AsyncMock(),
            ) as resume, patch.object(authoring_batch, "POLL_SECONDS", 0):
                await authoring_batch._run_target(target.id, asyncio.Semaphore(1))
            async with self.sessions() as session:
                persisted = await session.get(AuthoringBatchTarget, target.id)
                return (
                    resume.await_count,
                    resume.await_args_list[0].kwargs["force_session_reconstruction"],
                    resume.await_args_list[1].kwargs["force_session_reconstruction"],
                    persisted.status,
                )

        self.assertEqual(asyncio.run(exercise()), (2, False, True, "completed"))

    def test_resumed_target_completes_with_prior_and_batch_fresh_checkpoints(self):
        async def exercise():
            started_at = authoring_batch._now()
            persisted_started_at = started_at.replace(tzinfo=None)
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root),
                    collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["fixture-one"],
                    concurrency=1,
                    status="running",
                )
                session.add(batch)
                await session.flush()
                target = AuthoringBatchTarget(
                    batch_id=batch.id,
                    source_id="source",
                    game_key="alpha",
                    source_fingerprint="0" * 64,
                    adapter_id="fixture-one",
                    status="running",
                    draft_id="draft",
                    lane_set_id="lane-set",
                    lane_id="lane",
                    total_rounds=3,
                    started_at=started_at,
                )
                session.add(target)
                await session.commit()

            completed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "succeeded",
                    "active_attempt_id": None,
                    "next_round_position": 4,
                    "state_generation": 8,
                    "attempts": [],
                    "checkpoints": [
                        {
                            "round_position": position,
                            "publish_state": "ready",
                            "preview_url": f"/checkpoint/{position}/index.html",
                            "published_at": (
                                persisted_started_at - timedelta(hours=1)
                                if position < 3
                                else persisted_started_at + timedelta(minutes=1)
                            ),
                        }
                        for position in range(1, 4)
                    ],
                }],
            }
            with patch.object(
                authoring_batch,
                "_cancel_requested",
                new=AsyncMock(return_value=False),
            ), patch.object(
                authoring_batch.authoring_execution,
                "get_lane_execution_projection",
                new=AsyncMock(return_value=completed),
            ):
                await authoring_batch._run_target(target.id, asyncio.Semaphore(1))
            async with self.sessions() as session:
                target = await session.get(AuthoringBatchTarget, target.id)
                return target.status, target.current_round, target.error_code

        self.assertEqual(asyncio.run(exercise()), ("completed", 3, None))

    def test_orphaned_active_attempt_resumes_before_releasing_target_slot(self):
        async def exercise():
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root),
                    collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["fixture-one"],
                    concurrency=1,
                    status="running",
                )
                session.add(batch)
                await session.flush()
                target = AuthoringBatchTarget(
                    batch_id=batch.id,
                    source_id="source",
                    game_key="alpha",
                    source_fingerprint="0" * 64,
                    adapter_id="fixture-one",
                    status="running",
                    draft_id="draft",
                    lane_set_id="lane-set",
                    lane_id="lane",
                    total_rounds=1,
                )
                session.add(target)
                await session.commit()

            active = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "running",
                    "active_attempt_id": "orphan-attempt",
                    "next_round_position": 1,
                    "state_generation": 2,
                    "attempts": [{"terminal_reason": None}],
                    "checkpoints": [],
                }],
            }
            interrupted = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "interrupted",
                    "active_attempt_id": None,
                    "next_round_position": 1,
                    "state_generation": 3,
                    "attempts": [{"terminal_reason": "runner_lost"}],
                    "checkpoints": [],
                }],
            }
            completed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane",
                    "status": "succeeded",
                    "active_attempt_id": None,
                    "next_round_position": 2,
                    "state_generation": 4,
                    "attempts": [{"terminal_reason": None}],
                    "checkpoints": [{
                        "round_position": 1,
                        "publish_state": "ready",
                        "preview_url": "/checkpoint/index.html",
                        "published_at": None,
                    }],
                }],
            }
            with patch.object(authoring_batch, "_cancel_requested", new=AsyncMock(return_value=False)), patch.object(
                authoring_batch.authoring_execution,
                "get_lane_execution_projection",
                new=AsyncMock(side_effect=(active, interrupted, completed)),
            ), patch.object(
                authoring_batch.authoring_execution,
                "recover_orphaned_attempt",
                new=AsyncMock(return_value="interrupted"),
            ) as recover, patch.object(
                authoring_batch.authoring_execution,
                "resume_lane",
                new=AsyncMock(),
            ) as resume, patch.object(authoring_batch, "POLL_SECONDS", 0):
                await authoring_batch._run_target(target.id, asyncio.Semaphore(1))
            return recover.await_count, resume.await_count

        self.assertEqual(asyncio.run(exercise()), (1, 1))

    def test_orphaned_cancellation_is_not_resumed(self):
        async def exercise():
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root),
                    collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["fixture-one"],
                    concurrency=1,
                    status="running",
                )
                session.add(batch)
                await session.flush()
                target = AuthoringBatchTarget(
                    batch_id=batch.id, source_id="source", game_key="alpha",
                    source_fingerprint="0" * 64, adapter_id="fixture-one",
                    status="running", draft_id="draft", lane_set_id="lane-set",
                    lane_id="lane", total_rounds=1,
                )
                session.add(target)
                await session.commit()

            cancelling = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane", "status": "cancelling",
                    "active_attempt_id": "orphan-attempt", "next_round_position": 1,
                    "state_generation": 2, "attempts": [{"terminal_reason": None}],
                    "checkpoints": [],
                }],
            }
            cancelled = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane", "status": "cancelled",
                    "active_attempt_id": None, "next_round_position": 1,
                    "state_generation": 3,
                    "attempts": [{"terminal_reason": "cancelled"}],
                    "checkpoints": [],
                }],
            }
            with patch.object(authoring_batch, "_cancel_requested", new=AsyncMock(return_value=False)), patch.object(
                authoring_batch.authoring_execution,
                "get_lane_execution_projection",
                new=AsyncMock(side_effect=(cancelling, cancelled)),
            ), patch.object(
                authoring_batch.authoring_execution,
                "recover_orphaned_attempt",
                new=AsyncMock(return_value="cancelled"),
            ), patch.object(
                authoring_batch.authoring_execution, "resume_lane", new=AsyncMock(),
            ) as resume, patch.object(
                authoring_batch.authoring_execution, "start_round_attempt", new=AsyncMock(),
            ) as start, patch.object(authoring_batch, "POLL_SECONDS", 0):
                await authoring_batch._run_target(target.id, asyncio.Semaphore(1))
            return resume.await_count, start.await_count

        self.assertEqual(asyncio.run(exercise()), (0, 0))

    def test_non_resumable_orphan_failure_is_not_relaunched(self):
        async def exercise():
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root), collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["fixture-one"], concurrency=1,
                    status="running",
                )
                session.add(batch)
                await session.flush()
                target = AuthoringBatchTarget(
                    batch_id=batch.id, source_id="source", game_key="alpha",
                    source_fingerprint="0" * 64, adapter_id="fixture-one",
                    status="running", draft_id="draft", lane_set_id="lane-set",
                    lane_id="lane", total_rounds=1,
                )
                session.add(target)
                await session.commit()

            active = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane", "status": "running",
                    "active_attempt_id": "cursor-orphan", "next_round_position": 1,
                    "state_generation": 2, "attempts": [{"terminal_reason": None}],
                    "checkpoints": [],
                }],
            }
            failed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane", "status": "failed",
                    "active_attempt_id": None, "next_round_position": 1,
                    "state_generation": 3,
                    "attempts": [{"terminal_reason": "runner_lost"}],
                    "checkpoints": [],
                }],
            }
            with patch.object(authoring_batch, "_cancel_requested", new=AsyncMock(return_value=False)), patch.object(
                authoring_batch.authoring_execution,
                "get_lane_execution_projection",
                new=AsyncMock(side_effect=(active, failed)),
            ), patch.object(
                authoring_batch.authoring_execution,
                "recover_orphaned_attempt",
                new=AsyncMock(return_value="failed"),
            ), patch.object(
                authoring_batch.authoring_execution, "resume_lane", new=AsyncMock(),
            ) as resume, patch.object(
                authoring_batch.authoring_execution, "start_round_attempt", new=AsyncMock(),
            ) as start, patch.object(authoring_batch, "POLL_SECONDS", 0):
                await authoring_batch._run_target(target.id, asyncio.Semaphore(1))
            return resume.await_count, start.await_count

        self.assertEqual(asyncio.run(exercise()), (0, 0))

    def test_recovered_target_does_not_relaunch_runner_lost_failure(self):
        async def exercise():
            async with self.sessions() as session:
                batch = AuthoringBatch(
                    source_root=str(self.source_root), collection_key="fixture",
                    parser_adapter_id="fixture-parser",
                    target_adapter_ids_json=["fixture-one"], concurrency=1,
                    status="queued",
                )
                session.add(batch)
                await session.flush()
                target = AuthoringBatchTarget(
                    batch_id=batch.id, source_id="source", game_key="alpha",
                    source_fingerprint="0" * 64, adapter_id="fixture-one",
                    status="queued", draft_id="draft", lane_set_id="lane-set",
                    lane_id="lane", total_rounds=1, started_at=authoring_batch._now(),
                )
                session.add(target)
                await session.commit()

            failed = {
                "draft_revision": 4,
                "lanes": [{
                    "lane_id": "lane", "status": "failed",
                    "active_attempt_id": None, "next_round_position": 1,
                    "state_generation": 3,
                    "attempts": [{"terminal_reason": "runner_lost"}],
                    "checkpoints": [],
                }],
            }
            with patch.object(authoring_batch, "_cancel_requested", new=AsyncMock(return_value=False)), patch.object(
                authoring_batch.authoring_execution,
                "get_lane_execution_projection",
                new=AsyncMock(return_value=failed),
            ), patch.object(
                authoring_batch.authoring_execution, "resume_lane", new=AsyncMock(),
            ) as resume, patch.object(
                authoring_batch.authoring_execution, "start_round_attempt", new=AsyncMock(),
            ) as start:
                await authoring_batch._run_target(target.id, asyncio.Semaphore(1))
            return resume.await_count, start.await_count

        self.assertEqual(asyncio.run(exercise()), (0, 0))

    def test_repeated_prepare_installs_bundle_without_overwriting_authored_workspace(self):
        async def exercise():
            sandbox = self.root / "sandbox"
            with patch.object(authoring_batch.settings, "sandbox_dir", sandbox), patch.object(
                authoring_batch, "_adapter_is_eligible", new=AsyncMock(return_value=True)
            ), patch.object(authoring_batch, "schedule_batch"):
                async with self.sessions() as session:
                    created = await authoring_batch.start_batch(session, authoring_batch.AuthoringBatchStartRequest(
                        root_path=str(self.source_root),
                        parser_adapter_id="codex+gpt-5.6-sol",
                        target_adapter_ids=["codex+gpt-5.6-sol"],
                        game_keys=["alpha"],
                        concurrency=1,
                    ))
                    source = await session.scalar(select(AuthoringBatchSource).where(
                        AuthoringBatchSource.game_key == "alpha"
                    ))
                    parsed = {
                        "title": "alpha",
                        "rounds": [{
                            "turn_type": "build" if position == 1 else "add",
                            "prompt": f"Round {position}",
                        } for position in range(1, 6)],
                    }
                    await authoring_batch._create_source_draft(session, source, parsed)
                availability = SimpleNamespace(eligible=True, version="codex fixture")
                with patch.object(
                    authoring_batch.authoring_adapters,
                    "authoring_adapter_status",
                    new=AsyncMock(return_value=availability),
                ):
                    await authoring_batch._prepare_game_targets(
                        created["id"], source.id, ["codex+gpt-5.6-sol"]
                    )
                    async with self.sessions() as session:
                        target = await session.get(
                            AuthoringBatchTarget, created["targets"][0]["id"]
                        )
                        lane_root = sandbox / "authoring-lanes" / target.lane_set_id / "lane-1"
                    (lane_root / "workspace" / "index.html").write_text(
                        "authored checkpoint", encoding="utf-8"
                    )
                    await authoring_batch._prepare_game_targets(
                        created["id"], source.id, ["codex+gpt-5.6-sol"]
                    )
                    installed_bundle = lane_root / "state" / "source-bundle"
                    conflicting_bundle = self.root / "conflicting-source-bundle"
                    shutil.copytree(installed_bundle, conflicting_bundle)
                    conflict_manifest = conflicting_bundle / "bundle.json"
                    conflict_manifest.write_bytes(conflict_manifest.read_bytes() + b"\n")
                    original_manifest = (installed_bundle / "bundle.json").read_bytes()
                    with self.assertRaisesRegex(
                        authoring_batch.authoring_lanes.LaneSetupError,
                        "source_bundle_conflict",
                    ):
                        authoring_batch.authoring_lanes.install_lane_source_bundle(
                            target.lane_set_id,
                            1,
                            conflicting_bundle,
                        )
                    self.assertEqual(
                        (installed_bundle / "bundle.json").read_bytes(),
                        original_manifest,
                    )
                async with self.sessions() as session:
                    target = await session.get(AuthoringBatchTarget, created["targets"][0]["id"])
                    lane_root = sandbox / "authoring-lanes" / target.lane_set_id / "lane-1"
                    return target, lane_root

        target, lane_root = asyncio.run(exercise())
        self.assertEqual(target.status, "queued")
        self.assertIsNotNone(target.draft_id)
        self.assertIsNotNone(target.lane_id)
        self.assertTrue((lane_root / "state" / "source-bundle" / "bundle.json").is_file())
        self.assertEqual(
            (lane_root / "workspace" / "index.html").read_text(encoding="utf-8"),
            "authored checkpoint",
        )
        authoring_batch.authoring_execution._reset_workspace(lane_root / "workspace")
        self.assertEqual(
            (lane_root / "workspace" / "root-input.json").read_text(encoding="utf-8"),
            '{"fixture": true}',
        )
        self.assertEqual(
            (lane_root / "workspace" / "assets" / "sprite.bin").read_bytes(),
            b"sprite",
        )
        self.assertEqual(
            (lane_root / "workspace" / "index.html").read_text(encoding="utf-8"),
            "seed",
        )


class GeminiAuthoringAdapterTests(unittest.TestCase):
    def test_gemini_cli_is_registered_for_authoring_only(self):
        spec = authoring_adapters.get_authoring_adapter_spec("geminicli+default")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.binary, "gemini")
        self.assertEqual(spec.execution_mode, "acp_process")
        self.assertEqual(spec.prompt_transport, "stdin")
        self.assertIsNone(spec.prompt_flag)
        self.assertEqual(spec.argv, ("--acp",))
        self.assertIn("GEMINI_API_KEY", spec.environment_allowlist)
        self.assertIn("GEMINI_CLI_TRUST_WORKSPACE", spec.environment_allowlist)

    def test_gemini_38_flash_is_registered_with_fixed_acp_model(self):
        spec = authoring_adapters.get_authoring_adapter_spec(
            "geminicli+gemini-3.8-flash"
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec.binary, "gemini")
        self.assertEqual(spec.execution_mode, "acp_process")
        self.assertEqual(spec.argv, (
            "--model", "gemini-3.8-flash",
            "--approval-mode", "yolo",
            "--acp",
        ))
        self.assertIsNone(spec.acp_model_id)
        self.assertEqual(spec.selected_model_id, "gemini-3.8-flash")
        self.assertIn("GEMINI_API_KEY", spec.environment_allowlist)
        self.assertIn("GOOGLE_GEMINI_BASE_URL", spec.environment_allowlist)
        self.assertIn("GEMINI_CLI_TRUST_WORKSPACE", spec.environment_allowlist)


if __name__ == "__main__":
    unittest.main()
