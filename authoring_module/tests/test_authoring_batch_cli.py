import asyncio
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from arena_authoring import cli as authoring_batch_cli


class _SessionContext:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, exc_type, exc, traceback):
        return False


def _sessions():
    return _SessionContext()


def _batch(status: str) -> dict:
    return {
        "id": "batch-1",
        "source_root": "C:/prompts",
        "parser_adapter_id": "geminicli+default",
        "target_adapter_ids": ["geminicli+default"],
        "concurrency": 2,
        "status": status,
        "cancel_requested": False,
        "error_code": None,
        "created_at": None,
        "started_at": None,
        "finished_at": None,
        "targets": [{
            "id": "target-1",
            "game_key": "game-one",
            "source_fingerprint": "fingerprint",
            "adapter_id": "geminicli+default",
            "status": status,
            "draft_id": "draft-1",
            "lane_set_id": "lane-set-1",
            "lane_id": "lane-1",
            "current_round": 5 if status == "completed" else 0,
            "total_rounds": 5,
            "error_code": None,
            "started_at": None,
            "finished_at": None,
        }],
    }


class AuthoringBatchCliTests(unittest.TestCase):
    def test_import_accepts_all_games_and_multiple_harnesses(self):
        parser = authoring_batch_cli.build_parser()
        args = parser.parse_args([
            "import",
            "C:/prompts",
            "--harness",
            "geminicli+default",
            "codex+gpt-5.6-sol",
            "--concurrency",
            "12",
            "--through-round",
            "1",
        ])

        self.assertEqual(args.command, "import")
        self.assertEqual(args.harnesses, ["geminicli+default", "codex+gpt-5.6-sol"])
        self.assertEqual(args.games, [])
        self.assertEqual(args.concurrency, 12)
        self.assertEqual(args.through_round, 1)
        import_parser = next(
            action for action in parser._actions
            if isinstance(action, authoring_batch_cli.argparse._SubParsersAction)
        ).choices["import"]
        self.assertIn("after round N", import_parser.format_help())
        self.assertNotIn("checkpoint N", import_parser.format_help())
        self.assertNotIn("--json", import_parser.format_help())

    def test_concurrency_rejects_values_below_one(self):
        with self.assertRaises(authoring_batch_cli.argparse.ArgumentTypeError):
            authoring_batch_cli._positive_int("0")

    def test_import_default_concurrency_is_eight(self):
        args = authoring_batch_cli.build_parser().parse_args([
            "import",
            "C:/prompts",
            "--harness",
            "geminicli+default",
        ])
        self.assertEqual(args.concurrency, 8)

    def test_scan_calls_batch_service_directly(self):
        args = SimpleNamespace(root_path="C:/prompts", json=True)
        result = {
            "root_path": "C:/prompts",
            "collection_key": "key",
            "game_count": 1,
            "round_count": 5,
            "games": [],
        }
        output = io.StringIO()

        async def exercise():
            with patch.object(authoring_batch_cli, "async_session", _sessions), patch.object(
                authoring_batch_cli.authoring_batch,
                "scan_batch_sources",
                new=AsyncMock(return_value=result),
            ) as scan:
                code = await authoring_batch_cli._command_scan(args, output)
                return code, scan

        code, scan = asyncio.run(exercise())

        self.assertEqual(code, 0)
        scan.assert_awaited_once()
        self.assertEqual(scan.await_args.args[1], "C:/prompts")
        self.assertIn('"game_count": 1', output.getvalue())

    def test_import_defaults_to_passthrough_parser_and_waits(self):
        args = SimpleNamespace(
            root_path="C:/prompts",
            parser=None,
            harnesses=["geminicli+default"],
            games=[],
            concurrency=2,
            through_round=1,
        )
        output = io.StringIO()

        async def exercise():
            with patch.object(authoring_batch_cli, "async_session", _sessions), patch.object(
                authoring_batch_cli.authoring_batch,
                "start_batch",
                new=AsyncMock(return_value=_batch("queued")),
            ) as start, patch.object(
                authoring_batch_cli,
                "_wait_for_terminal",
                new=AsyncMock(return_value=_batch("completed")),
            ) as wait, patch.object(
                authoring_batch_cli.authoring_results,
                "materialize_batch_results",
                new=AsyncMock(return_value=[Path("/tmp/OUTPUT_DATA/game/adapter/batch-1")]),
            ) as materialize:
                code = await authoring_batch_cli._command_import(args, output)
                return code, start, wait, materialize

        code, start, wait, materialize = asyncio.run(exercise())

        self.assertEqual(code, 0)
        request = start.await_args.args[1]
        self.assertEqual(request.parser_adapter_id, authoring_batch_cli.authoring_batch.PASSTHROUGH_PARSER_ID)
        self.assertEqual(request.target_adapter_ids, ["geminicli+default"])
        self.assertEqual(request.game_keys, [])
        self.assertEqual(request.through_round, 1)
        wait.assert_awaited_once()
        self.assertFalse(wait.await_args.kwargs["quiet"])
        materialize.assert_awaited_once()
        self.assertIn("Batch batch-1 started with 1 targets.", output.getvalue())
        self.assertIn(f"Result: {Path('/tmp/OUTPUT_DATA/game/adapter/batch-1')}", output.getvalue())

    def test_import_ctrl_c_stops_runners_and_finalizes_batch(self):
        args = SimpleNamespace(
            root_path="C:/prompts",
            parser=None,
            harnesses=["geminicli+default"],
            games=[],
            concurrency=1,
            through_round=None,
        )

        async def exercise():
            with patch.object(authoring_batch_cli, "async_session", _sessions), patch.object(
                authoring_batch_cli.authoring_batch,
                "start_batch",
                new=AsyncMock(return_value=_batch("queued")),
            ), patch.object(
                authoring_batch_cli,
                "_wait_for_terminal",
                new=AsyncMock(side_effect=asyncio.CancelledError),
            ), patch.object(
                authoring_batch_cli.authoring_batch,
                "cancel_batch",
                new=AsyncMock(),
            ) as cancel, patch.object(
                authoring_batch_cli.authoring_batch,
                "shutdown_batches",
                new=AsyncMock(),
            ) as shutdown_batches, patch.object(
                authoring_batch_cli.authoring_execution,
                "shutdown_authoring_execution",
                new=AsyncMock(),
            ) as shutdown_execution, patch.object(
                authoring_batch_cli.authoring_batch,
                "finalize_batch_cancellation",
                new=AsyncMock(),
            ) as finalize, patch.object(
                authoring_batch_cli.authoring_results,
                "materialize_batch_results",
                new=AsyncMock(return_value=[]),
            ) as materialize:
                with self.assertRaises(asyncio.CancelledError):
                    await authoring_batch_cli._command_import(args, io.StringIO())
                return cancel, shutdown_batches, shutdown_execution, finalize, materialize

        cancel, shutdown_batches, shutdown_execution, finalize, materialize = asyncio.run(exercise())
        cancel.assert_awaited_once()
        shutdown_batches.assert_awaited_once()
        shutdown_execution.assert_awaited_once()
        finalize.assert_awaited_once()
        materialize.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
