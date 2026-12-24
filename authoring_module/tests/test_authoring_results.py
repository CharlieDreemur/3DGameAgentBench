import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from arena_authoring.config import settings
from arena_authoring.database import Base
from arena_authoring.models import AuthoringBatch, AuthoringBatchTarget
from arena_authoring.services import authoring_results


class AuthoringResultsTests(unittest.TestCase):
    def test_terminal_target_materializes_game_named_result(self):
        async def exercise(root: Path):
            engine = create_async_engine(f"sqlite+aiosqlite:///{root / 'test.db'}")
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(engine, expire_on_commit=False)
            async with session_factory() as db:
                db.add(AuthoringBatch(
                    id="run-1",
                    source_root="/input/breakfast_table_dash_3d_817",
                    collection_key="c" * 64,
                    parser_adapter_id="parser",
                    target_adapter_ids_json=["geminicli+gemini-3.8-flash"],
                    concurrency=1,
                    status="completed",
                ))
                db.add(AuthoringBatchTarget(
                    id="target-1",
                    batch_id="run-1",
                    source_id="source-1",
                    game_key="breakfast_table_dash_3d_817",
                    source_fingerprint="f" * 64,
                    adapter_id="geminicli+gemini-3.8-flash",
                    status="completed",
                    current_round=9,
                    total_rounds=9,
                ))
                await db.commit()
                with patch.object(settings, "authoring_results_dir", root / "OUTPUT_DATA"):
                    destination = await authoring_results.materialize_target_result(db, "target-1")
            await engine.dispose()
            return destination

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = asyncio.run(exercise(root))
            self.assertEqual(
                destination,
                (
                    root
                    / "OUTPUT_DATA"
                    / "breakfast_table_dash_3d_817"
                    / "geminicli+gemini-3.8-flash"
                    / "run-1"
                ).resolve(),
            )
            run = json.loads((destination / "run.json").read_text(encoding="utf-8"))
            usage = json.loads((destination / "token-usage.json").read_text(encoding="utf-8"))

        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["game_name"], "breakfast_table_dash_3d_817")
        self.assertEqual(usage["status"], "unavailable")
        self.assertIsNone(run["token_usage"]["timing"])

    def test_acp_target_exports_token_totals_elapsed_and_output_speed_in_run_json(self):
        from arena_authoring.models import (
            AuthoringLane,
            AuthoringLaneSet,
            AuthoringRoundAttempt,
            DraftTask,
        )
        from arena_authoring.services import authoring_execution

        async def exercise(root: Path):
            engine = create_async_engine(f"sqlite+aiosqlite:///{root / 'test.db'}")
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(engine, expire_on_commit=False)
            async with session_factory() as db:
                lane_set_id = "11111111-1111-4111-8111-111111111111"
                attempt_id = "22222222-2222-4222-8222-222222222222"
                db.add(DraftTask(id="draft-1", title="Neon Probe", revision=1, validation_status="ready"))
                db.add(AuthoringLaneSet(
                    id=lane_set_id, draft_id="draft-1", draft_revision=1,
                    frozen_snapshot_json={"rounds": []}, initialization_state="ready",
                ))
                db.add(AuthoringLane(
                    id="lane-1", lane_set_id=lane_set_id, ordinal=1, label="Neon",
                    adapter_id="agy+gemini-4-neon", adapter_version="1.5.21",
                    adapter_snapshot_json={
                        "execution_mode": "acp_process",
                        "display_name": "Antigravity CLI + Gemini 4 Neon (XHigh)",
                        "binary": "agy",
                        "probe": {"version": "1.5.21"},
                        "selected_model_provider": "google-antigravity",
                        "selected_model_id": "gemini-4-neon",
                        "acp_model_id": "gemini-4-neon",
                        "acp_thought_level": "xhigh",
                    },
                    generation_parameters_json={},
                    environment_policy_id="local-trusted-acp-agy",
                    workspace_namespace="ws-ns-1",
                    state_namespace="st-ns-1",
                    log_namespace="lg-ns-1",
                    checkpoint_namespace="cp-ns-1",
                ))
                db.add(AuthoringRoundAttempt(
                    id=attempt_id, lane_id="lane-1", round_position=1, attempt_ordinal=1,
                    status="succeeded", prompt_sha256="a" * 64,
                    adapter_id="agy+gemini-4-neon", adapter_version="1.5.21",
                    generation_parameters_json={}, environment_policy_id="local-trusted-acp-agy",
                    owner_token="owner-1",
                ))
                db.add(AuthoringBatch(
                    id="run-agy",
                    source_root="/input/neon_probe",
                    collection_key="c" * 64,
                    parser_adapter_id="parser",
                    target_adapter_ids_json=["agy+gemini-4-neon"],
                    concurrency=1,
                    status="completed",
                ))
                db.add(AuthoringBatchTarget(
                    id="target-agy",
                    batch_id="run-agy",
                    source_id="source-1",
                    game_key="demo_game",
                    source_fingerprint="f" * 64,
                    adapter_id="agy+gemini-4-neon",
                    draft_id="draft-1",
                    lane_set_id=lane_set_id,
                    lane_id="lane-1",
                    status="completed",
                    current_round=1,
                    total_rounds=1,
                ))
                await db.commit()
                with patch.object(settings, "sandbox_dir", root / "sandbox"), patch.object(
                    settings, "authoring_results_dir", root / "OUTPUT_DATA",
                ):
                    log_path = authoring_execution._attempt_log_path(lane_set_id, 1, attempt_id)
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_path.write_text("\n".join(json.dumps(item) for item in (
                        {"type": "arena_user_message", "content": "r1", "ts_ms": 1_000},
                        {"type": "acp_turn_start", "session_id": "s1", "ts_ms": 2_000},
                        {"type": "acp_session_update", "ts_ms": 7_000,
                         "update": {"sessionUpdate": "tool_call", "status": "in_progress", "toolCallId": "t1"}},
                        {"type": "acp_session_update", "ts_ms": 9_000,
                         "update": {"sessionUpdate": "tool_call_update", "status": "completed", "toolCallId": "t1"}},
                        {"type": "acp_session_update", "ts_ms": 12_000,
                         "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Done"}}},
                        {"type": "acp_turn_complete", "ts_ms": 12_000,
                         "usage": {"inputTokens": 1000, "outputTokens": 400, "thoughtTokens": 150, "cachedReadTokens": 500, "totalTokens": 1900}},
                    )) + "\n", encoding="utf-8")
                    destination = await authoring_results.materialize_target_result(db, "target-agy")
            await engine.dispose()
            return (
                json.loads((destination / "run.json").read_text(encoding="utf-8")),
                json.loads((destination / "token-usage.json").read_text(encoding="utf-8")),
            )

        with tempfile.TemporaryDirectory() as temporary:
            run, usage = asyncio.run(exercise(Path(temporary)))

        self.assertEqual(run["elapsed_seconds"], 11.0)
        self.assertEqual(run["elapsed_by_round"], {"1": 11.0})
        self.assertEqual(run["harness_run"]["acp_model_id"], "gemini-4-neon")
        self.assertEqual(run["harness_run"]["acp_thought_level"], "xhigh")
        self.assertEqual(run["token_usage"]["status"], "reported")
        self.assertEqual(run["token_usage"]["totals"]["output_tokens"], 400)
        self.assertEqual(run["token_usage"]["totals"]["cache_read_tokens"], 500)
        self.assertEqual(run["token_usage"]["totals"]["reasoning_tokens"], 150)
        # 10s prompt turn minus 2s tool call = 8s inference -> 400 / 8 = 50.0 tok/s
        self.assertEqual(run["token_usage"]["timing"]["output_tokens_per_second"], 50.0)
        self.assertEqual(usage["timing"]["output_tokens_per_second"], 50.0)


if __name__ == "__main__":
    unittest.main()
