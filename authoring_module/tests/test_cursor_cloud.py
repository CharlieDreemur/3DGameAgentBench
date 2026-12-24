import asyncio
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import httpx

from arena_authoring.services import cursor_cloud


class CursorCloudClientTests(unittest.TestCase):
    def test_create_follow_up_and_sse_stream_use_durable_agent(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"items": [
                    {"id": "composer-2", "displayName": "Composer 2"},
                    {"id": "claude-thinking", "displayName": "Claude Thinking"},
                ]})
            if request.url.path == "/v1/agents":
                return httpx.Response(200, json={
                    "agent": {"id": "bc-agent"},
                    "run": {"id": "run-one"},
                })
            if request.url.path == "/v1/agents/bc-agent/runs" and request.method == "POST":
                return httpx.Response(200, json={"run": {"id": "run-two"}})
            if request.url.path.endswith("/stream"):
                stream = (
                    'event: assistant\ndata: {"text":"Built."}\n\n'
                    'event: result\ndata: {"status":"FINISHED","text":"Done."}\n\n'
                    'event: done\ndata: {}\n\n'
                )
                return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})
            return httpx.Response(404)

        async def run():
            http = httpx.AsyncClient(
                base_url=cursor_cloud.API_BASE,
                auth=("secret", ""),
                transport=httpx.MockTransport(handler),
            )
            client = cursor_cloud.CursorCloudClient("secret", client=http)
            self.assertEqual(await client.list_models(), (
                ("composer-2", "Composer 2"),
                ("claude-thinking", "Claude Thinking"),
            ))
            agent_id, run_id = await client.create_agent("round one", "composer-2")
            self.assertEqual((agent_id, run_id), ("bc-agent", "run-one"))
            self.assertEqual(await client.create_run(agent_id, "round two"), "run-two")
            events = []
            self.assertEqual(await client.stream_run(agent_id, "run-two", lambda kind, data: events.append((kind, data))), "FINISHED")
            await http.aclose()
            return events

        events = asyncio.run(run())
        self.assertEqual([kind for kind, _ in events], ["assistant", "result", "done"])
        create_payload = json.loads(next(request.content for request in requests if request.url.path == "/v1/agents"))
        self.assertNotIn("repos", create_payload)
        self.assertEqual(create_payload["mode"], "agent")
        self.assertEqual(create_payload["model"], {"id": "composer-2"})


class CursorCloudArtifactTests(unittest.TestCase):
    def _archive(self, entries: dict[str, bytes]) -> bytes:
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            for name, payload in entries.items():
                archive.writestr(name, payload)
        return output.getvalue()

    def test_cloud_prompt_requires_one_shared_root_product(self):
        prompt = cursor_cloud.cloud_prompt("add the next feature", 2)
        self.assertIn("Modify index.html and its supporting assets in place", prompt)
        self.assertIn("current product tree at the archive root", prompt)
        self.assertNotIn("build this round at rounds/cp2", prompt)

    def test_shared_product_replaces_the_local_workspace(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / "lane" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "index.html").write_text("old", encoding="utf-8")
            (workspace / "removed.txt").write_text("old", encoding="utf-8")
            (workspace / "AGENTS.md").write_text("runner contract", encoding="utf-8")
            (workspace / "vendor" / "three").mkdir(parents=True)
            (workspace / "vendor" / "three" / "three.module.min.js").write_text(
                "runner-owned three", encoding="utf-8",
            )
            payload = self._archive({
                "index.html": b"new",
                "assets/game.js": b"game",
                "AGENTS.md": b"untrusted replacement",
            })
            cursor_cloud.extract_round_artifact(payload, workspace, 2, 1024)
            self.assertEqual((workspace / "index.html").read_text(), "new")
            self.assertEqual((workspace / "assets" / "game.js").read_text(), "game")
            self.assertFalse((workspace / "removed.txt").exists())
            self.assertEqual((workspace / "AGENTS.md").read_text(), "runner contract")
            self.assertEqual(
                (workspace / "vendor" / "three" / "three.module.min.js").read_text(),
                "runner-owned three",
            )

    def test_failed_promotion_restores_the_previous_workspace_when_backup_rename_also_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / "lane" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "index.html").write_text("old", encoding="utf-8")
            (workspace / "keep.txt").write_text("keep", encoding="utf-8")
            payload = self._archive({"index.html": b"new"})
            real_replace = cursor_cloud.os.replace

            def fail_new_and_backup_promotion(source, destination):
                source = Path(source)
                if source.name.startswith("cursor-workspace-"):
                    raise OSError("new workspace promotion failed")
                if source.name.startswith("cursor-workspace-backup-"):
                    raise OSError("backup rename failed")
                return real_replace(source, destination)

            with patch.object(cursor_cloud.os, "replace", side_effect=fail_new_and_backup_promotion):
                with self.assertRaises(cursor_cloud.CursorCloudError):
                    cursor_cloud.extract_round_artifact(payload, workspace, 2, 1024)

            self.assertEqual((workspace / "index.html").read_text(encoding="utf-8"), "old")
            self.assertEqual((workspace / "keep.txt").read_text(encoding="utf-8"), "keep")

    def test_parent_path_and_wrong_round_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / "lane" / "workspace"
            workspace.mkdir(parents=True)
            for name in ("../../../escape.txt", "rounds/cp1/index.html"):
                with self.subTest(name=name), self.assertRaises(cursor_cloud.CursorCloudError):
                    cursor_cloud.extract_round_artifact(self._archive({name: b"bad"}), workspace, 2, 1024)

    def test_historical_rebuild_refuses_an_unseeded_fresh_agent(self):
        async def exercise():
            with tempfile.TemporaryDirectory() as temporary:
                workspace = Path(temporary) / "lane" / "workspace"
                workspace.mkdir(parents=True)
                cursor_cloud._write_agent_id(workspace, "bc-old-agent")
                client = MagicMock()
                client.create_agent = AsyncMock()
                client.create_run = AsyncMock()
                client.close = AsyncMock()
                with patch.object(cursor_cloud, "api_key", return_value="secret"), patch.object(
                    cursor_cloud, "CursorCloudClient", return_value=client,
                ):
                    with self.assertRaisesRegex(
                        cursor_cloud.CursorCloudError,
                        "cursor_rebuild_predecessor_unavailable",
                    ):
                        await cursor_cloud.run_round(
                            workspace, "replay through cp1", 2, 1024, 1024,
                            lambda _output: None, lambda _remote: None,
                            fresh_session=True,
                        )
                client.create_agent.assert_not_awaited()
                client.create_run.assert_not_awaited()
                self.assertEqual(cursor_cloud._read_agent_id(workspace), "bc-old-agent")

        asyncio.run(exercise())

    def test_ambiguous_follow_up_response_adopts_the_new_remote_run_without_reposting(self):
        async def exercise():
            with tempfile.TemporaryDirectory() as temporary:
                workspace = Path(temporary) / "lane" / "workspace"
                workspace.mkdir(parents=True)
                cursor_cloud._write_cursor_state(workspace, "bc-agent", "run-old")
                payload = self._archive({"index.html": b"continued"})
                client = MagicMock()
                client.create_run = AsyncMock(
                    side_effect=cursor_cloud.CursorCloudError("cursor_backend_request_failed")
                )
                client.get_agent_latest_run = AsyncMock(return_value="run-new")
                client.stream_run = AsyncMock(return_value="FINISHED")
                client.download_round_artifact = AsyncMock(return_value=payload)
                client.close = AsyncMock()
                with patch.object(cursor_cloud, "api_key", return_value="secret"), patch.object(
                    cursor_cloud, "CursorCloudClient", return_value=client,
                ):
                    result = await cursor_cloud.run_round(
                        workspace, "round two", 2, 1024, 1024,
                        lambda _output: None, lambda _remote: None,
                    )

                self.assertEqual(result[0], 0)
                client.create_run.assert_awaited_once()
                client.stream_run.assert_awaited_once_with("bc-agent", "run-new", ANY)
                self.assertEqual(cursor_cloud._read_cursor_state(workspace), ("bc-agent", "run-new"))

        asyncio.run(exercise())

    def test_ambiguous_initial_response_recovers_the_client_named_agent_without_reposting(self):
        async def exercise():
            with tempfile.TemporaryDirectory() as temporary:
                workspace = Path(temporary) / "lane" / "workspace"
                workspace.mkdir(parents=True)
                payload = self._archive({"index.html": b"initial"})
                client = MagicMock()
                client.create_agent = AsyncMock(
                    side_effect=cursor_cloud.CursorCloudError("cursor_backend_request_failed")
                )
                client.get_agent_latest_run = AsyncMock(return_value="run-initial")
                client.stream_run = AsyncMock(return_value="FINISHED")
                client.download_round_artifact = AsyncMock(return_value=payload)
                client.close = AsyncMock()
                with patch.object(cursor_cloud, "api_key", return_value="secret"), patch.object(
                    cursor_cloud, "CursorCloudClient", return_value=client,
                ):
                    result = await cursor_cloud.run_round(
                        workspace, "round one", 1, 1024, 1024,
                        lambda _output: None, lambda _remote: None,
                    )

                self.assertEqual(result[0], 0)
                client.create_agent.assert_awaited_once()
                requested_agent_id = client.create_agent.await_args.kwargs["agent_id"]
                self.assertTrue(requested_agent_id.startswith("bc-"))
                client.stream_run.assert_awaited_once_with(requested_agent_id, "run-initial", ANY)
                self.assertEqual(
                    cursor_cloud._read_cursor_state(workspace),
                    (requested_agent_id, "run-initial"),
                )

        asyncio.run(exercise())

    def test_unaccepted_initial_request_can_be_manually_retried_with_the_same_idempotency_id(self):
        async def exercise():
            with tempfile.TemporaryDirectory() as temporary:
                workspace = Path(temporary) / "lane" / "workspace"
                workspace.mkdir(parents=True)
                payload = self._archive({"index.html": b"initial"})
                calls = 0

                async def create_agent(_prompt, _model, *, agent_id):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise cursor_cloud.CursorCloudError("cursor_backend_request_failed")
                    return agent_id, "run-initial"

                client = MagicMock()
                client.create_agent = AsyncMock(side_effect=create_agent)
                client.create_run = AsyncMock()
                client.get_agent_latest_run = AsyncMock(return_value=None)
                client.stream_run = AsyncMock(return_value="FINISHED")
                client.download_round_artifact = AsyncMock(return_value=payload)
                client.close = AsyncMock()
                with patch.object(cursor_cloud, "api_key", return_value="secret"), patch.object(
                    cursor_cloud, "CursorCloudClient", return_value=client,
                ):
                    with self.assertRaisesRegex(
                        cursor_cloud.CursorCloudError, "cursor_backend_request_failed",
                    ):
                        await cursor_cloud.run_round(
                            workspace, "round one", 1, 1024, 1024,
                            lambda _output: None, lambda _remote: None,
                        )
                    requested_agent_id = cursor_cloud._read_agent_id(workspace)
                    self.assertTrue(cursor_cloud._read_creation_pending(workspace))

                    result = await cursor_cloud.run_round(
                        workspace, "round one", 1, 1024, 1024,
                        lambda _output: None, lambda _remote: None,
                    )

                self.assertEqual(result[0], 0)
                self.assertEqual(client.create_agent.await_count, 2)
                self.assertEqual(
                    [call.kwargs["agent_id"] for call in client.create_agent.await_args_list],
                    [requested_agent_id, requested_agent_id],
                )
                client.create_run.assert_not_awaited()
                self.assertFalse(cursor_cloud._read_creation_pending(workspace))
                self.assertEqual(
                    cursor_cloud._read_cursor_state(workspace),
                    (requested_agent_id, "run-initial"),
                )

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
