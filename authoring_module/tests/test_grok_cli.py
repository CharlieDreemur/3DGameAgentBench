import unittest
from pathlib import Path

from arena_authoring.services.grok_cli import (
    grok_session_exists,
    grok_session_uuid,
    native_session_args,
)


class GrokCliSessionTests(unittest.TestCase):
    def test_uuid_passthrough_and_stable_hash(self):
        raw = "11111111-1111-1111-1111-111111111111"
        self.assertEqual(grok_session_uuid(raw), raw)
        hashed = grok_session_uuid("lane-branch-not-a-uuid")
        self.assertEqual(hashed, grok_session_uuid("lane-branch-not-a-uuid"))
        self.assertNotEqual(hashed, raw)

    def test_create_then_resume_for_existing_workspace_session(self, tmp_path=None):
        workspace = Path(self.id())
        # pathlib-only temp dir via TemporaryDirectory would also work; keep this
        # test hermetic with an explicit sessions root.
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as raw:
            root = Path(raw)
            workspace = root / "ws"
            workspace.mkdir()
            session_id = "11111111-1111-1111-1111-111111111111"
            create = native_session_args(
                binary="grok",
                session_id_flag="--session-id",
                native_session_id=session_id,
                workspace=workspace,
                adapter_id="grokbuild+grok-4.6",
                sessions_root=root / "sessions",
            )
            self.assertEqual(create, ["--session-id", session_id])
            from urllib.parse import quote

            stored = root / "sessions" / quote(str(workspace.resolve()), safe="") / session_id
            stored.mkdir(parents=True)
            self.assertTrue(grok_session_exists(session_id, workspace, sessions_root=root / "sessions"))
            resume = native_session_args(
                binary="grok",
                session_id_flag="--session-id",
                native_session_id=session_id,
                workspace=workspace,
                adapter_id="grokbuild+grok-4.6",
                sessions_root=root / "sessions",
            )
            self.assertEqual(resume, ["--resume", session_id])

    def test_non_grok_keeps_original_session_flag(self):
        args = native_session_args(
            binary="qoderclicn",
            session_id_flag="--session-id",
            native_session_id="session-123",
            workspace=Path("."),
            adapter_id="qoderclicn+default",
        )
        self.assertEqual(args, ["--session-id", "session-123"])
