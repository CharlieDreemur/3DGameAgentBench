"""The mcode wrapper must survive the harness's per-round workspace replacement.

``_restore_checkpoint`` replaces the whole ``workspace/`` tree with a copy of the previous
checkpoint, and checkpoints exclude ``.arena``.  Session state written inside the workspace
therefore disappears before round 2, which silently turned every round into a fresh mcode
session.  These tests pin the state to the lane directory beside the workspace and prove the
saved session id reaches the next invocation as ``--session``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WRAPPER = Path(__file__).resolve().parents[1] / "arena_authoring" / "scripts" / "mcode_session_wrapper.py"

STUB = """#!/usr/bin/env python3
import json, os, sys
with open(os.environ["STUB_ARGV_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
shot = int(os.environ.get("STUB_COUNT_FILE", "0"))
session = os.environ["STUB_SESSION"] + f"-{shot}"
print(json.dumps({"type": "exec.result", "status": "succeeded", "sessionId": session,
                  "durationMs": 1200, "usage": {"inputTokens": 10, "outputTokens": 20,
                  "totalTokens": 30, "cacheReadTokens": 0}}))
"""


class WrapperSessionStateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="mcode-wrapper-"))
        self.lane = self.root / "lane-1"
        self.workspace = self.lane / "workspace"
        self.workspace.mkdir(parents=True)
        (self.lane / ".arena").mkdir()
        self.stub = self.root / "stub-mcode"
        self.stub.write_text(STUB, encoding="utf-8")
        self.stub.chmod(0o755)
        self.argv_log = self.root / "argv.jsonl"
        self.env = {
            **os.environ,
            "MCODE_BIN": str(self.stub),
            "STUB_ARGV_LOG": str(self.argv_log),
            "STUB_SESSION": "mvs_test",
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _run(self, round_position: int) -> dict:
        result = subprocess.run(
            [sys.executable, str(WRAPPER), "exec", "--permission", "full",
             "--output-format", "json", "--model", "custom_provider:minimax-m4/MiniMax-M4",
             f"round {round_position} prompt"],
            cwd=self.workspace, capture_output=True, text=True, env=self.env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.strip().splitlines()[-1])

    def _restore_like_harness(self) -> None:
        """Mirror _promote_workspace: the workspace is replaced, the lane dir is not."""
        replacement = self.lane / "state" / "workspace.restore"
        replacement.mkdir(parents=True)
        shutil.rmtree(self.workspace)
        os.replace(replacement, self.workspace)

    def test_session_survives_workspace_replacement(self) -> None:
        first = self._run(1)
        self.assertTrue((self.lane / ".arena-mcode" / "mcode-session.json").is_file())
        self.assertFalse((self.workspace / ".arena-mcode").exists())

        self._restore_like_harness()
        second = self._run(2)

        argv_round_one, argv_round_two = [
            json.loads(line) for line in self.argv_log.read_text(encoding="utf-8").splitlines()
        ]
        self.assertNotIn("--session", argv_round_one)
        session_id = json.loads(
            (self.lane / ".arena-mcode" / "mcode-session.json").read_text(encoding="utf-8")
        )["session_id"]
        self.assertEqual(session_id, second["sessionId"])
        self.assertIn("--session", argv_round_two)
        self.assertEqual(argv_round_two[argv_round_two.index("--session") + 1], first["sessionId"])
        # The prompt stays the last positional argument, after --session.
        self.assertEqual(argv_round_two[-1], "round 2 prompt")

    def test_rounds_ledger_records_real_usage(self) -> None:
        self._run(1)
        self._run(2)
        rows = [
            json.loads(line)
            for line in (self.lane / ".arena-mcode" / "mcode-rounds.jsonl")
            .read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([row["status"] for row in rows], ["succeeded", "succeeded"])
        self.assertEqual([row["usage"]["outputTokens"] for row in rows], [20, 20])
        self.assertEqual([row["duration_ms"] for row in rows], [1200, 1200])

    def test_legacy_workspace_state_is_still_honoured(self) -> None:
        legacy = self.workspace / ".arena"
        legacy.mkdir()
        (legacy / "mcode-session.json").write_text(
            json.dumps({"session_id": "mvs_legacy"}) + "\n", encoding="utf-8")
        self._run(1)
        argv = json.loads(self.argv_log.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(argv[argv.index("--session") + 1], "mvs_legacy")


if __name__ == "__main__":
    unittest.main()
