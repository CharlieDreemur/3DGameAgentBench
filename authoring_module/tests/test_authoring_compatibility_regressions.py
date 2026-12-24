import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from arena_authoring.config import AuthoringAdapterSpec
from arena_authoring.models import AuthoringRoundAttempt
from arena_authoring.services import authoring_checkpoints, authoring_lanes


class AuthoringAdapterSnapshotTests(unittest.TestCase):
    @staticmethod
    def _spec():
        return AuthoringAdapterSpec(
            id="adapter",
            display_name="Adapter",
            kind="local_trusted",
            binary="adapter",
            argv=(),
            prompt_transport="stdin",
            cwd_binding="workspace",
            environment_policy_id="policy",
            environment_allowlist=(),
            version_probe_argv=("--version",),
            generation_parameters={},
            capabilities={},
            acp_thought_level="high",
        )

    def test_missing_acp_thought_level_defaults_to_none_for_legacy_adapters(self):
        values = asdict(self._spec())
        values.pop("acp_thought_level")
        snapshot = authoring_lanes._adapter_snapshot(SimpleNamespace(**values), "1.0.0")
        self.assertIsNone(snapshot["acp_thought_level"])

    def test_acp_thought_level_preserves_the_normal_spec_value(self):
        snapshot = authoring_lanes._adapter_snapshot(self._spec(), "1.0.0")
        self.assertEqual(snapshot["acp_thought_level"], "high")


class AuthoringCheckpointWorkspaceExclusionTests(unittest.TestCase):
    def test_runner_arena_tree_is_not_published_with_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            workspace, checkpoints = root / "workspace", root / "checkpoints"
            workspace.mkdir()
            files = {
                "AGENTS.md": b"workspace notes",
                "assets/game.js": b"game bytes",
                "index.html": b"<!doctype html><script src=\"assets/game.js\"></script>",
                "vendor/three/three.module.min.js": b"three bytes",
                ".arena/chrome-for-testing": b"runner launcher",
                ".arena/cache/state.json": b"runner state",
            }
            for relative, payload in files.items():
                target = workspace / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            attempt = AuthoringRoundAttempt(
                id="55555555-5555-5555-5555-555555555555",
                round_position=1,
                prompt_sha256="3" * 64,
            )

            publication = authoring_checkpoints.publish_checkpoint(workspace, checkpoints, attempt, "lane-1")

            final = checkpoints / f"cp-{attempt.round_position}-{attempt.id}"
            manifest = json.loads((final / authoring_checkpoints.MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertEqual([item["path"] for item in manifest["files"]], [
                "AGENTS.md",
                "assets/game.js",
                "index.html",
                "vendor/three/three.module.min.js",
            ])
            self.assertEqual(publication.file_count, 4)
            self.assertFalse((final / ".arena").exists())


if __name__ == "__main__":
    unittest.main()
