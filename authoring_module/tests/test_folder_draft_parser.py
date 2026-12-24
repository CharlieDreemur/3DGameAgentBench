import json
import unittest
from pathlib import Path

from arena_authoring.scripts.folder_draft_parser import main, parse_source


class FolderDraftParserTests(unittest.TestCase):
    def test_parse_five_rounds(self):
        text = "# Game folder: stadium\n"
        for index in range(1, 6):
            text += f"\n# Source round {index}: c{index}_model_input.md\n\nRound {index} body\n"
        payload = parse_source(text)
        self.assertEqual(payload["title"], "stadium")
        self.assertEqual(len(payload["rounds"]), 5)
        self.assertEqual(payload["rounds"][0]["turn_type"], "build")
        self.assertEqual(payload["rounds"][1]["turn_type"], "add")
        self.assertIn("Round 1 body", payload["rounds"][0]["prompt"])

    def test_writes_draft_json(self):
        # keep hermetic
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "source.md").write_text(
                "# Game folder: demo\n"
                + "".join(f"\n# Source round {i}: r{i}.md\n\nTask {i}\n" for i in range(1, 6)),
                encoding="utf-8",
            )
            import os

            old = os.getcwd()
            os.chdir(root)
            try:
                self.assertEqual(main([]), 0)
            finally:
                os.chdir(old)
            draft = json.loads((root / "draft.json").read_text(encoding="utf-8"))
            self.assertEqual(draft["title"], "demo")
            self.assertEqual(len(draft["rounds"]), 5)
