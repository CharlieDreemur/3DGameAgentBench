import hashlib
import json
import shutil
import unittest
import zipfile
from pathlib import Path

from .test_authoring_execution import _AuthoringExecutionFixture
from arena_authoring.services import authoring_execution, authoring_packages
from arena_authoring.services.attempt_logs import HEADER as ATTEMPT_LOG_HEADER, iter_log_lines


class AuthoringTaskPackageRoundTripTests(_AuthoringExecutionFixture):
    def test_package_session_continuity_marks_reconstructed_fallback(self):
        marker = {
            "type": "arena_session_continuity",
            "mode": "session_reconstructed",
            "session_id": "new-session",
            "previous_session_id": "old-session",
            "reason": "acp_session_load_failed",
        }

        continuity = authoring_packages._session_continuity([
            json.dumps(marker),
        ])

        self.assertEqual(continuity["final"], {
            "mode": "session_reconstructed",
            "session_id": "new-session",
            "previous_session_id": "old-session",
            "reason": "acp_session_load_failed",
        })

    def _run_first_round(self):
        draft, lane_set = self.ready_lane()
        lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        terminal = self.wait_for_lane_status(draft, lane_set, lane["id"])
        self.assertEqual(terminal["status"], "succeeded")
        return draft, lane_set, lane, started.json()["attempt_id"], terminal

    def test_complete_attempt_writes_durable_input_and_jsonl_log(self):
        draft, lane_set, lane, attempt_id, _terminal = self._run_first_round()
        log_path = (
            self.root / "sandbox" / "authoring-lanes" / lane_set["id"]
            / "lane-1" / "logs" / f"attempt-{attempt_id}.jsonl"
        )
        self.assertTrue(log_path.is_file())
        first = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(first["type"], "arena_user_message")
        self.assertEqual(first["role"], "user")
        self.assertIn("ROUND-ONE-EXACT-PROMPT", first["content"])

    def test_two_builds_from_one_lane_set_import_together(self):
        draft, lane_set = self.ready_lanes()
        first_lane = lane_set["lanes"][0]
        started = self.client.post(
            f"/api/drafts/{draft['id']}/lane-sets/{lane_set['id']}/lanes/{first_lane['id']}/rounds/1/attempts",
            json={"expected_draft_revision": draft["revision"], "expected_state_generation": 0},
        )
        self.assertEqual(started.status_code, 202, started.text)
        self.assertEqual(self.wait_for_lane_status(draft, lane_set, first_lane["id"])["status"], "succeeded")

        exported = self.client.post(f"/api/drafts/{draft['id']}/task-package/export")
        self.assertEqual(exported.status_code, 201, exported.text)
        self.assertEqual(exported.json()["build_count"], 2)
        imported = self.client.post(
            "/api/drafts/task-packages/import/folder",
            json={"folder_path": exported.json()["folder_path"]},
        )
        self.assertEqual(imported.status_code, 201, imported.text)
        history = self.client.get(f"/api/drafts/{imported.json()['draft_id']}/lane-set-history")
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual(len(history.json()), 1)
        self.assertEqual([lane["ordinal"] for lane in history.json()[0]["lanes"]], [1, 2])
        execution = self.client.get(
            f"/api/drafts/{imported.json()['draft_id']}/lane-sets/{history.json()[0]['id']}/execution"
        )
        self.assertEqual(execution.status_code, 200, execution.text)
        self.assertEqual(len(execution.json()["lanes"]), 2)
        self.assertEqual([len(lane["checkpoints"]) for lane in execution.json()["lanes"]], [1, 0])

    def test_folder_and_zip_package_round_trip_restore_build_checkpoint_and_history(self):
        draft, lane_set, lane, attempt_id, terminal = self._run_first_round()
        source_log = authoring_execution._attempt_log_path(lane_set["id"], lane["ordinal"], attempt_id)
        progress = [
            json.dumps({
                "type": "[redacted]_session_update",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "fixture-tool",
                    "status": "in_progress",
                    "content": [{"type": "text", "text": "game output " * 120 + suffix}],
                },
            })
            for suffix in ("first", "first, second")
        ]
        with source_log.open("a", encoding="utf-8") as log:
            log.write("\n".join(progress) + "\n")
        exported = self.client.post(f"/api/drafts/{draft['id']}/task-package/export")
        self.assertEqual(exported.status_code, 201, exported.text)
        package = exported.json()
        self.assertEqual(package["build_count"], 1)
        self.assertEqual(package["checkpoint_count"], 1)
        folder = Path(package["folder_path"])
        self.assertTrue((folder / "task.json").is_file())
        self.assertTrue((folder / "rounds.json").is_file())
        self.assertTrue((folder / "assets" / "manifest.json").is_file())
        build = next((folder / "builds").iterdir())
        self.assertTrue((build / "build.json").is_file())
        self.assertTrue((build / "token-usage.json").is_file())
        conversation = json.loads((build / "conversations/round-01/attempt-01.json").read_bytes())
        log = build / conversation["history"]["log_path"]
        self.assertNotIn("events", conversation)
        self.assertTrue(conversation["history"]["complete"])
        log_lines = log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(log_lines[0], ATTEMPT_LOG_HEADER)
        self.assertEqual(json.loads(log_lines[-1])["type"], "arena_tool_progress_delta")
        self.assertEqual(list(iter_log_lines(log_lines))[-2:], progress)
        self.assertTrue((build / "checkpoints" / "cp1" / "index.html").is_file())

        downloaded = self.client.get(
            f"/api/drafts/{draft['id']}/task-package/{package['package_id']}/download"
        )
        self.assertEqual(downloaded.status_code, 200, downloaded.text)
        archive = self.root / "download.zip"
        archive.write_bytes(downloaded.content)
        with zipfile.ZipFile(archive) as opened:
            self.assertIn("package.json", opened.namelist())
            self.assertIn("manifest.json", opened.namelist())

        imported = self.client.post(
            "/api/drafts/task-packages/import/folder",
            json={"folder_path": str(folder)},
        )
        self.assertEqual(imported.status_code, 201, imported.text)
        imported_task = imported.json()
        self.assertNotEqual(imported_task["draft_id"], draft["id"])
        self.assertEqual(imported_task["build_count"], 1)
        self.assertEqual(imported_task["checkpoint_count"], 1)
        imported_draft = self.client.get(f"/api/drafts/{imported_task['draft_id']}")
        self.assertEqual(imported_draft.status_code, 200, imported_draft.text)
        self.assertTrue(imported_draft.json()["title"].endswith("（导入）"))
        history = self.client.get(
            f"/api/drafts/{imported_task['draft_id']}/lane-set-history"
        )
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual(len(history.json()), 1)
        restored_set = history.json()[0]
        execution = self.client.get(
            f"/api/drafts/{imported_task['draft_id']}/lane-sets/{restored_set['id']}/execution"
        )
        self.assertEqual(execution.status_code, 200, execution.text)
        restored_lane = execution.json()["lanes"][0]
        self.assertEqual(len(restored_lane["attempts"]), 1)
        restored_log = authoring_execution._attempt_log_path(
            restored_set["id"], restored_set["lanes"][0]["ordinal"], restored_lane["attempts"][0]["id"],
        )
        self.assertEqual(restored_log.read_bytes(), log.read_bytes())
        self.assertEqual(len(restored_lane["checkpoints"]), 1)
        self.assertTrue(restored_lane["checkpoints"][0]["preview_url"])

        imported_zip = self.client.post(
            "/api/drafts/task-packages/import/zip",
            content=downloaded.content,
            headers={"Content-Type": "application/zip"},
        )
        self.assertEqual(imported_zip.status_code, 201, imported_zip.text)
        self.assertNotEqual(imported_zip.json()["draft_id"], imported_task["draft_id"])

    def test_import_legacy_package_with_inline_conversation(self):
        draft, _, _, _, _ = self._run_first_round()
        exported = self.client.post(f"/api/drafts/{draft['id']}/task-package/export")
        self.assertEqual(exported.status_code, 201, exported.text)
        folder = self.root / "legacy"
        shutil.copytree(exported.json()["folder_path"], folder)
        build = next((folder / "builds").iterdir())
        conversation_path = build / "conversations/round-01/attempt-01.json"
        conversation = json.loads(conversation_path.read_bytes())
        log_path = build / conversation["history"].pop("log_path")
        with log_path.open(encoding="utf-8") as log:
            original_lines = list(iter_log_lines(log))
        log_path.write_text("\n".join(original_lines) + "\n", encoding="utf-8")
        conversation["events"] = [json.loads(line) for line in original_lines]
        conversation["invalid_lines"] = []
        conversation_path.write_text(json.dumps(conversation), encoding="utf-8")
        rounds = json.loads((folder / "rounds.json").read_bytes())
        rounds["rounds"][0]["extra_metadata"] = "discard on import"
        (folder / "rounds.json").write_text(json.dumps(rounds), encoding="utf-8")
        for name in ("package.json", authoring_packages.MARKER_NAME, authoring_packages.MANIFEST_NAME):
            path = folder / name
            data = json.loads(path.read_bytes())
            data["version"] = 1
            if name == "package.json":
                data["rounds_and_scoring"] = data.pop("rounds")
                imported_rounds = authoring_packages.read_package_rounds(folder, data)
                self.assertNotIn("extra_metadata", imported_rounds["rounds"][0])
            for item in data.get("files", []):
                content = (folder / item["path"]).read_bytes()
                item.update(size=len(content), sha256=hashlib.sha256(content).hexdigest())
            path.write_text(json.dumps(data), encoding="utf-8")
        imported = self.client.post(
            "/api/drafts/task-packages/import/folder", json={"folder_path": str(folder)},
        )
        self.assertEqual(imported.status_code, 201, imported.text)
        self.assertEqual(imported.json()["checkpoint_count"], 1)

    def test_import_refuses_an_acp_harness_with_a_desktop_trajectory(self):
        draft, _, _, _, _ = self._run_first_round()
        exported = self.client.post(f"/api/drafts/{draft['id']}/task-package/export")
        self.assertEqual(exported.status_code, 201, exported.text)
        folder = Path(exported.json()["folder_path"])
        build = next((folder / "builds").iterdir())

        document = json.loads((build / "build.json").read_bytes())
        document["harness"]["adapter_id"] = "agy+gemini-4-neon"
        (build / "build.json").write_text(json.dumps(document), encoding="utf-8")

        conversation = json.loads((build / "conversations/round-01/attempt-01.json").read_bytes())
        log_path = build / conversation["history"]["log_path"]
        log_path.write_text("\n".join(json.dumps(event) for event in (
            {"type": "SYSTEM_MESSAGE", "content": "desktop session"},
            {"type": "PLANNER_RESPONSE", "content": "plan"},
            {"type": "desktop_turn_complete", "usage": {"input_tokens": 10, "output_tokens": 5}},
        )) + "\n", encoding="utf-8")

        manifest_path = folder / authoring_packages.MANIFEST_NAME
        manifest = json.loads(manifest_path.read_bytes())
        for item in manifest["files"]:
            content = (folder / item["path"]).read_bytes()
            item.update(size=len(content), sha256=hashlib.sha256(content).hexdigest())
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        imported = self.client.post(
            "/api/drafts/task-packages/import/folder", json={"folder_path": str(folder)},
        )
        self.assertEqual(imported.status_code, 422, imported.text)
        self.assertEqual(imported.json()["detail"]["code"], "adapter_evidence_mismatch")


class AuthoringPackageExecutionEvidenceTests(unittest.TestCase):
    def test_acp_events_are_recognized_including_redacted_names(self):
        evidence = authoring_packages._execution_evidence([
            json.dumps({"type": "acp_turn_start"}),
        ])
        self.assertEqual(evidence, {"lines": 1, "acp_events": True, "non_acp_trace": False})
        redacted = authoring_packages._execution_evidence(['{"type":"[redacted]_session_update"}'])
        self.assertTrue(redacted["acp_events"])

    def test_desktop_trajectory_is_not_mistaken_for_acp(self):
        evidence = authoring_packages._execution_evidence([
            json.dumps({"type": "PLANNER_RESPONSE"}),
            json.dumps({"type": "desktop_turn_complete"}),
        ])
        self.assertEqual(evidence, {"lines": 2, "acp_events": False, "non_acp_trace": True})

    def test_only_a_positive_mismatch_is_refused(self):
        self.assertEqual(
            authoring_packages._declared_execution_mode("agy+gemini-4-neon"), "acp_process",
        )
        desktop = {"lines": 2, "acp_events": False, "non_acp_trace": True}
        authoring_packages._check_execution_evidence(
            "agy+gemini-4-neon", {"lines": 0, "acp_events": False, "non_acp_trace": False},
        )
        authoring_packages._check_execution_evidence(
            "agy+gemini-4-neon", {"lines": 2, "acp_events": True, "non_acp_trace": True},
        )
        authoring_packages._check_execution_evidence("unknown-adapter", desktop)
        with self.assertRaises(authoring_packages.AuthoringPackageError) as raised:
            authoring_packages._check_execution_evidence("agy+gemini-4-neon", desktop)
        self.assertEqual(raised.exception.code, "adapter_evidence_mismatch")
