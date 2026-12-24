"""Security contracts for registered authoring-adapter discovery."""

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from arena_authoring.config import AuthoringAdapterSpec
from arena_authoring.schemas import AuthoringLaneSetupRequest
from arena_authoring.services import authoring_adapters


def _spec(*, adapter_id="fixture", kind="built_in"):
    return AuthoringAdapterSpec(
        id=adapter_id,
        display_name="Fixture",
        kind=kind,
        binary=sys.executable,
        argv=(),
        prompt_transport="stdin",
        cwd_binding="workspace",
        environment_policy_id="fixture-policy",
        environment_allowlist=("PATH",),
        version_probe_argv=("--version",),
        generation_parameters={"temperature": {"min": 0.0, "max": 1.0, "step": 0.1}},
        capabilities={"network": False},
    )


class AuthoringAdapterTests(unittest.TestCase):
    @staticmethod
    def _fake_credential_home(root: Path) -> Path:
        credential = root / ".codex" / "auth.json"
        credential.parent.mkdir(parents=True)
        credential.write_text('{"token": "fixture"}', encoding="utf-8")
        return credential

    def test_isolated_codex_environment_points_codex_at_plugin_free_home(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            credential = self._fake_credential_home(root)
            sandbox = root / "sandbox"
            with patch.object(authoring_adapters.settings, "sandbox_dir", sandbox), patch.object(
                Path, "home", return_value=root
            ):
                isolated = authoring_adapters.isolated_codex_environment(
                    "codex+gpt-6-astra", {"PATH": "/usr/bin"}
                )
                # Idempotent: a second launch must not break on the stale link.
                isolated = authoring_adapters.isolated_codex_environment(
                    "codex+gpt-6-astra", isolated
                )
            home = (sandbox / "codex-home").resolve()
            self.assertEqual(isolated["CODEX_HOME"], str(home))
            self.assertEqual(isolated["PATH"], "/usr/bin")
            self.assertTrue(home.is_dir())
            link = home / "auth.json"
            # Symlink is preferred; platforms without the privilege (plain
            # Windows) transparently take the copy fallback instead.
            if link.is_symlink():
                self.assertEqual(link.resolve(), credential.resolve())
            else:
                self.assertEqual(link.read_bytes(), credential.read_bytes())
            self.assertFalse((home / "plugins").exists())

    def test_isolated_codex_environment_preserves_custom_gateway_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._fake_credential_home(root)
            (root / ".codex" / "config.toml").write_text(
                'model_provider = "codex"\n'
                'model = "gpt-5.6-sol"\n'
                '[model_providers.codex]\n'
                'name = "codex"\n'
                'base_url = "https://gateway.example/v1"\n'
                'wire_api = "responses"\n'
                'requires_openai_auth = true\n',
                encoding="utf-8",
            )
            sandbox = root / "sandbox"
            with patch.object(authoring_adapters.settings, "sandbox_dir", sandbox), patch.object(
                Path, "home", return_value=root
            ):
                isolated = authoring_adapters.isolated_codex_environment("codex+gpt-6-astra", {"PATH": "/usr/bin"})

            override = json.loads(isolated["CODEX_CONFIG"])
            self.assertEqual(isolated["MODEL_PROVIDER"], "codex")
            self.assertEqual(override["model"], "gpt-5.6-sol")
            self.assertEqual(override["model_providers"]["codex"]["base_url"], "https://gateway.example/v1")
            self.assertFalse((sandbox / "codex-home" / "config.toml").exists())

    def test_isolated_codex_environment_copies_credential_when_symlink_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            credential = self._fake_credential_home(root)
            sandbox = root / "sandbox"

            def isolated_launch():
                with patch.object(authoring_adapters.settings, "sandbox_dir", sandbox), patch.object(
                    Path, "home", return_value=root
                ), patch.object(Path, "symlink_to", side_effect=OSError("privilege required")):
                    return authoring_adapters.isolated_codex_environment("codex+fixture", {})

            isolated = isolated_launch()
            home = (sandbox / "codex-home").resolve()
            self.assertEqual(isolated["CODEX_HOME"], str(home))
            copy = home / "auth.json"
            self.assertFalse(copy.is_symlink())
            self.assertEqual(copy.read_bytes(), credential.read_bytes())
            # A rotated token must be re-copied on the next launch.
            credential.write_text('{"token": "rotated"}', encoding="utf-8")
            isolated_launch()
            self.assertEqual(copy.read_bytes(), credential.read_bytes())

    def test_isolated_codex_environment_resolves_relative_sandbox_dir(self):
        # The child codex process runs with the round workspace as its cwd, so
        # CODEX_HOME must never inherit a relative sandbox path.
        with tempfile.TemporaryDirectory() as temporary:
            previous = os.getcwd()
            os.chdir(temporary)
            self.addCleanup(os.chdir, previous)
            with patch.object(authoring_adapters.settings, "sandbox_dir", Path("./sandbox")):
                isolated = authoring_adapters.isolated_codex_environment(
                    "codex+gpt-6-astra", {}
                )
            code_home = Path(isolated["CODEX_HOME"])
            self.assertTrue(code_home.is_absolute())
            self.assertEqual(code_home, Path(temporary).resolve() / "sandbox" / "codex-home")
            self.assertTrue(code_home.is_dir())

    def test_isolated_codex_environment_ignores_other_families(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(authoring_adapters.settings, "sandbox_dir", Path(temporary)):
                for adapter_id in ("opencode+glm-5.2", "kimi+kimi-k3", "cursor+default"):
                    env = authoring_adapters.isolated_codex_environment(adapter_id, {"PATH": "/usr/bin"})
                    self.assertEqual(env, {"PATH": "/usr/bin"})
                self.assertNotIn("CODEX_HOME", authoring_adapters.isolated_codex_environment(None, {}))

    def _probe_spec(self, payload: str):
        return replace(_spec(), version_probe_argv=("-c", payload))

    def _wait_for_file(self, path: Path, timeout: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.exists():
                return
            time.sleep(0.02)
        self.fail(f"timed out waiting for {path.name}")

    def test_probe_and_round_share_owned_process_factory(self):
        self.assertIsNotNone(
            importlib.util.find_spec("arena_authoring.services.owned_process"),
            "adapter probes and authoring rounds need one shared owned-process factory",
        )

    def test_completed_posix_process_reaps_without_windows_ownership_error(self):
        from arena_authoring.services import owned_process

        class CompletedProcess:
            pid = 123
            returncode = 0

            async def wait(self):
                return self.returncode

        tree = owned_process.OwnedProcessTree(CompletedProcess())
        with patch.object(
            owned_process,
            "os",
            SimpleNamespace(name="posix", killpg=Mock(side_effect=ProcessLookupError)),
        ), patch.object(owned_process.signal, "SIGKILL", 9, create=True):
            asyncio.run(tree.terminate_and_reap())

    def test_timed_probe_terminates_complete_descendant_tree(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_root = Path(temporary_directory)
            heartbeat = temporary_root / "heartbeat.txt"
            started = temporary_root / "started.txt"
            stop = temporary_root / "stop.txt"
            child_payload = """from pathlib import Path
import sys
import time

heartbeat, started, stop = map(Path, sys.argv[1:])
started.write_text("started")
while not stop.exists():
    heartbeat.open("a").write("x")
    time.sleep(0.03)
"""
            payload = (
                "from pathlib import Path; import subprocess, sys, time; "
                "Path('probe-relative-sentinel.txt').write_text('sentinel'); "
                f"subprocess.Popen([sys.executable, '-c', {child_payload!r}, "
                f"{str(heartbeat)!r}, {str(started)!r}, {str(stop)!r}], "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                "time.sleep(30)"
            )
            spec = self._probe_spec(payload)
            sandbox = temporary_root / "sandbox"
            sentinel = Path.cwd() / "probe-relative-sentinel.txt"
            sentinel.unlink(missing_ok=True)
            try:
                with patch.object(authoring_adapters, "PROBE_TIMEOUT_SECONDS", 1), patch.object(
                    authoring_adapters,
                    "settings",
                    SimpleNamespace(sandbox_dir=sandbox),
                    create=True,
                ):
                    probe = asyncio.run(authoring_adapters.probe_authoring_adapter(spec))
                self.assertEqual(probe.reason, "version_probe_timeout")
                self._wait_for_file(started)
                self._wait_for_file(heartbeat)
                before = heartbeat.stat().st_size
                time.sleep(0.2)
                self.assertEqual(heartbeat.stat().st_size, before)
                self.assertFalse(sentinel.exists())
            finally:
                stop.touch()
                time.sleep(0.1)
                sentinel.unlink(missing_ok=True)

    def test_probe_relative_write_is_contained_in_owned_sandbox(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_root = Path(temporary_directory)
            sandbox = temporary_root / "sandbox"
            relative_name = "probe-relative-sentinel.txt"
            repository_sentinel = Path.cwd() / relative_name
            repository_sentinel.unlink(missing_ok=True)
            spec = self._probe_spec(
                f"from pathlib import Path; Path({relative_name!r}).write_text('sentinel'); print('fixture 1.0')"
            )
            try:
                with patch.object(
                    authoring_adapters,
                    "settings",
                    SimpleNamespace(sandbox_dir=sandbox),
                    create=True,
                ):
                    probe = asyncio.run(authoring_adapters.probe_authoring_adapter(spec))
                self.assertTrue(probe.available)
                self.assertFalse(repository_sentinel.exists())
                self.assertFalse(any(temporary_root.rglob(relative_name)))
            finally:
                repository_sentinel.unlink(missing_ok=True)

    def test_concurrent_probes_own_disjoint_trees_and_directories(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            sandbox = Path(temporary_directory) / "sandbox"
            observed_cwds: list[Path] = []
            original_create = asyncio.create_subprocess_exec

            async def record_cwd(*args, **kwargs):
                observed_cwds.append(Path(kwargs["cwd"]).resolve())
                return await original_create(*args, **kwargs)

            async def run_concurrent():
                return await asyncio.gather(
                    authoring_adapters.probe_authoring_adapter(spec),
                    authoring_adapters.probe_authoring_adapter(spec),
                )

            spec = self._probe_spec("import time; time.sleep(0.05); print('fixture 1.0')")
            with patch.object(
                authoring_adapters,
                "settings",
                SimpleNamespace(sandbox_dir=sandbox),
                create=True,
            ), patch(
                "arena_authoring.services.authoring_adapters.asyncio.create_subprocess_exec",
                new=record_cwd,
            ):
                first, second = asyncio.run(run_concurrent())
            self.assertTrue(first.available)
            self.assertTrue(second.available)
            self.assertEqual(len(observed_cwds), 2)
            self.assertNotEqual(*observed_cwds)
            self.assertTrue(all(path.is_relative_to(sandbox.resolve()) for path in observed_cwds))

    def test_probe_process_tree_primitives_are_fail_closed_per_platform(self):
        sentinel = object()

        async def start_shared(spec):
            self.assertEqual(spec.binary, sys.executable)
            self.assertEqual(spec.argv, ("--version",))
            self.assertEqual(spec.env, {"PATH": "safe"})
            return sentinel

        with patch.object(authoring_adapters, "start_owned_process", new=start_shared):
            tree = asyncio.run(authoring_adapters._start_owned_probe(_spec(), cwd=Path.cwd(), env={"PATH": "safe"}))
        self.assertIs(tree, sentinel)

        async def unavailable_ownership(*args, **kwargs):
            raise RuntimeError("ownership primitive unavailable")

        with tempfile.TemporaryDirectory() as temporary_directory, patch.object(
            authoring_adapters,
            "settings",
            SimpleNamespace(sandbox_dir=Path(temporary_directory) / "sandbox"),
        ), patch.object(authoring_adapters, "_start_owned_probe", new=unavailable_ownership):
            probe = asyncio.run(authoring_adapters.probe_authoring_adapter(_spec()))
        self.assertFalse(probe.available)
        self.assertEqual(probe.reason, "version_probe_failed")

    def test_exec_probe_output_environment_and_public_error_remain_bounded(self):
        secret = "fixture-secret-value"

        class Stream:
            async def read(self, size):
                return b"x" * size

        class Process:
            returncode = 0
            stdout = Stream()
            stderr = Stream()

            async def wait(self):
                return 0

        class Tree:
            process = Process()
            terminated = False

            async def terminate_and_reap(self):
                self.terminated = True

        tree = Tree()

        async def start_owned_probe(spec, *, cwd, env):
            self.assertEqual(set(env), {"PATH"})
            self.assertFalse(any(value == secret for value in env.values()))
            return tree

        with tempfile.TemporaryDirectory() as temporary_directory, patch.dict(
            os.environ,
            {"PATH": "safe-path", "UNRELATED_SECRET": secret},
            clear=True,
        ), patch.object(
            authoring_adapters,
            "settings",
            SimpleNamespace(sandbox_dir=Path(temporary_directory) / "sandbox"),
        ), patch.object(authoring_adapters, "_start_owned_probe", new=start_owned_probe):
            probe = asyncio.run(authoring_adapters.probe_authoring_adapter(_spec()))
        self.assertEqual(probe.reason, "version_probe_output_limited")
        self.assertTrue(tree.terminated)
        self.assertNotIn(secret, repr(probe))

    def test_registry_status_is_unique_current_and_versioned(self):
        first = _spec(adapter_id="one")
        second = _spec(adapter_id="two")
        with patch.object(authoring_adapters, "AUTHORING_ADAPTER_SPECS", (first, second)):
            self.assertEqual(
                [spec.id for spec in authoring_adapters.registered_authoring_adapters()],
                ["one", "two"],
            )
        with patch.object(authoring_adapters, "AUTHORING_ADAPTER_SPECS", (first, _spec(adapter_id="one"))):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                authoring_adapters.registered_authoring_adapters()

        status = asyncio.run(authoring_adapters.authoring_adapter_status(first))
        self.assertTrue(status.available)
        self.assertTrue(status.version)
        self.assertTrue(status.eligible)

    def test_installed_cursor_without_authentication_is_visible_but_not_eligible(self):
        cursor = replace(_spec(adapter_id="cursor+default"), binary="cursor-agent")
        probe = authoring_adapters.AuthoringAdapterProbe(
            available=True,
            version="2026.08.11",
            reason="authentication_required",
        )
        with patch.object(authoring_adapters, "probe_authoring_adapter", return_value=probe):
            status = asyncio.run(authoring_adapters.authoring_adapter_status(cursor))
        self.assertTrue(status.available)
        self.assertFalse(status.eligible)
        self.assertEqual(status.version, "2026.08.11")
        self.assertEqual(status.reason, "authentication_required")

    def test_cursor_model_listing_becomes_bounded_server_owned_adapter_specs(self):
        cursor = replace(
            _spec(adapter_id="cursor+default"),
            display_name="Cursor CLI + Default Model",
            binary="cursor-agent",
            argv=("--print", "--force"),
        )
        output = b"""Available models

auto - Auto (default)
claude-opus-5-thinking-high - Claude Opus 5 1M Thinking
gpt-5.6-sol-high - GPT-5.6 Sol 1M High
../../bad - Must Not Be Registered
claude-opus-5-thinking-high - Duplicate
"""
        specs = authoring_adapters._cursor_specs_from_output(cursor, output)
        self.assertEqual(
            [spec.id for spec in specs],
            ["cursor+claude-opus-5-thinking-high", "cursor+gpt-5.6-sol-high"],
        )
        self.assertEqual(specs[0].display_name, "Cursor CLI + Claude Opus 5 1M Thinking")
        self.assertEqual(specs[0].argv, ("--print", "--force", "--model", "claude-opus-5-thinking-high"))
        self.assertEqual(specs[0].environment_policy_id, cursor.environment_policy_id)

        acp_cursor = replace(cursor, argv=("acp",), execution_mode="acp_process")
        acp_specs = authoring_adapters._cursor_specs_from_output(acp_cursor, output)
        self.assertEqual(acp_specs[0].argv, ("acp",))
        self.assertEqual(acp_specs[0].acp_model_id, "claude-opus-5-thinking-high")

    def test_other_cli_catalogs_become_model_specific_invocations(self):
        opencode = replace(
            _spec(adapter_id="opencode+fallback"),
            display_name="OpenCode + Fallback",
            binary="opencode",
            argv=("run", "--dangerously-skip-permissions", "-m", "fallback/model", "--"),
        )
        choices = authoring_adapters._opencode_choices(b"provider/alpha\nprovider/beta\nnoise\n")
        specs = authoring_adapters._direct_specs_from_choices(opencode, choices)
        self.assertEqual([spec.selected_model_id for spec in specs], ["provider/alpha", "provider/beta"])
        self.assertEqual(specs[0].argv[-3:], ("-m", "provider/alpha", "--"))
        self.assertTrue(specs[0].id.startswith("opencode+model-"))

        qoder = replace(
            _spec(adapter_id="qodercli+fallback"),
            display_name="QoderCLI + Fallback",
            binary="qodercli",
            argv=("--print", "-m", "Fallback"),
        )
        choices = authoring_adapters._qoder_choices(b"Model | Description\nQwen3.8-Max | Frontier\nauto - Smart routing\n")
        specs = authoring_adapters._direct_specs_from_choices(qoder, choices)
        self.assertEqual([spec.selected_model_id for spec in specs], ["Qwen3.8-Max", "auto"])
        self.assertEqual(specs[0].argv[-1], "Qwen3.8-Max")

    def test_acp_choices_create_server_owned_model_identities(self):
        acp = replace(
            _spec(adapter_id="opencode-acp+fallback"),
            display_name="OpenCode ACP + Fallback",
            execution_mode="acp_process",
            acp_model_id="fallback/model",
        )
        specs = authoring_adapters._acp_specs_from_choices(
            acp,
            (("provider/model", "Provider Model"),),
        )
        self.assertEqual(specs[0].acp_model_id, "provider/model")
        self.assertEqual(specs[0].selected_model_id, "provider/model")
        self.assertEqual(specs[0].display_name, "OpenCode ACP + Provider Model")

    def test_authoritative_catalog_replaces_stale_presets_but_keeps_default_profiles(self):
        stale = replace(_spec(adapter_id="opencode+stale"), display_name="OpenCode + Stale")
        current = replace(_spec(adapter_id="opencode+current"), display_name="OpenCode + Current")
        dsh_default = replace(_spec(adapter_id="deepseek-harness+headless"), display_name="DeepSeek Harness + Headless")
        dsh_model = replace(_spec(adapter_id="deepseek-harness+model-current"), display_name="DeepSeek Harness + Current")
        with patch.object(authoring_adapters, "AUTHORING_ADAPTER_SPECS", (stale, dsh_default)), patch.object(
            authoring_adapters, "_dynamic_model_specs", {"opencode": (current,), "deepseek-harness": (dsh_model,)},
        ), patch.object(authoring_adapters, "_cursor_model_specs", ()):
            ids = [spec.id for spec in authoring_adapters.registered_authoring_adapters()]
        self.assertEqual(ids, ["opencode+current", "deepseek-harness+headless", "deepseek-harness+model-current"])

    def test_every_evaluator_preset_has_one_authoring_projection(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS, HARNESS_PRESETS

        authoring_ids = [spec.id for spec in AUTHORING_ADAPTER_SPECS]
        self.assertTrue(set(HARNESS_PRESETS).issubset(authoring_ids))
        self.assertEqual(len(authoring_ids), len(set(authoring_ids)))
        deepseek = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "deepseek-harness+headless")
        self.assertEqual(deepseek.argv, ("--profile", "headless"))
        self.assertEqual(deepseek.prompt_transport, "argv_append")
        cursor = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "cursor+default")
        self.assertEqual(cursor.display_name, "Cursor CLI + Default Model")
        self.assertEqual(cursor.binary, "cursor-agent")
        self.assertEqual(cursor.argv, ("acp",))
        self.assertEqual(cursor.execution_mode, "acp_process")
        self.assertEqual(cursor.acp_mode_id, "agent")
        self.assertIn("CURSOR_API_KEY", cursor.environment_allowlist)
        backend = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "cursor-backend+default")
        self.assertEqual(backend.display_name, "Cursor Backend + Default Model")
        self.assertEqual(backend.kind, "remote_api")
        self.assertEqual(backend.execution_mode, "cursor_cloud")

    def test_every_registered_harness_family_has_secret_free_setup_help(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS, get_authoring_adapter_setup_guide

        expected_families = {
            "builtin-python", "qwencli", "opencode", "qodercli", "qoderclicn", "codex",
            "opencode-acp", "cursor", "cursor-backend", "kimi", "deepseek-harness", "geminicli",
            "grokbuild", "folder-draft", "zcode", "mimo", "minimaxcli", "agy",
        }
        observed_families = {spec.id.split("+", 1)[0] for spec in AUTHORING_ADAPTER_SPECS}
        self.assertEqual(observed_families, expected_families)
        for spec in AUTHORING_ADAPTER_SPECS:
            with self.subTest(adapter=spec.id):
                guide = get_authoring_adapter_setup_guide(spec)
                self.assertTrue(guide.harness_label)
                self.assertTrue(guide.configuration_steps)
                self.assertTrue(guide.verification_commands)
                public_text = "\n".join((*guide.install_commands, *guide.configuration_steps, *guide.verification_commands, *guide.notes))
                self.assertNotIn("your_api_key", public_text.lower())
                self.assertNotIn("fixture-secret", public_text)

        deepseek = get_authoring_adapter_setup_guide(
            next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "deepseek-harness+headless")
        )
        self.assertIn("npm install -g @deepseek-ai/dsh", deepseek.install_commands)
        self.assertIn("dsh --version", deepseek.verification_commands)

        deepseek_spec = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "deepseek-harness+headless")
        self.assertEqual(deepseek_spec.execution_mode, "dsh_session")
        zcode_spec = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "zcode+GLM-5.3-Flash")
        self.assertEqual(zcode_spec.execution_mode, "zcode_session")
        self.assertEqual(zcode_spec.selected_model_id, "GLM-5.3-Flash")
        self.assertEqual(zcode_spec.selected_model_provider, "zai-coding")

    def test_acp_adapters_are_separate_pinned_authoring_choices(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS, CODEX_ACP_PACKAGE

        codex = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "codex+gpt-5.6-sol")
        self.assertEqual(codex.execution_mode, "acp_process")
        self.assertEqual(codex.binary, "npx")
        self.assertEqual(codex.argv, ("--yes", CODEX_ACP_PACKAGE))
        self.assertEqual(codex.version_probe_argv, ("--yes", CODEX_ACP_PACKAGE, "--version"))
        self.assertEqual(codex.acp_model_id, "gpt-5.6-sol")
        self.assertEqual(codex.acp_mode_id, "agent-full-access")
        self.assertEqual(codex.generation_parameters, {})

        opencode = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "opencode-acp+glm-5.2")
        self.assertEqual(opencode.execution_mode, "acp_process")
        self.assertEqual(opencode.argv, ("acp",))
        self.assertEqual(opencode.acp_model_id, "zhipuai-coding-plan/glm-5.2")

    def test_acp_capable_primary_harnesses_all_use_native_sessions(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        expected = {
            "codex+gpt-5.6-sol": ("npx", "gpt-5.6-sol"),
            "opencode+glm-5.2": ("opencode", "zhipuai-coding-plan/glm-5.2"),
            "qwencli+qwen3.7-plus": ("qwen", "qwen3.7-plus"),
            "kimi+kimi-k3": ("kimi", None),
            "geminicli+default": ("gemini", None),
            "cursor+default": ("cursor-agent", None),
            "agy+gemini-4-neon": ("agy", "gemini-4-neon"),
        }
        by_id = {spec.id: spec for spec in AUTHORING_ADAPTER_SPECS}
        for adapter_id, (binary, model_id) in expected.items():
            with self.subTest(adapter=adapter_id):
                spec = by_id[adapter_id]
                self.assertEqual(spec.execution_mode, "acp_process")
                self.assertEqual(spec.binary, binary)
                self.assertEqual(spec.acp_model_id, model_id)

        agy_neon = by_id["agy+gemini-4-neon"]
        self.assertEqual(agy_neon.argv, ("acp", "--dangerously-skip-permissions"))
        self.assertEqual(agy_neon.acp_thought_level, "xhigh")
        self.assertEqual(agy_neon.selected_model_id, "gemini-4-neon")
        self.assertEqual(agy_neon.selected_model_provider, "google-antigravity")

        qoder = by_id["qodercli+qwen3.8-max-preview"]
        self.assertEqual(qoder.execution_mode, "native_cli_session")
        self.assertEqual(qoder.session_id_flag, "--session-id")

        grok = by_id["grokbuild+grok-4.6"]
        self.assertEqual(grok.binary, "grok")
        self.assertEqual(grok.execution_mode, "native_cli_session")
        self.assertIn("--no-plan", grok.argv)

        folder = by_id["folder-draft+local"]
        self.assertTrue(folder.argv[0].endswith("folder_draft_parser.py"))
        self.assertEqual(folder.prompt_transport, "argv_append")
        self.assertEqual(folder.kind, "local_trusted")
        self.assertEqual(grok.prompt_transport, "argv_after_flag")
        self.assertEqual(grok.prompt_flag, "-p")
        self.assertEqual(grok.session_id_flag, "--session-id")
        self.assertIn("-m", grok.argv)
        self.assertIn("grok-4.6", grok.argv)
        self.assertIn("XAI_API_KEY", grok.environment_allowlist)

    @unittest.skipUnless(os.name == "nt", "Windows npx shim resolution")
    def test_acp_npx_shim_resolves_to_owned_node_process_without_a_shell(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        acp = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "codex+gpt-5.6-sol")
        binary, argv = authoring_adapters.resolve_authoring_command(
            acp.binary,
            acp.argv,
            {"PATH": os.environ["PATH"]},
        )
        self.assertTrue(binary.lower().endswith("node.exe"), binary)
        self.assertTrue(argv[0].lower().endswith("npx-cli.js"), argv)
        self.assertEqual(argv[1:], acp.argv)

    @unittest.skipUnless(os.name == "nt", "Windows dsh shim resolution")
    def test_deepseek_harness_shim_resolves_to_owned_node_process_without_a_shell(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        deepseek = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "deepseek-harness+headless")
        binary, argv = authoring_adapters.resolve_authoring_command(
            deepseek.binary,
            deepseek.argv,
            {"PATH": os.environ["PATH"]},
        )
        self.assertTrue(binary.lower().endswith("node.exe"), binary)
        self.assertTrue(argv[0].lower().endswith("@deepseek-ai\\dsh\\lib\\bin.js"), argv)
        self.assertEqual(argv[1:], deepseek.argv)

    def test_cursor_backend_is_visible_but_ineligible_without_api_key(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        backend = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "cursor-backend+default")
        with patch.dict(os.environ, {}, clear=True):
            status = asyncio.run(authoring_adapters.authoring_adapter_status(backend))
        self.assertTrue(status.available)
        self.assertFalse(status.eligible)
        self.assertEqual(status.reason, "authentication_required")

    def test_zcode_status_probe_is_coalesced_across_concurrent_workers(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        spec = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "zcode+GLM-5.3-Flash")
        expected = authoring_adapters.AuthoringAdapterAvailability(
            spec, True, True, "fixture", None,
        )

        async def exercise():
            authoring_adapters._zcode_status_cache.clear()
            with patch.object(
                authoring_adapters,
                "_authoring_adapter_status_uncached",
                new=AsyncMock(return_value=expected),
            ) as probe:
                results = await asyncio.gather(*(
                    authoring_adapters.authoring_adapter_status(spec)
                    for _ in range(6)
                ))
                return results, probe

        results, probe = asyncio.run(exercise())
        self.assertEqual(probe.await_count, 1)
        self.assertEqual(results, [expected] * 6)

    def test_zcode_unavailable_probe_is_not_cached_as_a_batch_wide_failure(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        spec = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "zcode+GLM-5.3-Flash")
        unavailable = authoring_adapters.AuthoringAdapterAvailability(
            spec, False, False, None, "version_probe_timeout",
        )
        available = authoring_adapters.AuthoringAdapterAvailability(
            spec, True, True, "fixture", None,
        )

        async def exercise():
            authoring_adapters._zcode_status_cache.clear()
            with patch.object(
                authoring_adapters,
                "_authoring_adapter_status_uncached",
                new=AsyncMock(side_effect=[unavailable, available]),
            ) as probe:
                first = await authoring_adapters.authoring_adapter_status(spec)
                second = await authoring_adapters.authoring_adapter_status(spec)
                return first, second, probe

        first, second, probe = asyncio.run(exercise())
        self.assertEqual(first, unavailable)
        self.assertEqual(second, available)
        self.assertEqual(probe.await_count, 2)

    @unittest.skipUnless(os.name == "nt" and os.environ.get("LOCALAPPDATA"), "Windows Cursor shim resolution")
    def test_cursor_windows_shim_resolves_to_owned_node_process_without_a_shell(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS

        cursor = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "cursor+default")
        binary, argv = authoring_adapters.resolve_authoring_command(
            cursor.binary,
            cursor.argv,
            {"LOCALAPPDATA": os.environ["LOCALAPPDATA"]},
        )
        self.assertTrue(binary.lower().endswith("node.exe"), binary)
        self.assertTrue(argv[0].lower().endswith("index.js"), argv)
        self.assertEqual(argv[1:], cursor.argv)

    def test_custom_requires_current_all_six_enforced_controls(self):
        spec = _spec(kind="custom")
        now = datetime.now(timezone.utc)
        controls = {control: "enforced" for control in authoring_adapters.ISOLATION_CONTROLS}
        report = authoring_adapters.IsolationCapabilityReport(
            reporter_id="fixture-runtime",
            policy_id="fixture-policy",
            observed_at=now,
            expires_at=now + timedelta(minutes=1),
            **controls,
        )
        self.assertTrue(authoring_adapters.custom_adapter_is_eligible(spec, report, now=now))
        for control in authoring_adapters.ISOLATION_CONTROLS:
            self.assertFalse(
                authoring_adapters.custom_adapter_is_eligible(
                    spec, replace(report, **{control: "unknown"}), now=now,
                )
            )
        self.assertFalse(authoring_adapters.custom_adapter_is_eligible(spec, None, now=now))
        self.assertFalse(authoring_adapters.custom_adapter_is_eligible(spec, report, now=now + timedelta(minutes=2)))

    def test_registered_local_trusted_adapter_runs_when_probe_succeeds(self):
        """Registered local CLI profiles do not require a second feature switch."""
        spec = _spec(kind="local_trusted")
        admitted = asyncio.run(authoring_adapters.authoring_adapter_status(spec))
        self.assertTrue(admitted.available)
        self.assertTrue(admitted.eligible)
        self.assertIsNone(admitted.reason)

    def test_custom_adapter_still_requires_isolation_evidence(self):
        """Removing the local registry switch does not admit an unconfined custom command."""
        spec = _spec(kind="custom")
        status = asyncio.run(authoring_adapters.authoring_adapter_status(spec))
        self.assertFalse(status.eligible)
        self.assertEqual(status.reason, "isolation_unknown")

    def test_registered_codex_adapter_uses_the_native_acp_session(self):
        from arena_authoring.config import AUTHORING_ADAPTER_SPECS, get_harness_spec

        codex = next(spec for spec in AUTHORING_ADAPTER_SPECS if spec.id == "codex+gpt-5.6-sol")
        self.assertEqual(codex.kind, "local_trusted")
        self.assertEqual(codex.execution_mode, "acp_process")
        self.assertEqual(codex.binary, "npx")
        self.assertEqual(codex.prompt_transport, "stdin")
        self.assertEqual(codex.cwd_binding, "workspace")
        self.assertIn("codex-acp", codex.argv[-1])
        self.assertEqual(codex.acp_model_id, "gpt-5.6-sol")
        self.assertEqual(codex.acp_mode_id, "agent-full-access")
        self.assertIn("PATH", codex.environment_allowlist)
        self.assertIn("SystemDrive", codex.environment_allowlist)
        self.assertEqual(get_harness_spec(codex.id).binary, "codex")

    def test_operator_config_loads_only_structured_trusted_local_profiles(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "adapters.json"
            path.write_text(json.dumps([
                {
                    "id": "fixture-external",
                    "display_name": "Fixture External",
                    "binary": "fixture-cli",
                    "argv": ["run", "--yes"],
                    "prompt_transport": "argv_append",
                    "environment_policy_id": "fixture-external-policy",
                    "environment_allowlist": ["PATH"],
                    "version_probe_argv": ["--version"],
                },
                {
                    "id": "fixture-acp+model",
                    "display_name": "Fixture ACP",
                    "binary": "fixture-acp",
                    "argv": ["--acp"],
                    "prompt_transport": "stdin",
                    "environment_policy_id": "fixture-acp-policy",
                    "environment_allowlist": ["PATH"],
                    "version_probe_argv": ["--version"],
                    "execution_mode": "acp_process",
                    "acp_model_id": "provider/model",
                    "acp_mode_id": "agent",
                },
            ]), encoding="utf-8")
            with patch.object(authoring_adapters.settings, "authoring_adapter_config", path):
                loaded = authoring_adapters.registered_authoring_adapters()
        external = next(spec for spec in loaded if spec.id == "fixture-external")
        self.assertEqual(external.kind, "local_trusted")
        self.assertEqual(external.argv, ("run", "--yes"))
        self.assertEqual(external.prompt_transport, "argv_append")
        acp = next(spec for spec in loaded if spec.id == "fixture-acp+model")
        self.assertEqual(acp.execution_mode, "acp_process")
        self.assertEqual(acp.acp_model_id, "provider/model")
        self.assertEqual(acp.acp_mode_id, "agent")

    def test_operator_config_rejects_shell_strings_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "adapters.json"
            base = {
                "id": "fixture",
                "display_name": "Fixture External",
                "binary": "fixture-cli",
                "argv": ["run"],
                "prompt_transport": "argv_append",
                "environment_policy_id": "fixture-policy",
                "environment_allowlist": ["PATH"],
                "version_probe_argv": ["--version"],
            }
            path.write_text(json.dumps([{**base, "shell": "fixture-cli run"}]), encoding="utf-8")
            with patch.object(authoring_adapters.settings, "authoring_adapter_config", path):
                with self.assertRaisesRegex(ValueError, "invalid authoring adapter config"):
                    authoring_adapters.registered_authoring_adapters()

            path.write_text(json.dumps([base]), encoding="utf-8")
            with patch.object(authoring_adapters, "AUTHORING_ADAPTER_SPECS", (_spec(),)), patch.object(
                authoring_adapters.settings, "authoring_adapter_config", path,
            ):
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    authoring_adapters.registered_authoring_adapters()

    def test_exec_probe_is_bounded_and_redacted(self):
        spec = _spec()
        secret = "fixture-secret-value"

        class Stream:
            async def read(self, size):
                return b"Python fixture 1.0\n" if size else b""

        class Process:
            returncode = 0
            stdout = Stream()
            stderr = Stream()

            async def wait(self):
                return 0

            def terminate(self):
                raise AssertionError("successful process must not be terminated")

            def kill(self):
                raise AssertionError("successful process must not be killed")

        class Tree:
            process = Process()

            async def terminate_and_reap(self):
                return None

        async def start_owned_probe(*args, **kwargs):
            self.assertEqual(set(kwargs["env"]), {"PATH"})
            return Tree()

        with tempfile.TemporaryDirectory() as temporary_directory, patch.dict(
            os.environ,
            {"PATH": secret},
            clear=True,
        ), patch.object(
            authoring_adapters,
            "settings",
            SimpleNamespace(sandbox_dir=Path(temporary_directory) / "sandbox"),
        ), patch.object(authoring_adapters, "_start_owned_probe", new=start_owned_probe):
            probe = asyncio.run(authoring_adapters.probe_authoring_adapter(spec))
        self.assertTrue(probe.available)
        self.assertNotIn(secret, repr(probe))

    def test_status_response_and_setup_request_are_redacted_and_strict(self):
        with self.assertRaises(Exception):
            AuthoringLaneSetupRequest.model_validate({
                "base_revision": 1,
                "selections": [{"adapter_id": "fixture", "binary": "secret-cli"}],
            })
        status = authoring_adapters.AuthoringAdapterAvailability(
            _spec(), True, True, "fixture 1.0", None,
        )
        self.assertNotIn("secret", repr(status))
