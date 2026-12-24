"""Evaluate an existing slice of final-checkpoint shards on a local Arena server.

Use --only or --task-file to restrict the selection. Reports can be resumed
under the same directory or collected into a handback archive.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from app.services.deepseek_judge import external_api_harness  # noqa: E402
from app.services.scene_harness import (  # noqa: E402
    HARDBENCH_V5_XHIGH_JUDGE_HARNESS,
    scene_codex_model,
)
from app.services import terra_judge  # noqa: E402

DEFAULT_HARNESS = HARDBENCH_V5_XHIGH_JUDGE_HARNESS
DEFAULT_WORKERS = 3


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE / `export KEY=VALUE` file without executing shell code."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def load_task_ids(only: list[str] | None, task_file: Path | None) -> list[str]:
    tasks: list[str] = []
    if task_file is not None:
        for raw in task_file.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                tasks.append(line)
    if only:
        tasks.extend(t.strip() for t in only if t.strip())
    return list(dict.fromkeys(tasks))


def validate_harness_and_env(harness: str, env: dict[str, str]) -> None:
    """Fail fast with an actionable message before spawning Arena or burning shards."""
    is_codex = scene_codex_model(harness, allow_xhigh=True) is not None
    is_direct = harness in terra_judge.HARNESSES
    is_external = external_api_harness(harness)
    if not (is_codex or is_direct or is_external):
        raise SystemExit(
            f"Unsupported judge harness: {harness!r}. Use formal Codex "
            f"({DEFAULT_HARNESS}), another Codex preset, direct Terra/Kimi @xhigh, "
            "or a vetted deepseek-api+<model> harness."
        )
    if is_codex and env.get("ARENA_JUDGE_TRANSPORT") != "zcode-agent":
        if not shutil.which("codex", path=env.get("PATH")):
            raise SystemExit(
                f"Harness {harness!r} requires the `codex` CLI on PATH. "
                "Install/login Codex App or Codex CLI first (or pass --harness for an API judge)."
            )
    if (is_direct or is_external) and not env.get("JUDGE_BASE_URL"):
        raise SystemExit(
            f"Harness {harness!r} requires JUDGE_BASE_URL (and JUDGE_API_KEY) to be set "
            "in the environment or via --env-file."
        )


def pick_free_port(preferred: int, *, avoid: set[int] | None = None) -> int:
    avoid = avoid or set()
    for candidate in [preferred, *range(preferred + 1, preferred + 50)]:
        if candidate in avoid:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", candidate))
                return candidate
            except OSError:
                continue
    raise RuntimeError(f"Could not find a free local port near {preferred}")


def _user_codex_has_custom_provider(home: Path | None = None) -> bool:
    """Detect whether ~/.codex/config.toml defines a custom model_provider, proxy base_url, or profile."""
    cfg_path = (home or Path.home()) / ".codex" / "config.toml"
    if not cfg_path.is_file():
        return False
    try:
        import tomllib
        data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    provider = data.get("model_provider")
    providers = data.get("model_providers") or {}
    if provider and isinstance(providers, dict) and provider in providers:
        return True
    if data.get("openai_base_url") or data.get("http_headers"):
        return True
    profiles = data.get("profiles") or {}
    return bool(isinstance(profiles, dict) and profiles)


def probe_codex_connectivity(harness: str, env: dict[str, str], *, timeout_s: int = 60) -> tuple[bool, str]:
    """Run a minimal 1-turn codex exec check to verify model & auth reachability before launching."""
    from app.services.scene_harness import scene_codex_reasoning_effort

    model = scene_codex_model(harness, allow_xhigh=True)
    if not model:
        return True, "non-codex harness; probe skipped"
    binary = shutil.which("codex", path=env.get("PATH"))
    if not binary:
        return False, "codex binary not found on PATH"
    effort = scene_codex_reasoning_effort(harness)
    codex_base_url = env.get("ARENA_CODEX_BASE_URL")
    use_user_cfg = (
        not codex_base_url
        and str(env.get("ARENA_CODEX_USE_USER_CONFIG", "")).strip().lower()
        in {"1", "true", "yes", "on"}
    )
    cmd = [
        binary, "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
        "-m", model, "-c", f'model_reasoning_effort="{effort}"',
    ]
    if not use_user_cfg:
        cmd.append("--ignore-user-config")
    if codex_base_url:
        cmd += [
            "-c", 'model_provider="arena_env"',
            "-c", 'model_providers.arena_env.name="arena_env"',
            "-c", f'model_providers.arena_env.base_url="{codex_base_url}"',
            "-c", 'model_providers.arena_env.wire_api="responses"',
            "-c", 'model_providers.arena_env.requires_openai_auth=true',
        ]
    cmd.append("-")
    try:
        proc = subprocess.run(
            cmd, input="Reply with OK only.\n", capture_output=True, text=True,
            timeout=timeout_s, env=env,
        )
    except subprocess.TimeoutExpired:
        return False, f"codex probe timed out after {timeout_s}s for {harness}"
    if proc.returncode == 0:
        return True, f"codex probe succeeded for {harness} (model={model}, effort={effort})"
    return False, f"codex probe failed for {harness} (exit {proc.returncode})"


def build_runtime_env(
    base_env: dict[str, str],
    *,
    runtime_dir: Path,
    server_port: int,
    preview_port: int,
    allow_drift: bool,
) -> dict[str, str]:
    env = dict(base_env)
    py_parts = [str(REPO), str(REPO / "runtime_module"), str(REPO / "authoring_module")]
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    env["ARENA_SERVER_PORT"] = str(server_port)
    env["ARENA_PREVIEW_PORT"] = str(preview_port)
    env["ARENA_DATA_DIR"] = str(runtime_dir / "server_data")
    env["ARENA_SANDBOX_DIR"] = str(runtime_dir / "sandbox")
    # Enable validated accuracy & efficiency defaults unless the caller explicitly overrode them.
    env.setdefault("ARENA_LEAN_ROUTE_RECOVERY", "true")
    env.setdefault("ARENA_LEAN_VISUAL_AGENT", "true")
    env.setdefault("ARENA_LEAN_RECOVER_BLOCKED_ADAPTER", "true")
    env.setdefault("ARENA_LEAN_VISUAL_ARBITRATION_REPEATS", "1")
    env.setdefault("ARENA_LEAN_PRESPLIT_DIRECT_VISUAL", "true")
    env.setdefault("ARENA_PARALLEL_INDEPENDENT_JUDGMENTS", "true")
    env.setdefault("ARENA_JUDGE_IMAGE_MAX_WIDTH", "640")
    env.setdefault("ARENA_JUDGE_PROMPT_CACHE", "true")
    env.setdefault("ARENA_LEAN_ATOM_CONCURRENCY", "2")
    env.setdefault("ARENA_SKIP_REVIEW_FOR_NATIVE_ONLY_PLAN", "true")
    env.setdefault("ARENA_MAX_CONCURRENT_BROWSERS", "1")
    env.setdefault("ARENA_ADAPTIVE_MIN_DECISION_TIMEOUT_S", "90")
    # Respect ~/.codex/config.toml when the user configured a custom provider and did not
    # supply an explicit ARENA_CODEX_BASE_URL override.
    if not env.get("ARENA_CODEX_BASE_URL") and "ARENA_CODEX_USE_USER_CONFIG" not in env:
        if _user_codex_has_custom_provider():
            env["ARENA_CODEX_USE_USER_CONFIG"] = "true"
    if allow_drift:
        env["ARENA_EVALUATOR_DRIFT"] = "warn"
    else:
        # Clear any inherited ARENA_EVALUATOR_DRIFT=warn so strict mode is actually enforced.
        env["ARENA_EVALUATOR_DRIFT"] = "strict"
    return env


def wait_for_arena(
    api: str,
    timeout_s: int = 90,
    *,
    arena_proc: subprocess.Popen | None = None,
    arena_log_path: Path | None = None,
) -> dict:
    url = f"{api.rstrip('/')}/api/folder-eval/evaluator"
    deadline = time.monotonic() + timeout_s
    last_error = "no response"
    while time.monotonic() < deadline:
        if arena_proc is not None and arena_proc.poll() is not None:
            tail = ""
            if arena_log_path is not None and arena_log_path.is_file():
                lines = arena_log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                tail = "\n" + "\n".join(lines[-20:])
            raise RuntimeError(
                f"Arena server exited prematurely with code {arena_proc.returncode} before ready at {url}{tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
                last_error = f"HTTP {resp.status}"
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last_error = str(exc)
        time.sleep(1.5)
    raise RuntimeError(f"Arena server did not become ready at {url} within {timeout_s}s ({last_error})")


def stop_process_tree(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            if os.name != "nt":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            proc.kill()
        proc.wait(timeout=5)


def note_reused_arena_identity(api_url: str, identity: dict, runtime_dir: Path) -> dict:
    """Record whether a reused Arena is this checkout, without blocking the run.

    `--api` deliberately attaches to a server this script did not start, so the run cannot assume
    the remote checkout matches. Refusing on a mismatch would make the flag useless for the one
    case it exists for (a shared long-running Arena); silently continuing would leave the report
    with no evidence of where it ran. So the comparison is recorded next to the identity, echoed
    as one line, and the run proceeds either way.
    """
    from app.services.trajectory_evaluator import evaluator_sha256

    try:
        local = evaluator_sha256()
    except OSError as error:
        local = None
        local_error = f"{type(error).__name__}: {error}"
    else:
        local_error = None
    attested = identity.get("evaluator_sha256")
    record = {
        "api": api_url,
        "local_evaluator_sha256": local,
        "attested_evaluator_sha256": attested,
        "matches_local_checkout": (local == attested) if (local and attested) else None,
        "reused_server": True,
    }
    if local_error:
        record["local_evaluator_error"] = local_error
    if record["matches_local_checkout"] is False:
        record["warning"] = (
            "The reused Arena attests to a different evaluator than this checkout; reports "
            "written by it describe that code, not this one.")
    out = runtime_dir / "outputs" / "reused_arena_identity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"reused_arena_identity": record}, ensure_ascii=False), flush=True)
    return record


def package_handback(
    spec_root: Path,
    tasks: list[str],
    provider: str,
    output_archive: Path,
    extra_files: list[Path] | None = None,
) -> dict:
    """Bundle only the reports, specs, and logs for the evaluated tasks into a portable tarball."""
    output_archive.parent.mkdir(parents=True, exist_ok=True)
    report_dir_name = f"report_{provider}" if provider else "report"
    included = 0
    selected_tasks = set(tasks) if tasks else None
    with tarfile.open(output_archive, "w:gz") as tar:
        for task_dir in sorted(p for p in spec_root.iterdir() if p.is_dir() and not p.name.startswith("_")):
            if selected_tasks is not None and task_dir.name not in selected_tasks:
                continue
            for report_dir in sorted(task_dir.rglob(report_dir_name)):
                if not report_dir.is_dir():
                    continue
                arcname = Path("specs") / report_dir.relative_to(spec_root)
                tar.add(report_dir, arcname=str(arcname))
                included += 1
        log_root = spec_root / "_shard_logs"
        if log_root.is_dir():
            for log_file in sorted(log_root.glob("*.log")):
                if selected_tasks is not None and log_file.name.split("__", 1)[0] not in selected_tasks:
                    continue
                tar.add(log_file, arcname=str(Path("specs/_shard_logs") / log_file.name))
        for extra in extra_files or []:
            if extra.is_file():
                tar.add(extra, arcname=str(Path("meta") / extra.name))
    return {"archive": str(output_archive), "report_dirs": included}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec_root", type=Path, help="Directory holding <TaskID>/<Model>/parent_shards/*")
    parser.add_argument("--only", nargs="*", help="Task IDs to evaluate (e.g. T001 T002)")
    parser.add_argument("--task-file", type=Path, help="File with one task ID per line")
    parser.add_argument("--harness", default=DEFAULT_HARNESS,
                        help=f"Judge/progress harness (default: {DEFAULT_HARNESS})")
    parser.add_argument("--provider", default="codex_terra",
                        help="Report folder suffix label (default: codex_terra)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"Concurrent shards on this machine (default: {DEFAULT_WORKERS})")
    parser.add_argument("--port", type=int, default=8424, help="Preferred local Arena port")
    parser.add_argument("--preview-port", type=int, default=8415, help="Preferred local preview port")
    parser.add_argument("--api", help="Reuse an already-running Arena URL instead of starting one")
    parser.add_argument("--runtime-dir", type=Path,
                        help="Where to store local server DB, sandbox, logs, PIDs (default: <spec_root>/_student_runtime)")
    parser.add_argument("--env-file", type=Path, help="Optional .env file for API keys / ARENA_CODEX_BASE_URL")
    parser.add_argument("--label", default="slice", help="Identifier used for handback tarball naming")
    parser.add_argument("--allow-drift", action="store_true",
                        help="Set ARENA_EVALUATOR_DRIFT=warn so minor code drift warns instead of aborting")
    parser.add_argument("--no-heal", action="store_true", help="Pass --no-heal to run_final_only_shards.py")
    parser.add_argument("--no-pack", action="store_true", help="Skip creating the handback .tar.gz at the end")
    parser.add_argument("--easy-first", action="store_true", help="Evaluate smaller parent shards first")
    parser.add_argument("--probe-codex", action="store_true",
                        help="Run a 1-turn codex exec connectivity check before starting Arena (exits non-zero on failure)")
    parser.add_argument("--probe-only", action="store_true",
                        help="Only run the codex/environment connectivity check and exit (implies --probe-codex)")
    args = parser.parse_args(argv)

    spec_root = args.spec_root.resolve()
    if not spec_root.is_dir():
        raise SystemExit(f"spec_root does not exist: {spec_root}")

    tasks = load_task_ids(args.only, args.task_file)
    base_env = dict(os.environ)
    if args.env_file is not None:
        base_env.update(load_env_file(args.env_file))
    validate_harness_and_env(args.harness, base_env)

    runtime_dir = (args.runtime_dir or (spec_root / "_student_runtime")).resolve()
    if args.probe_codex or args.probe_only:
        probe_env = build_runtime_env(
            base_env,
            runtime_dir=runtime_dir,
            server_port=args.port,
            preview_port=args.preview_port,
            allow_drift=args.allow_drift,
        )
        ok, msg = probe_codex_connectivity(args.harness, probe_env)
        print(json.dumps({"codex_probe": {"ok": ok, "message": msg, "harness": args.harness,
                                          "use_user_config": probe_env.get("ARENA_CODEX_USE_USER_CONFIG")}},
                         ensure_ascii=False), flush=True)
        if not ok:
            return 2
        if args.probe_only:
            return 0
    (runtime_dir / "logs").mkdir(parents=True, exist_ok=True)
    (runtime_dir / "pids").mkdir(parents=True, exist_ok=True)
    (runtime_dir / "server_data").mkdir(parents=True, exist_ok=True)
    (runtime_dir / "sandbox").mkdir(parents=True, exist_ok=True)
    (runtime_dir / "outputs").mkdir(parents=True, exist_ok=True)

    arena_proc: subprocess.Popen | None = None
    driver_proc: subprocess.Popen | None = None
    arena_log = None
    arena_log_path: Path | None = None
    lock_fd = None
    prev_sigterm = None
    if os.name != "nt":
        import errno as _errno
        import fcntl
        lock_path = runtime_dir / "runner.lock"
        if lock_path.is_symlink():
            raise SystemExit(f"ERROR: refusing to open symlink lock file {lock_path}")
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            raw_fd = os.open(str(lock_path), flags, 0o600)
        except OSError as exc:
            if exc.errno in {_errno.ELOOP, _errno.EPERM}:
                raise SystemExit(f"ERROR: unsafe lock path {lock_path}: {exc}") from exc
            raise
        lock_fd = os.fdopen(raw_fd, "r+", encoding="utf-8")
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_fd.close()
            raise SystemExit(
                f"ERROR: another run_student_eval.py instance is already running for {runtime_dir} ({lock_path})"
            ) from exc
        lock_fd.seek(0)
        lock_fd.truncate()
        lock_fd.write(f"{os.getpid()}\n")
        lock_fd.flush()
        prev_sigterm = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    try:
        if args.api:
            api_url = args.api.rstrip("/")
            run_env = build_runtime_env(
                base_env,
                runtime_dir=runtime_dir,
                server_port=args.port,
                preview_port=args.preview_port,
                allow_drift=args.allow_drift,
            )
        else:
            server_port = pick_free_port(args.port)
            preview_port = pick_free_port(args.preview_port, avoid={server_port})
            api_url = f"http://127.0.0.1:{server_port}"
            run_env = build_runtime_env(
                base_env,
                runtime_dir=runtime_dir,
                server_port=server_port,
                preview_port=preview_port,
                allow_drift=args.allow_drift,
            )
            arena_log_path = runtime_dir / "logs" / "arena.log"
            arena_log = arena_log_path.open("a", encoding="utf-8")
            popen_kwargs: dict = {
                "cwd": str(REPO),
                "env": run_env,
                "stdout": arena_log,
                "stderr": subprocess.STDOUT,
            }
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            arena_proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app",
                 "--host", "127.0.0.1", "--port", str(server_port)],
                **popen_kwargs,
            )
            (runtime_dir / "pids" / "arena.pid").write_text(f"{arena_proc.pid}\n", encoding="utf-8")
            print(json.dumps({"arena_started": api_url, "pid": arena_proc.pid, "log": str(arena_log_path)}), flush=True)

        identity = wait_for_arena(api_url, arena_proc=arena_proc, arena_log_path=arena_log_path)
        if args.api:
            reused_identity = note_reused_arena_identity(api_url, identity, runtime_dir)
            identity = {**identity, "reused_arena": reused_identity}
        identity_file = runtime_dir / "outputs" / "evaluator_identity.json"
        identity_file.write_text(
            json.dumps({**identity, "harness": args.harness, "provider": args.provider, "tasks": tasks},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps({"arena_ready": api_url, **identity, "harness": args.harness}), flush=True)

        driver_cmd = [
            sys.executable,
            str(REPO / "scripts/run_final_only_shards.py"),
            str(spec_root),
            "--api", api_url,
            "--workers", str(args.workers),
            "--harness", args.harness,
            "--provider", args.provider,
        ]
        if args.no_heal:
            driver_cmd.append("--no-heal")
        if args.easy_first:
            driver_cmd.append("--easy-first")
        if tasks:
            driver_cmd += ["--only", *tasks]

        driver_log = runtime_dir / "logs" / f"driver_{args.provider}.log"
        driver_kwargs: dict = {
            "cwd": str(REPO),
            "env": run_env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
        }
        if os.name != "nt":
            driver_kwargs["start_new_session"] = True
        with driver_log.open("a", encoding="utf-8") as stream:
            driver_proc = subprocess.Popen(driver_cmd, **driver_kwargs)
            (runtime_dir / "pids" / "driver.pid").write_text(f"{driver_proc.pid}\n", encoding="utf-8")
            assert driver_proc.stdout is not None
            for line in driver_proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                stream.write(line)
                stream.flush()
            exit_code = driver_proc.wait()

        snap_out = runtime_dir / "outputs"
        subprocess.run(
            [sys.executable, str(REPO / "scripts/progress_snapshot.py"),
             str(spec_root), "--output", str(snap_out)],
            cwd=str(REPO),
            env=run_env,
            check=False,
        )

        if not args.no_pack:
            tar_path = snap_out / f"handback_{args.label}_{args.provider}.tar.gz"
            packed = package_handback(
                spec_root,
                tasks,
                args.provider,
                tar_path,
                extra_files=[identity_file, snap_out / "进度快照.md"],
            )
            print(json.dumps({"handback": packed}, ensure_ascii=False), flush=True)
        return exit_code
    finally:
        stop_process_tree(driver_proc)
        stop_process_tree(arena_proc)
        if arena_log is not None:
            try:
                arena_log.close()
            except Exception:
                pass
        pid_file = runtime_dir / "pids" / "arena.pid"
        if arena_proc is not None and pid_file.is_file():
            pid_file.unlink(missing_ok=True)
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if lock_fd is not None:
            try:
                lock_fd.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
