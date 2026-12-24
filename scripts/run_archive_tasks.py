"""Run prompt-only archive tasks with an explicit multi-round session protocol."""

import argparse
import asyncio
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import (  # noqa: E402
    get_harness_definition,
    get_harness_spec,
    harness_supports_sessions,
)
from app.services.archive_package_v3 import (  # noqa: E402
    PACKAGE_FINAL_NAME,
    PACKAGE_STAGE_NAME,
    ArchivePackageV3Error,
    SessionFileSnapshot,
    capture_session_slice,
    finalize_package,
    find_qoder_session_file,
    parse_qoder_session,
    publish_checkpoint,
    session_slice_dict,
    session_snapshot_dict,
    snapshot_session_file,
    verify_checkpoint,
    verify_package,
    write_session_slice,
)
from app.services.archive_package_v3 import (
    atomic_write_bytes as archive_write_bytes,
)
from app.services.archive_package_v3 import (
    atomic_write_json as archive_write_json,
)
from app.services.archive_package_v3 import (
    file_reference as package_reference,
)
from app.services.archive_package_v3 import (
    sha256_file as archive_sha256_file,
)
from app.services.executor import (  # noqa: E402
    HarnessCapturePaths,
    continue_harness,
    execute_harness,
    harness_environment,
    qoder_session_exists,
)
from probe_longhorizon.det_runner import serve_dir, stop  # noqa: E402
from probe_longhorizon.archive_infra import classify_infra, crash_report  # noqa: E402
from probe_longhorizon.smoke import smoke_check  # noqa: E402

SCHEMA_VERSION = 3
FULL_REWRITE_THRESHOLD = 0.5
PROMPT_NAME = re.compile(
    r"^(?:c(\d+)_model_input|round(\d+)_prompt|C(\d+))\.md$"
)
NON_RETRYABLE_INFRA = {
    "auth",
    "quota",
    "usage_limit",
    "binary_missing",
    "cancelled",
    "session_evidence",
}
SENSITIVE_ENV_NAME = re.compile(
    r"(?:TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE)",
    re.IGNORECASE,
)

CONTINUE_NEUTRAL = """You are continuing work on an EXISTING project in {sandbox_path}/.

The project already contains working code from earlier rounds. Before writing anything:
1. List the files in {sandbox_path}/ and READ {sandbox_path}/index.html to see what is already built.

The user's new message for this round is below. Apply it on top of what already exists.

HARD RULES:
- Do NOT rewrite index.html from scratch as a different game; make incremental edits.
- Do NOT remove or break features from earlier rounds unless the new message explicitly says so.
- Keep the same technical stack and the same import map.
- Keep exposing window.__arena_state every frame, updated with the fields the requests specify.

{feedback}
"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def log(task: str, message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}][{task}] {message}", flush=True)


def redact_diagnostic(value: str | None, limit: int) -> str:
    text = (value or "")[-limit:]
    secrets = {
        item
        for name, item in os.environ.items()
        if SENSITIVE_ENV_NAME.search(name) and len(item) >= 8
    }
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    text = re.sub(
        r"(?i)(bearer\s+)[a-z0-9._~+/=-]+",
        r"\1[redacted]",
        text,
    )
    text = re.sub(
        r"(?i)((?:api[_-]?key|token|secret|password|passwd|auth|cookie)\s*[:=]\s*)\S+",
        r"\1[redacted]",
        text,
    )
    text = re.sub(
        r"(?i)(authorization\s*:\s*basic\s+)\S+",
        r"\1[redacted]",
        text,
    )
    text = re.sub(
        r"(?i)(https?://)[^/@\s:]+:[^/@\s]+@",
        r"\1[redacted]@",
        text,
    )
    return text


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def chromium_profile_roots(workspace: Path) -> set[Path]:
    """Recognize Chromium user-data directories created by game self-tests."""
    candidates = [workspace / ".scratch" / "profile"]
    tests = workspace / "_test"
    if tests.is_dir() and not tests.is_symlink():
        candidates.extend(
            item for item in tests.iterdir()
            if re.fullmatch(r"(?:profile-\d+-\d+|prof-\d+)", item.name)
        )
    return {
        profile.relative_to(workspace) for profile in candidates
        if not profile.is_symlink() and not profile.parent.is_symlink()
        and not (profile / "Default").is_symlink()
        and all((profile / name).is_file() and not (profile / name).is_symlink()
                for name in ("Local State", "Last Version", "Default/Preferences"))
    }


def sha256_tree(path: Path, *, exclude_chromium_profiles: bool = False) -> str:
    digest = hashlib.sha256()
    if not path.exists():
        return digest.hexdigest()
    skip_dirs = {"node_modules", ".git", "__pycache__", ".venv"}
    profiles = chromium_profile_roots(path) if exclude_chromium_profiles else set()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        relative_path = item.relative_to(path)
        if any(part in skip_dirs for part in relative_path.parts[:-1]) or any(
            relative_path.is_relative_to(profile) for profile in profiles
        ):
            continue
        relative = relative_path.as_posix()
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(sha256_file(item).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def workspace_sha256(workspace: Path) -> str:
    return sha256_tree(workspace, exclude_chromium_profiles=True)


def workspace_matches(workspace: Path, expected: str) -> bool:
    if workspace_sha256(workspace) == expected:
        return True
    # Existing reports can contain the original fingerprint, including profiles.
    return bool(chromium_profile_roots(workspace)) and sha256_tree(workspace) == expected


def protocol_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "app" / "config.py",
        ROOT / "app" / "services" / "executor.py",
        ROOT / "app" / "services" / "archive_package_v3.py",
        ROOT / "app" / "services" / "scoring.py",
        ROOT / "probe_longhorizon" / "det_runner.py",
        ROOT / "probe_longhorizon" / "archive_infra.py",
        ROOT / "probe_longhorizon" / "smoke.py",
        ROOT / "runtime_module" / "arena_runtime" / "harness_invocation.py",
        ROOT / "runtime_module" / "arena_runtime" / "owned_process.py",
    ):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256_file(path).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        os.chmod(temporary, 0o600)
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    os.chmod(path, 0o600)


def secure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)


def write_package_text(package_root: Path, path: Path, value: str) -> None:
    archive_write_bytes(path, value.encode("utf-8"), root=package_root)


def ensure_package_file(package_root: Path, path: Path, payload: bytes = b"") -> None:
    if not path.exists():
        archive_write_bytes(path, payload, root=package_root)


def build_id_for_harness(harness: str) -> str:
    """Derive a filesystem-safe name from the registered harness/model identity."""
    slug = re.sub(r"[^a-z0-9]+", "-", harness.lower()).strip("-")
    if not slug:
        raise ValueError("empty harness build identity")
    return f"001-{slug}"


def report_build_id(report: dict) -> str:
    """Keep the recorded build directory when resuming."""
    recorded = (report.get("archive_v3") or {}).get("build")
    if recorded is not None:
        match = re.fullmatch(r"builds/([a-zA-Z0-9][a-zA-Z0-9._-]*)", recorded)
        if match is None:
            raise ValueError("invalid recorded archive build path")
        return match[1]
    return build_id_for_harness(report["harness"])


def archive_roots(task_out: Path, report: dict) -> tuple[Path, Path, Path]:
    stage = task_out / PACKAGE_STAGE_NAME
    final = task_out / PACKAGE_FINAL_NAME
    return stage, final, stage / "builds" / report_build_id(report)


def ensure_archive_stage(task_out: Path, report: dict, *, resume: bool) -> tuple[Path, Path]:
    stage, final, build = archive_roots(task_out, report)
    if final.exists() or final.is_symlink():
        if stage.exists() or stage.is_symlink():
            raise ValueError(f"archive v3 stage/final collision for {task_out.name}")
        return final, final / "builds" / build.name
    if stage.is_symlink():
        raise ValueError(f"archive v3 stage must not be a symlink: {stage}")
    if stage.exists() and not resume:
        raise ValueError(f"archive v3 stage already exists: {stage}")
    secure_directory(stage)
    for relative in ("logs", "conversations", "evidence", "checkpoints", "sessions"):
        secure_directory(build / relative)
    marker = stage / PACKAGE_STAGE_NAME
    if not marker.exists():
        archive_write_json(
            marker,
            {"format": "archive-v3", "version": SCHEMA_VERSION, "task": report["task"]},
            root=stage,
        )
    report["archive_v3"] = {
        **report.get("archive_v3", {}),
        "status": "in_progress",
        "path": PACKAGE_STAGE_NAME,
        "final_path": PACKAGE_FINAL_NAME,
        "build": f"builds/{build.name}",
    }
    return stage, build


def resolve_archive_root(task_out: Path, report: dict) -> Path:
    archive = report.get("archive_v3") or {}
    relative = archive.get("path")
    if relative not in {PACKAGE_STAGE_NAME, PACKAGE_FINAL_NAME}:
        raise ValueError(f"invalid archive v3 path for {task_out.name}")
    return task_out / relative


def validate_package_reference(package_root: Path, reference: dict, label: str) -> None:
    if not isinstance(reference, dict):
        raise ValueError(f"missing archive evidence reference: {label}")
    raw_path = reference.get("path")
    if not isinstance(raw_path, str) or raw_path.startswith(("/", "\\")):
        raise ValueError(f"invalid archive evidence reference: {label}")
    path = package_root / raw_path
    try:
        path.resolve().relative_to(package_root.resolve())
    except ValueError as exc:
        raise ValueError(f"invalid archive evidence reference: {label}") from exc
    if (
        not path.is_file()
        or path.stat().st_size != reference.get("size")
        or archive_sha256_file(path) != reference.get("sha256")
    ):
        raise ValueError(f"archive evidence mismatch: {label}")


def validate_archive_evidence(report: dict, task_out: Path) -> None:
    archive = report.get("archive_v3")
    if not isinstance(archive, dict):
        raise ValueError(f"missing archive_v3 state for {task_out.name}")
    package_root = resolve_archive_root(task_out, report)
    final_root = task_out / PACKAGE_FINAL_NAME
    if (
        archive.get("status") == "pending"
        and not report.get("rounds")
        and not package_root.exists()
        and not final_root.exists()
    ):
        return
    if (
        archive.get("status") != "finalized"
        and not package_root.exists()
        and final_root.is_dir()
        and not final_root.is_symlink()
    ):
        verified = verify_package(final_root)
        report["archive_v3"] = {
            **archive,
            "status": "finalized",
            "path": PACKAGE_FINAL_NAME,
            "manifest_sha256": verified["manifest_sha256"],
            "file_count": verified["file_count"],
            "total_bytes": verified["total_bytes"],
        }
        archive = report["archive_v3"]
        package_root = final_root
    if archive.get("status") == "finalized":
        verified = verify_package(package_root)
        if verified["manifest_sha256"] != archive.get("manifest_sha256"):
            raise ValueError(f"archive manifest mismatch for {task_out.name}")
    elif not package_root.is_dir() or package_root.is_symlink():
        raise ValueError(f"archive v3 stage is missing for {task_out.name}")
    for record in report.get("rounds", []):
        for attempt in record.get("attempts", []):
            references = attempt.get("archive_files")
            if not isinstance(references, dict):
                if attempt.get("status") in {"running", "pending"}:
                    continue
                raise ValueError(
                    f"missing attempt archive evidence for {task_out.name} round {record.get('round')}"
                )
            for key, reference in references.items():
                validate_package_reference(
                    package_root,
                    reference,
                    f"round {record.get('round')} attempt {attempt.get('attempt')} {key}",
                )
        checkpoint = record.get("checkpoint")
        if record.get("status") == "complete":
            if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("path"), str):
                raise ValueError(f"missing accepted checkpoint for {task_out.name} round {record.get('round')}")
            checkpoint_root = package_root / checkpoint["path"]
            verified = verify_checkpoint(checkpoint_root)
            if verified["manifest_sha256"] != checkpoint.get("manifest_sha256"):
                raise ValueError(f"checkpoint mismatch for {task_out.name} round {record.get('round')}")


def natural_prompts(task_dir: Path) -> list[Path]:
    numbered: dict[int, Path] = {}
    locations = [task_dir]
    prompt_dir = task_dir / "prompts"
    if prompt_dir.is_dir():
        locations.append(prompt_dir)
    for location in locations:
        for path in location.iterdir():
            if not path.is_file():
                continue
            match = PROMPT_NAME.fullmatch(path.name)
            if not match:
                continue
            number = int(next(group for group in match.groups() if group is not None))
            if number in numbered:
                raise ValueError(f"duplicate round {number} in {task_dir}")
            numbered[number] = path
    expected = list(range(1, len(numbered) + 1))
    if sorted(numbered) != expected:
        raise ValueError(f"round prompts must be consecutive from 1 in {task_dir}")
    return [numbered[number] for number in expected]


def input_manifest(task_dir: Path, prompts: list[Path]) -> dict:
    symlinks = [path for path in task_dir.rglob("*") if path.is_symlink()]
    if symlinks:
        raise ValueError(f"task inputs must not contain symlinks: {symlinks[0]}")
    assets = task_dir / "assets"
    return {
        "task_dir": str(task_dir.resolve()),
        "prompts": [
            {"round": index, "file": path.name, "sha256": sha256_file(path)}
            for index, path in enumerate(prompts, 1)
        ],
        "assets_sha256": sha256_tree(assets) if assets.is_dir() else None,
    }


def batch_manifest(provenance: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "harness": provenance["harness"],
        "session_mode": provenance["session_mode"],
        "run_config": provenance["run_config"],
        "protocol_sha256": provenance["protocol_sha256"],
        "inputs": provenance["inputs"],
    }


def command_output(argv: list[str]) -> str:
    result = subprocess.run(
        argv,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return (result.stdout or result.stderr).strip()[:500]


def git_provenance() -> dict:
    return {
        "head": command_output(["git", "rev-parse", "HEAD"]),
        "dirty": bool(
            command_output(["git", "status", "--porcelain", "--untracked-files=no"])
        ),
    }


async def verify_chromium() -> None:
    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=True,
            args=[
                "--password-store=basic",
                "--use-mock-keychain",
                "--use-gl=angle",
                "--enable-unsafe-swiftshader",
            ],
        )
        await browser.close()


async def preflight(
    task_dirs: list[Path],
    harness: str,
    session_mode: str,
    out_root: Path,
    *,
    resume: bool,
    run_config: dict | None = None,
    check_browser: bool = True,
) -> dict:
    if session_mode not in {"same", "fresh"}:
        raise ValueError(f"unknown session mode '{session_mode}'")
    spec = get_harness_spec(harness)
    definition = get_harness_definition(harness)
    if spec is None or definition is None:
        raise ValueError(f"unknown harness preset '{harness}'")
    if session_mode == "same" and not harness_supports_sessions(harness):
        raise ValueError(f"harness '{harness}' does not support same-session execution")

    binary = shutil.which(spec.binary, path=harness_environment()["PATH"])
    if binary is None:
        raise ValueError(f"binary '{spec.binary}' not found in PATH")

    for task_dir in task_dirs:
        if task_dir.is_symlink():
            raise ValueError(f"task directory must not be a symlink: {task_dir}")
    resolved_tasks = [path.resolve() for path in task_dirs]
    resolved_output = out_root.resolve()
    names = [path.name for path in resolved_tasks]
    if len(names) != len(set(names)):
        raise ValueError("task directory basenames must be unique")
    for task_dir in resolved_tasks:
        if resolved_output.is_relative_to(task_dir) or task_dir.is_relative_to(
            resolved_output
        ):
            raise ValueError(f"output root must not overlap task inputs: {task_dir}")
    if not resume and resolved_output.exists() and any(resolved_output.iterdir()):
        raise ValueError(f"fresh output root is not empty: {resolved_output}")

    manifests = {}
    for task_dir in resolved_tasks:
        if not task_dir.is_dir():
            raise ValueError(f"task directory does not exist: {task_dir}")
        prompts = natural_prompts(task_dir)
        if not prompts:
            raise ValueError(
                f"task directory has no supported round prompts: {task_dir}"
            )
        manifests[task_dir.name] = input_manifest(task_dir, prompts)
        task_out = out_root / task_dir.name
        report_path = task_out / "report.json"
        if resume and task_out.exists():
            if task_out.is_symlink() or any(
                path.is_symlink() for path in task_out.rglob("*")
            ):
                raise ValueError(f"resume output must not contain symlinks: {task_out}")
            if not report_path.is_file():
                raise ValueError(f"incomplete task output has no report: {report_path}")
        elif not resume and task_out.exists():
            raise ValueError(f"fresh output already exists: {task_out}")

    if check_browser:
        await verify_chromium()

    provenance = {
        "harness": harness,
        "display_name": spec.display_name,
        "binary": str(Path(binary).resolve()),
        "cli_version": command_output([binary, "--version"]),
        "argv": list(definition.evaluation.argv),
        "session_mode": session_mode,
        "session_start_flag": definition.evaluation.session_start_flag,
        "session_resume_flag": definition.evaluation.session_resume_flag,
        "git": git_provenance(),
        "runner_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": protocol_sha256(),
        "run_config": run_config or {},
        "inputs": manifests,
    }
    if resume:
        batch_path = out_root / "run.json"
        try:
            recorded_batch = json.loads(batch_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load batch manifest {batch_path}: {exc}") from exc
        if recorded_batch.get("schema_version") == 2:
            raise ValueError("batch schema v2 requires archive-v3 backfill before resume")
        if recorded_batch != batch_manifest(provenance):
            raise ValueError(f"resume batch provenance mismatch: {batch_path}")
        for task_dir in resolved_tasks:
            task_out = out_root / task_dir.name
            if not task_out.exists():
                continue
            try:
                report = json.loads(
                    (task_out / "report.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"cannot load resume report for {task_dir.name}: {exc}"
                ) from exc
            validate_report(
                report,
                task_dir,
                harness,
                session_mode,
                manifests[task_dir.name],
                provenance,
                task_out,
            )
    return provenance


def new_report(
    task_dir: Path,
    harness: str,
    session_mode: str,
    provenance: dict,
) -> dict:
    now = utc_now()
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": str(uuid.uuid4()),
        "task": task_dir.name,
        "task_dir": str(task_dir.resolve()),
        "harness": harness,
        "session_mode": session_mode,
        "session_id": str(uuid.uuid4()) if session_mode == "same" else None,
        "session_established": False,
        "status": "pending",
        "created_at": now,
        "updated_at": now,
        "provenance": {
            key: provenance[key]
            for key in (
                "display_name",
                "binary",
                "cli_version",
                "argv",
                "session_start_flag",
                "session_resume_flag",
                "git",
                "runner_sha256",
                "protocol_sha256",
                "run_config",
                "command",
            )
        },
        "inputs": provenance["inputs"][task_dir.name],
        "archive_v3": {
            "status": "pending",
            "path": PACKAGE_STAGE_NAME,
            "final_path": PACKAGE_FINAL_NAME,
            "build": f"builds/{build_id_for_harness(harness)}",
        },
        "rounds": [],
    }


def validate_report(
    report: dict,
    task_dir: Path,
    harness: str,
    session_mode: str,
    manifest: dict,
    provenance: dict,
    task_out: Path,
) -> None:
    if report.get("schema_version") == 2:
        raise ValueError(
            f"report schema v2 for {task_dir.name} requires archive-v3 backfill"
        )
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported report schema for {task_dir.name}")
    expected = {
        "task": task_dir.name,
        "task_dir": str(task_dir.resolve()),
        "harness": harness,
        "session_mode": session_mode,
        "inputs": manifest,
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"resume provenance mismatch for {task_dir.name}: {key}")
    if session_mode == "same":
        try:
            parsed_session_id = uuid.UUID(report.get("session_id", ""))
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"invalid or missing session id for {task_dir.name}"
            ) from exc
        if parsed_session_id.version != 4:
            raise ValueError(f"session id must be UUIDv4 for {task_dir.name}")
        if not isinstance(report.get("session_established"), bool):
            raise ValueError(f"invalid session state for {task_dir.name}")
    elif report.get("session_id") is not None:
        raise ValueError(f"fresh-session report has a session id for {task_dir.name}")

    recorded_provenance = report.get("provenance", {})
    for key in (
        "binary",
        "cli_version",
        "argv",
        "session_start_flag",
        "session_resume_flag",
        "runner_sha256",
        "protocol_sha256",
        "run_config",
    ):
        if recorded_provenance.get(key) != provenance.get(key):
            raise ValueError(f"resume runtime mismatch for {task_dir.name}: {key}")

    prompt_records = manifest["prompts"]
    records = report.get("rounds", [])
    if not isinstance(records, list) or len(records) > len(prompt_records):
        raise ValueError(f"invalid report rounds for {task_dir.name}")
    terminal_statuses = {"complete", "complete_with_failures"}
    if report.get("status") in terminal_statuses:
        if len(records) != len(prompt_records) or any(
            record.get("status") not in {"complete", "failed"}
            for record in records
        ):
            raise ValueError(
                f"incomplete rounds in terminal report for {task_dir.name}"
            )
        expected_status = (
            "complete"
            if all(record.get("status") == "complete" for record in records)
            else "complete_with_failures"
        )
        if report.get("status") != expected_status:
            raise ValueError(f"invalid terminal status for {task_dir.name}")
        if report.get("summary") != summarize(report, len(prompt_records)):
            raise ValueError(f"summary mismatch for terminal report {task_dir.name}")
    unfinished_seen = False
    for expected_round, record in enumerate(records, 1):
        expected_prompt = prompt_records[expected_round - 1]
        if record.get("round") != expected_round:
            raise ValueError(f"non-consecutive report rounds for {task_dir.name}")
        if (
            record.get("prompt_file") != expected_prompt["file"]
            or record.get("prompt_sha256") != expected_prompt["sha256"]
        ):
            raise ValueError(
                f"round provenance mismatch for {task_dir.name} round {expected_round}"
            )
        staged_prompt = task_out / "artifacts" / f"round{expected_round:02d}_prompt.md"
        if (
            not staged_prompt.is_file()
            or sha256_file(staged_prompt) != expected_prompt["sha256"]
        ):
            raise ValueError(
                f"staged prompt mismatch for {task_dir.name} round {expected_round}"
            )
        status = record.get("status")
        if status not in {"complete", "failed"}:
            if unfinished_seen:
                raise ValueError(f"multiple unfinished rounds for {task_dir.name}")
            unfinished_seen = True
            continue
        if unfinished_seen:
            raise ValueError(
                f"finalized round follows an unfinished round for {task_dir.name}"
            )
        if not isinstance(record.get("workspace_sha256"), str):
            raise ValueError(
                f"missing workspace evidence for {task_dir.name} round {expected_round}"
            )
        expected_snapshot = Path("artifacts") / f"round{expected_round:02d}_index.html"
        snapshot_sha256 = None
        if record.get("snapshot") is not None:
            if record.get("snapshot") != str(expected_snapshot):
                raise ValueError(
                    f"invalid snapshot path for {task_dir.name} round {expected_round}"
                )
            snapshot = task_out / expected_snapshot
            snapshot_sha256 = sha256_file(snapshot) if snapshot.is_file() else None
            if snapshot_sha256 != record.get("snapshot_sha256"):
                raise ValueError(
                    f"snapshot mismatch for {task_dir.name} round {expected_round}"
                )
        attempts = record.get("attempts")
        last_attempt = attempts[-1] if isinstance(attempts, list) and attempts else None
        if not last_attempt or last_attempt.get("status") not in {
            "finished",
            "interrupted",
        }:
            raise ValueError(
                f"incomplete attempt evidence for {task_dir.name} round {expected_round}"
            )
        if status == "complete":
            outcome = last_attempt.get("outcome")
            accepted = bool(
                outcome == "completed"
                or (outcome == "timeout" and last_attempt.get("timeout_accepted"))
            )
            if not (
                accepted
                and (last_attempt.get("smoke") or {}).get("alive")
                and snapshot_sha256 is not None
                and last_attempt.get("index_sha256") == snapshot_sha256
                and record.get("no_op")
                == (outcome == "completed" and not last_attempt.get("index_changed"))
            ):
                raise ValueError(
                    f"incomplete success evidence for {task_dir.name} round {expected_round}"
                )
        elif not isinstance(record.get("failure_reason"), str):
            raise ValueError(
                f"missing failure evidence for {task_dir.name} round {expected_round}"
            )
    validate_archive_evidence(report, task_out)


def load_or_create_report(
    task_dir: Path,
    harness: str,
    session_mode: str,
    task_out: Path,
    provenance: dict,
    *,
    resume: bool,
) -> dict:
    report_path = task_out / "report.json"
    manifest = provenance["inputs"][task_dir.name]
    if not resume:
        return new_report(task_dir, harness, session_mode, provenance)
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load resume report {report_path}: {exc}") from exc
    validate_report(
        report,
        task_dir,
        harness,
        session_mode,
        manifest,
        provenance,
        task_out,
    )
    return report


async def screenshot(url: str, path: Path) -> None:
    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            args=[
                "--password-store=basic",
                "--use-mock-keychain",
                "--use-gl=angle",
                "--enable-unsafe-swiftshader",
            ]
        )
        try:
            page = await (
                await browser.new_context(viewport={"width": 1280, "height": 720})
            ).new_page()
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(2500)
            await page.screenshot(path=str(path))
        finally:
            await browser.close()


def stage_inputs(
    task_dir: Path,
    prompts: list[Path],
    artifacts: Path,
    workspace: Path,
    manifest: dict,
    *,
    prepare_assets: bool,
) -> None:
    for source, expected in zip(prompts, manifest["prompts"]):
        destination = artifacts / f"round{expected['round']:02d}_prompt.md"
        if prepare_assets:
            payload = source.read_bytes()
            if hashlib.sha256(payload).hexdigest() != expected["sha256"]:
                raise ValueError(f"prompt changed after preflight: {source}")
            destination.write_bytes(payload)
        elif (
            not destination.is_file() or sha256_file(destination) != expected["sha256"]
        ):
            raise ValueError(f"staged prompt mismatch: {destination}")

    if not prepare_assets:
        return
    assets = task_dir / "assets"
    if assets.is_dir():
        destination = workspace / "assets"
        shutil.copytree(assets, destination, dirs_exist_ok=True)
        if sha256_tree(destination) != manifest["assets_sha256"]:
            raise ValueError(f"assets changed during staging: {assets}")

    three_dst = workspace / "assets" / "_shared" / "three"
    repo_three = ROOT / "benchmarks" / "_shared" / "three"
    if (
        repo_three.is_dir()
        and (three_dst / "build").is_dir()
        and not (three_dst / "jsm").is_dir()
    ):
        shutil.rmtree(three_dst, ignore_errors=True)
        shutil.copytree(repo_three, three_dst)


def finalized_prefix(report: dict, task_out: Path) -> int:
    finalized = 0
    for record in report["rounds"]:
        if record.get("status") not in {"complete", "failed"}:
            break
        if snapshot_path := record.get("snapshot"):
            snapshot = task_out / snapshot_path
            if not snapshot.is_file() or sha256_file(snapshot) != record.get(
                "snapshot_sha256"
            ):
                raise ValueError(f"snapshot changed after round {record['round']}")
        finalized += 1
    return finalized


def file_similarity(first: Path, second: Path) -> float:
    return difflib.SequenceMatcher(
        None,
        first.read_text(errors="replace").splitlines(),
        second.read_text(errors="replace").splitlines(),
    ).ratio()


def summarize(report: dict, total_rounds: int) -> dict:
    finalized = [
        record
        for record in report["rounds"]
        if record.get("status") in {"complete", "failed"}
    ]
    complete = [record for record in finalized if record.get("status") == "complete"]
    failed = [record for record in finalized if record.get("status") == "failed"]
    return {
        "rounds_total": total_rounds,
        "rounds_processed": len(finalized),
        "rounds_completed": len(complete),
        "rounds_failed": len(failed),
        "rounds_alive": sum(
            bool((record.get("smoke") or {}).get("alive")) for record in finalized
        ),
        "timeouts_accepted": sum(
            bool(record.get("timeout_accepted")) for record in complete
        ),
        "no_op_rounds": sum(bool(record.get("no_op")) for record in complete),
    }


def attempt_ready_to_finalize(attempt: dict, index_path: Path) -> bool:
    infra_kind = attempt.get("infra", [None])[0] if attempt.get("infra") else None
    if infra_kind in NON_RETRYABLE_INFRA:
        return False
    if not (
        attempt.get("status") == "finished"
        and attempt.get("outcome") in {"completed", "timeout"}
        and (attempt.get("smoke") or {}).get("alive")
        and index_path.is_file()
        and attempt.get("index_sha256") == sha256_file(index_path)
    ):
        return False
    return attempt.get("outcome") == "completed" or bool(
        attempt.get("timeout_accepted")
    )


class TaskOutputLock:
    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                if self.handle.tell() == 0:
                    self.handle.write(b"\0")
                    self.handle.flush()
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError) as exc:
            self.handle.close()
            self.handle = None
            raise RuntimeError(
                f"task output is already locked: {self.path.parent}"
            ) from exc

    def release(self) -> None:
        if self.handle is None:
            return
        if os.name == "nt":
            import msvcrt

            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()
        self.handle = None


def attempt_process_is_alive(
    build_root: Path,
    round_number: int,
    attempt_number: int,
) -> bool:
    invocation = (
        build_root
        / "logs"
        / f"round-{round_number:02d}"
        / f"attempt-{attempt_number:02d}"
        / "invocation.json"
    )
    try:
        process_id = json.loads(invocation.read_bytes()).get("process_id")
        if not isinstance(process_id, int) or process_id <= 0:
            return False
        os.kill(process_id, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def attempt_directories(
    build_root: Path, round_number: int, attempt_number: int
) -> tuple[Path, Path, Path]:
    relative = Path(f"round-{round_number:02d}") / f"attempt-{attempt_number:02d}"
    logs = build_root / "logs" / relative
    evidence = build_root / "evidence" / relative
    conversation = build_root / "conversations" / relative
    for path in (logs, evidence, conversation):
        if path.exists():
            raise ValueError(f"archive attempt directory collision: {path}")
        secure_directory(path)
    return logs, evidence, conversation


def locate_qoder_session(report: dict, workspace: Path, harness: str) -> Path | None:
    spec = get_harness_spec(harness)
    if report.get("session_mode") != "same" or spec is None or spec.binary != "qodercli":
        return None
    try:
        return find_qoder_session_file(report["session_id"], workspace)
    except ArchivePackageV3Error as exc:
        if exc.code == "session_missing":
            return None
        raise


def snapshot_attempt_session(
    report: dict, workspace: Path, harness: str
) -> tuple[Path, object] | None:
    session_path = locate_qoder_session(report, workspace, harness)
    if session_path is None:
        return None
    return session_path, snapshot_session_file(session_path)


def persisted_session_before(
    attempt: dict,
) -> tuple[Path, SessionFileSnapshot] | None:
    stored = attempt.get("session_before")
    if not isinstance(stored, dict) or stored.get("exists") is False:
        return None
    path = stored.get("path")
    snapshot = stored.get("snapshot")
    if not isinstance(path, str) or not isinstance(snapshot, dict):
        return None
    try:
        return Path(path), SessionFileSnapshot(**snapshot)
    except TypeError:
        return None


def capture_attempt_session(
    package_root: Path,
    logs: Path,
    conversation: Path,
    report: dict,
    workspace: Path,
    harness: str,
    before: tuple[Path, object] | None,
) -> dict:
    trace = logs / "native-trace.jsonl"
    usage_path = logs / "usage.json"
    metadata_path = conversation / "session.json"
    spec = get_harness_spec(harness)
    native_applicable = (
        report.get("session_mode") == "same"
        and spec is not None
        and spec.binary == "qodercli"
    )
    if not native_applicable:
        ensure_package_file(package_root, trace)
        metadata = {
            "status": "not_applicable",
            "protocol": (
                "fresh_session"
                if report.get("session_mode") != "same"
                else "non_qoder_harness"
            ),
        }
        parsed = {"status": "not_applicable", "usage": {"records": [], "totals": {}}}
    else:
        after = locate_qoder_session(report, workspace, harness)
        if after is None:
            ensure_package_file(package_root, trace)
            metadata = {"status": "missing", "protocol": "native_cli"}
            parsed = {"status": "missing", "usage": {"records": [], "totals": {}}}
        else:
            if before is None:
                session_slice = write_session_slice(
                    after, trace, start=0, root=package_root
                )
                start_snapshot = None
            else:
                before_path, start_snapshot = before
                if before_path != after:
                    raise ArchivePackageV3Error("session_replaced", str(after))
                session_slice = capture_session_slice(
                    after, trace, start_snapshot, root=package_root
                )
            parsed = parse_qoder_session(trace)
            metadata = {
                "status": "captured",
                "protocol": "native_cli",
                "session_id": report["session_id"],
                "slice": session_slice_dict(session_slice),
                "start_snapshot": (
                    session_snapshot_dict(start_snapshot, include_path=False)
                    if start_snapshot is not None
                    else {"exists": False, "size": 0}
                ),
            }
    archive_write_json(usage_path, parsed, root=package_root)
    archive_write_json(metadata_path, metadata, root=package_root)
    return metadata


def safe_capture_attempt_session(
    package_root: Path,
    logs: Path,
    conversation: Path,
    report: dict,
    workspace: Path,
    harness: str,
    before: tuple[Path, object] | None,
) -> dict:
    try:
        return capture_attempt_session(
            package_root,
            logs,
            conversation,
            report,
            workspace,
            harness,
            before,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        ensure_package_file(package_root, logs / "native-trace.jsonl")
        archive_write_json(
            logs / "usage.json",
            {"status": "capture_error", "error": error, "usage": {"records": [], "totals": {}}},
            root=package_root,
        )
        archive_write_json(
            conversation / "session.json",
            {"status": "capture_error", "error": error},
            root=package_root,
        )
        return {"status": "capture_error", "error": error}


def capture_not_started_session(
    package_root: Path,
    logs: Path,
    conversation: Path,
) -> dict:
    ensure_package_file(package_root, logs / "native-trace.jsonl")
    archive_write_json(
        logs / "usage.json",
        {"status": "not_started", "usage": {"records": [], "totals": {}}},
        root=package_root,
    )
    archive_write_json(
        conversation / "session.json",
        {"status": "not_started", "protocol": "native_cli"},
        root=package_root,
    )
    return {"status": "not_started", "protocol": "native_cli"}


def attempt_capture_paths(logs: Path) -> HarnessCapturePaths:
    return HarnessCapturePaths(
        invocation_path=logs / "invocation.json",
        effective_prompt_path=logs / "effective.md",
        stdout_path=logs / "stdout.log",
        stderr_path=logs / "stderr.log",
    )


def complete_executor_capture(
    package_root: Path,
    logs: Path,
    submitted: str,
    harness: str,
    action: str,
) -> None:
    ensure_package_file(package_root, logs / "effective.md", submitted.encode("utf-8"))
    if not (logs / "invocation.json").exists():
        archive_write_json(
            logs / "invocation.json",
            {"harness": harness, "action": action, "capture": "runner_fallback"},
            root=package_root,
        )
    for path in (logs / "stdout.log", logs / "stderr.log"):
        partial = Path(f"{path}.partial")
        if not path.exists() and partial.is_file() and not partial.is_symlink():
            os.replace(partial, path)
        ensure_package_file(package_root, path)
    for path in (
        logs / "effective.md",
        logs / "invocation.json",
        logs / "stdout.log",
        logs / "stderr.log",
    ):
        os.chmod(path, 0o600)


async def capture_attempt_evidence(
    package_root: Path,
    evidence: Path,
    index_path: Path,
    url: str,
    browser_call,
) -> tuple[dict | None, dict]:
    smoke = None
    smoke_error = None
    if index_path.is_file():
        try:
            smoke = await browser_call(smoke_check, url)
        except Exception as exc:
            smoke_error = f"{type(exc).__name__}: {exc}"
    smoke_payload = (
        smoke
        if smoke is not None
        else {
            "alive": False,
            "attempted": index_path.is_file(),
            "reason": smoke_error or "index.html is missing",
        }
    )
    smoke_path = evidence / "smoke.json"
    archive_write_json(smoke_path, smoke_payload, root=package_root)

    image = evidence / "post-attempt.png"
    screenshot_error = None
    if smoke and smoke.get("alive"):
        try:
            await browser_call(screenshot, url, image)
            if image.is_file():
                os.chmod(image, 0o600)
            else:
                screenshot_error = "screenshot capture produced no file"
        except Exception as exc:
            screenshot_error = f"{type(exc).__name__}: {exc}"
    screenshot_state = "captured" if image.is_file() else "missing"
    browser = {
        "url": url,
        "smoke": package_reference(package_root, smoke_path),
        "post_attempt": (
            package_reference(package_root, image) if image.is_file() else None
        ),
        "post_attempt_status": screenshot_state,
        "smoke_error": smoke_error,
        "screenshot_error": screenshot_error,
    }
    browser_path = evidence / "browser.json"
    archive_write_json(browser_path, browser, root=package_root)
    attachments_path = evidence / "attachments.json"
    archive_write_json(
        attachments_path,
        {
            "status": "unsupported",
            "attachments": [],
            "notes": ["local image command parsing is intentionally not inferred"],
        },
        root=package_root,
    )
    return smoke, {
        "smoke": smoke_path,
        "browser": browser_path,
        "attachments": attachments_path,
        **({"post_attempt": image} if image.is_file() else {}),
    }


def capture_unavailable_evidence(
    package_root: Path, evidence: Path, url: str, reason: str
) -> dict:
    smoke_path = evidence / "smoke.json"
    browser_path = evidence / "browser.json"
    attachments_path = evidence / "attachments.json"
    archive_write_json(
        smoke_path,
        {"alive": False, "attempted": False, "reason": reason},
        root=package_root,
    )
    archive_write_json(
        browser_path,
        {"url": url, "post_attempt": None, "post_attempt_status": "missing", "reason": reason},
        root=package_root,
    )
    archive_write_json(
        attachments_path,
        {"status": "unsupported", "attachments": [], "notes": [reason]},
        root=package_root,
    )
    return {
        "smoke": smoke_path,
        "browser": browser_path,
        "attachments": attachments_path,
    }


def persist_attempt_result(
    package_root: Path,
    logs: Path,
    evidence_files: dict,
    attempt: dict,
    result: dict | None,
) -> None:
    metrics_path = logs / "metrics.json"
    archive_write_json(metrics_path, (result or {}).get("metrics") or {}, root=package_root)
    attempt_path = logs / "attempt.json"
    stored = {
        key: value
        for key, value in attempt.items()
        if key not in {"archive_files", "stdout_tail", "stderr_tail"}
    }
    archive_write_json(attempt_path, stored, root=package_root)
    files = {
        "source": logs / "source.md",
        "submitted": logs / "submitted.md",
        "effective": logs / "effective.md",
        "invocation": logs / "invocation.json",
        "stdout": logs / "stdout.log",
        "stderr": logs / "stderr.log",
        "native_trace": logs / "native-trace.jsonl",
        "usage": logs / "usage.json",
        "metrics": metrics_path,
        "attempt": attempt_path,
        **evidence_files,
    }
    attempt["archive_files"] = {
        key: package_reference(package_root, path) for key, path in files.items()
    }


def _credential_path(relative: Path) -> bool:
    names = {part.casefold() for part in relative.parts}
    filename = relative.name.casefold()
    return bool(
        filename == ".env"
        or filename.startswith(".env.")
        or filename in {"credentials.json", "secrets.json", "id_rsa", "id_ed25519"}
        or any(part in {".aws", ".ssh", ".qoder"} for part in names)
    )


def publish_round_checkpoint(
    workspace: Path,
    task_out: Path,
    package_root: Path,
    build_root: Path,
    round_number: int,
    previous: Path | None,
) -> dict:
    checkpoint_parent = build_root / "checkpoints" / f"cp{round_number:02d}"
    final = checkpoint_parent / "game"
    if final.exists():
        verified = verify_checkpoint(final)
        return {
            "path": final.relative_to(package_root).as_posix(),
            "manifest_sha256": verified["manifest_sha256"],
            "artifact_sha256": verified["artifact_sha256"],
            "file_count": verified["file_count"],
        }

    excluded: list[str] = []
    profiles = chromium_profile_roots(workspace)
    with tempfile.TemporaryDirectory(prefix="archive-checkpoint-", dir=task_out) as temporary:
        sanitized = Path(temporary) / "game"
        secure_directory(sanitized)
        for source in sorted(workspace.rglob("*")):
            relative = source.relative_to(workspace)
            if any(relative.is_relative_to(profile) for profile in profiles):
                continue
            if any(part in {"node_modules", ".git", ".venv", "__pycache__"} for part in relative.parts):
                continue
            if source.is_symlink():
                raise ValueError(f"workspace checkpoint contains symlink: {source}")
            if _credential_path(relative):
                excluded.append(relative.as_posix())
                continue
            destination = sanitized / relative
            if source.is_dir():
                secure_directory(destination)
            elif source.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                shutil.copyfile(source, destination)
                os.chmod(destination, 0o600)
        metadata = {"round": round_number, "excluded_credentials": excluded}
        if profiles:
            metadata["excluded_chromium_profiles"] = sorted(path.as_posix() for path in profiles)
        published = publish_checkpoint(
            sanitized,
            checkpoint_parent,
            "game",
            metadata=metadata,
            previous_checkpoint=previous,
        )
    return {
        "path": final.relative_to(package_root).as_posix(),
        "manifest_sha256": published["manifest_sha256"],
        "artifact_sha256": published["artifact_sha256"],
        "file_count": published["file_count"],
    }


def capture_full_session(
    package_root: Path,
    build_root: Path,
    report: dict,
    workspace: Path,
    harness: str,
) -> dict:
    sessions = build_root / "sessions"
    trace = sessions / "native-session.jsonl"
    spec = get_harness_spec(harness)
    native_applicable = (
        report.get("session_mode") == "same"
        and spec is not None
        and spec.binary == "qodercli"
    )
    if not native_applicable:
        metadata = {
            "status": "not_applicable",
            "protocol": (
                "fresh_session"
                if report.get("session_mode") != "same"
                else "non_qoder_harness"
            ),
        }
    else:
        session_path = locate_qoder_session(report, workspace, harness)
        if session_path is None:
            metadata = {"status": "missing", "protocol": "native_cli"}
        else:
            snapshot = snapshot_session_file(session_path)
            session_slice = write_session_slice(
                session_path,
                trace,
                start=0,
                end=snapshot.size,
                root=package_root,
            )
            metadata = {
                "status": "captured",
                "protocol": "native_cli",
                "session_id": report["session_id"],
                "trace": package_reference(package_root, trace),
                "slice": session_slice_dict(session_slice),
                "parser": parse_qoder_session(trace),
            }
    archive_write_json(sessions / "session.json", metadata, root=package_root)
    return metadata


def verify_native_trace_chain(
    package_root: Path,
    report: dict,
    full_session: dict,
) -> None:
    if full_session.get("status") != "captured":
        return
    full_reference = full_session.get("trace")
    if not isinstance(full_reference, dict):
        raise ArchivePackageV3Error("session_trace_missing")
    full_path = package_root / full_reference["path"]
    digest = hashlib.sha256()
    expected_start = 0
    total = 0
    for record in report.get("rounds", []):
        for attempt in record.get("attempts", []):
            session = attempt.get("session") or {}
            reference = (attempt.get("archive_files") or {}).get("native_trace")
            if session.get("status") in {"missing", "not_started"} and reference:
                if reference.get("size") != 0:
                    raise ArchivePackageV3Error("session_trace_gap")
                continue
            if session.get("status") != "captured" or not isinstance(reference, dict):
                raise ArchivePackageV3Error("session_trace_incomplete")
            interval = session.get("slice") or {}
            if interval.get("start") != expected_start:
                raise ArchivePackageV3Error("session_trace_gap")
            if interval.get("end") - interval.get("start") != reference.get("size"):
                raise ArchivePackageV3Error("session_trace_size_mismatch")
            path = package_root / reference["path"]
            payload = path.read_bytes()
            if len(payload) != reference["size"] or hashlib.sha256(payload).hexdigest() != reference["sha256"]:
                raise ArchivePackageV3Error("session_trace_mismatch")
            digest.update(payload)
            total += len(payload)
            expected_start = interval["end"]
    if (
        total != full_reference.get("size")
        or expected_start != full_reference.get("size")
        or digest.hexdigest() != full_reference.get("sha256")
        or archive_sha256_file(full_path) != full_reference.get("sha256")
    ):
        raise ArchivePackageV3Error("session_trace_chain_mismatch")


def portable_inputs(inputs: dict) -> dict:
    return {
        "source_task_name": Path(str(inputs.get("task_dir", ""))).name,
        "prompts": inputs.get("prompts", []),
        "assets_sha256": inputs.get("assets_sha256"),
    }


def portable_rounds(rounds: list[dict]) -> list[dict]:
    copied = json.loads(json.dumps(rounds))
    for record in copied:
        for attempt in record.get("attempts", []):
            session_before = attempt.get("session_before")
            if isinstance(session_before, dict):
                session_before.pop("path", None)
                snapshot = session_before.get("snapshot")
                if isinstance(snapshot, dict):
                    snapshot.pop("path", None)
    return copied


def finalize_archive(
    task_dir: Path,
    task_out: Path,
    workspace: Path,
    harness: str,
    report: dict,
) -> dict:
    stage, final, build = archive_roots(task_out, report)
    if final.exists():
        verified = verify_package(final)
    else:
        if not stage.is_dir() or stage.is_symlink():
            raise ValueError(f"archive v3 stage is missing for {task_dir.name}")
        session = capture_full_session(stage, build, report, workspace, harness)
        spec = get_harness_spec(harness)
        capture_required = any(
            attempt.get("capture_required")
            for record in report.get("rounds", [])
            for attempt in record.get("attempts", [])
        )
        if (
            capture_required
            and report.get("session_mode") == "same"
            and spec is not None
            and spec.binary == "qodercli"
            and session.get("status") != "captured"
        ):
            raise ArchivePackageV3Error("session_trace_missing")
        verify_native_trace_chain(stage, report, session)
        prompts = []
        for record in report["rounds"]:
            source = record["attempts"][0]["archive_files"]["source"]
            prompts.append(
                {
                    "round": record["round"],
                    "file": record["prompt_file"],
                    "sha256": record["prompt_sha256"],
                    "source": source,
                }
            )
        archive_write_json(
            build / "task.json",
            {
                "task": report["task"],
                "inputs": portable_inputs(report["inputs"]),
                "prompts": prompts,
            },
            root=stage,
        )
        archive_write_json(
            build / "build.json",
            {
                "build_id": build.name,
                "harness": harness,
                "session_mode": report["session_mode"],
                "status": report["status"],
                "rounds": portable_rounds(report["rounds"]),
                "session": session,
            },
            root=stage,
        )
        archive_write_json(
            stage / "package.json",
            {
                "format": "archive-v3",
                "version": SCHEMA_VERSION,
                "task": report["task"],
                "builds": [f"builds/{build.name}"],
                "confidentiality": {
                    "native_traces": "confidential",
                    "contains_credentials": "unknown",
                    "distribution_safe": False,
                    "credential_scan": "not_performed",
                },
            },
            root=stage,
        )
        verified = finalize_package(
            stage,
            final,
            metadata={
                "task": report["task"],
                "run_id": report["run_id"],
                "native_traces": "confidential",
            },
        )
    report["archive_v3"] = {
        "status": "finalized",
        "path": PACKAGE_FINAL_NAME,
        "final_path": PACKAGE_FINAL_NAME,
        "build": f"builds/{build.name}",
        "manifest_sha256": verified["manifest_sha256"],
        "file_count": verified["file_count"],
        "total_bytes": verified["total_bytes"],
    }
    return verified


async def finalize_archive_uninterruptibly(*args) -> dict:
    task = asyncio.create_task(asyncio.to_thread(finalize_archive, *args))
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


def is_terminal_report(report: dict) -> bool:
    return report.get("status") in {"complete", "complete_with_failures"} or (
        report.get("status") == "failed"
        and any(record.get("chain_aborted") for record in report.get("rounds", []))
    )


async def run_task(
    task_dir: Path,
    harness: str,
    out_root: Path,
    gen_timeout: int,
    retries: int,
    provenance: dict,
    *,
    resume: bool,
    session_mode: str,
    browser_semaphore: asyncio.Semaphore | None = None,
    max_interrupt_resumes: int = 1,
) -> dict:
    lock = TaskOutputLock(out_root / task_dir.name / ".run.lock")
    lock.acquire()
    try:
        return await _run_task(
            task_dir,
            harness,
            out_root,
            gen_timeout,
            retries,
            provenance,
            resume=resume,
            session_mode=session_mode,
            browser_semaphore=browser_semaphore,
            max_interrupt_resumes=max_interrupt_resumes,
        )
    finally:
        lock.release()


async def _run_task(
    task_dir: Path,
    harness: str,
    out_root: Path,
    gen_timeout: int,
    retries: int,
    provenance: dict,
    *,
    resume: bool,
    session_mode: str,
    browser_semaphore: asyncio.Semaphore | None = None,
    max_interrupt_resumes: int = 1,
) -> dict:
    name = task_dir.name
    task_out = out_root / name
    workspace = task_out / "ws"
    artifacts = task_out / "artifacts"
    report_path = task_out / "report.json"
    prompts = natural_prompts(task_dir)

    resume_existing = resume and report_path.is_file()
    report = load_or_create_report(
        task_dir,
        harness,
        session_mode,
        task_out,
        provenance,
        resume=resume_existing,
    )
    if not resume_existing:
        atomic_write_json(report_path, report)
    package_root, build_root = ensure_archive_stage(
        task_out, report, resume=resume_existing
    )
    final_root = task_out / PACKAGE_FINAL_NAME
    terminal_report = is_terminal_report(report)
    if package_root == final_root:
        if not terminal_report:
            raise ValueError(
                f"final archive exists for non-terminal report {task_out.name}"
            )
        verified = verify_package(final_root)
        report["archive_v3"] = {
            **report["archive_v3"],
            "status": "finalized",
            "path": PACKAGE_FINAL_NAME,
            "manifest_sha256": verified["manifest_sha256"],
            "file_count": verified["file_count"],
            "total_bytes": verified["total_bytes"],
        }
    spec = get_harness_spec(harness)
    if (
        resume_existing
        and not terminal_report
        and session_mode == "same"
        and report.get("session_established")
        and spec is not None
        and spec.binary == "qodercli"
        and not await asyncio.to_thread(
            qoder_session_exists,
            report["session_id"],
            workspace,
        )
    ):
        raise ValueError(f"Qoder session evidence is missing for {name}")
    if terminal_report:
        expected_hash = (
            report["rounds"][-1].get("workspace_sha256") if report["rounds"] else None
        )
        if expected_hash and not await asyncio.to_thread(
            workspace_matches, workspace, expected_hash
        ):
            raise ValueError(f"workspace changed after completed run for {name}")
        await finalize_archive_uninterruptibly(
            task_dir, task_out, workspace, harness, report
        )
        atomic_write_json(report_path, report)
        return report

    artifacts.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    if not report.get("workspace_prepared"):
        await asyncio.to_thread(
            stage_inputs,
            task_dir,
            prompts,
            artifacts,
            workspace,
            report["inputs"],
            prepare_assets=True,
        )
        report["workspace_prepared"] = True
        report["workspace_baseline_sha256"] = await asyncio.to_thread(
            workspace_sha256,
            workspace,
        )
        report["updated_at"] = utc_now()
        atomic_write_json(report_path, report)
    else:
        await asyncio.to_thread(
            stage_inputs,
            task_dir,
            prompts,
            artifacts,
            workspace,
            report["inputs"],
            prepare_assets=False,
        )

    interrupted_attempts: list[tuple[dict, dict]] = []
    for record in report["rounds"]:
        if record.get("status") == "running":
            record["status"] = "interrupted"
            for attempt in record.get("attempts", []):
                if attempt.get("status") == "running":
                    if attempt_process_is_alive(
                        build_root,
                        record["round"],
                        attempt["attempt"],
                    ):
                        raise ValueError(
                            f"previous harness process is still running for {name} "
                            f"round {record['round']} attempt {attempt['attempt']}"
                        )
                    attempt["status"] = "interrupted"
                    attempt["outcome"] = attempt.get("outcome") or "interrupted"
                    attempt["finished_at"] = utc_now()
                    interrupted_attempts.append((record, attempt))

    done = finalized_prefix(report, task_out)
    if not report["rounds"] and report.get("workspace_baseline_sha256"):
        if not await asyncio.to_thread(
            workspace_matches, workspace, report["workspace_baseline_sha256"]
        ):
            raise ValueError(f"workspace changed before first round for {name}")
    if done and len(report["rounds"]) == done:
        expected_hash = report["rounds"][-1].get("workspace_sha256")
        if expected_hash and not await asyncio.to_thread(
            workspace_matches, workspace, expected_hash
        ):
            raise ValueError(f"workspace changed after finalized round for {name}")
    if report.get("status") == "interrupted" and report.get("workspace_sha256"):
        if not await asyncio.to_thread(
            workspace_matches, workspace, report["workspace_sha256"]
        ):
            raise ValueError(f"workspace changed after interruption for {name}")

    server, port = serve_dir(workspace)
    url = f"http://127.0.0.1:{port}/index.html"

    async def browser_call(function, *args):
        if browser_semaphore is None:
            return await function(*args)
        async with browser_semaphore:
            return await function(*args)

    report["url"] = url
    report["status"] = "running"
    report.pop("error", None)
    report.pop("workspace_sha256", None)
    report["updated_at"] = utc_now()
    atomic_write_json(report_path, report)
    log(name, f"{len(prompts)} rounds, harness={harness}, session_mode={session_mode}")

    current_record = None
    current_attempt = None
    current_logs = None
    current_evidence = None
    current_conversation = None
    current_task_text = None
    current_action = None
    current_result = None
    current_session_before = None

    async def recover_interrupted_attempt(record: dict, attempt: dict) -> None:
        round_number = record["round"]
        attempt_number = attempt["attempt"]
        relative = Path(f"round-{round_number:02d}") / f"attempt-{attempt_number:02d}"
        logs = build_root / "logs" / relative
        evidence = build_root / "evidence" / relative
        conversation = build_root / "conversations" / relative
        for directory in (logs, evidence, conversation):
            secure_directory(directory)
        submitted_path = logs / "submitted.md"
        submitted = (
            submitted_path.read_text(encoding="utf-8", errors="replace")
            if submitted_path.is_file()
            else ""
        )
        complete_executor_capture(
            package_root,
            logs,
            submitted,
            harness,
            attempt.get("action") or "resume",
        )
        if attempt.get("invocation_started"):
            attempt["session"] = await asyncio.to_thread(
                safe_capture_attempt_session,
                package_root,
                logs,
                conversation,
                report,
                workspace,
                harness,
                persisted_session_before(attempt),
            )
        else:
            attempt["session"] = capture_not_started_session(
                package_root,
                logs,
                conversation,
            )
        attempt["metrics"] = attempt.get("metrics") or {}
        evidence_files = capture_unavailable_evidence(
            package_root,
            evidence,
            url,
            "recovered after runner interruption; browser state was not captured",
        )
        persist_attempt_result(
            package_root,
            logs,
            evidence_files,
            attempt,
            None,
        )

    for interrupted_record, interrupted_attempt in interrupted_attempts:
        if not interrupted_attempt.get("archive_files"):
            await recover_interrupted_attempt(interrupted_record, interrupted_attempt)
    if interrupted_attempts:
        report["updated_at"] = utc_now()
        atomic_write_json(report_path, report)

    async def persist_interrupted_capture(reason: str) -> None:
        if (
            current_attempt is None
            or current_logs is None
            or current_evidence is None
            or current_conversation is None
            or current_task_text is None
            or current_action is None
            or current_attempt.get("archive_files")
        ):
            return
        complete_executor_capture(
            package_root,
            current_logs,
            current_task_text,
            harness,
            current_action,
        )
        current_attempt["session"] = await asyncio.to_thread(
            safe_capture_attempt_session,
            package_root,
            current_logs,
            current_conversation,
            report,
            workspace,
            harness,
            current_session_before,
        )
        current_attempt["status"] = "interrupted"
        current_attempt["outcome"] = current_attempt.get("outcome") or "interrupted"
        current_attempt["metrics"] = current_attempt.get("metrics") or {}
        current_attempt["finished_at"] = utc_now()
        evidence_files = capture_unavailable_evidence(
            package_root, current_evidence, url, reason
        )
        persist_attempt_result(
            package_root,
            current_logs,
            evidence_files,
            current_attempt,
            current_result,
        )

    try:
        for index, prompt_file in enumerate(prompts):
            round_number = index + 1
            if round_number <= done:
                log(
                    name,
                    f"round {round_number}/{len(prompts)}: verified finalized -> skip",
                )
                continue

            prompt_copy = artifacts / f"round{round_number:02d}_prompt.md"
            text = prompt_copy.read_text(encoding="utf-8")
            if len(report["rounds"]) > index:
                record = report["rounds"][index]
            else:
                record = {
                    "round": round_number,
                    "prompt_file": prompt_file.name,
                    "prompt_sha256": sha256_file(prompt_copy),
                    "prompt_chars": len(text),
                    "status": "pending",
                    "attempts": [],
                }
                report["rounds"].append(record)
            current_record = record

            log(
                name,
                f"=== round {round_number}/{len(prompts)} ({prompt_file.name}) ===",
            )
            index_path = workspace / "index.html"
            last_attempt = record["attempts"][-1] if record["attempts"] else None
            smoke = (last_attempt or {}).get("smoke") or record.get("smoke")
            round_passed = bool(
                last_attempt and attempt_ready_to_finalize(last_attempt, index_path)
            )
            while not round_passed and (
                sum(
                    attempt.get("status") == "finished"
                    for attempt in record["attempts"]
                )
                < retries + 1
                and sum(
                    attempt.get("status") == "interrupted"
                    for attempt in record["attempts"]
                )
                <= max_interrupt_resumes
            ):
                attempt_number = len(record["attempts"]) + 1
                prior_attempts = [
                    attempt
                    for item in report["rounds"]
                    for attempt in item.get("attempts", [])
                ]
                first_call = not prior_attempts
                if session_mode == "same":
                    if first_call:
                        action = "start"
                    elif report["session_established"]:
                        action = "resume"
                    else:
                        session_exists = await asyncio.to_thread(
                            qoder_session_exists,
                            report["session_id"],
                            workspace,
                        )
                        if session_exists:
                            report["session_established"] = True
                            action = "resume"
                        elif all(
                            attempt.get("status") == "interrupted"
                            or attempt.get("outcome") == "timeout"
                            for attempt in prior_attempts
                        ):
                            action = "start"
                        else:
                            raise RuntimeError(
                                f"native session {report['session_id']} was not created"
                            )
                    session_kwargs = {
                        "session_id": report["session_id"],
                        "session_mode": action,
                    }
                else:
                    action = "execute" if first_call else "continue"
                    session_kwargs = {}

                task_text = text
                if smoke and not smoke.get("alive"):
                    task_text = text + crash_report(smoke)

                before_index_sha256 = (
                    sha256_file(index_path) if index_path.is_file() else None
                )
                session_before = None
                attempt = {
                    "attempt": attempt_number,
                    "action": action,
                    "status": "running",
                    "started_at": utc_now(),
                    "index_before_sha256": before_index_sha256,
                    "invocation_started": False,
                }
                record["attempts"].append(attempt)
                current_attempt = attempt
                record["status"] = "running"
                report["status"] = "running"
                report["updated_at"] = utc_now()
                atomic_write_json(report_path, report)

                logs, evidence, conversation = attempt_directories(
                    build_root, round_number, attempt_number
                )
                current_logs = logs
                current_evidence = evidence
                current_conversation = conversation
                current_task_text = task_text
                current_action = action
                current_result = None
                current_session_before = None
                write_package_text(package_root, logs / "source.md", text)
                write_package_text(package_root, logs / "submitted.md", task_text)

                run_id = f"{report['run_id']}_{name}_r{round_number}a{attempt_number}"
                result = None
                try:
                    session_before = await asyncio.to_thread(
                        snapshot_attempt_session, report, workspace, harness
                    )
                    current_session_before = session_before
                    attempt["session_before"] = (
                        {
                            "path": str(session_before[0]),
                            "snapshot": session_snapshot_dict(session_before[1]),
                        }
                        if session_before is not None
                        else {"exists": False, "size": 0}
                    )
                    attempt["invocation_started"] = True
                    report["updated_at"] = utc_now()
                    atomic_write_json(report_path, report)
                    capture = attempt_capture_paths(logs)
                    if action in {"start", "execute"}:
                        result = await execute_harness(
                            harness,
                            task_text,
                            workspace,
                            timeout=gen_timeout,
                            run_id=run_id,
                            capture=capture,
                            **session_kwargs,
                        )
                    else:
                        result = await continue_harness(
                            harness,
                            task_text,
                            workspace,
                            timeout=gen_timeout,
                            run_id=run_id,
                            prompt_template=(
                                None if session_mode == "same" else CONTINUE_NEUTRAL
                            ),
                            capture=capture,
                            **session_kwargs,
                        )
                except BaseException as exc:
                    complete_executor_capture(
                        package_root, logs, task_text, harness, action
                    )
                    if attempt.get("invocation_started"):
                        attempt["session"] = await asyncio.to_thread(
                            safe_capture_attempt_session,
                            package_root,
                            logs,
                            conversation,
                            report,
                            workspace,
                            harness,
                            session_before,
                        )
                    else:
                        attempt["session"] = capture_not_started_session(
                            package_root,
                            logs,
                            conversation,
                        )
                    attempt.update(
                        {
                            "status": "interrupted",
                            "outcome": "interrupted",
                            "error": redact_diagnostic(
                                f"{type(exc).__name__}: {exc}", 800
                            ),
                            "metrics": {},
                            "finished_at": utc_now(),
                            "artifact_present": index_path.is_file(),
                            "index_sha256": (
                                sha256_file(index_path) if index_path.is_file() else None
                            ),
                        }
                    )
                    attempt["index_changed"] = bool(
                        attempt["index_sha256"]
                        and attempt["index_sha256"] != before_index_sha256
                    )
                    evidence_files = capture_unavailable_evidence(
                        package_root,
                        evidence,
                        url,
                        "executor call interrupted before browser evidence",
                    )
                    persist_attempt_result(
                        package_root, logs, evidence_files, attempt, result
                    )
                    report["updated_at"] = utc_now()
                    atomic_write_json(report_path, report)
                    raise

                current_result = result
                complete_executor_capture(package_root, logs, task_text, harness, action)
                attempt["capture_required"] = result.get("capture") is not None
                attempt.update(
                    {
                        key: result.get(key)
                        for key in (
                            "success",
                            "outcome",
                            "exit_code",
                            "artifact_changed",
                            "generation_time_ms",
                            "files_created",
                            "metrics",
                        )
                    }
                )
                attempt["error"] = redact_diagnostic(result.get("error"), 800)
                attempt["artifact_present"] = index_path.is_file()
                attempt["index_sha256"] = (
                    sha256_file(index_path) if index_path.is_file() else None
                )
                attempt["index_changed"] = bool(
                    attempt["index_sha256"]
                    and attempt["index_sha256"] != before_index_sha256
                )
                infra = classify_infra(
                    result.get("stdout_tail"),
                    result.get("stderr_tail"),
                    result.get("error"),
                )
                attempt["infra"] = (
                    [infra[0], redact_diagnostic(infra[1], 300)] if infra else None
                )
                attempt["finished_at"] = utc_now()
                attempt["status"] = "finished"
                if session_mode == "same" and action == "start":
                    session_observed = result.get("outcome") == "completed"
                    if result.get("outcome") == "timeout":
                        session_observed = await asyncio.to_thread(
                            qoder_session_exists,
                            report["session_id"],
                            workspace,
                        )
                    attempt["session_observed"] = session_observed
                    if session_observed:
                        report["session_established"] = True

                attempt["session"] = await asyncio.to_thread(
                    safe_capture_attempt_session,
                    package_root,
                    logs,
                    conversation,
                    report,
                    workspace,
                    harness,
                    session_before,
                )
                capture_result = result.get("capture")
                capture_incomplete = bool(
                    isinstance(capture_result, dict)
                    and any(
                        not reference.get("complete")
                        for reference in capture_result.values()
                        if isinstance(reference, dict)
                    )
                )
                native_required = bool(
                    session_mode == "same"
                    and spec is not None
                    and spec.binary == "qodercli"
                )
                if (
                    capture_incomplete
                    or (
                        capture_result is not None
                        and native_required
                        and attempt["session"].get("status") != "captured"
                    )
                ):
                    attempt["infra"] = [
                        "session_evidence",
                        "required attempt capture is incomplete",
                    ]
                smoke, evidence_files = await capture_attempt_evidence(
                    package_root, evidence, index_path, url, browser_call
                )
                attempt["smoke"] = smoke
                changed_timeout_artifact = bool(
                    result.get("outcome") == "timeout" and attempt["index_changed"]
                )
                infra_kind = attempt["infra"][0] if attempt["infra"] else None
                attempt["timeout_accepted"] = (
                    infra_kind not in NON_RETRYABLE_INFRA
                    and changed_timeout_artifact
                    and bool(smoke and smoke.get("alive"))
                    and (session_mode != "same" or report["session_established"])
                )
                attempt["no_op"] = bool(
                    infra_kind not in NON_RETRYABLE_INFRA
                    and result.get("outcome") == "completed"
                    and smoke
                    and smoke.get("alive")
                    and not attempt["index_changed"]
                )
                persist_attempt_result(
                    package_root, logs, evidence_files, attempt, result
                )
                round_passed = attempt_ready_to_finalize(attempt, index_path)
                report["updated_at"] = utc_now()
                atomic_write_json(report_path, report)
                log(
                    name,
                    f"round {round_number} attempt {attempt_number}: "
                    f"action={action} outcome={result.get('outcome')} "
                    f"index_changed={attempt['index_changed']} "
                    f"alive={bool(smoke and smoke.get('alive'))}",
                )
                if round_passed:
                    break
                infra_kind = attempt["infra"][0] if attempt["infra"] else None
                if infra_kind in NON_RETRYABLE_INFRA or (
                    session_mode == "same"
                    and action == "start"
                    and result.get("outcome") == "failed"
                    and not attempt.get("session_observed")
                ):
                    if infra_kind not in NON_RETRYABLE_INFRA:
                        attempt["infra"] = [
                            "session_missing",
                            "initial failed call did not establish a resumable session",
                        ]
                        persist_attempt_result(
                            package_root, logs, evidence_files, attempt, result
                        )
                    break

            last_attempt = record["attempts"][-1] if record["attempts"] else None
            infra_kind = (
                last_attempt["infra"][0]
                if last_attempt and last_attempt.get("infra")
                else None
            )
            if not round_passed and (
                infra_kind in NON_RETRYABLE_INFRA or infra_kind == "session_missing"
            ):
                record["status"] = "failed"
                record["chain_aborted"] = True
                record["failure_reason"] = f"non-retryable infrastructure: {infra_kind}"
                record["workspace_sha256"] = await asyncio.to_thread(
                    workspace_sha256,
                    workspace,
                )
                report["status"] = "failed"
                report["summary"] = summarize(report, len(prompts))
                report["updated_at"] = utc_now()
                atomic_write_json(report_path, report)
                log(name, f"ABORTING: {record['failure_reason']}")
                break

            if not round_passed:
                record["status"] = "failed"
                record["failure_reason"] = (
                    f"round failed after {len(record['attempts'])} attempts"
                )
                record["smoke"] = (last_attempt or {}).get("smoke")
                record["timeout_accepted"] = False
                record["no_op"] = False
                if index_path.is_file():
                    snapshot = artifacts / f"round{round_number:02d}_index.html"
                    await asyncio.to_thread(shutil.copy2, index_path, snapshot)
                    record["snapshot"] = str(snapshot.relative_to(task_out))
                    record["snapshot_sha256"] = sha256_file(snapshot)
                    record["index_bytes"] = index_path.stat().st_size
                record["workspace_sha256"] = await asyncio.to_thread(
                    workspace_sha256,
                    workspace,
                )
                record["finalized_at"] = utc_now()
                report["summary"] = summarize(report, len(prompts))
                report["updated_at"] = utc_now()
                atomic_write_json(report_path, report)
                log(name, f"CONTINUING AFTER FAILURE: {record['failure_reason']}")
                continue

            snapshot = artifacts / f"round{round_number:02d}_index.html"
            await asyncio.to_thread(shutil.copy2, index_path, snapshot)
            record["snapshot"] = str(snapshot.relative_to(task_out))
            record["snapshot_sha256"] = sha256_file(snapshot)
            record["index_bytes"] = index_path.stat().st_size
            record["smoke"] = smoke
            record["timeout_accepted"] = bool(last_attempt.get("timeout_accepted"))
            record["no_op"] = bool(last_attempt.get("no_op"))
            previous_snapshot = next(
                (
                    task_out / prior["snapshot"]
                    for prior in reversed(report["rounds"][:index])
                    if prior.get("snapshot")
                ),
                None,
            )
            if previous_snapshot is not None:
                similarity = await asyncio.to_thread(
                    file_similarity,
                    previous_snapshot,
                    index_path,
                )
                record["index_similarity"] = round(similarity, 4)
                record["full_rewrite"] = similarity < FULL_REWRITE_THRESHOLD
            image = artifacts / f"round{round_number:02d}.png"
            post_attempt = (last_attempt.get("archive_files") or {}).get("post_attempt")
            try:
                if post_attempt:
                    source_image = package_root / post_attempt["path"]
                    await asyncio.to_thread(shutil.copy2, source_image, image)
                else:
                    await browser_call(screenshot, url, image)
                if image.is_file():
                    record["screenshot"] = str(image.relative_to(task_out))
                    evidence_round = build_root / "evidence" / f"round-{round_number:02d}"
                    secure_directory(evidence_round)
                    formal_image = evidence_round / "screenshot.png"
                    archive_write_bytes(formal_image, image.read_bytes(), root=package_root)
                    record["archive_screenshot"] = package_reference(
                        package_root, formal_image
                    )
                else:
                    record["screenshot_error"] = "screenshot capture produced no file"
            except Exception as exc:
                record["screenshot_error"] = f"{type(exc).__name__}: {exc}"
            previous_checkpoint = next(
                (
                    package_root / prior["checkpoint"]["path"]
                    for prior in reversed(report["rounds"][:index])
                    if prior.get("checkpoint")
                ),
                None,
            )
            record["checkpoint"] = await asyncio.to_thread(
                publish_round_checkpoint,
                workspace,
                task_out,
                package_root,
                build_root,
                round_number,
                previous_checkpoint,
            )
            record["workspace_sha256"] = await asyncio.to_thread(
                workspace_sha256,
                workspace,
            )
            record["status"] = "complete"
            record["completed_at"] = utc_now()
            report["summary"] = summarize(report, len(prompts))
            report["updated_at"] = utc_now()
            atomic_write_json(report_path, report)

        if (
            not any(record.get("chain_aborted") for record in report["rounds"])
            and len(report["rounds"]) == len(prompts)
            and all(
                record.get("status") in {"complete", "failed"}
                for record in report["rounds"]
            )
        ):
            report["status"] = (
                "complete"
                if all(record.get("status") == "complete" for record in report["rounds"])
                else "complete_with_failures"
            )
        report["summary"] = summarize(report, len(prompts))
        report["updated_at"] = utc_now()
        atomic_write_json(report_path, report)
        if is_terminal_report(report):
            await finalize_archive_uninterruptibly(
                task_dir, task_out, workspace, harness, report
            )
            report["updated_at"] = utc_now()
            atomic_write_json(report_path, report)
        log(name, f"DONE: {report['summary']}")
        return report
    except asyncio.CancelledError:
        await persist_interrupted_capture(
            "execution interrupted before browser evidence completed"
        )
        if current_attempt is not None and current_attempt.get("status") == "running":
            current_attempt["status"] = "interrupted"
            current_attempt["finished_at"] = utc_now()
        workspace_hash = await asyncio.to_thread(workspace_sha256, workspace)
        if current_record is not None:
            current_record["status"] = "interrupted"
            current_record["workspace_sha256"] = workspace_hash
        report["status"] = "interrupted"
        report["workspace_sha256"] = workspace_hash
        report["error"] = "CancelledError: execution interrupted"
        report["summary"] = summarize(report, len(prompts))
        report["updated_at"] = utc_now()
        atomic_write_json(report_path, report)
        raise
    except Exception as exc:
        await persist_interrupted_capture(
            "execution failed before browser evidence completed"
        )
        if current_attempt is not None and current_attempt.get("status") == "running":
            current_attempt["status"] = "interrupted"
            current_attempt["finished_at"] = utc_now()
            current_attempt["error"] = redact_diagnostic(
                f"{type(exc).__name__}: {exc}", 800
            )
        workspace_hash = await asyncio.to_thread(workspace_sha256, workspace)
        if current_record is not None and current_record.get("status") == "running":
            current_record["status"] = "interrupted"
            current_record["workspace_sha256"] = workspace_hash
        report["status"] = "interrupted"
        report["workspace_sha256"] = workspace_hash
        report["error"] = redact_diagnostic(f"{type(exc).__name__}: {exc}", 800)
        report["summary"] = summarize(report, len(prompts))
        report["updated_at"] = utc_now()
        atomic_write_json(report_path, report)
        raise
    finally:
        await asyncio.to_thread(stop, server)


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run prompt-only archive tasks with an explicit session protocol.",
        epilog=(
            "Use --session-mode same for the canonical Qoder 1M protocol. "
            "Runner --resume restores report progress; Qoder continuation uses -r internally."
        ),
    )
    parser.add_argument(
        "--harness",
        default="qodercli+qwen3.8-max-1m",
        help="registered Harness preset (default: qodercli+qwen3.8-max-1m)",
    )
    parser.add_argument(
        "--session-mode",
        choices=("same", "fresh"),
        required=True,
        help="same: one native CLI session per task; fresh: workspace-only continuation",
    )
    parser.add_argument(
        "--task",
        action="append",
        required=True,
        help="archive task directory; repeat for parallel tasks",
    )
    parser.add_argument(
        "--out", default=None, help="result root; required with --resume"
    )
    parser.add_argument(
        "--gen-timeout",
        type=int,
        default=14400,
        help="seconds allowed per model attempt (default: 14400 / 4 hours)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="extra completed attempts per failed round",
    )
    parser.add_argument(
        "--max-interrupt-resumes",
        type=int,
        default=1,
        help="extra resumptions after interrupted calls",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=20,
        help="maximum concurrently active tasks",
    )
    parser.add_argument(
        "--browser-concurrency",
        type=int,
        default=4,
        help="maximum concurrent browser checks",
    )
    parser.add_argument(
        "--resume", action="store_true", help="resume a compatible report in --out"
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate without invoking a model",
    )
    parser.add_argument(
        "--allow-unsafe-local-agent",
        action="store_true",
        help="acknowledge that trusted prompts run a local CLI with permission checks disabled",
    )
    args = parser.parse_args()

    if not args.preflight_only and not args.allow_unsafe_local_agent:
        parser.error("model execution requires --allow-unsafe-local-agent")
    if args.resume and not args.out:
        parser.error("--resume requires an explicit --out")
    if args.gen_timeout <= 0:
        parser.error("--gen-timeout must be positive")
    if args.retries < 0:
        parser.error("--retries must be non-negative")
    if args.max_interrupt_resumes < 0:
        parser.error("--max-interrupt-resumes must be non-negative")
    if args.max_concurrency <= 0:
        parser.error("--max-concurrency must be positive")
    if args.browser_concurrency <= 0:
        parser.error("--browser-concurrency must be positive")

    task_dirs = [Path(value) for value in args.task]
    out_root = (
        Path(args.out).expanduser().resolve()
        if args.out
        else (Path("results").resolve() / f"archive_run_{time.strftime('%Y%m%d_%H%M%S')}")
    )
    run_config = {
        "out_root": str(out_root),
        "gen_timeout": args.gen_timeout,
        "retries": args.retries,
        "max_interrupt_resumes": args.max_interrupt_resumes,
        "max_concurrency": args.max_concurrency,
        "browser_concurrency": args.browser_concurrency,
        "trusted_input_acknowledged": bool(args.allow_unsafe_local_agent),
    }
    try:
        provenance = await preflight(
            task_dirs,
            args.harness,
            args.session_mode,
            out_root,
            resume=args.resume,
            run_config=run_config,
        )
        provenance["command"] = [
            sys.executable,
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ]
    except ValueError as exc:
        parser.error(str(exc))

    if args.preflight_only:
        print(json.dumps(provenance, indent=2, ensure_ascii=False))
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    batch_lock = TaskOutputLock(out_root / ".run.lock")
    batch_lock.acquire()
    try:
        if not args.resume:
            atomic_write_json(out_root / "run.json", batch_manifest(provenance))
        task_semaphore = asyncio.Semaphore(args.max_concurrency)
        browser_semaphore = asyncio.Semaphore(args.browser_concurrency)

        async def run_limited(task_dir: Path):
            async with task_semaphore:
                return await run_task(
                    task_dir.resolve(),
                    args.harness,
                    out_root,
                    args.gen_timeout,
                    args.retries,
                    provenance,
                    resume=args.resume,
                    session_mode=args.session_mode,
                    browser_semaphore=browser_semaphore,
                    max_interrupt_resumes=args.max_interrupt_resumes,
                )

        results = await asyncio.gather(
            *[run_limited(task_dir) for task_dir in task_dirs],
            return_exceptions=True,
        )
        failures = []
        summaries = []
        for task_dir, result in zip(task_dirs, results):
            if isinstance(result, BaseException):
                failures.append(
                    {
                        "task": task_dir.name,
                        "error": f"{type(result).__name__}: {result}",
                    }
                )
            else:
                summaries.append({"task": task_dir.name, **result.get("summary", {})})
        print(
            json.dumps(
                {
                    "out_root": str(out_root),
                    "tasks": summaries,
                    "failures": failures,
                },
                indent=2,
            )
        )
        incomplete = any(
            item.get("rounds_completed") != item.get("rounds_total")
            for item in summaries
        )
        return 1 if failures or incomplete else 0
    finally:
        batch_lock.release()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
