"""Cursor Cloud Agent API integration for repository-less authoring lanes."""

import asyncio
import io
import json
import os
import shutil
import stat
import uuid
import zipfile
from pathlib import Path, PurePosixPath

import httpx


API_BASE = "https://api.cursor.com"
TERMINAL_STATUSES = {"FINISHED", "ERROR", "CANCELLED", "EXPIRED"}


class CursorCloudError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def api_key() -> str | None:
    value = os.environ.get("CURSOR_API_KEY", "").strip()
    return value or None


class CursorCloudClient:
    def __init__(self, key: str, *, client: httpx.AsyncClient | None = None) -> None:
        self._owned_client = client is None
        self.client = client or httpx.AsyncClient(
            base_url=API_BASE,
            auth=(key, ""),
            timeout=httpx.Timeout(30, read=None),
            follow_redirects=False,
        )

    async def close(self) -> None:
        if self._owned_client:
            await self.client.aclose()

    async def _json(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = await self.client.request(method, path, **kwargs)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise CursorCloudError("cursor_backend_request_failed") from error
        if not isinstance(payload, dict):
            raise CursorCloudError("cursor_backend_response_invalid")
        return payload

    async def probe(self) -> str:
        await self._json("GET", "/v1/models", params={"limit": 1})
        return "Cursor Cloud Agents API v1"

    async def list_models(self) -> tuple[tuple[str, str], ...]:
        payload = await self._json("GET", "/v1/models")
        items = payload.get("items")
        if not isinstance(items, list):
            raise CursorCloudError("cursor_backend_response_invalid")
        choices: list[tuple[str, str]] = []
        seen: set[str] = set()
        for item in items[:256]:
            model_id = item.get("id") if isinstance(item, dict) else None
            display_name = item.get("displayName") if isinstance(item, dict) else None
            if (
                isinstance(model_id, str) and model_id and len(model_id) <= 200
                and isinstance(display_name, str) and display_name and len(display_name) <= 200
                and model_id not in seen
            ):
                seen.add(model_id)
                choices.append((model_id, display_name))
        return tuple(choices)

    async def create_agent(
        self,
        prompt: str,
        model_id: str | None = None,
        *,
        agent_id: str | None = None,
    ) -> tuple[str, str]:
        request = {"prompt": {"text": prompt}, "mode": "agent"}
        if model_id is not None:
            request["model"] = {"id": model_id}
        if agent_id is not None:
            request["agentId"] = agent_id
        payload = await self._json(
            "POST",
            "/v1/agents",
            json=request,
        )
        agent, run = payload.get("agent"), payload.get("run")
        agent_id = agent.get("id") if isinstance(agent, dict) else None
        run_id = run.get("id") if isinstance(run, dict) else None
        if not isinstance(agent_id, str) or not isinstance(run_id, str):
            raise CursorCloudError("cursor_backend_response_invalid")
        return agent_id, run_id

    async def create_run(self, agent_id: str, prompt: str) -> str:
        payload = await self._json(
            "POST",
            f"/v1/agents/{agent_id}/runs",
            json={"prompt": {"text": prompt}, "mode": "agent"},
        )
        run = payload.get("run")
        run_id = run.get("id") if isinstance(run, dict) else None
        if not isinstance(run_id, str):
            raise CursorCloudError("cursor_backend_response_invalid")
        return run_id

    async def get_agent_latest_run(self, agent_id: str) -> str | None:
        payload = await self._json("GET", f"/v1/agents/{agent_id}")
        run_id = payload.get("latestRunId")
        if run_id is None:
            return None
        if not isinstance(run_id, str) or not run_id:
            raise CursorCloudError("cursor_backend_response_invalid")
        return run_id

    async def stream_run(self, agent_id: str, run_id: str, on_event) -> str:
        result_status = None
        event_name = None
        data_lines: list[str] = []

        async def dispatch() -> None:
            nonlocal result_status, event_name, data_lines
            if not event_name or not data_lines:
                event_name, data_lines = None, []
                return
            try:
                payload = json.loads("\n".join(data_lines))
            except json.JSONDecodeError:
                raise CursorCloudError("cursor_backend_stream_invalid")
            on_event(event_name, payload)
            if event_name == "result" and isinstance(payload, dict):
                result_status = payload.get("status")
            if event_name == "error":
                raise CursorCloudError("cursor_backend_run_failed")
            event_name, data_lines = None, []

        try:
            async with self.client.stream(
                "GET",
                f"/v1/agents/{agent_id}/runs/{run_id}/stream",
                headers={"Accept": "text/event-stream"},
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        await dispatch()
                    elif line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].strip())
                await dispatch()
        except CursorCloudError:
            raise
        except httpx.HTTPError as error:
            raise CursorCloudError("cursor_backend_request_failed") from error
        if result_status != "FINISHED":
            raise CursorCloudError("cursor_backend_run_failed")
        return result_status

    async def cancel_run(self, agent_id: str, run_id: str) -> None:
        await self._json("POST", f"/v1/agents/{agent_id}/runs/{run_id}/cancel")

    async def download_round_artifact(self, agent_id: str, position: int, max_bytes: int) -> bytes:
        listed = await self._json("GET", f"/v1/agents/{agent_id}/artifacts")
        items = listed.get("items")
        expected = {f"artifacts/cp{position}.zip", f"cp{position}.zip"}
        artifact = next(
            (item for item in items or [] if isinstance(item, dict) and item.get("path") in expected),
            None,
        )
        if artifact is None:
            raise CursorCloudError("cursor_backend_artifact_missing")
        size = artifact.get("sizeBytes")
        if not isinstance(size, int) or size < 0 or size > max_bytes:
            raise CursorCloudError("cursor_backend_artifact_too_large")
        download = await self._json(
            "GET",
            f"/v1/agents/{agent_id}/artifacts/download",
            params={"path": artifact["path"]},
        )
        url = download.get("url")
        if not isinstance(url, str) or not url.startswith("https://"):
            raise CursorCloudError("cursor_backend_response_invalid")
        try:
            async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
                async with client.stream("GET", url) as response:
                    response.raise_for_status()
                    chunks, total = [], 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > max_bytes:
                            raise CursorCloudError("cursor_backend_artifact_too_large")
                        chunks.append(chunk)
        except CursorCloudError:
            raise
        except httpx.HTTPError as error:
            raise CursorCloudError("cursor_backend_request_failed") from error
        return b"".join(chunks)


def cloud_prompt(prompt: str, position: int) -> str:
    history = (
        f"Continue the same product and conversation from the accepted cp{position - 1} state"
        if position > 1 else "This round starts the single shared product"
    )
    return "\n".join((
        prompt,
        "",
        "# Cursor Backend publication contract",
        "This is a repository-less persistent Cursor Cloud Agent workspace. Do not clone, push, or create a pull request.",
        f"{history}. Modify index.html and its supporting assets in place; do not create per-round product copies.",
        f"When complete, create artifacts/cp{position}.zip containing the current product tree at the archive root, including index.html.",
        "Exclude artifacts/, .git/, node_modules/, and any rounds/ directory from the ZIP.",
        "The ZIP must contain regular files only: no symlinks, absolute paths, or parent-directory paths.",
    ))


def _state_path(workspace: Path) -> Path:
    return workspace.parent / "state" / "cursor-backend.json"


def _read_cursor_state(workspace: Path) -> tuple[str | None, str | None]:
    try:
        payload = json.loads(_state_path(workspace).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    agent_id = payload.get("agent_id") if isinstance(payload, dict) else None
    run_id = payload.get("last_run_id") if isinstance(payload, dict) else None
    valid_agent = agent_id if isinstance(agent_id, str) and agent_id.startswith("bc-") else None
    valid_run = run_id if isinstance(run_id, str) and run_id else None
    return valid_agent, valid_run


def _read_creation_pending(workspace: Path) -> bool:
    try:
        payload = json.loads(_state_path(workspace).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("create_pending") is True


def _read_agent_id(workspace: Path) -> str | None:
    return _read_cursor_state(workspace)[0]


def _write_cursor_state(
    workspace: Path,
    agent_id: str,
    last_run_id: str | None,
    *,
    create_pending: bool = False,
) -> None:
    state = _state_path(workspace)
    state.parent.mkdir(parents=True, exist_ok=True)
    temporary = state.with_name(f"{state.name}.{uuid.uuid4().hex}.tmp")
    payload = {"version": 2, "agent_id": agent_id}
    if last_run_id is not None:
        payload["last_run_id"] = last_run_id
    if create_pending:
        payload["create_pending"] = True
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, state)


def _write_agent_id(workspace: Path, agent_id: str) -> None:
    _write_cursor_state(workspace, agent_id, None)


def clear_session_state(workspace: Path) -> None:
    """Forget the prior cloud Agent when a checkpoint rebuild starts a new branch."""
    try:
        _state_path(workspace).unlink(missing_ok=True)
    except OSError as error:
        raise CursorCloudError("cursor_backend_artifact_invalid") from error


def _preserve_runner_owned_seed(workspace: Path, replacement: Path) -> None:
    for relative in (Path("AGENTS.md"), Path(".arena"), Path("vendor") / "three"):
        source = workspace / relative
        destination = replacement / relative
        if not source.exists() or source.is_symlink():
            continue
        if destination.is_dir():
            shutil.rmtree(destination)
        elif destination.exists() or destination.is_symlink():
            destination.unlink()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination)
        elif source.is_file():
            shutil.copy2(source, destination)


def extract_round_artifact(payload: bytes, workspace: Path, position: int, max_bytes: int) -> None:
    staging = workspace.parent / "state" / f"cursor-artifact-{uuid.uuid4().hex}"
    total = 0
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            infos = archive.infolist()
            if not infos or len(infos) > 20000:
                raise CursorCloudError("cursor_backend_artifact_invalid")
            for info in infos:
                path = PurePosixPath(info.filename.replace("\\", "/"))
                if (
                    path.is_absolute()
                    or not path.parts
                    or ".." in path.parts
                    or path.parts[0] in {"artifacts", ".git", "node_modules", "rounds"}
                ):
                    raise CursorCloudError("cursor_backend_artifact_invalid")
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise CursorCloudError("cursor_backend_artifact_invalid")
                file_type = stat.S_IFMT(mode)
                if not info.is_dir() and file_type not in {0, stat.S_IFREG}:
                    raise CursorCloudError("cursor_backend_artifact_invalid")
                if not info.is_dir():
                    total += info.file_size
                    if total > max_bytes:
                        raise CursorCloudError("cursor_backend_artifact_too_large")
            archive.extractall(staging)
        if not (staging / "index.html").is_file() or (staging / "index.html").is_symlink():
            raise CursorCloudError("cursor_backend_artifact_invalid")
        replacement = workspace.parent / "state" / f"cursor-workspace-{uuid.uuid4().hex}"
        backup = workspace.parent / "state" / f"cursor-workspace-backup-{uuid.uuid4().hex}"
        shutil.copytree(staging, replacement)
        _preserve_runner_owned_seed(workspace, replacement)
        moved = False
        promoted = False
        restored = False
        try:
            if workspace.exists():
                os.replace(workspace, backup)
                moved = True
            os.replace(replacement, workspace)
            promoted = True
        except OSError:
            if workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)
            if moved and backup.exists():
                try:
                    os.replace(backup, workspace)
                except OSError:
                    shutil.copytree(backup, workspace)
                restored = True
            raise
        finally:
            shutil.rmtree(replacement, ignore_errors=True)
            if promoted or restored or not moved:
                shutil.rmtree(backup, ignore_errors=True)
    except (zipfile.BadZipFile, OSError) as error:
        if isinstance(error, CursorCloudError):
            raise
        raise CursorCloudError("cursor_backend_artifact_invalid") from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _log_event(event_name: str, payload: object, agent_id: str) -> str | None:
    if not isinstance(payload, dict):
        return None
    if event_name == "assistant" and isinstance(payload.get("text"), str):
        return json.dumps({
            "type": "assistant",
            "session_id": agent_id,
            "message": {"content": [{"type": "text", "text": payload["text"]}]},
        }, ensure_ascii=False)
    if event_name == "tool_call":
        return json.dumps({
            "type": "tool_call",
            "subtype": "completed" if payload.get("status") == "completed" else "started",
            "call_id": payload.get("callId"),
            "cloud_tool": {"name": payload.get("name"), "args": payload.get("args"), "result": payload.get("result")},
        }, ensure_ascii=False)
    if event_name == "result":
        return json.dumps({
            "type": "result",
            "subtype": "success" if payload.get("status") == "FINISHED" else "error",
            "is_error": payload.get("status") != "FINISHED",
            "result": payload.get("text", ""),
            "session_id": agent_id,
        }, ensure_ascii=False)
    if event_name == "error":
        return json.dumps({"type": "error", "message": payload.get("message", "Cursor Backend failed.")}, ensure_ascii=False)
    return None


async def run_round(workspace: Path, prompt: str, position: int, max_bytes: int, log_max_bytes: int, on_output, on_remote, model_id: str | None = None, fresh_session: bool = False) -> tuple[int, list[str], int, int, bool]:
    if fresh_session and position > 1:
        raise CursorCloudError("cursor_rebuild_predecessor_unavailable")
    key = api_key()
    if key is None:
        raise CursorCloudError("authentication_required")
    client = CursorCloudClient(key)
    lines: list[str] = []
    line_count = 0
    retained_bytes = 0
    truncated = False

    def emit(event_name: str, payload: object) -> None:
        nonlocal line_count, retained_bytes, truncated
        line = _log_event(event_name, payload, agent_id)
        if line is not None:
            line_count += 1
            size = len(line.encode("utf-8")) + 1
            if size > log_max_bytes:
                truncated = True
            else:
                while lines and (len(lines) >= 80 or retained_bytes + size > log_max_bytes):
                    retained_bytes -= len(lines.pop(0).encode("utf-8")) + 1
                    truncated = True
                lines.append(line)
                retained_bytes += size
            on_output((list(lines), line_count, retained_bytes, truncated))

    try:
        if fresh_session:
            clear_session_state(workspace)
        agent_id, previous_run_id = _read_cursor_state(workspace)
        create_pending = _read_creation_pending(workspace)
        full_prompt = cloud_prompt(prompt, position)
        if agent_id is None:
            agent_id = f"bc-{uuid.uuid4()}"
            create_pending = True
            _write_cursor_state(workspace, agent_id, None, create_pending=True)
        if create_pending:
            try:
                agent_id, run_id = await client.create_agent(
                    full_prompt, model_id, agent_id=agent_id,
                )
            except CursorCloudError as error:
                if error.code != "cursor_backend_request_failed":
                    raise
                run_id = await client.get_agent_latest_run(agent_id)
                if run_id is None:
                    raise
            requested_agent_id = _read_agent_id(workspace)
            if agent_id != requested_agent_id:
                raise CursorCloudError("cursor_backend_response_invalid")
        else:
            if previous_run_id is None:
                # Version-1 state did not record the prior run. Establish a
                # baseline before POST so a transport failure cannot mistake
                # the already-finished old run for the new one.
                previous_run_id = await client.get_agent_latest_run(agent_id)
                if previous_run_id is None:
                    raise CursorCloudError("cursor_backend_response_invalid")
                _write_cursor_state(workspace, agent_id, previous_run_id)
            try:
                run_id = await client.create_run(agent_id, full_prompt)
            except CursorCloudError as error:
                if error.code != "cursor_backend_request_failed":
                    raise
                recovered_run_id = await client.get_agent_latest_run(agent_id)
                if recovered_run_id is None or recovered_run_id == previous_run_id:
                    raise
                run_id = recovered_run_id
        _write_cursor_state(workspace, agent_id, run_id)
        on_remote((agent_id, run_id, key))
        await asyncio.wait_for(
            client.stream_run(agent_id, run_id, emit),
            timeout=max(1, int(os.environ.get("ARENA_AUTHORING_ATTEMPT_WALL_TIMEOUT_SECONDS", "3600"))),
        )
        artifact = await client.download_round_artifact(agent_id, position, max_bytes)
        extract_round_artifact(artifact, workspace, position, max_bytes)
        result = (0, list(lines), line_count, retained_bytes, truncated)
        on_output(result[1:])
        return result
    except asyncio.TimeoutError as error:
        if "agent_id" in locals() and "run_id" in locals():
            try:
                await client.cancel_run(agent_id, run_id)
            except CursorCloudError:
                pass
        raise CursorCloudError("wall_timeout") from error
    finally:
        on_remote(None)
        await client.close()


async def cancel_remote(remote: tuple[str, str, str]) -> None:
    agent_id, run_id, key = remote
    client = CursorCloudClient(key)
    try:
        await client.cancel_run(agent_id, run_id)
    finally:
        await client.close()
