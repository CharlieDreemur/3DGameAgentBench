"""Verify individual checkpoint artifacts before packaging."""

import hashlib
import stat
from pathlib import Path


EXCLUDED_NAMES = {
    ".ds_store", ".env", ".git", ".hg", ".svn", "__pycache__", "node_modules", "thumbs.db",
}


def _safe_component(value: str) -> bool:
    return bool(value) and value not in {".", ".."} and not any(char in value for char in "\\/:\x00\r\n\t")


def _safe_relative_path(value: str) -> bool:
    return bool(value) and not value.startswith("/") and all(_safe_component(part) for part in value.split("/"))


def _excluded_reason(relative: str) -> str | None:
    """Name the excluded component that keeps an artifact out of the kit, if any.

    Checkpoints copy the harness workspace verbatim, so caches, credentials and runtime state
    reach the checkpoint. They are dropped from the kit rather than rejecting the whole export,
    and every drop is recorded so the checkpoint manifest still accounts for the missing files.
    """
    for part in relative.split("/"):
        if part.casefold() in EXCLUDED_NAMES or part.casefold().startswith(".env."):
            return part.casefold()
    return None


def _read_verified_file(root: Path, relative: str, expected_size: int, expected_sha256: str) -> bytes:
    if not _safe_relative_path(relative):
        raise ValueError("artifact_unsafe")
    source = root / relative
    try:
        details = source.lstat()
        if source.is_symlink() or not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
            raise ValueError("artifact_unsafe")
        payload = source.read_bytes()
        after = source.lstat()
    except OSError as error:
        raise ValueError("artifact_unsafe") from error
    if (
        (details.st_dev, details.st_ino, details.st_mode, details.st_nlink, details.st_size)
        != (after.st_dev, after.st_ino, after.st_mode, after.st_nlink, after.st_size)
        or len(payload) != expected_size
        or hashlib.sha256(payload).hexdigest() != expected_sha256
    ):
        raise ValueError("artifact_unsafe")
    return payload
