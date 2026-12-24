"""Independent artifact copies, using copy-on-write when macOS supports it."""
import ctypes
import os
from pathlib import Path
import shutil
import stat
import sys


_clonefile = None
if sys.platform == "darwin":
    try:
        _clonefile = ctypes.CDLL(None, use_errno=True).clonefile
        _clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
        _clonefile.restype = ctypes.c_int
    except AttributeError:
        pass


def copy_evaluation_file(source, target):
    """Copy bytes into an independent file; never hardlink retained evidence.

    Cloning is only an optimization for new regular writable files. Existing
    destinations and unsupported filesystems retain shutil.copyfile semantics.
    Hash validation remains the caller's responsibility on both paths.
    """
    source_path, target_path = Path(source), Path(target)
    if _clonefile is not None and not target_path.exists() and not target_path.is_symlink():
        source_stat = source_path.lstat()
        if (stat.S_ISREG(source_stat.st_mode) and source_stat.st_mode & stat.S_IWUSR
                and not getattr(source_stat, "st_flags", 0) & ~getattr(stat, "UF_COMPRESSED", 0)):
            if _clonefile(os.fsencode(source_path), os.fsencode(target_path), 0) == 0:
                return target
    return shutil.copyfile(source, target)
