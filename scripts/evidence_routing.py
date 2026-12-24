"""Backwards-compatible shim re-exporting app.services.evidence_routing."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from app.services.evidence_routing import (  # noqa: E402,F401
    CODE_KINDS,
    KNOWN_KINDS,
    NATIVE_EVENT_LOG_REQUIREMENT,
    RUNTIME_KINDS,
    STATE_TRANSITION_EVENT_REQUIREMENT,
    UNSUPPORTED_RUNTIME_KINDS,
    _UNSET,
    _kinds,
    __all__,
    alternative_evidence,
    atom_route,
    common_evidence,
    evidence_selection,
    needs_static_code,
    route_counts,
    selected_evidence_requirements,
    selected_obligations,
    unresolved_reason,
)
