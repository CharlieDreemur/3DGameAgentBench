"""Kimi quota-failure signals shared by the ACP provider and the execution layer.
"""

from __future__ import annotations

import re

_QUOTA_MARKERS = (
    re.compile(r"insufficient[_\s-]?quota", re.IGNORECASE),
    re.compile(r"quota[_\s-]?(?:exceeded|exhausted|depleted)", re.IGNORECASE),
    re.compile(r"billing[_\s-]?(?:hard[_\s-]?limit|limit[_\s-]?reached)", re.IGNORECASE),
    re.compile(r"(?:insufficient|not enough)[_\s-]?(?:balance|credit)", re.IGNORECASE),
    re.compile(r"you(?:'|’)?ve reached your .{0,24}usage limit", re.IGNORECASE),
    re.compile(r"quota will be refreshed", re.IGNORECASE),
    re.compile(r"(?:额度|配额|余额).{0,12}(?:不足|耗尽|用尽|已达|上限)"),
    re.compile(r"(?:用量|使用量).{0,12}(?:不足|耗尽|用尽|已达|上限)"),
)


def quota_signal(text: str) -> bool:
    """True when a harness/stderr/error text explicitly reports quota exhaustion."""
    if not text:
        return False
    return any(marker.search(text) for marker in _QUOTA_MARKERS)
